"""Gemini multimodal service using the official google-genai SDK with Urdu, Sindhi, and native speech."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import io
import json
import logging
import os
import time
import wave
from typing import Any, Literal, Optional

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field, model_validator

from backend import database
from backend.config import (
    GEMINI_API_KEY,
    GEMINI_API_KEYS,
    GEMINI_FALLBACK_MODELS,
    GEMINI_MODEL,
    GEMINI_TTS_MODELS,
    GOOGLE_CLOUD_LOCATION,
    GOOGLE_CLOUD_PROJECT,
    GOOGLE_GENAI_USE_VERTEXAI,
    LITERACY_BRIDGE_API_KEY,
    LITERACY_BRIDGE_API_URL,
    LITERACY_BRIDGE_TTS_URL,
    USE_GEMINI_TTS,
    setup_google_credentials,
)

logger = logging.getLogger(__name__)


def normalize_audio_mime_type(mime_type: str | None, filename: str | None = None) -> str:
    clean_mime = (mime_type or "audio/webm").split(";")[0].strip().lower()
    if clean_mime in ("application/octet-stream", ""):
        suffix = os.path.splitext(filename or "")[1].lower()
        return "audio/mp4" if suffix in (".mp4", ".m4a") else "audio/webm"
    return clean_mime


def _short_audio_replies(language: str) -> tuple[str, str]:
    if (language or "urdu").strip().lower() == "sindhi":
        return (
            "Please hold the button a little longer and speak for a moment more.",
            "مهرباني ڪري بٽڻ ٿورو وڌيڪ دٻائي رکو ۽ ذرو وڌيڪ وقت ڳالهايو.",
        )
    return (
        "Please hold the button a little longer and speak for a moment more.",
        "براہِ کرم بٹن کو تھوڑی دیر مزید دبائے رکھیں اور ذرا لمبا بولیں۔",
    )


def short_audio_voice_turn_result(
    session_data: dict[str, Any], language: str
) -> VoiceTurnResult:
    reply_en, reply_native = _short_audio_replies(language)
    next_field = next(
        (
            field.get("field_key")
            for field in session_data.get("fields", [])
            if field.get("required")
            and field.get("status") != "confirmed"
            and not field.get("confirmed_value")
        ),
        None,
    )
    return VoiceTurnResult(
        user_transcript_en="",
        user_transcript_native="",
        needs_clarification=True,
        field_updates=[],
        reply_en=reply_en,
        reply_native=reply_native,
        next_field_key=next_field,
        all_required_completed=False,
    )


def short_audio_discovery_result(language: str) -> FormDiscoveryResult:
    reply_en, reply_native = _short_audio_replies(language)
    return FormDiscoveryResult(
        action="general_help",
        reply=reply_native,
        reply_en=reply_en,
        reply_native=reply_native,
        user_transcript_en="",
        user_transcript_native="",
        form_data=None,
    )


# In-memory audio cache: (language, text) -> (audio_bytes, mime_type)
_IN_MEMORY_AUDIO_CACHE: dict[tuple[str, str], tuple[bytes, str]] = {}

# Reusable client instances: (vertexai, project, location, api_key) -> genai.Client
_CLIENT_INSTANCES: dict[tuple[bool, str, str, str], genai.Client] = {}
_GENERATION_BACKOFF_SECONDS = (0.8, 2.0)


def _configured_api_keys() -> list[str]:
    configured = os.getenv("GEMINI_API_KEYS", "")
    keys = [key.strip() for key in configured.split(",") if key.strip()]
    if keys:
        return list(dict.fromkeys(keys))
    fallback = os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()
    return [fallback] if fallback else []


def _is_rotation_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    message = str(exc).upper()
    return (
        code in (403, 429, 503)
        or any(marker in status or marker in message for marker in (
            "PERMISSION_DENIED",
            "RESOURCE_EXHAUSTED",
            "INVALID_ARGUMENT",
            "SERVICE_UNAVAILABLE",
            "UNAVAILABLE",
            "400",
            "403",
            "429",
            "503",
        ))
    )


def _is_unavailable_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    message = str(exc).upper()
    return code == 503 or any(
        marker in status or marker in message
        for marker in (
            "UNAVAILABLE",
            "HIGH DEMAND",
            "HIGH-DEMAND",
            "HIGH_DEMAND",
            "SERVER OVERLOADED",
        )
    )


def reset_client_singletons() -> None:
    """Clear cached genai.Client singletons."""
    _CLIENT_INSTANCES.clear()

# Circuit breaker for exhausted Gemini TTS models: model_name -> timestamp of 429 exhaustion
_TTS_CIRCUIT_BREAKER: dict[str, float] = {}
_TTS_CIRCUIT_BREAKER_TTL = 900.0  # 15 minutes cooldown before re-testing an exhausted model


def is_tts_model_exhausted(model_name: str) -> bool:
    """Return True if model is currently tripped by the circuit breaker."""
    exhausted_at = _TTS_CIRCUIT_BREAKER.get(model_name)
    if exhausted_at is None:
        return False
    if time.time() - exhausted_at < _TTS_CIRCUIT_BREAKER_TTL:
        return True
    _TTS_CIRCUIT_BREAKER.pop(model_name, None)
    return False


def trip_tts_circuit_breaker(model_name: str) -> None:
    """Mark a Gemini TTS model as exhausted in the circuit breaker."""
    _TTS_CIRCUIT_BREAKER[model_name] = time.time()
    logger.warning(
        "Circuit breaker TRIPPED for Gemini TTS model %s (skipping for %ds).",
        model_name,
        int(_TTS_CIRCUIT_BREAKER_TTL),
    )


def reset_tts_circuit_breaker() -> None:
    """Clear all tripped circuit breakers."""
    _TTS_CIRCUIT_BREAKER.clear()

URDU_SCRIPT_INSTRUCTION = (
    "CRITICAL SCRIPT RULE (URDU): Every field ending in '_native' or '_ur' "
    "(summary_native, rule_native, label_native, description_native, first_prompt_native, "
    "user_transcript_native, reply_native) MUST be written in authentic, natural Urdu script "
    "(اردو رسم الخط, e.g. 'یہ سرکاری امداد کا فارم ہے') using simple, everyday spoken Urdu words. "
    "NEVER write Roman Urdu (such as 'Yeh form hai' or 'Aap ka naam'). "
    "Keep English ('_en') fields clear, warm, and concise."
)

SINDHI_SCRIPT_INSTRUCTION = (
    "CRITICAL SCRIPT RULE (SINDHI): Every field ending in '_native' or '_ur' "
    "(summary_native, rule_native, label_native, description_native, first_prompt_native, "
    "user_transcript_native, reply_native) MUST be written in authentic Perso-Arabic Sindhi script "
    "(سنڌي رسم الخط, e.g. 'هي بينظير انڪم سپورٽ جو فارم آهي') using genuine Sindhi characters "
    "(ٻ، ڄ، ڌ، ڳ، ڱ، ڻ، ڙ، ٺ، ڦ، ڇ) and natural spoken Sindhi vocabulary. "
    "NEVER write Roman Sindhi, and NEVER substitute Hindi or Urdu phrasing. "
    "Keep English ('_en') fields clear, warm, and concise."
)


def get_language_instructions(language: str) -> tuple[str, str, str]:
    """Return language name, script name, and system prompt instruction."""
    normalized = (language or "urdu").strip().lower()
    if normalized == "sindhi":
        return "Sindhi", "سنڌي رسم الخط", SINDHI_SCRIPT_INSTRUCTION
    return "Urdu", "اردو رسم الخط", URDU_SCRIPT_INSTRUCTION


def _normalize_sindhi_for_urdu_tts(text: str) -> str:
    replacements = (
        ("ٻ", "ب"),
        ("ڀ", "بھ"),
        ("ٺ", "ٹھ"),
        ("ٽ", "ٹ"),
        ("ٿ", "تھ"),
        ("ڄ", "ج"),
        ("ڃ", "نج"),
        ("ڇ", "چھ"),
        ("ڌ", "دھ"),
        ("ڊ", "ڈ"),
        ("ڍ", "ڈھ"),
        ("ڏ", "ڈ"),
        ("ڙ", "ڑ"),
        ("ڦ", "پھ"),
        ("ڪ", "ک"),
        ("ڳ", "گ"),
        ("گھ", "گھ"),
        ("ڱ", "نگ"),
        ("ڻ", "ن"),
        ("۽", "اور"),
        ("۾", "میں"),
    )
    for source, target in replacements:
        text = text.replace(source, target)
    return text


def pcm_to_riff_wav(
    pcm_bytes: bytes,
    channels: int = 1,
    sample_width: int = 2,
    frame_rate: int = 24000,
) -> bytes:
    """Wrap raw 24kHz 16-bit PCM audio in a valid RIFF WAV header for browser audio playback."""
    if pcm_bytes.startswith(b"RIFF"):
        return pcm_bytes
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(frame_rate)
        wav_file.writeframes(pcm_bytes)
    return buf.getvalue()


def synthesize_literacy_bridge_tts(
    text: str,
    language: str = "urdu",
    voice_name: str = "default",
    timeout: float = 8.0,
    tts_url: str | None = None,
    api_key: str | None = None,
) -> tuple[bytes, str] | None:
    """Synthesize speech using Literacy Bridge dedicated credits TTS API or proxy endpoint.

    Prioritized when LITERACY_BRIDGE_TTS_URL or LITERACY_BRIDGE_API_KEY or LITERACY_BRIDGE_API_URL is configured.
    Supports Sindhi and Urdu. Accepts raw audio stream or JSON payload containing base64 audio.
    """
    clean_text = (text or "").strip()
    if not clean_text:
        return None

    resolved_tts_url = (tts_url or os.getenv("LITERACY_BRIDGE_TTS_URL") or LITERACY_BRIDGE_TTS_URL or "").strip()
    api_url = (os.getenv("LITERACY_BRIDGE_API_URL") or LITERACY_BRIDGE_API_URL or "").strip()
    if not resolved_tts_url and api_url:
        resolved_tts_url = f"{api_url.rstrip('/')}/api/speak"

    if not resolved_tts_url:
        return None

    resolved_key = (api_key or os.getenv("LITERACY_BRIDGE_API_KEY") or LITERACY_BRIDGE_API_KEY or "").strip()
    clean_lang = (language or "urdu").strip().lower()
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "audio/*, application/json",
    }
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"
        headers["X-API-Key"] = resolved_key

    payload = {
        "text": clean_text,
        "language": clean_lang,
        "voice": voice_name,
    }

    try:
        import httpx
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(resolved_tts_url, json=payload, headers=headers)
            if resp.status_code == 200:
                content_type = resp.headers.get("content-type", "").lower()
                if "audio" in content_type:
                    mime = "audio/mpeg" if ("mpeg" in content_type or "mp3" in content_type) else "audio/wav"
                    return resp.content, mime
                # Try parsing JSON with audio_base64 or audio
                try:
                    data = resp.json()
                    b64_audio = data.get("audio_base64") or data.get("audio")
                    if b64_audio:
                        raw = base64.b64decode(b64_audio)
                        mime = data.get("mime_type") or "audio/mpeg"
                        return raw, mime
                except Exception:
                    if len(resp.content) > 100:
                        return resp.content, "audio/mpeg"
            else:
                logger.warning(
                    "Literacy Bridge TTS returned status %d: %s",
                    resp.status_code,
                    resp.text[:200],
                )
    except Exception as exc:
        logger.warning("Literacy Bridge TTS request failed: %s", exc)

    return None


async def _async_edge_tts(text: str, language: str) -> tuple[bytes, str] | None:
    """Generate speech using the configured Edge Urdu voice with clean error catching and normalization."""
    try:
        import edge_tts
        try:
            from edge_tts.exceptions import NoAudioReceived
        except ImportError:
            NoAudioReceived = Exception  # type: ignore[misc, assignment]
    except ImportError:
        logger.error("edge-tts is not installed. Add it to requirements.txt.")
        return None

    clean_lang = (language or "urdu").strip().lower()
    synthesis_text = (
        _normalize_sindhi_for_urdu_tts(text) if clean_lang == "sindhi" else text
    )
    # Strip zero-width and invisible directional markers that trip NoAudioReceived
    for zw in ("\u200b", "\u200c", "\u200d", "\ufeff", "\u200e", "\u200f"):
        synthesis_text = synthesis_text.replace(zw, "")
    synthesis_text = synthesis_text.strip()
    if not synthesis_text:
        return None

    voice_candidates = [
        "ur-PK-UzmaNeural",
        "ur-PK-AsadNeural",
        "ur-IN-GulNeural",
        "hi-IN-SwaraNeural",
    ]

    for voice in voice_candidates:
        try:
            comm = edge_tts.Communicate(synthesis_text, voice=voice)
            chunks: list[bytes] = []
            async for chunk in comm.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    chunks.append(chunk["data"])
            data = b"".join(chunks)
            if data:
                return (data, "audio/mpeg")
        except (NoAudioReceived, Exception) as exc:
            logger.warning(
                "edge-tts voice %s failed for %s: %r",
                voice,
                clean_lang,
                exc,
            )
            continue

    logger.warning("All edge-tts voice candidates failed for %s text: %s", clean_lang, text[:40])
    return None


def generate_edge_tts_backup(text: str, language: str = "urdu") -> tuple[bytes, str] | None:
    """Synchronous safe wrapper for edge-tts generation."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(lambda: asyncio.run(_async_edge_tts(text, language))).result()
    return asyncio.run(_async_edge_tts(text, language))


def synthesize_google_cloud_tts(
    api_key: str,
    text: str,
    language: str = "sindhi",
) -> tuple[bytes, str] | None:
    """Call Google Cloud Text-to-Speech using API key or Application Default Credentials.

    Authenticates via client_options={"api_key": api_key} or direct HTTP call to
    https://texttospeech.googleapis.com/v1/text:synthesize?key={api_key}.
    In Vertex AI mode with ADC, initializes TextToSpeechClient without api_key.
    For Sindhi, tries 'sd-IN' first, falling back to 'ur-IN' and 'hi-IN'.
    For Urdu, tries 'ur-IN', 'ur-PK', and 'hi-IN'.
    Returns (mp3_bytes, 'audio/mpeg') on success, or None on failure.
    """
    clean_text = (text or "").strip()
    clean_key = (api_key or "").strip()
    if not clean_text:
        return None

    # Ensure credentials file is written if GOOGLE_CREDENTIALS_JSON is set
    setup_google_credentials()

    if not clean_key and not GOOGLE_GENAI_USE_VERTEXAI:
        return None

    clean_lang = (language or "sindhi").strip().lower()
    if clean_lang == "sindhi":
        voice_candidates = ["sd-IN", "ur-IN", "hi-IN"]
    else:
        voice_candidates = ["ur-IN", "ur-PK", "hi-IN"]

    # 1. Attempt google-cloud-texttospeech client if installed
    try:
        from google.cloud import texttospeech
        if clean_key:
            client = texttospeech.TextToSpeechClient(client_options={"api_key": clean_key})
        else:
            client = texttospeech.TextToSpeechClient()
        synthesis_input = texttospeech.SynthesisInput(text=clean_text)
        audio_config = texttospeech.AudioConfig(audio_encoding=texttospeech.AudioEncoding.MP3)

        for lang_code in voice_candidates:
            try:
                voice = texttospeech.VoiceSelectionParams(language_code=lang_code)
                resp = client.synthesize_speech(
                    input=synthesis_input,
                    voice=voice,
                    audio_config=audio_config,
                )
                if resp.audio_content:
                    logger.info("Google Cloud TTS client generated speech with voice %s", lang_code)
                    return (resp.audio_content, "audio/mpeg")
            except Exception as exc:
                err_msg = str(exc)
                logger.debug("Google Cloud TTS client voice %s failed: %s", lang_code, exc)
                if "401" in err_msg or "403" in err_msg or "PermissionDenied" in err_msg or "Unauthenticated" in err_msg:
                    logger.warning("Google Cloud TTS client unauthorized or disabled: %s", exc)
                    break
                continue
    except (ImportError, Exception) as exc:
        logger.debug("Google Cloud TTS client library unavailable: %s", exc)

    if not clean_key:
        return None

    # 2. Direct HTTP call via httpx or urllib to https://texttospeech.googleapis.com/v1/text:synthesize?key={clean_key}
    url = f"https://texttospeech.googleapis.com/v1/text:synthesize?key={clean_key}"
    for lang_code in voice_candidates:
        payload = {
            "input": {"text": clean_text},
            "voice": {"languageCode": lang_code},
            "audioConfig": {"audioEncoding": "MP3"},
        }
        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": clean_key,
        }

        # Try httpx first
        try:
            import httpx
            with httpx.Client(timeout=8.0) as http_client:
                resp = http_client.post(url, json=payload, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    audio_content = data.get("audioContent")
                    if audio_content:
                        audio_bytes = base64.b64decode(audio_content)
                        logger.info("Google Cloud TTS HTTP generated speech with voice %s", lang_code)
                        return (audio_bytes, "audio/mpeg")
                elif resp.status_code in (401, 403):
                    logger.warning(
                        "Google Cloud TTS HTTP returned status %d (%s). Skipping further Cloud TTS attempts.",
                        resp.status_code,
                        resp.text[:120],
                    )
                    break
                else:
                    logger.debug(
                        "Google Cloud TTS HTTP voice %s returned status %d: %s",
                        lang_code,
                        resp.status_code,
                        resp.text[:120],
                    )
        except ImportError:
            # Fallback to urllib.request if httpx is missing
            try:
                import urllib.request
                req_data = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(url, data=req_data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        audio_content = data.get("audioContent")
                        if audio_content:
                            audio_bytes = base64.b64decode(audio_content)
                            logger.info("Google Cloud TTS urllib generated speech with voice %s", lang_code)
                            return (audio_bytes, "audio/mpeg")
            except Exception as exc:
                logger.debug("Google Cloud TTS urllib voice %s failed: %s", lang_code, exc)
                continue
        except Exception as exc:
            logger.debug("Google Cloud TTS HTTP voice %s request failed: %s", lang_code, exc)
            continue

    logger.debug("Google Cloud TTS candidates exhausted for %s", clean_lang)
    return None


class ExtractedRule(BaseModel):
    rule_en: str = Field(description="Plain-language rule, deadline, or warning in English.")
    rule_native: str = Field(
        description="Plain-language rule, deadline, or warning in authentic Urdu (اردو) or Sindhi (سنڌي) script."
    )
    rule_ur: Optional[str] = Field(
        default=None,
        description="Mirrored alias for backward compatibility with Urdu/Sindhi script.",
    )
    importance: Literal["critical", "important", "info"] = "important"

    @model_validator(mode="after")
    def sync_ur_field(self) -> ExtractedRule:
        if not self.rule_ur and self.rule_native:
            self.rule_ur = self.rule_native
        elif not self.rule_native and self.rule_ur:
            self.rule_native = self.rule_ur
        return self


class ExtractedField(BaseModel):
    field_key: str = Field(description="Short snake_case identifier, e.g. full_name, cnic_number.")
    label_en: str = Field(description="Human-friendly field label in English.")
    label_native: str = Field(
        description="Human-friendly field label in authentic Urdu (اردو) or Sindhi (سنڌي) script."
    )
    label_ur: Optional[str] = Field(default=None, description="Mirrored alias for backward compatibility.")
    description_en: str = Field(default="", description="Simple explanation of what to provide in English.")
    description_native: str = Field(
        default="",
        description="Simple explanation of what to provide in authentic Urdu (اردو) or Sindhi (سنڌي) script."
    )
    description_ur: Optional[str] = Field(default=None, description="Mirrored alias for backward compatibility.")
    required: bool = True
    confirmed_value: Optional[str] = Field(
        default=None,
        description="Value only if already clearly filled in on the uploaded document; otherwise null.",
    )

    @model_validator(mode="after")
    def sync_ur_fields(self) -> ExtractedField:
        if not self.label_ur and self.label_native:
            self.label_ur = self.label_native
        elif not self.label_native and self.label_ur:
            self.label_native = self.label_ur

        if not self.description_ur and self.description_native:
            self.description_ur = self.description_native
        elif not self.description_native and self.description_ur:
            self.description_native = self.description_ur
        return self


class DocumentAnalysisResult(BaseModel):
    document_type: str = Field(
        description="Category such as Welfare Form, Medical Notice, Government Application."
    )
    language: str = Field(
        default="urdu",
        description="Selected language code or name ('urdu' or 'sindhi').",
    )
    summary_en: str = Field(
        description="Warm, empathetic spoken-style explanation of what this document is and what the user needs to do, in simple English."
    )
    summary_native: str = Field(
        description="Warm, empathetic spoken-style explanation in natural Urdu (اردو) or Sindhi (سنڌي) script, never Romanized."
    )
    summary_ur: Optional[str] = Field(default=None, description="Mirrored alias for backward compatibility.")
    rules: list[ExtractedRule] = Field(default_factory=list)
    fields: list[ExtractedField] = Field(default_factory=list)
    first_prompt_en: str = Field(
        description="Empathetic opening and first step-by-step question for the first missing field in English."
    )
    first_prompt_native: str = Field(
        description="Empathetic opening and first step-by-step question in natural Urdu (اردو) or Sindhi (سنڌي) script."
    )
    first_prompt_ur: Optional[str] = Field(default=None, description="Mirrored alias for backward compatibility.")

    @model_validator(mode="after")
    def sync_ur_fields(self) -> DocumentAnalysisResult:
        if not self.summary_ur and self.summary_native:
            self.summary_ur = self.summary_native
        elif not self.summary_native and self.summary_ur:
            self.summary_native = self.summary_ur

        if not self.first_prompt_ur and self.first_prompt_native:
            self.first_prompt_ur = self.first_prompt_native
        elif not self.first_prompt_native and self.first_prompt_ur:
            self.first_prompt_native = self.first_prompt_ur
        return self


class FieldUpdate(BaseModel):
    field_key: str = Field(description="Exact field_key from the form's field list.")
    value: str = Field(description="Confirmed value provided by the user.")


class VoiceTurnResult(BaseModel):
    user_transcript_en: str = Field(description="User's message or audio understood in English.")
    user_transcript_native: str = Field(
        description="User's message or audio understood in authentic Urdu (اردو) or Sindhi (سنڌي) script."
    )
    user_transcript_ur: Optional[str] = Field(default=None, description="Mirrored alias for backward compatibility.")
    needs_clarification: bool = Field(
        default=False,
        description="True if user speech was muffled, noisy, ambiguous, incomplete, or numbers/names were unclear so clarification is requested before confirming values.",
    )
    field_updates: list[FieldUpdate] = Field(
        default_factory=list,
        description="Any form fields confirmed or corrected by the user in this turn.",
    )
    reply_en: str = Field(
        description="Empathetic, clear spoken-style response in English confirming values, answering questions, and asking the next missing field."
    )
    reply_native: str = Field(
        description="Empathetic, clear spoken-style response in authentic Urdu (اردو) or Sindhi (سنڌي) script."
    )
    reply_ur: Optional[str] = Field(default=None, description="Mirrored alias for backward compatibility.")
    next_field_key: Optional[str] = Field(
        default=None,
        description="The field_key of the next missing field to ask about, or null if all required fields are complete.",
    )
    all_required_completed: bool = Field(
        default=False,
        description="True when all required fields now have confirmed values.",
    )

    @model_validator(mode="after")
    def sync_ur_fields(self) -> VoiceTurnResult:
        if not self.user_transcript_ur and self.user_transcript_native:
            self.user_transcript_ur = self.user_transcript_native
        elif not self.user_transcript_native and self.user_transcript_ur:
            self.user_transcript_native = self.user_transcript_ur

        if not self.reply_ur and self.reply_native:
            self.reply_ur = self.reply_native
        elif not self.reply_native and self.reply_ur:
            self.reply_native = self.reply_ur
        return self


class DiscoveredFormData(BaseModel):
    matched_prototype: Optional[str] = Field(
        default=None,
        description="Exact prototype ID if query matches one of: 'domicile', 'bisp', 'sehat', 'flood_relief'. Otherwise null if dynamic form generation is needed.",
    )
    document_name_en: str = Field(
        default="",
        description="Official name of the form in English.",
    )
    document_name_native: str = Field(
        default="",
        description="Official name of the form in authentic Urdu or Sindhi script.",
    )
    document_name_ur: Optional[str] = Field(default=None)
    document_type: str = Field(
        default="Official Government Form",
        description="Classification e.g. government_id, welfare_benefit, health_service, certificate, relief_subsidy, etc.",
    )
    issuing_authority_en: str = Field(
        default="",
        description="Department or authority in English.",
    )
    issuing_authority_native: str = Field(
        default="",
        description="Department or authority in Urdu or Sindhi script.",
    )
    issuing_authority_ur: Optional[str] = Field(default=None)
    official_fee_en: str = Field(
        default="Official Fee: Free (Rs. 0)",
        description="Official fee or 'Official Fee: Free (Rs. 0)' in English.",
    )
    official_fee_native: str = Field(
        default="سرڪاري فيس: مفت (0 رپيا)",
        description="Official fee or 'مفت (0 روپيا)' in Urdu or Sindhi.",
    )
    official_fee_ur: Optional[str] = Field(default=None)
    summary_en: str = Field(
        default="",
        description="Clear plain-language explanation of what this form is for, who qualifies, and why no middleman/agent is needed.",
    )
    summary_native: str = Field(
        default="",
        description="Clear plain-language explanation in Urdu or Sindhi script.",
    )
    summary_ur: Optional[str] = Field(default=None)
    rules: list[ExtractedRule] = Field(
        default_factory=list,
        description="Key eligibility criteria, official documents required, and anti-fraud warnings.",
    )
    fields: list[ExtractedField] = Field(
        default_factory=list,
        description="List of fields to collect in natural order.",
    )
    first_prompt_en: str = Field(
        default="",
        description="Spoken greeting and question asking for the very first field in English.",
    )
    first_prompt_native: str = Field(
        default="",
        description="Spoken greeting and question asking for the very first field in Urdu or Sindhi.",
    )
    first_prompt_ur: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def sync_ur_fields(self) -> DiscoveredFormData:
        if not self.document_name_ur and self.document_name_native:
            self.document_name_ur = self.document_name_native
        elif not self.document_name_native and self.document_name_ur:
            self.document_name_native = self.document_name_ur

        if not self.issuing_authority_ur and self.issuing_authority_native:
            self.issuing_authority_ur = self.issuing_authority_native
        elif not self.issuing_authority_native and self.issuing_authority_ur:
            self.issuing_authority_native = self.issuing_authority_ur

        if not self.official_fee_ur and self.official_fee_native:
            self.official_fee_ur = self.official_fee_native
        elif not self.official_fee_native and self.official_fee_ur:
            self.official_fee_native = self.official_fee_ur

        if not self.summary_ur and self.summary_native:
            self.summary_ur = self.summary_native
        elif not self.summary_native and self.summary_ur:
            self.summary_native = self.summary_ur

        if not self.first_prompt_ur and self.first_prompt_native:
            self.first_prompt_ur = self.first_prompt_native
        elif not self.first_prompt_native and self.first_prompt_ur:
            self.first_prompt_native = self.first_prompt_ur
        return self


class FormDiscoveryResult(BaseModel):
    action: Literal["list_forms", "open_form", "general_help"] = Field(
        default="general_help",
        description="Strictly one of: 'list_forms', 'open_form', or 'general_help'.",
    )
    reply: str = Field(
        default="",
        description="Natural spoken response in the selected language (Sindhi Perso-Arabic script or Urdu Nastaliq script).",
    )
    reply_en: Optional[str] = Field(
        default=None,
        description="English translation of the spoken reply.",
    )
    reply_native: Optional[str] = Field(default=None)
    reply_ur: Optional[str] = Field(default=None)
    user_transcript_en: str = Field(
        default="",
        description="User's query transcribed or translated into English.",
    )
    user_transcript_native: str = Field(
        default="",
        description="User's query transcribed in authentic Urdu (اردو) or Sindhi (سنڌي) script.",
    )
    user_transcript_ur: Optional[str] = Field(default=None)
    form_data: Optional[DiscoveredFormData] = Field(
        default=None,
        description="Populated ONLY when action == 'open_form', otherwise null.",
    )

    def __init__(self, **data: Any):
        legacy_keys = {
            "matched_prototype",
            "document_name_en",
            "document_name_native",
            "document_name_ur",
            "document_type",
            "issuing_authority_en",
            "issuing_authority_native",
            "issuing_authority_ur",
            "official_fee_en",
            "official_fee_native",
            "official_fee_ur",
            "summary_en",
            "summary_native",
            "summary_ur",
            "rules",
            "fields",
            "first_prompt_en",
            "first_prompt_native",
            "first_prompt_ur",
        }
        if "form_data" not in data and any(k in data for k in legacy_keys):
            form_dict = {k: data.pop(k) for k in legacy_keys if k in data}
            data["form_data"] = DiscoveredFormData(**form_dict)
            if "action" not in data:
                data["action"] = "open_form"
        if not data.get("reply"):
            if data.get("reply_native"):
                data["reply"] = data["reply_native"]
            elif data.get("form_data") and (data["form_data"].first_prompt_native or data["form_data"].summary_native):
                data["reply"] = data["form_data"].first_prompt_native or data["form_data"].summary_native
            else:
                data["reply"] = ""
        super().__init__(**data)

    @model_validator(mode="after")
    def sync_reply_and_native(self) -> FormDiscoveryResult:
        if not self.reply and self.reply_native:
            self.reply = self.reply_native
        elif not self.reply_native and self.reply:
            self.reply_native = self.reply
        if not self.reply_ur and self.reply:
            self.reply_ur = self.reply

        if not self.user_transcript_ur and self.user_transcript_native:
            self.user_transcript_ur = self.user_transcript_native
        elif not self.user_transcript_native and self.user_transcript_ur:
            self.user_transcript_native = self.user_transcript_ur

        if self.action != "open_form":
            self.form_data = None
        elif self.action == "open_form" and self.form_data is None:
            self.form_data = DiscoveredFormData()
        return self

    @property
    def matched_prototype(self) -> Optional[str]:
        return self.form_data.matched_prototype if self.form_data else None

    @property
    def document_name_native(self) -> str:
        return self.form_data.document_name_native if self.form_data else ""

    @property
    def document_name_ur(self) -> Optional[str]:
        return self.form_data.document_name_ur if self.form_data else None

    @property
    def document_name_en(self) -> str:
        return self.form_data.document_name_en if self.form_data else ""

    @property
    def document_type(self) -> str:
        return self.form_data.document_type if self.form_data else "Official Government Form"

    @property
    def summary_native(self) -> str:
        return self.form_data.summary_native if self.form_data else ""

    @property
    def summary_ur(self) -> Optional[str]:
        return self.form_data.summary_ur if self.form_data else None

    @property
    def summary_en(self) -> str:
        return self.form_data.summary_en if self.form_data else ""

    @property
    def rules(self) -> list[ExtractedRule]:
        return self.form_data.rules if self.form_data else []

    @property
    def fields(self) -> list[ExtractedField]:
        return self.form_data.fields if self.form_data else []

    @property
    def first_prompt_native(self) -> str:
        return self.form_data.first_prompt_native if self.form_data else ""

    @property
    def first_prompt_ur(self) -> Optional[str]:
        return self.form_data.first_prompt_ur if self.form_data else None

    @property
    def first_prompt_en(self) -> str:
        return self.form_data.first_prompt_en if self.form_data else ""

    @property
    def official_fee_native(self) -> str:
        return self.form_data.official_fee_native if self.form_data else ""

    @property
    def official_fee_ur(self) -> Optional[str]:
        return self.form_data.official_fee_ur if self.form_data else None

    @property
    def official_fee_en(self) -> str:
        return self.form_data.official_fee_en if self.form_data else ""


def is_retryable_gemini_error(exc: Exception) -> bool:
    """Check if the error is 503 UNAVAILABLE, 429 RESOURCE_EXHAUSTED, or server overload."""
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    msg = str(exc).upper()

    if code in (429, 503):
        return True
    if "429" in msg or "RESOURCE_EXHAUSTED" in status or "RESOURCE_EXHAUSTED" in msg:
        return True
    if "503" in msg or "UNAVAILABLE" in status or "UNAVAILABLE" in msg:
        return True
    if code in (500, 502, 504) or "BAD GATEWAY" in msg or "GATEWAY TIMEOUT" in msg:
        return True
    return False


class GeminiService:
    """Wrapper around google-genai Client with retry, exponential backoff, and model fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        fallback_models: list[str] | None = None,
        tts_models: list[str] | None = None,
        use_gemini_tts: bool | None = None,
        max_attempts_per_model: int = 3,
        initial_backoff_seconds: float = 1.0,
        vertexai: bool | None = None,
        project: str | None = None,
        location: str | None = None,
    ) -> None:
        vertex_mode_enabled = (
            os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "false").strip().lower() == "true"
        )
        self.vertexai = vertex_mode_enabled and bool(vertexai is not False)

        # Ensure credentials file is written if GOOGLE_CREDENTIALS_JSON is set
        setup_google_credentials()

        default_loc = "global" if self.vertexai else "us-central1"
        self.project = (
            project
            if project is not None
            else os.getenv("GOOGLE_CLOUD_PROJECT", GOOGLE_CLOUD_PROJECT)
        ).strip()
        self.location = (
            location
            if location is not None
            else os.getenv("GOOGLE_CLOUD_LOCATION", default_loc)
        ).strip() or default_loc

        if self.vertexai:
            self.api_keys: list[str] = []
        elif api_key is not None:
            self.api_keys = [api_key.strip()] if api_key.strip() else []
        else:
            self.api_keys = _configured_api_keys()
        self.api_key = self.api_keys[0] if self.api_keys else ""

        default_primary = GEMINI_MODEL
        default_chain = [default_primary, *GEMINI_FALLBACK_MODELS]

        primary = model or default_primary

        fallbacks = fallback_models if fallback_models is not None else GEMINI_FALLBACK_MODELS

        self.models: list[str] = list(
            dict.fromkeys([primary, *fallbacks, *default_chain])
        )
        self.model = self.models[0]

        if tts_models is not None:
            self.tts_models: list[str] = list(dict.fromkeys(m.strip() for m in tts_models if m.strip()))
        else:
            default_tts = [
                "gemini-3.8-flash-tts",
                "gemini-3.8-flash-lite-tts",
                "gemini-2.5-flash-tts",
            ]
            self.tts_models: list[str] = list(dict.fromkeys([*GEMINI_TTS_MODELS, *default_tts]))
        self.use_gemini_tts: bool = (
            use_gemini_tts if use_gemini_tts is not None else USE_GEMINI_TTS
        )

        self.max_attempts_per_model = max(1, max_attempts_per_model)
        self.initial_backoff_seconds = initial_backoff_seconds
        self._custom_model_passed = bool(model or fallback_models)
        self._client: genai.Client | None = None

    def _get_client(self, api_key: str | None = None) -> genai.Client:
        selected_key = (api_key if api_key is not None else self.api_key).strip()
        if self._client is not None and (self.vertexai or selected_key == self.api_key):
            return self._client

        # Ensure credentials file is written and env var set before initializing genai.Client
        setup_google_credentials()
        if not self.project and os.getenv("GOOGLE_CLOUD_PROJECT"):
            self.project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()

        client_key = (self.vertexai, self.project, self.location, selected_key)
        if client_key in _CLIENT_INSTANCES:
            client = _CLIENT_INSTANCES[client_key]
            if self.vertexai or selected_key == self.api_key:
                self._client = client
            return client

        if self.vertexai:
            client_kwargs: dict[str, Any] = {"vertexai": True}
            if self.project:
                client_kwargs["project"] = self.project
            if self.location:
                client_kwargs["location"] = self.location
            # Do NOT pass api_key when vertexai=True
            client = genai.Client(**client_kwargs)
        else:
            if not selected_key:
                raise RuntimeError(
                    "GEMINI_API_KEYS or GEMINI_API_KEY is not configured. Add a Google AI Studio key to your .env file, or set GOOGLE_GENAI_USE_VERTEXAI=true."
                )
            client = genai.Client(api_key=selected_key)

        _CLIENT_INSTANCES[client_key] = client
        if self.vertexai or selected_key == self.api_key:
            self._client = client
        return client

    def _generate_with_rotation(
        self,
        contents: list[Any],
        config: types.GenerateContentConfig | None = None,
        models: list[str] | None = None,
    ) -> types.GenerateContentResponse:
        """Try every configured key/model pair after quota or service failures."""
        keys = [""] if self.vertexai else self.api_keys
        if not keys:
            raise RuntimeError(
                "GEMINI_API_KEYS or GEMINI_API_KEY is not configured. Add a Google AI Studio key to your .env file."
            )
        models_to_try = models or self.models
        last_error: Exception | None = None
        for key_index, key in enumerate(keys, start=1):
            for model_name in models_to_try:
                for retry_index in range(len(_GENERATION_BACKOFF_SECONDS) + 1):
                    try:
                        client = self._get_client(key if key else None)
                        request = {"model": model_name, "contents": contents}
                        if config is not None:
                            request["config"] = config
                        return client.models.generate_content(**request)
                    except Exception as exc:
                        last_error = exc
                        status = str(getattr(exc, "status", "") or "").upper()
                        if _is_unavailable_error(exc):
                            if retry_index < len(_GENERATION_BACKOFF_SECONDS):
                                delay = _GENERATION_BACKOFF_SECONDS[retry_index]
                                logger.warning(
                                    "Gemini model %s is temporarily unavailable; retrying key slot %d in %.1fs: %s",
                                    model_name,
                                    key_index,
                                    delay,
                                    exc,
                                )
                                time.sleep(delay)
                                continue
                        if _is_rotation_error(exc) or _is_unavailable_error(exc) or "NOT_FOUND" in status:
                            logger.warning(
                                "Gemini request failed for key slot %d and model %s; rotating: %s",
                                key_index,
                                model_name,
                                exc,
                            )
                            break
                        raise
        if last_error is not None:
            raise last_error
        raise RuntimeError("No Gemini API keys or models are configured.")

    def _generate_with_fallback(
        self,
        *,
        contents: list[Any],
        config: types.GenerateContentConfig,
        models: list[str] | None = None,
    ) -> types.GenerateContentResponse:
        """Generate content while rotating through configured keys and models."""
        return self._generate_with_rotation(contents, config, models)

    async def _agenerate_with_fallback(
        self,
        *,
        contents: list[Any],
        config: types.GenerateContentConfig,
        models: list[str] | None = None,
    ) -> types.GenerateContentResponse:
        """Asynchronously call Gemini models with bounded backoff and rotation."""
        return await self._agenerate_with_rotation(contents, config, models)

    async def _agenerate_with_rotation(
        self,
        contents: list[Any],
        config: types.GenerateContentConfig | None = None,
        models: list[str] | None = None,
    ) -> types.GenerateContentResponse:
        """Try every configured key/model pair with bounded retries for 503s."""
        keys = [""] if self.vertexai else self.api_keys
        if not keys:
            raise RuntimeError(
                "GEMINI_API_KEYS or GEMINI_API_KEY is not configured. Add a Google AI Studio key to your .env file."
            )
        last_error: Exception | None = None
        for key_index, key in enumerate(keys, start=1):
            for model_name in models or self.models:
                for retry_index in range(len(_GENERATION_BACKOFF_SECONDS) + 1):
                    try:
                        client = self._get_client(key if key else None)
                        request = {"model": model_name, "contents": contents}
                        if config is not None:
                            request["config"] = config
                        return await client.aio.models.generate_content(**request)
                    except Exception as exc:
                        last_error = exc
                        status = str(getattr(exc, "status", "") or "").upper()
                        if _is_unavailable_error(exc):
                            if retry_index < len(_GENERATION_BACKOFF_SECONDS):
                                delay = _GENERATION_BACKOFF_SECONDS[retry_index]
                                logger.warning(
                                    "Gemini model %s is temporarily unavailable; retrying key slot %d in %.1fs: %s",
                                    model_name,
                                    key_index,
                                    delay,
                                    exc,
                                )
                                await asyncio.sleep(delay)
                                continue
                        if _is_rotation_error(exc) or _is_unavailable_error(exc) or "NOT_FOUND" in status:
                            logger.warning(
                                "Gemini request failed for key slot %d and model %s; rotating: %s",
                                key_index,
                                model_name,
                                exc,
                            )
                            break
                        raise
        if last_error is not None:
            raise last_error
        raise RuntimeError("No Gemini API keys or models are configured.")

    def synthesize_literacy_bridge_tts(
        self,
        text: str,
        language: str = "urdu",
        voice_name: str = "default",
        timeout: float = 8.0,
        tts_url: str | None = None,
        api_key: str | None = None,
    ) -> tuple[bytes, str] | None:
        """Call Literacy Bridge dedicated credits TTS API or proxy."""
        return synthesize_literacy_bridge_tts(
            text=text,
            language=language,
            voice_name=voice_name,
            timeout=timeout,
            tts_url=tts_url,
            api_key=api_key,
        )

    def synthesize_google_cloud_tts(
        self,
        text: str,
        language: str = "sindhi",
    ) -> tuple[bytes, str] | None:
        """Call Google Cloud Text-to-Speech using self.api_key or ADC credentials in Vertex AI mode."""
        return synthesize_google_cloud_tts(self.api_key, text, language=language)

    def synthesize_speech(
        self,
        *,
        text: str,
        language: str = "urdu",
        voice_name: str = "Aoede",
    ) -> tuple[bytes, str]:
        """Synthesize spoken audio in Urdu or Sindhi with language-smart routing and caching."""
        return self.generate_speech(text=text, language=language, voice_name=voice_name)

    def generate_speech(
        self,
        *,
        text: str,
        language: str = "urdu",
        voice_name: str = "Aoede",
    ) -> tuple[bytes, str]:
        """Generate spoken audio in Urdu or Sindhi with language-smart routing and persistent caching.

        Routing:
        - Sindhi: Gemini native TTS first (gemini-3.8-flash-tts, gemini-3.8-flash-lite-tts, gemini-2.5-flash-tts)
          with authentic Sindhi pronunciation instructions. If tripped by circuit breaker or failed,
          falls back to Google Cloud Text-to-Speech (sd-IN -> ur-IN -> hi-IN) using GEMINI_API_KEY directly,
          and finally to edge-tts.
        - Urdu: edge-tts (ur-PK-UzmaNeural) first for natural Urdu speech with zero Gemini TTS quota usage.
          Falls back to Google Cloud TTS, then to Gemini TTS only if edge-tts fails.
        - Circuit Breaker: Tripped on 429 RESOURCE_EXHAUSTED so exhausted gemini-*-tts models are skipped
          immediately on subsequent calls without looping.
        - Persistent SQLite (tts_cache table in app.db) and in-memory cache prevent re-synthesizing
          identical text, saving latency and quota.
        """
        cleaned_text = (text or "").strip()
        if not cleaned_text:
            return (b"", "audio/wav")

        clean_lang = (language or "urdu").strip().lower()
        cache_key = f"{clean_lang}:{cleaned_text}"

        # 1. In-memory cache check
        if cache_key in _IN_MEMORY_AUDIO_CACHE:
            return _IN_MEMORY_AUDIO_CACHE[cache_key]

        # 2. SQLite persistent cache check (tts_cache table)
        try:
            cached_db = database.get_cached_audio(clean_lang, cleaned_text)
            if cached_db:
                _IN_MEMORY_AUDIO_CACHE[cache_key] = cached_db
                return cached_db
        except Exception as exc:
            logger.debug("Database cache read skipped: %s", exc)

        audio_bytes: bytes | None = None
        audio_mime: str = "audio/mpeg"

        # 0. Prioritize Literacy Bridge dedicated credits TTS API if configured
        lb_tts_url = os.getenv("LITERACY_BRIDGE_TTS_URL") or LITERACY_BRIDGE_TTS_URL
        lb_api_key = os.getenv("LITERACY_BRIDGE_API_KEY") or LITERACY_BRIDGE_API_KEY
        lb_api_url = os.getenv("LITERACY_BRIDGE_API_URL") or LITERACY_BRIDGE_API_URL
        if lb_tts_url or lb_api_key or lb_api_url:
            try:
                lb_res = self.synthesize_literacy_bridge_tts(
                    cleaned_text,
                    language=clean_lang,
                    voice_name=voice_name,
                    tts_url=lb_tts_url,
                    api_key=lb_api_key,
                )
                if lb_res:
                    audio_bytes, audio_mime = lb_res
            except Exception as exc:
                logger.debug("Literacy Bridge TTS call failed: %s", exc)

        if not audio_bytes and not self.vertexai:
            edge_res = generate_edge_tts_backup(cleaned_text, language=clean_lang)
            if edge_res:
                audio_bytes, audio_mime = edge_res
        elif not audio_bytes and clean_lang == "sindhi":
            # --- SINDHI ROUTING: Gemini native TTS first for authentic Sindhi speech ---
            # Prioritize active 2026 Vertex AI TTS models: gemini-3.8-flash-tts, gemini-3.8-flash-lite-tts, gemini-2.5-flash-tts
            sindhi_models: list[str] = []
            vertex_tts_candidates = [
                "gemini-3.8-flash-tts",
                "gemini-3.8-flash-lite-tts",
                "gemini-2.5-flash-tts",
            ]
            for candidate in vertex_tts_candidates:
                if candidate in self.tts_models and candidate not in sindhi_models:
                    sindhi_models.append(candidate)
            for candidate in self.tts_models:
                if candidate not in sindhi_models:
                    sindhi_models.append(candidate)
            if not sindhi_models:
                sindhi_models = list(vertex_tts_candidates)

            # Filter out models that are currently tripped by the circuit breaker (e.g. 429 quota exhaustion)
            available_sindhi_models = [m for m in sindhi_models if not is_tts_model_exhausted(m)]

            client = None
            if available_sindhi_models:
                try:
                    client = self._get_client()
                except Exception as exc:
                    logger.warning("Gemini client unavailable for Sindhi TTS (%s).", exc)
            else:
                logger.info("Circuit breaker active: all Gemini TTS models exhausted for Sindhi, skipping Gemini TTS.")

            if client is not None and available_sindhi_models:
                prompt = (
                    "Read the following text aloud in natural, authentic spoken Sindhi (سنڌي رسم الخط) "
                    "with clear, warm, natural Sindhi pronunciation. Speak with natural human cadence. "
                    "Do not add any introduction, greeting, or extra commentary:\n\n"
                    f"{cleaned_text}"
                )
                speech_config = types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                    )
                )

                for model_name in available_sindhi_models:
                    try:
                        resp = client.models.generate_content(
                            model=model_name,
                            contents=[prompt],
                            config=types.GenerateContentConfig(
                                response_modalities=["AUDIO"],
                                speech_config=speech_config,
                            ),
                        )
                        for cand in getattr(resp, "candidates", []) or []:
                            content = getattr(cand, "content", None)
                            parts = getattr(content, "parts", []) or []
                            for part in parts:
                                inline = getattr(part, "inline_data", None)
                                if inline and getattr(inline, "data", None):
                                    raw_bytes = inline.data
                                    wav_bytes = pcm_to_riff_wav(raw_bytes, channels=1, sample_width=2, frame_rate=24000)
                                    audio_bytes = wav_bytes
                                    audio_mime = "audio/wav"
                                    break
                            if audio_bytes:
                                break
                        if audio_bytes:
                            break
                    except Exception as exc:
                        err_str = str(exc)
                        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str.upper():
                            trip_tts_circuit_breaker(model_name)
                        logger.warning("Gemini Sindhi TTS model %s failed: %s", model_name, exc)
                        continue

            # Fall back to Google Cloud TTS (sd-IN -> ur-IN -> hi-IN) if Gemini native TTS failed or was circuit-broken
            if not audio_bytes:
                logger.info("Engaging Google Cloud TTS fallback for Sindhi audio.")
                cloud_res = self.synthesize_google_cloud_tts(cleaned_text, language="sindhi")
                if cloud_res:
                    audio_bytes, audio_mime = cloud_res

            # Fall back to edge-tts only if both Gemini native TTS and Google Cloud TTS failed
            if not audio_bytes:
                logger.info("Engaging edge-tts fallback for Sindhi audio.")
                backup_res = generate_edge_tts_backup(cleaned_text, language="sindhi")
                if backup_res:
                    audio_bytes, audio_mime = backup_res

        elif not audio_bytes:
            # --- URDU (AND OTHER) ROUTING: edge-tts (ur-PK-UzmaNeural) first to save Gemini quota ---
            edge_res = generate_edge_tts_backup(cleaned_text, language=clean_lang)
            if edge_res:
                audio_bytes, audio_mime = edge_res
            else:
                logger.info("Edge-tts unavailable for %s; attempting Google Cloud TTS fallback.", clean_lang)
                cloud_res = self.synthesize_google_cloud_tts(cleaned_text, language=clean_lang)
                if cloud_res:
                    audio_bytes, audio_mime = cloud_res
                else:
                    logger.info("Google Cloud TTS unavailable for %s; attempting Gemini TTS fallback.", clean_lang)
                    available_tts_models = [m for m in self.tts_models if not is_tts_model_exhausted(m)]
                    client = None
                    if available_tts_models:
                        try:
                            client = self._get_client()
                        except Exception as exc:
                            logger.warning("Gemini client unavailable for %s TTS fallback (%s).", clean_lang, exc)

                    if client is not None and available_tts_models:
                        lang_name, lang_script, _ = get_language_instructions(clean_lang)
                        prompt = (
                            f"Read the following text aloud in natural, authentic spoken {lang_name} ({lang_script}). "
                            f"Speak warmly, calmly, and clearly with natural human cadence. "
                            f"Do not add any introduction, greeting, or extra commentary:\n\n{cleaned_text}"
                        )
                        speech_config = types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                            )
                        )
                        for model_name in available_tts_models:
                            try:
                                resp = client.models.generate_content(
                                    model=model_name,
                                    contents=[prompt],
                                    config=types.GenerateContentConfig(
                                        response_modalities=["AUDIO"],
                                        speech_config=speech_config,
                                    ),
                                )
                                for cand in getattr(resp, "candidates", []) or []:
                                    content = getattr(cand, "content", None)
                                    parts = getattr(content, "parts", []) or []
                                    for part in parts:
                                        inline = getattr(part, "inline_data", None)
                                        if inline and getattr(inline, "data", None):
                                            raw_bytes = inline.data
                                            wav_bytes = pcm_to_riff_wav(raw_bytes, channels=1, sample_width=2, frame_rate=24000)
                                            audio_bytes = wav_bytes
                                            audio_mime = "audio/wav"
                                            break
                                    if audio_bytes:
                                        break
                                if audio_bytes:
                                    break
                            except Exception as exc:
                                err_str = str(exc)
                                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str.upper():
                                    trip_tts_circuit_breaker(model_name)
                                logger.warning("Gemini TTS fallback model %s failed: %s", model_name, exc)
                                continue

        # Ultimate fallback: minimal silent WAV so client playback never breaks
        if not audio_bytes:
            logger.error("All TTS engines failed for text: %s", cleaned_text[:40])
            audio_bytes = pcm_to_riff_wav(b"\x00\x00" * 2400, channels=1, sample_width=2, frame_rate=24000)
            audio_mime = "audio/wav"

        result = (audio_bytes, audio_mime)
        # Store in caches
        _IN_MEMORY_AUDIO_CACHE[cache_key] = result
        try:
            database.set_cached_audio(clean_lang, cleaned_text, audio_bytes, audio_mime)
        except Exception as exc:
            logger.debug("Database cache write skipped: %s", exc)

        return result

    def _build_analysis_request(
        self,
        *,
        file_bytes: bytes,
        mime_type: str,
        filename: str = "document",
        language: str = "urdu",
    ) -> tuple[list[Any], types.GenerateContentConfig]:
        lang_name, lang_script, script_instruction = get_language_instructions(language)

        system_instruction = (
            f"You are a kind, patient, empathetic community helper assisting people with low literacy "
            f"or unfamiliarity with bureaucracy. You speak in warm, simple, spoken-style everyday {lang_name} "
            f"and plain English—never stiff legal or bureaucratic jargon. "
            f"Carefully read the uploaded government, medical, or welfare document (image or PDF). "
            f"Extract: (1) what the document is, (2) important rules, deadlines, eligibility conditions, "
            f"or warnings, (3) every field the person needs to fill or confirm (with snake_case field_key), "
            f"and (4) a gentle spoken explanation plus the very first question to help them get started. "
            f"{script_instruction}"
        )

        prompt = (
            f"Analyze this uploaded document ({filename}). "
            f"Selected user language: {lang_name}. "
            f"Provide simple, reassuring spoken-style explanations in both English and {lang_name} script ({lang_script}). "
            f"Never use Romanized text in any '_native' or '_ur' field. "
            f"If there are no fillable fields (e.g. an informational notice), still include key confirmation "
            f"or follow-up action items if helpful, or an empty fields list if none apply."
        )

        contents = [
            types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
            prompt,
        ]
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=DocumentAnalysisResult,
            temperature=0.2,
        )
        return contents, config

    def _parse_analysis_response(
        self, response: types.GenerateContentResponse, language: str
    ) -> DocumentAnalysisResult:
        if response.parsed is not None and isinstance(response.parsed, DocumentAnalysisResult):
            parsed = response.parsed
            parsed.language = language
            return parsed
        res = DocumentAnalysisResult.model_validate_json(response.text)
        res.language = language
        return res

    def analyze_document(
        self,
        *,
        file_bytes: bytes,
        mime_type: str,
        filename: str = "document",
        language: str = "urdu",
    ) -> DocumentAnalysisResult:
        """Analyze an image or PDF document and extract rules, fields, and bilingual guidance."""
        contents, config = self._build_analysis_request(
            file_bytes=file_bytes, mime_type=mime_type, filename=filename, language=language
        )
        response = self._generate_with_fallback(contents=contents, config=config)
        return self._parse_analysis_response(response, language)

    async def aanalyze_document(
        self,
        *,
        file_bytes: bytes,
        mime_type: str,
        filename: str = "document",
        language: str = "urdu",
    ) -> DocumentAnalysisResult:
        """Asynchronously analyze an image or PDF document using client.aio."""
        contents, config = self._build_analysis_request(
            file_bytes=file_bytes, mime_type=mime_type, filename=filename, language=language
        )
        response = await self._agenerate_with_fallback(contents=contents, config=config)
        return self._parse_analysis_response(response, language)

    def _build_voice_turn_request(
        self,
        *,
        session_data: dict[str, Any],
        user_text: str | None = None,
        audio_bytes: bytes | None = None,
        audio_mime_type: str | None = None,
        language: str = "urdu",
    ) -> tuple[list[Any], types.GenerateContentConfig, list[str]]:
        if not user_text and not audio_bytes:
            raise ValueError("Either user_text or audio_bytes must be provided.")

        lang_name, lang_script, script_instruction = get_language_instructions(language)

        fields = session_data.get("fields", [])
        unfilled_fields = [
            f for f in fields
            if f.get("required") and f.get("status") != "confirmed" and not f.get("confirmed_value")
        ]
        active_target_field = unfilled_fields[0] if unfilled_fields else None

        system_instruction = (
            f"You are a kind, patient, empathetic voice assistant helping someone complete a form or "
            f"understand a bureaucratic/medical/welfare notice. Speak warmly in simple everyday {lang_name} "
            f"and plain English. Keep responses concise (1-2 short sentences) so they sound natural and synthesize quickly when read aloud.\n\n"
            f"SPEECH COMPREHENSION & ACCURACY RULES ({lang_name}):\n"
            f"1. Accurately understand spoken Urdu and Sindhi, including numbers (Urdu: ایک، دو، تین... vs Sindhi: ھڪ، ٻه، ٽي، چار، پنج، ڇھ، ست، اٺ، نو، ڏھ), "
            f"Pakistani CNIC numbers (13 digits: 5 digits - 7 digits - 1 digit), phone numbers, names, and mixed Pakistani vocabulary.\n"
            f"2. Transcribe accurately what was heard into user_transcript_native ({lang_script}) and user_transcript_en.\n"
            f"3. STRICT ACCURACY / DO NOT GUESS: If the audio is unclear, cut off, noisy, muffled, or ambiguous, DO NOT guess or force-fill any field. "
            f"Instead: set needs_clarification = true, leave field_updates empty (or only update definitely clear fields), and in reply_native/reply_en "
            f"politely ask the user in {lang_name} to repeat or clarify only that specific item.\n"
            f"4. When information is clearly provided, extract the confirmed value into field_updates with its exact field_key, confirm it warmly, and ask for the next missing field.\n"
            f"{script_instruction}"
        )

        context_payload = {
            "language": language,
            "document_type": session_data.get("document_type"),
            "summary_en": session_data.get("summary_en"),
            "summary_native": session_data.get("summary_native") or session_data.get("summary_ur"),
            "rules": session_data.get("rules", []),
            "all_fields": fields,
            "unfilled_fields": unfilled_fields,
            "active_target_field": active_target_field,
            "recent_turns": session_data.get("turns", [])[-8:],
        }

        parts: list[Any] = [
            f"Current form session state (JSON):\n{json.dumps(context_payload, ensure_ascii=False)}"
        ]
        if active_target_field:
            parts.append(
                f"Active target field being requested: {active_target_field.get('field_key')} "
                f"('{active_target_field.get('label_native') or active_target_field.get('label_ur')}' / '{active_target_field.get('label_en')}')."
            )

        if audio_bytes and len(audio_bytes) >= 500:
            clean_mime = normalize_audio_mime_type(audio_mime_type)
            parts.append(
                types.Part.from_bytes(
                    data=audio_bytes,
                    mime_type=clean_mime,
                )
            )
            parts.append(
                f"Carefully listen to the user's audio above. Transcribe accurately in {lang_name} ({lang_script}) "
                f"and English. If audio is unclear, noisy or incomplete, set needs_clarification = true."
            )
        if user_text:
            parts.append(f"User said: {user_text}")

        parts.append(
            f"Update confirmed fields in field_updates (unless unclear/noisy, in which case set needs_clarification=true), "
            f"and guide the user to the next missing required field. "
            f"Always write all '_native' and '_ur' fields in proper {lang_name} script ({lang_script}), never Romanized."
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=VoiceTurnResult,
            temperature=0.2,
        )

        voice_models = self.models
        return parts, config, voice_models

    def _parse_voice_turn_response(
        self, response: types.GenerateContentResponse
    ) -> VoiceTurnResult:
        if response.parsed is not None and isinstance(response.parsed, VoiceTurnResult):
            return response.parsed
        return VoiceTurnResult.model_validate_json(response.text)

    def process_voice_turn(
        self,
        *,
        session_data: dict[str, Any],
        user_text: str | None = None,
        audio_bytes: bytes | None = None,
        audio_mime_type: str | None = None,
        language: str = "urdu",
    ) -> VoiceTurnResult:
        """Process a spoken/text user turn, extract field values, and guide the next step."""
        if audio_bytes is not None and len(audio_bytes) < 500:
            if not user_text:
                return short_audio_voice_turn_result(session_data, language)
            audio_bytes = None
            audio_mime_type = None
        contents, config, models = self._build_voice_turn_request(
            session_data=session_data,
            user_text=user_text,
            audio_bytes=audio_bytes,
            audio_mime_type=audio_mime_type,
            language=language,
        )
        response = self._generate_with_fallback(contents=contents, config=config, models=models)
        return self._parse_voice_turn_response(response)

    async def aprocess_voice_turn(
        self,
        *,
        session_data: dict[str, Any],
        user_text: str | None = None,
        audio_bytes: bytes | None = None,
        audio_mime_type: str | None = None,
        language: str = "urdu",
    ) -> VoiceTurnResult:
        """Asynchronously process a spoken/text user turn using client.aio."""
        if audio_bytes is not None and len(audio_bytes) < 500:
            if not user_text:
                return short_audio_voice_turn_result(session_data, language)
            audio_bytes = None
            audio_mime_type = None
        contents, config, models = self._build_voice_turn_request(
            session_data=session_data,
            user_text=user_text,
            audio_bytes=audio_bytes,
            audio_mime_type=audio_mime_type,
            language=language,
        )
        response = await self._agenerate_with_fallback(contents=contents, config=config, models=models)
        return self._parse_voice_turn_response(response)

    def _build_discover_form_request(
        self,
        *,
        user_text: str | None = None,
        audio_bytes: bytes | None = None,
        audio_mime_type: str | None = None,
        language: str = "urdu",
    ) -> tuple[list[Any], types.GenerateContentConfig, list[str]]:
        clean_lang = (language or "urdu").strip().lower()
        if clean_lang not in ("urdu", "sindhi"):
            clean_lang = "urdu"
        lang_name, lang_script, lang_instruction = get_language_instructions(clean_lang)

        system_instruction = (
            f"You are LiteracyBridge, an empathetic, conversational AI civic assistant in Pakistan helping citizens "
            f"via voice interaction in {lang_name} ({lang_script}) and English.\n\n"
            f"{lang_instruction}\n\n"
            f"Built-in official prototypes in the system:\n"
            f"1) 'domicile': سنڌ ڊوميسائل ۽ پي آر سي (Sindh Domicile & PRC Form-P) - District Administration / DC Office. (Official Fee: Rs. 200 via Bank Challan)\n"
            f"2) 'bisp': بينظير ڪفالت / 8171 فارم (BISP Kafalat / 8171 Registration) - Benazir Income Support Programme. (Official Fee: Free / Rs. 0)\n"
            f"3) 'sehat': صحت سهولت هيلٿ ڪارڊ (Sehat Sahulat Health Card) - Free Medical Treatment Registration. (Official Fee: Free / Rs. 0)\n"
            f"4) 'flood_relief': زرعي ۽ ٻوڏ امداد فارم (Sindh Agricultural & Flood Relief) - Revenue & Relief Department. (Official Fee: Free / Rs. 0)\n\n"
            f"INTENT CLASSIFICATION & ROUTING RULES:\n"
            f"You must strictly classify the user's intent into one of three actions:\n\n"
            f"1. action = 'list_forms':\n"
            f"   - When the user asks what forms are available, asks for a list of forms, or asks 'what can you do?' "
            f"     (e.g., 'ڪهڙا فارم موجود آهن؟', 'کون سے فارم دستیاب ہیں؟', 'tell me the names of available forms', 'فارمن جا نالا ٻڌايو', 'آپ کیا کر سکتے ہیں؟').\n"
            f"   - Set form_data = null.\n"
            f"   - In 'reply', warmly speak in {lang_name} ({lang_script}) clearly listing the 4 built-in forms:\n"
            f"     1. سنڌ ڊوميسائل ۽ پي آر سي (Sindh Domicile & PRC)\n"
            f"     2. بينظير ڪفالت / 8171 فارم (BISP Kafalat)\n"
            f"     3. صحت سهولت هيلٿ ڪارڊ (Sehat Sahulat Health Card)\n"
            f"     4. زرعي ۽ ٻوڏ امداد فارم (Sindh Agricultural & Flood Relief)\n"
            f"     and explicitly state that they can also ask for any other government form by name or scan an uploaded paper document.\n\n"
            f"2. action = 'open_form':\n"
            f"   - ONLY when the user EXPLICITLY names or requests a specific form to open or fill "
            f"     (e.g., 'مجھے ڈومیسائل چاہیے', 'اوپن بينظير فارم', 'سندھ ڈومیسائل کھولو', 'Open Domicile', 'I need BISP form', 'Fill Birth Certificate', 'مجھے برتھ سرٹیفکیٹ بنوانا ہے').\n"
            f"   - In 'reply', provide a warm, concise 1-sentence confirmation in {lang_name} ({lang_script}) confirming that you are opening that form.\n"
            f"   - Populate 'form_data':\n"
            f"     * If matching one of the 4 built-in prototypes ('domicile', 'bisp', 'sehat', 'flood_relief'), set matched_prototype to that exact key.\n"
            f"     * If asking for ANY OTHER official Pakistani document (e.g., NADRA CNIC, Birth Certificate / Form-B, Nikahnama / Marriage Registration, Passport, Driving License, Pension Claim):\n"
            f"       Set matched_prototype = null, and dynamically generate a complete form schema in form_data with document_name_en, document_name_native, issuing_authority_en, issuing_authority_native, official_fee_en, official_fee_native, summary_en, summary_native, rules (2 to 4), fields (3 to 6 key fields to collect), and first_prompt_en, first_prompt_native.\n\n"
            f"3. action = 'general_help':\n"
            f"   - For greetings ('السلام علیکم', 'ہیلو', 'سلام ادا', 'صبح بخیر'), conversational questions, or unclear requests.\n"
            f"   - Set form_data = null.\n"
            f"   - In 'reply', answer politely and warmly in {lang_name} ({lang_script}), explaining that you are their civic assistant, and invite them to speak the name of any form they need or ask what forms are available.\n\n"
            f"Always write 'reply' in authentic, beautiful {lang_name} ({lang_script}), never in Romanized English script."
        )

        parts: list[Any] = []
        if audio_bytes and len(audio_bytes) >= 500:
            clean_mime = normalize_audio_mime_type(audio_mime_type)
            parts.append(
                types.Part.from_bytes(
                    data=audio_bytes,
                    mime_type=clean_mime,
                )
            )
            parts.append(
                f"Listen carefully to the user's voice in {lang_name} ({lang_script}) or Urdu or English. "
                f"Classify their intent ('list_forms', 'open_form', or 'general_help') and provide the appropriate response."
            )
        if user_text:
            parts.append(f"User message: {user_text}")

        parts.append(
            f"Determine action ('list_forms', 'open_form', or 'general_help'). "
            f"Populate form_data ONLY when action == 'open_form', otherwise set form_data = null. "
            f"Always provide warm spoken reply in {lang_name} script ({lang_script})."
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=FormDiscoveryResult,
            temperature=0.2,
        )

        voice_models = self.models
        return parts, config, voice_models

    def _parse_discover_form_response(
        self, response: types.GenerateContentResponse
    ) -> FormDiscoveryResult:
        if response.parsed is not None and isinstance(response.parsed, FormDiscoveryResult):
            return response.parsed
        return FormDiscoveryResult.model_validate_json(response.text)

    def discover_form(
        self,
        *,
        user_text: str | None = None,
        audio_bytes: bytes | None = None,
        audio_mime_type: str | None = None,
        language: str = "urdu",
    ) -> FormDiscoveryResult:
        """Discover a form prototype or generate a dynamic form from spoken audio or text."""
        if audio_bytes is not None and len(audio_bytes) < 500:
            if not user_text:
                return short_audio_discovery_result(language)
            audio_bytes = None
            audio_mime_type = None
        contents, config, models = self._build_discover_form_request(
            user_text=user_text,
            audio_bytes=audio_bytes,
            audio_mime_type=audio_mime_type,
            language=language,
        )
        response = self._generate_with_fallback(contents=contents, config=config, models=models)
        return self._parse_discover_form_response(response)

    async def adiscover_form(
        self,
        *,
        user_text: str | None = None,
        audio_bytes: bytes | None = None,
        audio_mime_type: str | None = None,
        language: str = "urdu",
    ) -> FormDiscoveryResult:
        """Asynchronously discover a form prototype or generate a dynamic form from spoken audio or text."""
        if audio_bytes is not None and len(audio_bytes) < 500:
            if not user_text:
                return short_audio_discovery_result(language)
            audio_bytes = None
            audio_mime_type = None
        contents, config, models = self._build_discover_form_request(
            user_text=user_text,
            audio_bytes=audio_bytes,
            audio_mime_type=audio_mime_type,
            language=language,
        )
        response = await self._agenerate_with_fallback(contents=contents, config=config, models=models)
        return self._parse_discover_form_response(response)
