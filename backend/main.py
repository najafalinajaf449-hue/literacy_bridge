"""FastAPI application for Voice-Only Bureaucracy & Literacy Bridge with Urdu & Sindhi speech."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend import database
from backend.config import DB_PATH, GEMINI_MODEL, GEMINI_TTS_MODELS
from backend.gemini_service import (
    DocumentAnalysisResult,
    GeminiService,
    normalize_audio_mime_type,
    short_audio_discovery_result,
    short_audio_voice_turn_result,
)
from backend.samples import SAMPLE_DOCUMENTS, build_sample_session_data

ALLOWED_DOCUMENT_MIME_PREFIXES = ("image/",)
ALLOWED_DOCUMENT_EXACT_MIMES = {"application/pdf"}
MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MB
BASE_DIR = Path(__file__).resolve().parent.parent

_service_singleton: GeminiService | None = None


def get_gemini_service() -> GeminiService:
    global _service_singleton
    if _service_singleton is None:
        _service_singleton = GeminiService()
    return _service_singleton


def get_db_path() -> Path:
    return database.get_effective_db_path(DB_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    database.init_db(get_db_path())
    yield


app = FastAPI(
    title="Voice-Only Bureaucracy & Literacy Bridge",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class FieldPatchRequest(BaseModel):
    confirmed_value: str


class SpeakRequest(BaseModel):
    text: str
    language: str = "urdu"
    voice: str = "Kore"
    request_seq: int | None = None
    form_id: str | None = None
    session_id: str | None = None


class SampleDocumentRequest(BaseModel):
    sample_type: str = "bisp"
    language: str = "urdu"
    include_audio: bool = False


def _clean_language(lang: str | None) -> str:
    cleaned = (lang or "urdu").strip().lower()
    return "sindhi" if cleaned in ("sindhi", "sd", "sd-pk") else "urdu"


def _gemini_retry_status(exc: Exception) -> int | None:
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    message = str(exc).upper()
    if code == 429 or "RESOURCE_EXHAUSTED" in status or "RESOURCE_EXHAUSTED" in message:
        return 429
    if code == 503 or any(
        marker in status or marker in message
        for marker in ("UNAVAILABLE", "HIGH DEMAND", "HIGH-DEMAND", "HIGH_DEMAND", "503")
    ):
        return 503
    return None


def _is_supported_document_mime(mime_type: str | None) -> bool:
    if not mime_type:
        return False
    normalized = mime_type.split(";")[0].strip().lower()
    return normalized in ALLOWED_DOCUMENT_EXACT_MIMES or normalized.startswith(
        ALLOWED_DOCUMENT_MIME_PREFIXES
    )


def _infer_mime_type(upload: UploadFile) -> str:
    if upload.content_type and upload.content_type != "application/octet-stream":
        return upload.content_type.split(";")[0].strip().lower()
    suffix = Path(upload.filename or "").suffix.lower()
    mapping = {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".heic": "image/heic",
    }
    return mapping.get(suffix, upload.content_type or "")


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": GEMINI_MODEL,
        "languages": ["urdu", "sindhi"],
        "tts_models": GEMINI_TTS_MODELS,
    }


@app.get("/api/sessions/{session_id}")
def read_session(
    session_id: str,
    db_path: Path = Depends(get_db_path),
) -> dict[str, Any]:
    session = database.get_session(session_id, db_path=db_path)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@app.get("/api/samples")
def list_samples() -> list[dict[str, Any]]:
    """List available pre-configured sample documents for one-click testing."""
    return [
        {
            "id": sample_id,
            "icon": data.get("icon", "📋"),
            "agency_en": data.get("agency_en", ""),
            "agency_ur": data.get("agency_ur", ""),
            "agency_sd": data.get("agency_sd", ""),
            "title_en": data["title_en"],
            "title_ur": data["title_ur"],
            "title_sd": data["title_sd"],
            "official_fee_en": data.get("official_fee_en", ""),
            "official_fee_ur": data.get("official_fee_ur", ""),
            "official_fee_sd": data.get("official_fee_sd", ""),
            "summary_en": data.get("summary_en", ""),
            "summary_ur": data.get("summary_ur", ""),
            "summary_sd": data.get("summary_sd", ""),
        }
        for sample_id, data in SAMPLE_DOCUMENTS.items()
    ]


@app.post("/api/sample-document")
def create_sample_document(
    body: SampleDocumentRequest,
    gemini: GeminiService = Depends(get_gemini_service),
    db_path: Path = Depends(get_db_path),
) -> dict[str, Any]:
    """Create a pre-configured official document session for one-click testing."""
    clean_lang = _clean_language(body.language)
    data = build_sample_session_data(body.sample_type, clean_lang)

    session_id = database.create_session(
        document_name=data["document_name"],
        document_type=data["document_type"],
        language=clean_lang,
        summary_en=data["summary_en"],
        summary_native=data["summary_native"],
        rules=data["rules"],
        fields=data["fields"],
        initial_turn_en=data["first_prompt_en"],
        initial_turn_native=data["first_prompt_native"],
        official_fee=data.get("official_fee", ""),
        official_fee_en=data.get("official_fee_en", ""),
        db_path=db_path,
    )

    audio_base64: str | None = None
    audio_mime: str | None = None
    if body.include_audio:
        try:
            summary_text = (data.get("summary_native") or "").strip()
            prompt_text = (data.get("first_prompt_native") or "").strip()
            if summary_text and prompt_text:
                spoken_text = f"{summary_text} {prompt_text}"
            else:
                spoken_text = prompt_text or summary_text
            if spoken_text:
                audio_result = gemini.generate_speech(text=spoken_text, language=clean_lang)
                if audio_result:
                    raw_bytes, audio_mime = audio_result
                    audio_base64 = base64.b64encode(raw_bytes).decode("ascii")
        except Exception:
            pass

    session = database.get_session(session_id, db_path=db_path)
    assert session is not None
    return {
        **session,
        "first_prompt_en": data["first_prompt_en"],
        "first_prompt_ur": data["first_prompt_native"],
        "first_prompt_native": data["first_prompt_native"],
        "official_fee": session.get("official_fee") or data.get("official_fee", ""),
        "official_fee_en": session.get("official_fee_en") or data.get("official_fee_en", ""),
        "audio_base64": audio_base64,
        "audio_mime_type": audio_mime,
    }


@app.post("/api/discover-form")
async def discover_form(
    audio: UploadFile | None = File(None),
    user_text: str | None = Form(None),
    language: str = Form("urdu"),
    include_audio: bool = Form(False),
    request_seq: int | None = Form(None),
    form_id: str | None = Form(None),
    gemini: GeminiService = Depends(get_gemini_service),
    db_path: Path = Depends(get_db_path),
) -> dict[str, Any]:
    """Voice intent-to-prototype endpoint: match request to built-in prototypes or dynamically generate form."""
    clean_lang = _clean_language(language)

    audio_bytes: bytes | None = None
    audio_mime: str | None = None
    if audio is not None:
        raw_bytes = await audio.read()
        if len(raw_bytes) > MAX_FILE_BYTES:
            raise HTTPException(status_code=400, detail="Voice audio file too large (max 20MB).")
        audio_bytes = raw_bytes
        audio_mime = normalize_audio_mime_type(audio.content_type, audio.filename)

    clean_text = (user_text or "").strip()
    short_audio = audio is not None and (not audio_bytes or len(audio_bytes) < 500)
    if not audio and not clean_text:
        raise HTTPException(status_code=400, detail="Please provide spoken audio or text request.")

    # Call Gemini to discover or dynamically build form
    if short_audio and not clean_text:
        discovery = short_audio_discovery_result(clean_lang)
    else:
        if short_audio:
            audio_bytes = None
            audio_mime = None
        try:
            if hasattr(gemini, "adiscover_form"):
                discovery = await gemini.adiscover_form(
                    user_text=clean_text or None,
                    audio_bytes=audio_bytes,
                    audio_mime_type=audio_mime,
                    language=clean_lang,
                )
            else:
                discovery = gemini.discover_form(
                    user_text=clean_text or None,
                    audio_bytes=audio_bytes,
                    audio_mime_type=audio_mime,
                    language=clean_lang,
                )
        except Exception as exc:
            retry_status = _gemini_retry_status(exc)
            if retry_status is not None:
                if clean_lang == "sindhi":
                    retry_message = "هن وقت سروس تي گهڻو بار آهي. مهرباني ڪري ٿوري دير کان پوءِ ٻيهر ڪوشش ڪريو."
                else:
                    retry_message = "اس وقت سروس پر زیادہ درخواستوں کا دباؤ ہے۔ براہِ کرم تھوڑی دیر بعد دوبارہ کوشش کریں۔"
                raise HTTPException(
                    status_code=retry_status,
                    detail=retry_message,
                ) from exc
            raise HTTPException(status_code=500, detail=f"Failed to discover form: {exc}") from exc

    # Determine intent action ('list_forms', 'open_form', or 'general_help')
    action = getattr(discovery, "action", "general_help")
    if action not in ("list_forms", "open_form", "general_help"):
        action = "general_help"

    reply = getattr(discovery, "reply", "") or getattr(discovery, "reply_native", "") or getattr(discovery, "reply_ur", "") or ""
    reply_en = getattr(discovery, "reply_en", "") or ""
    user_trans_native = (
        getattr(discovery, "user_transcript_native", "")
        or getattr(discovery, "user_transcript_ur", "")
        or clean_text
    )
    user_trans_en = getattr(discovery, "user_transcript_en", "") or clean_text

    # Only create a form session if action is strictly 'open_form' and form_data is present
    form_data_obj = getattr(discovery, "form_data", None)
    if action == "open_form" and form_data_obj is not None:
        matched = getattr(form_data_obj, "matched_prototype", None)
        if matched and matched in SAMPLE_DOCUMENTS:
            # Load official prototype
            data = build_sample_session_data(matched, clean_lang)
            first_prompt_native = data["first_prompt_native"]
            first_prompt_en = data["first_prompt_en"]
            doc_name = data["document_name"]
            doc_type = data["document_type"]
            summary_native = data["summary_native"]
            summary_en = data["summary_en"]
            rules = data["rules"]
            fields = data["fields"]
            official_fee = data.get("official_fee", "")
            official_fee_en = data.get("official_fee_en", "")
        else:
            # Dynamic Pakistani form schema generated by Gemini
            matched = None
            doc_name = (
                getattr(form_data_obj, "document_name_native", None)
                or getattr(form_data_obj, "document_name_ur", None)
                or getattr(form_data_obj, "document_name_en", None)
                or "سرڪاري درخواست فارم"
            )
            doc_type = getattr(form_data_obj, "document_type", None) or "Government Service Application"
            summary_native = (
                getattr(form_data_obj, "summary_native", None)
                or getattr(form_data_obj, "summary_ur", None)
                or getattr(form_data_obj, "summary_en", None)
                or ""
            )
            summary_en = getattr(form_data_obj, "summary_en", None) or summary_native
            raw_rules = getattr(form_data_obj, "rules", []) or []
            rules = [r.model_dump() if hasattr(r, "model_dump") else dict(r) for r in raw_rules]
            raw_fields = getattr(form_data_obj, "fields", []) or []
            fields = [f.model_dump() if hasattr(f, "model_dump") else dict(f) for f in raw_fields]
            first_prompt_native = (
                getattr(form_data_obj, "first_prompt_native", None)
                or getattr(form_data_obj, "first_prompt_ur", None)
                or getattr(form_data_obj, "first_prompt_en", None)
                or ""
            )
            first_prompt_en = getattr(form_data_obj, "first_prompt_en", None) or first_prompt_native
            official_fee = (
                getattr(form_data_obj, "official_fee_native", None)
                or getattr(form_data_obj, "official_fee_ur", None)
                or getattr(form_data_obj, "official_fee_en", None)
                or ""
            )
            official_fee_en = getattr(form_data_obj, "official_fee_en", None) or official_fee

        session_id = database.create_session(
            document_name=doc_name,
            document_type=doc_type,
            language=clean_lang,
            summary_en=summary_en,
            summary_native=summary_native,
            rules=rules,
            fields=fields,
            initial_turn_en=first_prompt_en,
            initial_turn_native=first_prompt_native,
            official_fee=official_fee,
            official_fee_en=official_fee_en,
            db_path=db_path,
        )

        audio_base64: str | None = None
        audio_out_mime: str | None = None
        spoken_for_audio = reply or first_prompt_native
        if include_audio and spoken_for_audio:
            try:
                tts_res = gemini.generate_speech(text=spoken_for_audio, language=clean_lang)
                if tts_res:
                    raw_audio, audio_out_mime = tts_res
                    audio_base64 = base64.b64encode(raw_audio).decode("ascii")
            except Exception:
                pass

        session = database.get_session(session_id, db_path=db_path)
        assert session is not None

        form_payload = {
            **session,
            "matched_prototype": matched,
            "first_prompt_en": first_prompt_en,
            "first_prompt_native": first_prompt_native,
            "first_prompt_ur": first_prompt_native,
            "official_fee": official_fee,
            "official_fee_en": official_fee_en,
            "audio_base64": audio_base64,
            "audio_mime_type": audio_out_mime,
        }

        return {
            "action": "open_form",
            "reply": reply or first_prompt_native,
            "reply_native": reply or first_prompt_native,
            "reply_en": reply_en or first_prompt_en,
            "user_transcript_en": user_trans_en,
            "user_transcript_native": user_trans_native,
            "user_transcript_ur": user_trans_native,
            "form_data": form_payload,
            "request_seq": request_seq,
            "form_id": form_id or matched or session_id,
            # Backwards compatibility for existing clients:
            **form_payload,
        }

    # Otherwise: 'list_forms' or 'general_help' (stay on home screen, no session created)
    audio_base64: str | None = None
    audio_out_mime: str | None = None
    if include_audio and reply:
        try:
            tts_res = gemini.generate_speech(text=reply, language=clean_lang)
            if tts_res:
                raw_audio, audio_out_mime = tts_res
                audio_base64 = base64.b64encode(raw_audio).decode("ascii")
        except Exception:
            pass

    return {
        "action": action,
        "reply": reply,
        "reply_native": reply,
        "reply_en": reply_en,
        "user_transcript_en": user_trans_en,
        "user_transcript_native": user_trans_native,
        "user_transcript_ur": user_trans_native,
        "form_data": None,
        "request_seq": request_seq,
        "form_id": form_id,
        "audio_base64": audio_base64,
        "audio_mime_type": audio_out_mime,
    }


@app.post("/api/speak")
def speak_text(
    body: SpeakRequest,
    gemini: GeminiService = Depends(get_gemini_service),
) -> dict[str, Any]:
    """Generate model voice in Urdu or Sindhi for arbitrary text."""
    lang = _clean_language(body.language)
    audio_res = gemini.generate_speech(text=body.text, language=lang, voice_name=body.voice)
    if not audio_res:
        return {
            "audio_base64": None,
            "mime_type": None,
            "success": False,
            "request_seq": body.request_seq,
            "form_id": body.form_id,
            "session_id": body.session_id,
        }
    audio_bytes, mime_type = audio_res
    return {
        "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
        "mime_type": mime_type,
        "success": True,
        "request_seq": body.request_seq,
        "form_id": body.form_id,
        "session_id": body.session_id,
    }


@app.post("/api/analyze-document")
async def analyze_document(
    file: UploadFile = File(...),
    language: str = Form(default="urdu"),
    include_audio: bool = Form(default=False),
    request_seq: int | None = Form(None),
    form_id: str | None = Form(None),
    gemini: GeminiService = Depends(get_gemini_service),
    db_path: Path = Depends(get_db_path),
) -> dict[str, Any]:
    clean_lang = _clean_language(language)
    mime_type = _infer_mime_type(file)
    if not _is_supported_document_mime(mime_type):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload an image (PNG/JPG/WEBP) or PDF.",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(file_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 20 MB limit.")

    file_hash = hashlib.sha256(file_bytes).hexdigest()
    cached_analysis = database.get_cached_document_analysis(file_hash, clean_lang, db_path=db_path)

    if cached_analysis is not None:
        analysis = DocumentAnalysisResult.model_validate(cached_analysis)
    else:
        try:
            if hasattr(gemini, "aanalyze_document") and not isinstance(gemini, MagicMock):
                analysis = await gemini.aanalyze_document(
                    file_bytes=file_bytes,
                    mime_type=mime_type,
                    filename=file.filename or "document",
                    language=clean_lang,
                )
            elif asyncio.iscoroutinefunction(getattr(gemini, "aanalyze_document", None)):
                analysis = await gemini.aanalyze_document(
                    file_bytes=file_bytes,
                    mime_type=mime_type,
                    filename=file.filename or "document",
                    language=clean_lang,
                )
            else:
                analysis = gemini.analyze_document(
                    file_bytes=file_bytes,
                    mime_type=mime_type,
                    filename=file.filename or "document",
                    language=clean_lang,
                )
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Document analysis failed: {exc}") from exc

        database.set_cached_document_analysis(
            file_hash, clean_lang, analysis.model_dump(), db_path=db_path
        )

    rules_dicts = [rule.model_dump() for rule in analysis.rules]
    fields_dicts = [field.model_dump() for field in analysis.fields]

    session_id = database.create_session(
        document_name=file.filename or "document",
        document_type=analysis.document_type,
        language=clean_lang,
        summary_en=analysis.summary_en,
        summary_native=analysis.summary_native,
        rules=rules_dicts,
        fields=fields_dicts,
        initial_turn_en=analysis.first_prompt_en,
        initial_turn_native=analysis.first_prompt_native,
        db_path=db_path,
    )

    audio_base64: str | None = None
    audio_mime: str | None = None
    if include_audio:
        try:
            summary_text = (analysis.summary_native or "").strip()
            prompt_text = (analysis.first_prompt_native or "").strip()
            if summary_text and prompt_text:
                spoken_text = f"{summary_text} {prompt_text}"
            else:
                spoken_text = prompt_text or summary_text
            if spoken_text:
                audio_result = gemini.generate_speech(text=spoken_text, language=clean_lang)
                if audio_result:
                    raw_bytes, audio_mime = audio_result
                    audio_base64 = base64.b64encode(raw_bytes).decode("ascii")
        except Exception:
            # Fallback gracefully if speech generation fails
            pass

    session = database.get_session(session_id, db_path=db_path)
    assert session is not None
    return {
        **session,
        "first_prompt_en": analysis.first_prompt_en,
        "first_prompt_ur": analysis.first_prompt_native,
        "first_prompt_native": analysis.first_prompt_native,
        "audio_base64": audio_base64,
        "audio_mime_type": audio_mime,
        "request_seq": request_seq,
        "form_id": form_id or session_id,
    }


@app.post("/api/voice-turn")
async def voice_turn(
    request: Request,
    session_id: str | None = Form(default=None),
    user_text: str | None = Form(default=None),
    language: str | None = Form(default=None),
    include_audio: bool = Form(default=False),
    request_seq: int | None = Form(default=None),
    form_id: str | None = Form(default=None),
    audio: UploadFile | None = File(default=None),
    gemini: GeminiService = Depends(get_gemini_service),
    db_path: Path = Depends(get_db_path),
) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type.lower():
        payload = await request.json()
        session_id = payload.get("session_id")
        user_text = payload.get("user_text")
        if language is None:
            language = payload.get("language")
        if "include_audio" in payload:
            include_audio = bool(payload.get("include_audio"))
        if request_seq is None:
            request_seq = payload.get("request_seq")
        if form_id is None:
            form_id = payload.get("form_id")

    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required.")

    session = database.get_session(session_id, db_path=db_path)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    clean_lang = _clean_language(language or session.get("language", "urdu"))

    audio_bytes: bytes | None = None
    audio_mime_type: str | None = None
    audio_uploaded = audio is not None
    if audio is not None:
        audio_bytes = await audio.read()
        if audio_bytes:
            audio_mime_type = normalize_audio_mime_type(audio.content_type, audio.filename)

    cleaned_text = user_text.strip() if user_text else None
    short_audio = audio_uploaded and (not audio_bytes or len(audio_bytes) < 500)
    if not cleaned_text and not audio_uploaded:
        raise HTTPException(
            status_code=400,
            detail="Please provide spoken text or an audio recording.",
        )

    if short_audio and not cleaned_text:
        result = short_audio_voice_turn_result(session, clean_lang)
    else:
        if short_audio:
            audio_bytes = None
            audio_mime_type = None
        try:
            if hasattr(gemini, "aprocess_voice_turn") and not isinstance(gemini, MagicMock):
                result = await gemini.aprocess_voice_turn(
                    session_data=session,
                    user_text=cleaned_text,
                    audio_bytes=audio_bytes,
                    audio_mime_type=audio_mime_type,
                    language=clean_lang,
                )
            elif asyncio.iscoroutinefunction(getattr(gemini, "aprocess_voice_turn", None)):
                result = await gemini.aprocess_voice_turn(
                    session_data=session,
                    user_text=cleaned_text,
                    audio_bytes=audio_bytes,
                    audio_mime_type=audio_mime_type,
                    language=clean_lang,
                )
            else:
                result = gemini.process_voice_turn(
                    session_data=session,
                    user_text=cleaned_text,
                    audio_bytes=audio_bytes,
                    audio_mime_type=audio_mime_type,
                    language=clean_lang,
                )
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Voice turn processing failed: {exc}") from exc

    updates_map = {item.field_key: item.value for item in result.field_updates}

    updated_session = database.update_fields_and_add_turns(
        session_id=session_id,
        field_updates=updates_map,
        user_text_en=result.user_transcript_en or (cleaned_text or ""),
        user_text_native=result.user_transcript_native or (cleaned_text or ""),
        assistant_text_en=result.reply_en,
        assistant_text_native=result.reply_native,
        mark_completed=result.all_required_completed,
        db_path=db_path,
    )
    assert updated_session is not None

    audio_base64: str | None = None
    audio_mime: str | None = None
    if include_audio:
        try:
            audio_result = gemini.generate_speech(text=result.reply_native, language=clean_lang)
            if audio_result:
                raw_bytes, audio_mime = audio_result
                audio_base64 = base64.b64encode(raw_bytes).decode("ascii")
        except Exception:
            pass

    return {
        **updated_session,
        "reply_en": result.reply_en,
        "reply_ur": result.reply_native,
        "reply_native": result.reply_native,
        "user_transcript_en": result.user_transcript_en,
        "user_transcript_native": result.user_transcript_native,
        "user_transcript_ur": result.user_transcript_native,
        "needs_clarification": result.needs_clarification,
        "next_field_key": result.next_field_key,
        "all_required_completed": result.all_required_completed,
        "updated_fields": updates_map,
        "audio_base64": audio_base64,
        "audio_mime_type": audio_mime,
        "request_seq": request_seq,
        "form_id": form_id or session_id,
    }


@app.patch("/api/sessions/{session_id}/fields/{field_key}")
def patch_field(
    session_id: str,
    field_key: str,
    body: FieldPatchRequest,
    db_path: Path = Depends(get_db_path),
) -> dict[str, Any]:
    session = database.get_session(session_id, db_path=db_path)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    known_keys = {f["field_key"] for f in session["fields"]}
    if field_key not in known_keys:
        raise HTTPException(status_code=404, detail="Field not found in session.")

    updated = database.update_fields_and_add_turns(
        session_id=session_id,
        field_updates={field_key: body.confirmed_value},
        user_text_en="",
        user_text_native="",
        assistant_text_en="",
        assistant_text_native="",
        mark_completed=all(
            (f["field_key"] == field_key and bool(body.confirmed_value.strip()))
            or (f["field_key"] != field_key and (not f["required"] or f["status"] == "confirmed"))
            for f in session["fields"]
        ),
        db_path=db_path,
    )
    assert updated is not None
    return updated


if (BASE_DIR / "frontend").exists():
    app.mount(
        "/static",
        StaticFiles(directory=str(BASE_DIR / "frontend"), check_dir=False),
        name="static",
    )

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(str(BASE_DIR / "frontend" / "index.html"))
