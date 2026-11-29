"""Application configuration loaded from environment variables."""

import json
import logging
import os
from pathlib import Path
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def setup_google_credentials(target_path: Path | str = "/tmp/gcp-key.json") -> Path | None:
    """If GOOGLE_CREDENTIALS_JSON is set in the environment, write it to /tmp/gcp-key.json
    and set os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/tmp/gcp-key.json".
    Also extracts project_id into GOOGLE_CLOUD_PROJECT if not already configured.
    """
    raw_creds = os.getenv("GOOGLE_CREDENTIALS_JSON", "")
    if not raw_creds.strip():
        existing = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        return Path(existing) if existing else None

    credential_content = raw_creds
    trimmed_creds = raw_creds.strip()
    # Strip surrounding single or double quotes if present
    if (trimmed_creds.startswith("'") and trimmed_creds.endswith("'")) or (
        trimmed_creds.startswith('"') and trimmed_creds.endswith('"')
    ):
        credential_content = trimmed_creds[1:-1].strip()

    parsed = None
    try:
        parsed = json.loads(credential_content)
    except Exception as exc:
        logger.warning("Could not parse GOOGLE_CREDENTIALS_JSON as JSON: %s", exc)

    target = Path(target_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_text(credential_content, encoding="utf-8")
        try:
            target.chmod(0o600)
        except OSError:
            pass
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(target)
        logger.info("Wrote Google service account credentials to %s", target)
    except OSError as exc:
        logger.error("Failed to write GOOGLE_CREDENTIALS_JSON to %s: %s", target, exc)
        return None

    if isinstance(parsed, dict):
        proj_id = str(parsed.get("project_id", "")).strip()
        if proj_id:
            if not os.getenv("GOOGLE_CLOUD_PROJECT"):
                os.environ["GOOGLE_CLOUD_PROJECT"] = proj_id
            global GOOGLE_CLOUD_PROJECT
            try:
                GOOGLE_CLOUD_PROJECT = proj_id
            except NameError:
                pass

    return target


def is_path_writable(target: Path) -> bool:
    """Test whether target path and its directory are writable."""
    try:
        if str(target) == ":memory:":
            return True
        if target.exists():
            if not os.access(target, os.W_OK):
                return False
            # Directory must also be writable for SQLite journal/lock files
            test_file = target.parent / f".write_test_{os.getpid()}_{id(target)}"
            try:
                with open(test_file, "a") as f:
                    pass
                test_file.unlink(missing_ok=True)
                return True
            except OSError:
                return False
        else:
            parent = target.parent
            parent.mkdir(parents=True, exist_ok=True)
            test_file = parent / f".write_test_{os.getpid()}_{id(target)}"
            with open(test_file, "a") as f:
                pass
            test_file.unlink(missing_ok=True)
            return True
    except OSError:
        return False


def resolve_db_path(candidate_path: Path | str | None = None) -> Path:
    """Resolve database path, falling back to /tmp/app.db if target directory/filesystem is read-only or running on Vercel."""
    if os.getenv("VERCEL"):
        return Path("/tmp/app.db")
    candidate = (
        Path(candidate_path)
        if candidate_path is not None
        else Path(os.getenv("DB_PATH", str(BASE_DIR / "app.db")))
    )
    if is_path_writable(candidate):
        return candidate
    logger.warning(
        "Target database path %s is not writable (read-only filesystem). Falling back to /tmp/app.db",
        candidate,
    )
    return Path("/tmp/app.db")


# Setup credentials from environment on import
setup_google_credentials()

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
raw_gemini_keys = os.getenv("GEMINI_API_KEYS", "").strip()
GEMINI_API_KEYS: list[str] = [k.strip() for k in raw_gemini_keys.split(",") if k.strip()]
if not GEMINI_API_KEYS and GEMINI_API_KEY:
    GEMINI_API_KEYS = [GEMINI_API_KEY]
elif GEMINI_API_KEYS and not GEMINI_API_KEY:
    GEMINI_API_KEY = GEMINI_API_KEYS[0]

# Literacy Bridge Credits API & Dedicated TTS configuration
LITERACY_BRIDGE_API_URL: str = os.getenv("LITERACY_BRIDGE_API_URL", "").strip().rstrip("/")
LITERACY_BRIDGE_API_KEY: str = os.getenv("LITERACY_BRIDGE_API_KEY", "").strip()
LITERACY_BRIDGE_TTS_URL: str = os.getenv("LITERACY_BRIDGE_TTS_URL", "").strip()

# Google Cloud Vertex AI configuration
GOOGLE_GENAI_USE_VERTEXAI: bool = os.getenv(
    "GOOGLE_GENAI_USE_VERTEXAI", "false"
).strip().lower() in ("true", "1", "yes")
GOOGLE_CLOUD_PROJECT: str = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
_default_location = "global" if GOOGLE_GENAI_USE_VERTEXAI else "us-central1"
GOOGLE_CLOUD_LOCATION: str = (
    os.getenv("GOOGLE_CLOUD_LOCATION", _default_location).strip() or _default_location
)

# Active multimodal model and fallback chain
GEMINI_MODEL: str = "gemini-3.5-flash-lite"

GEMINI_FALLBACK_MODELS: list[str] = ["gemini-3.8-flash"]

# Dedicated Gemini Native Audio/TTS models with automatic fallback
# Primary is gemini-3.8-flash-tts on Vertex AI
_default_tts = (
    "gemini-3.8-flash-tts,gemini-3.8-flash-lite-tts,gemini-2.5-flash-tts"
    if GOOGLE_GENAI_USE_VERTEXAI
    else "gemini-3.8-flash-tts,gemini-3.8-flash-lite-tts,gemini-2.5-flash-tts"
)
_raw_tts = os.getenv("GEMINI_TTS_MODELS", _default_tts)
GEMINI_TTS_MODELS: list[str] = list(
    dict.fromkeys(m.strip() for m in _raw_tts.split(",") if m.strip())
)

# TTS provider control: on Vertex AI, native Gemini TTS is re-enabled (no 10 RPD Free Tier cap)
_default_use_gemini_tts = "true" if GOOGLE_GENAI_USE_VERTEXAI else "false"
USE_GEMINI_TTS: bool = os.getenv(
    "USE_GEMINI_TTS", _default_use_gemini_tts
).strip().lower() in ("true", "1", "yes")

DEFAULT_LANGUAGE: str = os.getenv("DEFAULT_LANGUAGE", "urdu").strip().lower()

DB_PATH: Path = resolve_db_path()
FRONTEND_DIR: Path = BASE_DIR / "frontend"
