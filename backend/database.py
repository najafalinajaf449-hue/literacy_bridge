"""SQLite persistence layer for sessions, extracted document fields, and turns with Urdu & Sindhi support."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from backend.config import BASE_DIR, DB_PATH, is_path_writable

logger = logging.getLogger(__name__)

# Track databases where tables and migrations have been executed
_INITIALIZED_DBS: set[str] = set()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_effective_db_path(db_path: Path | str | None = None) -> Path:
    """Use /tmp/app.db on Vercel or when the configured database path is read-only."""
    if db_path is not None and str(db_path) == ":memory:":
        return Path(db_path)

    if os.getenv("VERCEL") or not is_path_writable(BASE_DIR / "app.db"):
        return Path("/tmp/app.db")

    if db_path is not None:
        target = Path(db_path)
        if str(target) == ":memory:":
            return target
        if is_path_writable(target):
            return target
        logger.warning(
            "Specified database path %s is not writable (read-only filesystem). Falling back to /tmp/app.db",
            target,
        )
        return Path("/tmp/app.db")

    current_db_path = Path(DB_PATH)
    if str(current_db_path) == ":memory:":
        return current_db_path
    if is_path_writable(current_db_path):
        return current_db_path

    logger.warning(
        "Configured database path %s is not writable (read-only filesystem). Falling back to /tmp/app.db",
        current_db_path,
    )
    return Path("/tmp/app.db")


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with foreign keys and Row factory enabled.
    Automatically falls back to /tmp/app.db if the target filesystem is read-only.
    """
    effective_path = get_effective_db_path(db_path)
    if str(effective_path) != ":memory:":
        resolved = str(effective_path.resolve())
        if resolved not in _INITIALIZED_DBS:
            _INITIALIZED_DBS.add(resolved)
            init_db(effective_path)
        try:
            effective_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(effective_path), check_same_thread=False)
        except (sqlite3.OperationalError, OSError) as exc:
            err_msg = str(exc).lower()
            if (
                "readonly" in err_msg
                or "read-only" in err_msg
                or "permission denied" in err_msg
                or "unable to open" in err_msg
            ):
                fallback_path = Path("/tmp/app.db")
                fallback_path.parent.mkdir(parents=True, exist_ok=True)
                effective_path = fallback_path
                fallback_resolved = str(fallback_path.resolve())
                if fallback_resolved not in _INITIALIZED_DBS:
                    _INITIALIZED_DBS.add(fallback_resolved)
                    init_db(fallback_path)
                conn = sqlite3.connect(str(effective_path), check_same_thread=False)
            else:
                raise
    else:
        conn = sqlite3.connect(":memory:", check_same_thread=False)

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _add_column_if_missing(conn: sqlite3.Connection, table: str, column: str, col_type: str) -> None:
    """Safely migrate tables by adding missing columns."""
    cursor = conn.execute(f"PRAGMA table_info({table});")
    existing_cols = [row[1] for row in cursor.fetchall()]
    if column not in existing_cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type};")


def init_db(db_path: Path | str | None = None) -> None:
    """Create database tables and safely add any new columns for migrations."""
    effective_path = get_effective_db_path(db_path)
    if str(effective_path) != ":memory:":
        _INITIALIZED_DBS.add(str(effective_path.resolve()))
    with get_connection(effective_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                language TEXT NOT NULL DEFAULT 'urdu',
                document_name TEXT,
                document_type TEXT,
                summary_en TEXT,
                summary_ur TEXT,
                summary_native TEXT,
                rules_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'active'
            );

            CREATE TABLE IF NOT EXISTS document_fields (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                field_key TEXT NOT NULL,
                label_en TEXT NOT NULL,
                label_ur TEXT NOT NULL,
                label_native TEXT,
                description_en TEXT DEFAULT '',
                description_ur TEXT DEFAULT '',
                description_native TEXT DEFAULT '',
                required INTEGER NOT NULL DEFAULT 1,
                confirmed_value TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                sort_order INTEGER NOT NULL DEFAULT 0,
                UNIQUE(session_id, field_key)
            );

            CREATE TABLE IF NOT EXISTS conversation_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                text_en TEXT DEFAULT '',
                text_ur TEXT DEFAULT '',
                text_native TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tts_cache (
                language TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                text_content TEXT NOT NULL,
                audio_bytes BLOB NOT NULL,
                mime_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (language, text_hash)
            );

            CREATE TABLE IF NOT EXISTS audio_cache (
                cache_key TEXT PRIMARY KEY,
                language TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                text_content TEXT NOT NULL,
                audio_bytes BLOB NOT NULL,
                mime_type TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS document_analysis_cache (
                file_hash TEXT NOT NULL,
                language TEXT NOT NULL,
                analysis_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (file_hash, language)
            );
            """
        )

        # Migrations for existing databases
        _add_column_if_missing(conn, "sessions", "language", "TEXT NOT NULL DEFAULT 'urdu'")
        _add_column_if_missing(conn, "sessions", "summary_native", "TEXT")
        _add_column_if_missing(conn, "sessions", "official_fee", "TEXT DEFAULT ''")
        _add_column_if_missing(conn, "sessions", "official_fee_en", "TEXT DEFAULT ''")
        _add_column_if_missing(conn, "document_fields", "label_native", "TEXT")
        _add_column_if_missing(conn, "document_fields", "description_native", "TEXT DEFAULT ''")
        _add_column_if_missing(conn, "conversation_turns", "text_native", "TEXT DEFAULT ''")


def _make_audio_cache_key(language: str, text: str) -> tuple[str, str]:
    clean_lang = (language or "urdu").strip().lower()
    clean_text = (text or "").strip()
    text_hash = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
    return f"{clean_lang}:{text_hash}", text_hash


def get_cached_audio(
    language: str,
    text: str,
    db_path: Path | str | None = None,
) -> tuple[bytes, str] | None:
    """Retrieve pre-synthesized audio bytes from SQLite cache if exists."""
    cache_key, text_hash = _make_audio_cache_key(language, text)
    clean_lang = (language or "urdu").strip().lower()
    try:
        with get_connection(db_path) as conn:
            # Check tts_cache (keyed by language, text_hash)
            row = conn.execute(
                "SELECT audio_bytes, mime_type FROM tts_cache WHERE language = ? AND text_hash = ?",
                (clean_lang, text_hash),
            ).fetchone()
            if row is not None:
                return (bytes(row["audio_bytes"]), str(row["mime_type"]))

            # Fallback check in audio_cache
            row_legacy = conn.execute(
                "SELECT audio_bytes, mime_type FROM audio_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row_legacy is not None:
                return (bytes(row_legacy["audio_bytes"]), str(row_legacy["mime_type"]))
    except Exception:
        pass
    return None


def set_cached_audio(
    language: str,
    text: str,
    audio_bytes: bytes,
    mime_type: str,
    db_path: Path | str | None = None,
) -> None:
    """Persist synthesized audio bytes into SQLite cache for identical future requests."""
    clean_text = (text or "").strip()
    if not clean_text or not audio_bytes:
        return
    cache_key, text_hash = _make_audio_cache_key(language, text)
    clean_lang = (language or "urdu").strip().lower()
    now = _utc_now()
    try:
        with get_connection(db_path) as conn:
            # Insert into tts_cache (keyed by language, text_hash)
            conn.execute(
                """
                INSERT OR REPLACE INTO tts_cache (
                    language, text_hash, text_content, audio_bytes, mime_type, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (clean_lang, text_hash, clean_text, audio_bytes, mime_type, now),
            )
            # Also keep audio_cache updated
            conn.execute(
                """
                INSERT OR REPLACE INTO audio_cache (
                    cache_key, language, text_hash, text_content, audio_bytes, mime_type, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cache_key, clean_lang, text_hash, clean_text[:200], audio_bytes, mime_type, now),
            )
    except Exception:
        pass


def get_cached_document_analysis(
    file_hash: str,
    language: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Retrieve cached document analysis JSON dictionary by file SHA-256 hash and language."""
    clean_lang = (language or "urdu").strip().lower()
    clean_hash = (file_hash or "").strip()
    if not clean_hash:
        return None
    try:
        with get_connection(db_path) as conn:
            row = conn.execute(
                "SELECT analysis_json FROM document_analysis_cache WHERE file_hash = ? AND language = ?",
                (clean_hash, clean_lang),
            ).fetchone()
            if row is not None:
                return json.loads(row["analysis_json"])
    except Exception:
        pass
    return None


def set_cached_document_analysis(
    file_hash: str,
    language: str,
    analysis_dict: dict[str, Any],
    db_path: Path | str | None = None,
) -> None:
    """Persist document analysis JSON dictionary into SQLite cache."""
    clean_lang = (language or "urdu").strip().lower()
    clean_hash = (file_hash or "").strip()
    if not clean_hash or not analysis_dict:
        return
    now = _utc_now()
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO document_analysis_cache (
                    file_hash, language, analysis_json, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (clean_hash, clean_lang, json.dumps(analysis_dict, ensure_ascii=False), now),
            )
    except Exception:
        pass


def create_session(
    *,
    document_name: str,
    document_type: str,
    language: str = "urdu",
    summary_en: str,
    summary_native: str,
    rules: list[dict[str, Any]],
    fields: list[dict[str, Any]],
    initial_turn_en: str = "",
    initial_turn_native: str = "",
    official_fee: str = "",
    official_fee_en: str = "",
    db_path: Path | str | None = None,
) -> str:
    """Create a new document session with extracted rules and fields."""
    session_id = str(uuid.uuid4())
    now = _utc_now()
    clean_lang = language.strip().lower() if language else "urdu"
    if clean_lang not in ("urdu", "sindhi"):
        clean_lang = "urdu"

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sessions (
                id, created_at, updated_at, language, document_name, document_type,
                summary_en, summary_ur, summary_native, rules_json, official_fee, official_fee_en, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active')
            """,
            (
                session_id,
                now,
                now,
                clean_lang,
                document_name,
                document_type,
                summary_en,
                summary_native,  # legacy summary_ur column
                summary_native,
                json.dumps(rules, ensure_ascii=False),
                official_fee,
                official_fee_en,
            ),
        )
        for idx, field in enumerate(fields):
            label_native = field.get("label_native") or field.get("label_ur", "")
            desc_native = field.get("description_native") or field.get("description_ur", "")
            conn.execute(
                """
                INSERT INTO document_fields (
                    session_id, field_key, label_en, label_ur, label_native,
                    description_en, description_ur, description_native, required,
                    confirmed_value, status, sort_order
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    field["field_key"],
                    field["label_en"],
                    label_native,
                    label_native,
                    field.get("description_en", ""),
                    desc_native,
                    desc_native,
                    1 if field.get("required", True) else 0,
                    field.get("confirmed_value"),
                    "confirmed" if field.get("confirmed_value") else "pending",
                    idx,
                ),
            )
        if initial_turn_en or initial_turn_native:
            conn.execute(
                """
                INSERT INTO conversation_turns (
                    session_id, role, text_en, text_ur, text_native, created_at
                )
                VALUES (?, 'assistant', ?, ?, ?, ?)
                """,
                (session_id, initial_turn_en, initial_turn_native, initial_turn_native, now),
            )
    return session_id


def get_session(session_id: str, db_path: Path | str | None = None) -> dict[str, Any] | None:
    """Fetch a session along with its fields and conversation turns."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            return None

        field_rows = conn.execute(
            """
            SELECT field_key, label_en, label_ur, label_native,
                   description_en, description_ur, description_native,
                   required, confirmed_value, status, sort_order
            FROM document_fields
            WHERE session_id = ?
            ORDER BY sort_order ASC, id ASC
            """,
            (session_id,),
        ).fetchall()

        turn_rows = conn.execute(
            """
            SELECT role, text_en, text_ur, text_native, created_at
            FROM conversation_turns
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()

    session_lang = row["language"] if "language" in row.keys() and row["language"] else "urdu"
    summary_native = row["summary_native"] if "summary_native" in row.keys() and row["summary_native"] else row["summary_ur"]

    return {
        "session_id": row["id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "language": session_lang,
        "document_name": row["document_name"],
        "document_type": row["document_type"],
        "summary_en": row["summary_en"],
        "summary_ur": summary_native,
        "summary_native": summary_native,
        "rules": json.loads(row["rules_json"] or "[]"),
        "official_fee": row["official_fee"] if "official_fee" in row.keys() and row["official_fee"] else "",
        "official_fee_en": row["official_fee_en"] if "official_fee_en" in row.keys() and row["official_fee_en"] else "",
        "status": row["status"],
        "fields": [
            {
                "field_key": f["field_key"],
                "label_en": f["label_en"],
                "label_ur": f["label_native"] or f["label_ur"],
                "label_native": f["label_native"] or f["label_ur"],
                "description_en": f["description_en"],
                "description_ur": f["description_native"] or f["description_ur"],
                "description_native": f["description_native"] or f["description_ur"],
                "required": bool(f["required"]),
                "confirmed_value": f["confirmed_value"],
                "status": f["status"],
            }
            for f in field_rows
        ],
        "turns": [
            {
                "role": t["role"],
                "text_en": t["text_en"],
                "text_ur": t["text_native"] or t["text_ur"],
                "text_native": t["text_native"] or t["text_ur"],
                "created_at": t["created_at"],
            }
            for t in turn_rows
        ],
    }


def update_fields_and_add_turns(
    *,
    session_id: str,
    field_updates: dict[str, str],
    user_text_en: str,
    user_text_native: str,
    assistant_text_en: str,
    assistant_text_native: str,
    mark_completed: bool = False,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Apply confirmed field updates and append user/assistant conversation turns."""
    now = _utc_now()
    with get_connection(db_path) as conn:
        exists = conn.execute("SELECT id FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if exists is None:
            return None

        for key, value in field_updates.items():
            cleaned = value.strip() if isinstance(value, str) else str(value)
            if not cleaned:
                continue
            conn.execute(
                """
                UPDATE document_fields
                SET confirmed_value = ?, status = 'confirmed'
                WHERE session_id = ? AND field_key = ?
                """,
                (cleaned, session_id, key),
            )

        if user_text_en or user_text_native:
            conn.execute(
                """
                INSERT INTO conversation_turns (
                    session_id, role, text_en, text_ur, text_native, created_at
                )
                VALUES (?, 'user', ?, ?, ?, ?)
                """,
                (session_id, user_text_en, user_text_native, user_text_native, now),
            )

        if assistant_text_en or assistant_text_native:
            conn.execute(
                """
                INSERT INTO conversation_turns (
                    session_id, role, text_en, text_ur, text_native, created_at
                )
                VALUES (?, 'assistant', ?, ?, ?, ?)
                """,
                (session_id, assistant_text_en, assistant_text_native, assistant_text_native, now),
            )

        new_status = "completed" if mark_completed else "active"
        conn.execute(
            "UPDATE sessions SET updated_at = ?, status = ? WHERE id = ?",
            (now, new_status, session_id),
        )

    return get_session(session_id, db_path=db_path)
