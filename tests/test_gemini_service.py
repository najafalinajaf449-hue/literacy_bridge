"""Unit tests for GeminiService retry, exponential backoff, fallback chain, and speech generation."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from google.genai import errors

from backend.gemini_service import (
    GeminiService,
    is_retryable_gemini_error,
    DocumentAnalysisResult,
    VoiceTurnResult,
    _IN_MEMORY_AUDIO_CACHE,
    synthesize_google_cloud_tts,
    trip_tts_circuit_breaker,
    reset_tts_circuit_breaker,
    is_tts_model_exhausted,
    normalize_audio_mime_type,
)


@pytest.fixture(autouse=True)
def reset_audio_cache(monkeypatch, tmp_path):
    _IN_MEMORY_AUDIO_CACHE.clear()
    reset_tts_circuit_breaker()
    from backend import database
    test_db = tmp_path / "test_service.db"
    database.init_db(test_db)
    monkeypatch.setattr(database, "DB_PATH", test_db)
    yield
    _IN_MEMORY_AUDIO_CACHE.clear()
    reset_tts_circuit_breaker()


def test_is_retryable_gemini_error():
    err_503 = errors.APIError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Service unavailable"}})
    err_429 = errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}})
    err_400 = errors.APIError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "Bad request"}})
    
    assert is_retryable_gemini_error(err_503) is True
    assert is_retryable_gemini_error(err_429) is True
    assert is_retryable_gemini_error(err_400) is False
    assert is_retryable_gemini_error(Exception("503 Service Unavailable")) is True


def test_fallback_chain_initialization():
    service = GeminiService(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        fallback_models=["gemini-3.8-flash"],
    )
    assert service.models == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    assert len(service.tts_models) >= 2


@patch("backend.gemini_service.time.sleep")
def test_retry_on_503_success_on_next_model(mock_sleep):
    service = GeminiService(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        fallback_models=["gemini-3.8-flash"],
        max_attempts_per_model=3,
        initial_backoff_seconds=0.01,
    )
    
    mock_client = MagicMock()
    service._client = mock_client
    
    success_resp = MagicMock()
    success_resp.parsed = DocumentAnalysisResult(
        document_type="Welfare Form",
        language="sindhi",
        summary_en="This is a test summary in English.",
        summary_native="هي هڪ آزمائشي خلاصو آهي سنڌي رسم الخط ۾.",
        rules=[],
        fields=[],
        first_prompt_en="Please state your full name.",
        first_prompt_native="مهرباني ڪري پنهنجو پورو نالو ٻڌايو.",
    )

    err_503 = errors.APIError(503, {"error": {"code": 503, "status": "UNAVAILABLE"}})
    mock_client.models.generate_content.side_effect = [err_503, success_resp]

    result = service.analyze_document(
        file_bytes=b"fake-bytes",
        mime_type="image/png",
        filename="test.png",
        language="sindhi",
    )

    assert result.document_type == "Welfare Form"
    assert result.language == "sindhi"
    assert "سنڌي" in result.summary_native
    assert mock_client.models.generate_content.call_count == 2
    calls = mock_client.models.generate_content.call_args_list
    assert calls[0].kwargs["model"] == "gemini-3.5-flash-lite"
    assert calls[1].kwargs["model"] == "gemini-3.5-flash-lite"
    mock_sleep.assert_called_once_with(0.8)


@patch("backend.gemini_service.time.sleep")
def test_503_retries_then_rotates_to_fallback_model(mock_sleep):
    service = GeminiService(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        fallback_models=["gemini-3.8-flash"],
    )
    mock_client = MagicMock()
    service._client = mock_client
    error_503 = errors.APIError(503, {"error": {"code": 503, "status": "UNAVAILABLE"}})
    response = MagicMock()
    mock_client.models.generate_content.side_effect = [error_503, error_503, error_503, response]

    result = service._generate_with_rotation(["hello"])

    assert result is response
    assert [call.kwargs["model"] for call in mock_client.models.generate_content.call_args_list] == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
    ]
    assert [call.args[0] for call in mock_sleep.call_args_list] == [0.8, 2.0]


def test_async_503_retries_with_backoff_and_rotates():
    service = GeminiService(api_key="test-key")
    mock_client = MagicMock()
    error_503 = errors.APIError(503, {"error": {"code": 503, "status": "UNAVAILABLE"}})
    response = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(side_effect=[error_503, response])
    service._get_client = MagicMock(return_value=mock_client)
    sleep = AsyncMock()

    async def run_rotation():
        with patch("backend.gemini_service.asyncio.sleep", sleep):
            return await service._agenerate_with_rotation(
                ["hello"], models=["gemini-3.5-flash-lite", "gemini-3.8-flash"]
            )

    result = asyncio.run(run_rotation())

    assert result is response
    assert mock_client.aio.models.generate_content.call_count == 2
    assert [call.kwargs["model"] for call in mock_client.aio.models.generate_content.call_args_list] == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    sleep.assert_awaited_once_with(0.8)


def test_invalid_argument_rotates_to_fallback_model():
    service = GeminiService(api_key="test-key")
    mock_client = MagicMock()
    service._client = mock_client
    invalid_argument = errors.APIError(
        400, {"error": {"code": 400, "status": "INVALID_ARGUMENT"}}
    )
    response = MagicMock()
    mock_client.models.generate_content.side_effect = [invalid_argument, response]

    result = service._generate_with_rotation(["hello"])

    assert result is response
    assert [call.kwargs["model"] for call in mock_client.models.generate_content.call_args_list] == [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
    ]


def test_fallback_switches_model_after_429():
    service = GeminiService(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        fallback_models=["gemini-3.8-flash"],
    )
    
    mock_client = MagicMock()
    service._client = mock_client

    err_429 = errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})
    
    success_resp = MagicMock()
    success_resp.parsed = VoiceTurnResult(
        user_transcript_en="Ali",
        user_transcript_native="علي",
        field_updates=[],
        reply_en="Thank you.",
        reply_native="مهرباني.",
        next_field_key=None,
        all_required_completed=True,
    )

    mock_client.models.generate_content.side_effect = [err_429, success_resp]

    result = service.process_voice_turn(
        session_data={"document_type": "Form", "fields": [], "turns": []},
        user_text="My name is Ali",
        language="sindhi",
    )

    assert result.all_required_completed is True
    assert mock_client.models.generate_content.call_count == 2
    
    calls = mock_client.models.generate_content.call_args_list
    assert calls[0].kwargs["model"] == "gemini-3.5-flash-lite"
    assert calls[1].kwargs["model"] == "gemini-3.8-flash"


def test_generate_rotation_uses_next_key_after_models(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEYS", "rotation-key-one,rotation-key-two")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
    service = GeminiService()
    first_client = MagicMock()
    second_client = MagicMock()
    error_429 = errors.APIError(
        429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}
    )
    response = MagicMock()
    first_client.models.generate_content.side_effect = [error_429, error_429]
    second_client.models.generate_content.return_value = response

    with patch(
        "backend.gemini_service.genai.Client",
        side_effect=[first_client, second_client],
    ) as client_factory:
        result = service._generate_with_rotation(["hello"])

    assert result is response
    assert first_client.models.generate_content.call_count == 2
    assert first_client.models.generate_content.call_args_list[0].kwargs["model"] == "gemini-3.5-flash-lite"
    assert first_client.models.generate_content.call_args_list[1].kwargs["model"] == "gemini-3.8-flash"
    assert second_client.models.generate_content.call_count == 1
    assert second_client.models.generate_content.call_args.kwargs["model"] == "gemini-3.5-flash-lite"
    assert [call.kwargs["api_key"] for call in client_factory.call_args_list] == [
        "rotation-key-one",
        "rotation-key-two",
    ]


def test_generate_speech_sindhi_uses_gemini_first(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    service = GeminiService(
        api_key="test-key",
        tts_models=["gemini-2.5-flash-preview-tts", "gemini-3.1-flash-tts"],
    )
    mock_client = MagicMock()
    service._client = mock_client

    part = MagicMock()
    part.inline_data.data = b"RIFFfake_wav_audio_data"
    part.inline_data.mime_type = "audio/wav"

    cand = MagicMock()
    cand.content.parts = [part]

    resp = MagicMock()
    resp.candidates = [cand]

    mock_client.models.generate_content.return_value = resp

    audio_res = service.generate_speech(
        text="مهرباني ڪري پنهنجو نالو ٻڌايو.",
        language="sindhi",
    )

    assert audio_res is not None
    audio_bytes, mime_type = audio_res
    assert audio_bytes == b"RIFFfake_wav_audio_data"
    assert mime_type == "audio/wav"

    # Verify Gemini TTS was called first for Sindhi with gemini-2.5-flash-preview-tts
    assert mock_client.models.generate_content.call_count == 1
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-flash-preview-tts"
    assert "سنڌي رسم الخط" in call_kwargs["contents"][0]


def test_generate_speech_urdu_defaults_to_edge_tts_zero_gemini_quota(monkeypatch):
    service = GeminiService(api_key="test-key")
    mock_client = MagicMock()
    service._client = mock_client

    from backend import gemini_service
    fake_mp3 = b"ID3fake_mp3_urdu"
    monkeypatch.setattr(gemini_service, "generate_edge_tts_backup", lambda text, language: (fake_mp3, "audio/mpeg"))

    res = service.generate_speech(text="آپ کا نام کیا ہے؟", language="urdu")
    assert res == (fake_mp3, "audio/mpeg")
    # Urdu uses edge-tts directly: zero Gemini TTS quota consumed
    assert mock_client.models.generate_content.call_count == 0


def test_edge_tts_normalizes_sindhi_and_uses_voice_fallbacks(monkeypatch, caplog):
    import sys
    from types import SimpleNamespace

    from backend import gemini_service

    source_text = "مهرباني ڪري پنهنجو سنڌ ڊوميسائل فارم ڀريو"
    attempts: list[tuple[str, str]] = []

    class FakeCommunicate:
        def __init__(self, text: str, voice: str):
            attempts.append((text, voice))
            self.voice = voice

        async def stream(self):
            if self.voice != "hi-IN-SwaraNeural":
                raise RuntimeError(f"{self.voice} stream failed")
            yield {"type": "audio", "data": b"fake-neural-audio"}

    monkeypatch.setitem(
        sys.modules,
        "edge_tts",
        SimpleNamespace(Communicate=FakeCommunicate),
    )

    result = asyncio.run(gemini_service._async_edge_tts(source_text, "sindhi"))

    assert result == (b"fake-neural-audio", "audio/mpeg")
    assert [voice for _, voice in attempts] == [
        "ur-PK-UzmaNeural",
        "ur-PK-AsadNeural",
        "ur-IN-GulNeural",
        "hi-IN-SwaraNeural",
    ]
    assert {text for text, _ in attempts} == {
        "مهرباني کري پنهنجو سندھ ڈوميسائل فارم بھريو"
    }
    assert source_text == "مهرباني ڪري پنهنجو سنڌ ڊوميسائل فارم ڀريو"
    assert "RuntimeError('ur-PK-UzmaNeural stream failed')" in caplog.text


def test_generate_speech_sindhi_falls_back_to_edge_tts_on_429(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    service = GeminiService(
        api_key="test-key",
        tts_models=["gemini-2.5-flash-preview-tts", "gemini-3.1-flash-tts"],
    )
    mock_client = MagicMock()
    service._client = mock_client

    # Gemini throws 429 quota exhaustion
    err_429 = errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})
    mock_client.models.generate_content.side_effect = err_429

    from backend import gemini_service
    fake_fallback_mp3 = b"ID3fake_sindhi_fallback"
    monkeypatch.setattr(gemini_service, "generate_edge_tts_backup", lambda text, language: (fake_fallback_mp3, "audio/mpeg"))

    res = service.generate_speech(text="هي هڪ نئون جملو آهي", language="sindhi")
    assert res == (fake_fallback_mp3, "audio/mpeg")
    # Tried Gemini models before falling back to edge-tts
    assert mock_client.models.generate_content.call_count >= 2


def test_speech_caching_in_memory_and_sqlite(tmp_path):
    from backend import database
    db_file = tmp_path / "test_cache.db"
    database.init_db(db_file)

    service = GeminiService(api_key="test-key")
    mock_client = MagicMock()
    service._client = mock_client

    test_text = "آواز جي جانچ لاءِ نمونو"
    test_bytes = b"RIFFcached_audio_sample"

    # Pre-populate SQLite tts_cache
    database.set_cached_audio("sindhi", test_text, test_bytes, "audio/wav", db_path=db_file)
    
    # Retrieve from DB directly (tts_cache table)
    db_res = database.get_cached_audio("sindhi", test_text, db_path=db_file)
    assert db_res is not None
    assert db_res[0] == test_bytes

    # Also verify tts_cache table schema and record in SQLite
    with database.get_connection(db_file) as conn:
        row = conn.execute("SELECT language, text_content, audio_bytes FROM tts_cache WHERE language = 'sindhi'").fetchone()
        assert row is not None
        assert row["text_content"] == test_text
        assert bytes(row["audio_bytes"]) == test_bytes

    # If in in-memory cache, generate_speech does not call Gemini client
    cache_key = f"sindhi:{test_text}"
    from backend.gemini_service import _IN_MEMORY_AUDIO_CACHE
    _IN_MEMORY_AUDIO_CACHE[cache_key] = (test_bytes, "audio/wav")

    cached_out = service.generate_speech(text=test_text, language="sindhi")
    assert cached_out[0] == test_bytes
    assert mock_client.models.generate_content.call_count == 0


def test_voice_turn_needs_clarification():
    service = GeminiService(api_key="test-key")
    mock_client = MagicMock()
    service._client = mock_client

    unclear_resp = MagicMock()
    unclear_resp.parsed = VoiceTurnResult(
        user_transcript_en="muffled audio",
        user_transcript_native="آواز چٽو نه هو",
        needs_clarification=True,
        field_updates=[],
        reply_en="I couldn't hear clearly. Could you please repeat your name?",
        reply_native="مان صاف ٻڌي نه سگهيس. ڇا اوهان پنهنجو نالو وري ٻڌائي سگهو ٿا؟",
        next_field_key="full_name",
        all_required_completed=False,
    )
    mock_client.models.generate_content.return_value = unclear_resp

    res = service.process_voice_turn(
        session_data={
            "document_type": "Form",
            "fields": [{"field_key": "full_name", "label_en": "Full Name", "label_native": "پورو نالو", "required": True, "status": "pending"}],
            "turns": []
        },
        user_text="...",
        language="sindhi",
    )

    assert res.needs_clarification is True
    assert len(res.field_updates) == 0
    assert "نالو" in res.reply_native


def test_synthesize_google_cloud_tts_success(monkeypatch):
    import base64
    fake_mp3 = b"ID3mock_cloud_tts_mp3_data"
    fake_b64 = base64.b64encode(fake_mp3).decode("ascii")

    class MockResponse:
        def __init__(self):
            self.status_code = 200
            self.text = "OK"

        def json(self):
            return {"audioContent": fake_b64}

    recorded_calls = []

    class MockHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

        def post(self, url, json=None, headers=None):
            recorded_calls.append({"url": url, "json": json, "headers": headers})
            return MockResponse()

    monkeypatch.setattr("httpx.Client", MockHttpClient)

    res = synthesize_google_cloud_tts(
        api_key="my-test-api-key",
        text="سنڌي رسم الخط ۾ آزمائش",
        language="sindhi",
    )

    assert res is not None
    audio_bytes, mime_type = res
    assert audio_bytes == fake_mp3
    assert mime_type == "audio/mpeg"
    assert len(recorded_calls) == 1
    call = recorded_calls[0]
    assert "key=my-test-api-key" in call["url"]
    assert call["headers"]["X-Goog-Api-Key"] == "my-test-api-key"
    assert call["json"]["voice"]["languageCode"] == "sd-IN"
    assert call["json"]["audioConfig"]["audioEncoding"] == "MP3"
    assert call["json"]["input"]["text"] == "سنڌي رسم الخط ۾ آزمائش"


def test_synthesize_google_cloud_tts_voice_fallback(monkeypatch):
    import base64
    fake_mp3 = b"ID3mock_cloud_tts_ur_in_mp3"
    fake_b64 = base64.b64encode(fake_mp3).decode("ascii")

    recorded_calls = []

    class MockHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

        def post(self, url, json=None, headers=None):
            recorded_calls.append({"url": url, "json": json, "headers": headers})
            lang_code = json["voice"]["languageCode"]
            resp = MagicMock()
            if lang_code == "sd-IN":
                resp.status_code = 400
                resp.text = "Language sd-IN not supported"
            elif lang_code == "ur-IN":
                resp.status_code = 200
                resp.json.return_value = {"audioContent": fake_b64}
            else:
                resp.status_code = 400
            return resp

    monkeypatch.setattr("httpx.Client", MockHttpClient)

    res = synthesize_google_cloud_tts(
        api_key="test-key",
        text="آزمائشي جملو",
        language="sindhi",
    )

    assert res is not None
    audio_bytes, mime_type = res
    assert audio_bytes == fake_mp3
    assert mime_type == "audio/mpeg"
    # Tested sd-IN first, then fell back to ur-IN
    assert len(recorded_calls) == 2
    assert recorded_calls[0]["json"]["voice"]["languageCode"] == "sd-IN"
    assert recorded_calls[1]["json"]["voice"]["languageCode"] == "ur-IN"


def test_synthesize_google_cloud_tts_unauthorized_breaks_early(monkeypatch):
    recorded_calls = []

    class MockHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

        def post(self, url, json=None, headers=None):
            recorded_calls.append({"url": url, "json": json, "headers": headers})
            resp = MagicMock()
            resp.status_code = 401
            resp.text = "API key not valid or unauthorized"
            return resp

    monkeypatch.setattr("httpx.Client", MockHttpClient)

    res = synthesize_google_cloud_tts(
        api_key="bad-key",
        text="ٽيسٽ",
        language="sindhi",
    )

    assert res is None
    # 401 breaks out immediately rather than looping through all candidates
    assert len(recorded_calls) == 1


def test_gemini_service_synthesize_google_cloud_tts_method(monkeypatch):
    service = GeminiService(api_key="svc-key-123")
    fake_audio = (b"ID3svc_cloud_audio", "audio/mpeg")

    called_args = []
    def mock_synth(api_key, text, language="sindhi"):
        called_args.append({"api_key": api_key, "text": text, "language": language})
        return fake_audio

    from backend import gemini_service
    monkeypatch.setattr(gemini_service, "synthesize_google_cloud_tts", mock_synth)

    res = service.synthesize_google_cloud_tts(text="سلام", language="sindhi")
    assert res == fake_audio
    assert len(called_args) == 1
    assert called_args[0]["api_key"] == "svc-key-123"
    assert called_args[0]["language"] == "sindhi"


def test_generate_speech_sindhi_falls_back_to_cloud_tts_and_stores_in_sqlite(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    from backend import database
    db_file = tmp_path / "test_cloud_tts.db"
    database.init_db(db_file)
    monkeypatch.setattr(database, "DB_PATH", db_file)

    service = GeminiService(
        api_key="test-key",
        tts_models=["gemini-2.5-flash-preview-tts", "gemini-3.1-flash-tts"],
    )
    mock_client = MagicMock()
    service._client = mock_client

    # Gemini throws 429 quota exhaustion
    err_429 = errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})
    mock_client.models.generate_content.side_effect = err_429

    fake_cloud_mp3 = b"ID3fake_cloud_tts_sindhi"
    from backend import gemini_service
    monkeypatch.setattr(
        gemini_service,
        "synthesize_google_cloud_tts",
        lambda api_key, text, language: (fake_cloud_mp3, "audio/mpeg"),
    )

    edge_called = False
    def mock_edge(*args, **kwargs):
        nonlocal edge_called
        edge_called = True
        return (b"ID3edge", "audio/mpeg")

    monkeypatch.setattr(gemini_service, "generate_edge_tts_backup", mock_edge)

    test_text = "هي هڪ آزمائشي سنڌي پيغام آهي"
    res = service.generate_speech(text=test_text, language="sindhi")

    assert res == (fake_cloud_mp3, "audio/mpeg")
    # Cloud TTS succeeded, so edge-tts fallback was not called
    assert edge_called is False

    # Verify cached in SQLite tts_cache with audio/mpeg
    cached = database.get_cached_audio("sindhi", test_text, db_path=db_file)
    assert cached is not None
    assert cached[0] == fake_cloud_mp3
    assert cached[1] == "audio/mpeg"


def test_circuit_breaker_skips_exhausted_gemini_tts_models(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    service = GeminiService(
        api_key="test-key",
        tts_models=["gemini-2.5-flash-preview-tts", "gemini-3.1-flash-tts"],
    )
    mock_client = MagicMock()
    service._client = mock_client

    # Trip circuit breaker for all candidate Gemini TTS models
    trip_tts_circuit_breaker("gemini-2.5-flash-preview-tts")
    trip_tts_circuit_breaker("gemini-3.1-flash-tts")
    assert is_tts_model_exhausted("gemini-2.5-flash-preview-tts") is True
    assert is_tts_model_exhausted("gemini-3.1-flash-tts") is True

    fake_cloud_mp3 = b"ID3circuit_breaker_cloud_mp3"
    from backend import gemini_service
    monkeypatch.setattr(
        gemini_service,
        "synthesize_google_cloud_tts",
        lambda api_key, text, language: (fake_cloud_mp3, "audio/mpeg"),
    )

    res = service.generate_speech(text="سڀني لاءِ سلام", language="sindhi")
    assert res == (fake_cloud_mp3, "audio/mpeg")
    # Because circuit breaker is tripped, Gemini generate_content is skipped completely without looping
    assert mock_client.models.generate_content.call_count == 0


def test_circuit_breaker_trips_on_gemini_429_and_skips_next_call(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    service = GeminiService(
        api_key="test-key",
        tts_models=["gemini-2.5-flash-preview-tts", "gemini-3.1-flash-tts"],
    )
    mock_client = MagicMock()
    service._client = mock_client

    err_429 = errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})
    mock_client.models.generate_content.side_effect = err_429

    from backend import gemini_service
    monkeypatch.setattr(
        service,
        "synthesize_google_cloud_tts",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        gemini_service,
        "generate_edge_tts_backup",
        lambda text, language: (b"ID3fallback", "audio/mpeg"),
    )

    # Call 1: Gemini models encounter 429 and trip circuit breaker
    res1 = service.generate_speech(text="پهريون جملو", language="sindhi")
    assert res1 == (b"ID3fallback", "audio/mpeg")
    assert mock_client.models.generate_content.call_count == 2
    assert is_tts_model_exhausted("gemini-2.5-flash-preview-tts") is True
    assert is_tts_model_exhausted("gemini-3.1-flash-tts") is True

    # Call 2: Next text - circuit breaker skips Gemini immediately without calling generate_content again
    res2 = service.generate_speech(text="ٻيو جملو", language="sindhi")
    assert res2 == (b"ID3fallback", "audio/mpeg")
    assert mock_client.models.generate_content.call_count == 2  # Still 2, no new calls made


def test_gemini_service_vertexai_init_without_api_key(monkeypatch):
    """Verify Vertex AI initializes genai.Client with vertexai=True, project, global location and NO api_key."""
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    mock_genai_client = MagicMock()
    with patch("google.genai.Client", return_value=mock_genai_client) as mock_cls:
        service = GeminiService(
            vertexai=True,
            project="test-vertex-project",
        )
        assert service.vertexai is True
        assert service.project == "test-vertex-project"
        assert service.location == "global"
        assert service.api_key == ""
        # Primary multimodal model and fallback chain
        assert service.models == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
        # Primary Sindhi TTS models
        assert service.tts_models[:3] == [
            "gemini-3.8-flash-tts",
            "gemini-3.8-flash-lite-tts",
            "gemini-2.5-flash-tts",
        ]

        client = service._get_client()
        assert client is mock_genai_client
        mock_cls.assert_called_once_with(
            vertexai=True,
            project="test-vertex-project",
            location="global",
        )
        # Ensure api_key was NOT passed in kwargs or args
        call_kwargs = mock_cls.call_args.kwargs
        assert "api_key" not in call_kwargs


def test_gemini_service_ai_studio_missing_api_key_raises_error():
    """Verify that when vertexai=False, missing api_key raises an informative error."""
    service = GeminiService(vertexai=False, api_key="")
    with pytest.raises(RuntimeError) as exc_info:
        service._get_client()
    assert "GEMINI_API_KEYS or GEMINI_API_KEY is not configured" in str(exc_info.value)
    assert "GOOGLE_GENAI_USE_VERTEXAI" in str(exc_info.value)


def test_gemini_service_ai_studio_client_uses_api_key_only():
    mock_client = MagicMock()
    service = GeminiService(vertexai=False, api_key="test-api-key")
    with patch("backend.gemini_service.genai.Client", return_value=mock_client) as client_factory:
        assert service._get_client() is mock_client

    client_factory.assert_called_once_with(api_key="test-api-key")
    assert service.models == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


def test_short_audio_and_mime_normalization():
    assert normalize_audio_mime_type("audio/webm;codecs=opus") == "audio/webm"
    assert normalize_audio_mime_type("application/octet-stream", "recording.m4a") == "audio/mp4"
    assert normalize_audio_mime_type("application/octet-stream") == "audio/webm"
    assert normalize_audio_mime_type("", "recording.webm") == "audio/webm"

    service = GeminiService(api_key="test-key")
    service._generate_with_fallback = MagicMock(side_effect=AssertionError("Gemini should not be called"))
    session_data = {
        "fields": [{"field_key": "name", "required": True, "status": "pending"}],
        "turns": [],
    }
    voice_result = service.process_voice_turn(
        session_data=session_data,
        audio_bytes=b"x" * 499,
        audio_mime_type="application/octet-stream",
        language="urdu",
    )
    discovery_result = service.discover_form(
        audio_bytes=b"x" * 499,
        audio_mime_type="application/octet-stream",
        language="sindhi",
    )
    empty_audio_result = service.process_voice_turn(
        session_data=session_data,
        audio_bytes=b"",
        language="urdu",
    )

    assert voice_result.needs_clarification is True
    assert "لمبا بولیں" in voice_result.reply_native
    assert discovery_result.action == "general_help"
    assert "ذرو وڌيڪ وقت ڳالهايو" in discovery_result.reply
    assert empty_audio_result.needs_clarification is True
    service._generate_with_fallback.assert_not_called()


def test_gemini_service_vertexai_voice_turn_uses_active_model_without_thinking_config(monkeypatch):
    """Verify voice turns use the active model pair without unsupported thinking config."""
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    service = GeminiService(
        vertexai=True,
        project="test-proj",
        location="global",
    )
    mock_client = MagicMock()
    service._client = mock_client

    mock_resp = MagicMock()
    mock_resp.parsed = VoiceTurnResult(
        user_transcript_en="Hello",
        user_transcript_native="سلام",
        field_updates=[],
        reply_en="Welcome. What is your name?",
        reply_native="ڀلي ڪري آيا. اوهان جو نالو ڇا آهي؟",
        next_field_key="full_name",
        all_required_completed=False,
    )
    mock_client.models.generate_content.return_value = mock_resp

    res = service.process_voice_turn(
        session_data={"document_type": "Form", "fields": [], "turns": []},
        user_text="Salam",
        language="sindhi",
    )

    assert res.reply_native == "ڀلي ڪري آيا. اوهان جو نالو ڇا آهي؟"
    assert mock_client.models.generate_content.call_count == 1
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"
    config = call_kwargs["config"]
    assert config.thinking_config is None


def test_gemini_service_vertexai_sindhi_speech_and_sqlite_cache(monkeypatch, tmp_path):
    """Verify Sindhi TTS calls gemini-3.8-flash-tts on Vertex AI and caches in SQLite."""
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    from backend import database
    db_file = tmp_path / "test_vertex_tts.db"
    database.init_db(db_file)
    monkeypatch.setattr(database, "DB_PATH", db_file)

    service = GeminiService(
        vertexai=True,
        project="test-proj",
        location="global",
    )
    mock_client = MagicMock()
    service._client = mock_client

    part = MagicMock()
    part.inline_data.data = b"RIFFvertex_sindhi_wav"
    part.inline_data.mime_type = "audio/wav"
    cand = MagicMock()
    cand.content.parts = [part]
    mock_resp = MagicMock()
    mock_resp.candidates = [cand]
    mock_client.models.generate_content.return_value = mock_resp

    test_text = "هي ورٽيڪس اي آءِ ذريعي سنڌي آواز آهي"
    audio_bytes, mime = service.synthesize_speech(text=test_text, language="sindhi")

    assert audio_bytes == b"RIFFvertex_sindhi_wav"
    assert mime == "audio/wav"
    assert mock_client.models.generate_content.call_count == 1
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.8-flash-tts"

    # Verify cached in SQLite
    cached = database.get_cached_audio("sindhi", test_text, db_path=db_file)
    assert cached is not None
    assert cached[0] == b"RIFFvertex_sindhi_wav"


def test_form_discovery_result_intent_and_routing():
    """Verify FormDiscoveryResult action classification, form_data isolation, and backward compatibility."""
    from backend.gemini_service import FormDiscoveryResult, DiscoveredFormData

    # 1. action == 'list_forms' -> form_data is None
    res_list = FormDiscoveryResult(
        action="list_forms",
        reply="اسان وٽ چار فارم موجود آهن: سنڌ ڊوميسائل، بينظير ڪفالت، صحت سهولت ۽ ٻوڏ رليف.",
        form_data=None,
    )
    assert res_list.action == "list_forms"
    assert res_list.form_data is None
    assert res_list.matched_prototype is None
    assert "سنڌ ڊوميسائل" in res_list.reply

    # 2. action == 'general_help' -> form_data is None
    res_help = FormDiscoveryResult(
        action="general_help",
        reply="السلام علیکم! آپ کی کیا مدد کر سکتا ہوں؟",
        form_data=None,
    )
    assert res_help.action == "general_help"
    assert res_help.form_data is None
    assert res_help.matched_prototype is None

    # 3. action == 'open_form' -> form_data is populated
    res_open = FormDiscoveryResult(
        action="open_form",
        reply="اوھان جو سنڌ ڊوميسائل فارم کولي رھيو آھيان.",
        form_data=DiscoveredFormData(
            matched_prototype="domicile",
            document_name_native="سنڌ ڊوميسائل",
            official_fee_native="200 رپيا چالان",
        ),
    )
    assert res_open.action == "open_form"
    assert res_open.form_data is not None
    assert res_open.matched_prototype == "domicile"
    assert res_open.document_name_native == "سنڌ ڊوميسائل"
    assert res_open.official_fee_native == "200 رپيا چالان"

    # 4. Backward compatibility: passing matched_prototype directly without form_data
    res_legacy = FormDiscoveryResult(
        matched_prototype="bisp",
        document_name_native="بينظير ڪفالت",
        first_prompt_native="پنهنجو نالو ٻڌايو",
    )
    assert res_legacy.action == "open_form"
    assert res_legacy.form_data is not None
    assert res_legacy.matched_prototype == "bisp"
    assert res_legacy.document_name_native == "بينظير ڪفالت"
    assert res_legacy.reply == "پنهنجو نالو ٻڌايو"


def test_build_discover_form_request_contains_routing_rules():
    """Verify _build_discover_form_request specifies the 3 actions and the 4 prototypes."""
    service = GeminiService(vertexai=True, project="test-p")
    parts, config, models = service._build_discover_form_request(
        user_text="ڪهڙا فارم آهن؟",
        language="sindhi",
    )
    system_instruction = config.system_instruction
    assert "list_forms" in system_instruction
    assert "open_form" in system_instruction
    assert "general_help" in system_instruction
    assert "سنڌ ڊوميسائل" in system_instruction
    assert "بينظير ڪفالت" in system_instruction
    assert "صحت سهولت" in system_instruction
    assert "ٻوڏ امداد" in system_instruction
    assert config.thinking_config is None
    assert models == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


def test_setup_google_credentials_writes_file_and_sets_env(monkeypatch, tmp_path):
    """Verify GOOGLE_CREDENTIALS_JSON is parsed, written to /tmp/gcp-key.json, and sets env vars."""
    import json
    import os
    from backend.config import setup_google_credentials

    fake_sa_json = json.dumps({
        "type": "service_account",
        "project_id": "test-auto-project-123",
        "private_key_id": "key-xyz",
        "client_email": "sa@test-auto-project-123.iam.gserviceaccount.com",
    })
    target_key_file = tmp_path / "gcp-key.json"

    monkeypatch.setenv("GOOGLE_CREDENTIALS_JSON", fake_sa_json)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

    out_path = setup_google_credentials(target_path=target_key_file)
    assert out_path == target_key_file
    assert target_key_file.exists()
    assert "test-auto-project-123" in target_key_file.read_text()
    assert os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") == str(target_key_file)
    assert os.environ.get("GOOGLE_CLOUD_PROJECT") == "test-auto-project-123"


def test_setup_google_credentials_quoted_json(monkeypatch, tmp_path):
    """Verify single or double-quoted JSON strings in GOOGLE_CREDENTIALS_JSON are cleanly stripped."""
    import json
    import os
    from backend.config import setup_google_credentials

    raw_sa = '{"type": "service_account", "project_id": "quoted-proj-456"}'
    quoted_env = f"'{raw_sa}'"
    target_key_file = tmp_path / "gcp-quoted-key.json"

    monkeypatch.setenv("GOOGLE_CREDENTIALS_JSON", quoted_env)
    out_path = setup_google_credentials(target_path=target_key_file)
    assert out_path == target_key_file
    content = json.loads(target_key_file.read_text())
    assert content["project_id"] == "quoted-proj-456"
    assert os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") == str(target_key_file)


def test_setup_google_credentials_preserves_raw_content_and_skips_rewrite(
    monkeypatch, tmp_path
):
    from backend.config import setup_google_credentials

    raw_creds = ' \n{"type": "service_account", "project_id": "raw-project"}\n '
    target_key_file = tmp_path / "gcp-raw-key.json"
    monkeypatch.setenv("GOOGLE_CREDENTIALS_JSON", raw_creds)

    assert setup_google_credentials(target_path=target_key_file) == target_key_file
    assert target_key_file.read_text() == raw_creds

    monkeypatch.setenv("GOOGLE_CREDENTIALS_JSON", '{"project_id": "new-project"}')
    assert setup_google_credentials(target_path=target_key_file) == target_key_file
    assert target_key_file.read_text() == raw_creds


def test_gemini_service_vertexai_with_credentials_json(monkeypatch, tmp_path):
    """Verify GeminiService with GOOGLE_CREDENTIALS_JSON writes key file and passes extracted project to Client."""
    import json
    import os
    from backend.config import setup_google_credentials
    from backend.gemini_service import reset_client_singletons

    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    reset_client_singletons()
    target_key = "/tmp/gcp-key.json"
    fake_creds = json.dumps({
        "type": "service_account",
        "project_id": "service-account-proj-999",
        "client_email": "sa@service-account-proj-999.iam.gserviceaccount.com",
    })
    monkeypatch.setenv("GOOGLE_CREDENTIALS_JSON", fake_creds)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

    mock_client = MagicMock()
    with patch("google.genai.Client", return_value=mock_client) as mock_cls:
        service = GeminiService(vertexai=True)
        assert service.vertexai is True
        assert service.project == "service-account-proj-999"
        assert os.path.exists(target_key)
        assert os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") == target_key

        client = service._get_client()
        assert client is mock_client
        mock_cls.assert_called_once_with(
            vertexai=True,
            project="service-account-proj-999",
            location="global",
        )
    reset_client_singletons()


def test_sqlite_fallback_to_tmp_on_readonly_filesystem(monkeypatch, tmp_path):
    """Verify database automatically falls back to /tmp/app.db when root/target path is read-only."""
    from pathlib import Path
    from backend import database
    from backend.config import is_path_writable, resolve_db_path

    fake_ro_dir = tmp_path / "readonly_root"
    fake_ro_dir.mkdir(parents=True, exist_ok=True)
    fake_ro_db = fake_ro_dir / "app.db"

    # Simulate read-only path by forcing is_path_writable to return False for fake_ro_db
    original_is_writable = is_path_writable
    def mock_is_writable(path: Path) -> bool:
        if str(path) == str(fake_ro_db):
            return False
        return original_is_writable(path)

    monkeypatch.setattr("backend.config.is_path_writable", mock_is_writable)
    monkeypatch.setattr("backend.database.is_path_writable", mock_is_writable)

    # 1. resolve_db_path falls back to /tmp/app.db
    assert resolve_db_path(fake_ro_db) == Path("/tmp/app.db")

    # 2. get_effective_db_path falls back to /tmp/app.db
    assert database.get_effective_db_path(fake_ro_db) == Path("/tmp/app.db")

    # 3. init_db succeeds on fallback
    database.init_db(fake_ro_db)

    # 4. Persistence writes work on fallback database
    database.set_cached_audio(
        language="urdu",
        text="آزمائشی آواز",
        audio_bytes=b"test-audio-bytes-fallback",
        mime_type="audio/mpeg",
        db_path=fake_ro_db,
    )
    cached = database.get_cached_audio(
        language="urdu",
        text="آزمائشی آواز",
        db_path=fake_ro_db,
    )
    assert cached is not None
    assert cached[0] == b"test-audio-bytes-fallback"
    assert cached[1] == "audio/mpeg"


def test_vercel_database_uses_tmp_path(monkeypatch, tmp_path):
    from pathlib import Path
    from backend import database
    from backend.main import get_db_path

    monkeypatch.setenv("VERCEL", "1")

    assert database.get_effective_db_path(tmp_path / "app.db") == Path("/tmp/app.db")
    assert get_db_path() == Path("/tmp/app.db")
    database.init_db()
    with database.get_connection() as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    assert {"sessions", "tts_cache"} <= tables


def test_synthesize_literacy_bridge_tts_success(monkeypatch):
    """Verify Literacy Bridge TTS issues correct HTTP request and returns audio bytes."""
    from backend import gemini_service
    import httpx

    fake_mp3 = b"ID3_LITERACY_BRIDGE_AUDIO"

    class FakeResponse:
        status_code = 200
        headers = {"content-type": "audio/mpeg"}
        content = fake_mp3

        def raise_for_status(self):
            pass

    def mock_post(url, json=None, headers=None, timeout=None):
        assert url == "https://api.literacybridge.org/v1/tts"
        assert json["text"] == "سلام"
        assert json["language"] == "sindhi"
        assert headers["Authorization"] == "Bearer test-lb-key"
        return FakeResponse()

    monkeypatch.setattr(httpx.Client, "post", lambda self, url, **kwargs: mock_post(url, **kwargs))

    audio_bytes, mime = gemini_service.synthesize_literacy_bridge_tts(
        text="سلام",
        language="sindhi",
        tts_url="https://api.literacybridge.org/v1/tts",
        api_key="test-lb-key",
    )
    assert audio_bytes == fake_mp3
    assert mime == "audio/mpeg"


def test_generate_speech_prioritizes_literacy_bridge(monkeypatch):
    """Verify GeminiService.generate_speech calls Literacy Bridge TTS first when configured."""
    from backend import gemini_service

    monkeypatch.setenv("LITERACY_BRIDGE_TTS_URL", "https://api.literacybridge.org/v1/tts")
    monkeypatch.setenv("LITERACY_BRIDGE_API_KEY", "lb-secret-key")

    service = gemini_service.GeminiService(
        api_key="test-key",
        tts_models=["gemini-2.5-flash-preview-tts"],
    )

    called = {}

    def mock_lb(text, language="urdu", voice_name="default", **kwargs):
        called["lb"] = (text, language, kwargs)
        return (b"ID3_LB_AUDIO", "audio/mpeg")

    monkeypatch.setattr(gemini_service, "synthesize_literacy_bridge_tts", mock_lb)

    res = service.generate_speech(text="خوش آمدید", language="urdu")
    assert res == (b"ID3_LB_AUDIO", "audio/mpeg")
    assert called["lb"][0] == "خوش آمدید"
    assert called["lb"][1] == "urdu"
    assert called["lb"][2].get("tts_url") == "https://api.literacybridge.org/v1/tts"
    assert called["lb"][2].get("api_key") == "lb-secret-key"


def test_generate_speech_sindhi_truncates_long_intro_to_final_two_sentences(monkeypatch):
    """Verify Sindhi TTS skips long introductory text (> 280 chars) and speaks only the final 2 sentences."""
    from backend import gemini_service

    service = gemini_service.GeminiService(api_key="test-key")

    called_text = []

    def mock_edge(text, language="sindhi"):
        called_text.append(text)
        return (b"ID3_AUDIO", "audio/mpeg")

    monkeypatch.setattr(gemini_service, "generate_edge_tts_backup", mock_edge)
    monkeypatch.setattr(service, "synthesize_google_cloud_tts", lambda *args, **kwargs: None)

    # Long text with 4 sentences, length > 280 chars
    long_sindhi_text = (
        "هي هڪ انتهائي اهم سرڪاري فارم آهي جنهن ذريعي توهان پنهنجي سنڌ ڊوميسائل سرٽيفڪيٽ ۽ مستقل رهائشي سرٽيفڪيٽ (پي آر سي) لاءِ سولائي سان درخواست ڏئي سگهو ٿا. "
        "مهرباني ڪري پنهنجا سمورا اصل دستاويز ۽ تعليمي سندون تيار رکو ۽ ڊپٽي ڪمشنر آفيس ۾ مقرر وقت تي جمع ڪرايو. "
        "توهان جو پورو نالو ڇا آهي؟ "
        "ڇا توهان وٽ قومي سڃاڻپ ڪارڊ موجود آهي؟"
    )
    assert len(long_sindhi_text) > 280

    res = service.generate_speech(text=long_sindhi_text, language="sindhi")
    assert res == (b"ID3_AUDIO", "audio/mpeg")
    assert len(called_text) == 1
    # Check that called text contains only the last 2 questions/sentences
    assert "توهان جو پورو نالو ڇا آهي" in called_text[0]
    assert "ڇا توهان وٽ قومي سڃاڻپ ڪارڊ موجود آهي" in called_text[0]
    assert "هي هڪ سرڪاري فارم آهي" not in called_text[0]




