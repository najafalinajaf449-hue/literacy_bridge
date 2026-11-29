"""API integration tests for Voice-Only Bureaucracy & Literacy Bridge with Urdu & Sindhi."""

from pathlib import Path
from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from backend.main import app, get_db_path, get_gemini_service
from backend.database import init_db
from backend.gemini_service import (
    DocumentAnalysisResult,
    ExtractedField,
    ExtractedRule,
    VoiceTurnResult,
    FieldUpdate,
    FormDiscoveryResult,
)


@pytest.fixture
def test_db(tmp_path: Path):
    db_file = tmp_path / "test.db"
    init_db(db_file)
    return db_file


@pytest.fixture
def mock_gemini():
    mock = MagicMock()
    mock.analyze_document.return_value = DocumentAnalysisResult(
        document_type="Government Welfare Notice",
        language="sindhi",
        summary_en="This notice informs you about monthly stipend eligibility.",
        summary_native="هي نوٽيس اوهان کي ماهوار وظيفي جي باري ۾ ٻڌائي ٿو.",
        rules=[
            ExtractedRule(
                rule_en="Submit by the 15th of next month.",
                rule_native="ايندڙ مهيني جي 15 تاريخ تائين جمع ڪرايو.",
                importance="critical",
            )
        ],
        fields=[
            ExtractedField(
                field_key="full_name",
                label_en="Full Name",
                label_native="پورو نالو",
                description_en="Your legal name as on CNIC.",
                description_native="قومي سڃاڻپ ڪارڊ موجب اوهان جو نالو.",
                required=True,
            ),
            ExtractedField(
                field_key="cnic_number",
                label_en="CNIC Number",
                label_native="شناختي ڪارڊ نمبر",
                description_en="13 digit CNIC number.",
                description_native="13 انگن وارو سڃاڻپ ڪارڊ نمبر.",
                required=True,
            ),
        ],
        first_prompt_en="Welcome. What is your full legal name?",
        first_prompt_native="ڀلي ڪري آيا. اوهان جو پورو قانوني نالو ڇا آهي؟",
    )

    mock.process_voice_turn.return_value = VoiceTurnResult(
        user_transcript_en="Muhammad Ali",
        user_transcript_native="محمد علي",
        field_updates=[FieldUpdate(field_key="full_name", value="Muhammad Ali")],
        reply_en="Noted, Muhammad Ali. What is your 13-digit CNIC number?",
        reply_native="محمد علي نالو درج ٿي ويو. هاڻي پنهنجو 13 انگن وارو سڃاڻپ ڪارڊ نمبر ٻڌايو.",
        next_field_key="cnic_number",
        all_required_completed=False,
    )

    mock.generate_speech.return_value = (b"FAKE_WAV_HEADER_AUDIO_STREAM", "audio/wav")

    mock.discover_form.return_value = FormDiscoveryResult(
        user_transcript_en="I want to apply for domicile certificate.",
        user_transcript_native="مجھے ڈومیسائل سرٹیفکیٹ بنوانا ہے۔",
        matched_prototype="domicile",
        document_name_en="Sindh Domicile & PRC (Form-P)",
        document_name_native="سندھ ڈومیسائل اور پی آر سی",
        document_type="Citizenship Certificate",
        issuing_authority_en="District Administration",
        issuing_authority_native="ڈسٹرکٹ ایڈمنسٹریشن",
        official_fee_en="Official Fee: Rs. 200 Bank Challan",
        official_fee_native="سرکاری فیس: 200 روپے چالان",
        summary_en="Domicile application",
        summary_native="ڈومیسائل کی درخواست",
        rules=[ExtractedRule(rule_en="Rs 200 fee", rule_native="200 روپے فیس", importance="critical")],
        fields=[ExtractedField(field_key="applicant_name", label_en="Applicant Name", label_native="امیدوار کا نام", required=True)],
        first_prompt_en="Welcome! What is your name?",
        first_prompt_native="خوش آمدید! آپ کا نام کیا ہے؟",
    )

    async def _async_discover(*args, **kwargs):
        return mock.discover_form.return_value

    mock.adiscover_form = _async_discover
    return mock


@pytest.fixture
def client(test_db: Path, mock_gemini: MagicMock):
    app.dependency_overrides[get_db_path] = lambda: test_db
    app.dependency_overrides[get_gemini_service] = lambda: mock_gemini
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_health_check(client: TestClient):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "sindhi" in data["languages"]
    assert "urdu" in data["languages"]


def test_database_uses_tmp_when_vercel_or_current_directory_is_read_only(monkeypatch, tmp_path):
    from backend import database

    monkeypatch.setenv("VERCEL", "1")
    assert database.get_effective_db_path(tmp_path / "app.db") == Path("/tmp/app.db")

    monkeypatch.delenv("VERCEL")
    current_app_db = Path.cwd() / "app.db"
    monkeypatch.setattr(
        database,
        "is_path_writable",
        lambda target: Path(target) != current_app_db,
    )
    assert database.get_effective_db_path(tmp_path / "app.db") == Path("/tmp/app.db")


def test_speak_endpoint(client: TestClient):
    resp = client.post(
        "/api/speak",
        json={"text": "ڀلي ڪري آيا", "language": "sindhi"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["audio_base64"] is not None
    assert data["mime_type"] == "audio/wav"


def test_analyze_document_and_voice_turn_sindhi(client: TestClient, mock_gemini: MagicMock):
    # Step 1: Analyze Document in Sindhi
    fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    resp = client.post(
        "/api/analyze-document",
        data={"language": "sindhi", "include_audio": "true"},
        files={"file": ("welfare.png", fake_png, "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    session_id = data["session_id"]
    assert session_id is not None
    assert data["language"] == "sindhi"
    assert data["document_type"] == "Government Welfare Notice"
    assert data["audio_base64"] is not None
    # Verify single combined spoken audio call combines summary and first prompt
    mock_gemini.generate_speech.assert_called_with(
        text="هي نوٽيس اوهان کي ماهوار وظيفي جي باري ۾ ٻڌائي ٿو. ڀلي ڪري آيا. اوهان جو پورو قانوني نالو ڇا آهي؟",
        language="sindhi",
    )
    assert len(data["fields"]) == 2
    assert data["fields"][0]["label_native"] == "پورو نالو"

    # Step 2: Voice Turn in Sindhi
    turn_resp = client.post(
        "/api/voice-turn",
        data={
            "session_id": session_id,
            "user_text": "منهنجو نالو محمد علي آهي",
            "language": "sindhi",
            "include_audio": "true",
        },
    )
    assert turn_resp.status_code == 200
    turn_data = turn_resp.json()
    assert "محمد علي" in turn_data["reply_native"]
    assert turn_data["audio_base64"] is not None
    assert turn_data["needs_clarification"] is False
    assert turn_data["user_transcript_native"] is not None

    fields = {f["field_key"]: f for f in turn_data["fields"]}
    assert fields["full_name"]["confirmed_value"] == "Muhammad Ali"
    assert fields["full_name"]["status"] == "confirmed"

    # Step 3: Patch Remaining Field
    patch_resp = client.patch(
        f"/api/sessions/{session_id}/fields/cnic_number",
        json={"confirmed_value": "42101-1234567-1"},
    )
    assert patch_resp.status_code == 200
    patch_data = patch_resp.json()
    assert patch_data["status"] == "completed"


def test_samples_endpoints(client: TestClient, mock_gemini: MagicMock):
    # Test GET /api/samples
    list_resp = client.get("/api/samples")
    assert list_resp.status_code == 200
    samples = list_resp.json()
    assert len(samples) == 4
    sample_ids = [s["id"] for s in samples]
    assert "domicile" in sample_ids
    assert "bisp" in sample_ids
    assert "sehat" in sample_ids
    assert "flood_relief" in sample_ids
    # Check official fees and icons
    for s in samples:
        assert s["icon"] != ""
        assert "official_fee_en" in s
        assert "official_fee_ur" in s
        assert "official_fee_sd" in s

    # Test POST /api/sample-document (Urdu)
    urdu_resp = client.post(
        "/api/sample-document",
        json={"sample_type": "bisp", "language": "urdu", "include_audio": True},
    )
    assert urdu_resp.status_code == 200
    urdu_data = urdu_resp.json()
    assert urdu_data["session_id"] is not None
    assert urdu_data["language"] == "urdu"
    assert "بینظیر" in urdu_data["document_name"]
    assert len(urdu_data["fields"]) >= 4
    assert urdu_data["audio_base64"] is not None
    assert "official_fee" in urdu_data

    # Test POST /api/sample-document (Sindhi)
    sd_resp = client.post(
        "/api/sample-document",
        json={"sample_type": "domicile", "language": "sindhi", "include_audio": False},
    )
    assert sd_resp.status_code == 200
    sd_data = sd_resp.json()
    assert sd_data["session_id"] is not None
    assert sd_data["language"] == "sindhi"
    assert "ڊوميسائل" in sd_data["document_name"]
    assert len(sd_data["fields"]) >= 4
    assert sd_data["audio_base64"] is None


def test_discover_form_endpoint_matched_prototype(client: TestClient, mock_gemini: MagicMock):
    """Test voice discovery matching one of the 4 built-in prototypes."""
    resp = client.post(
        "/api/discover-form",
        data={
            "user_text": "مجھے ڈومیسائل بنوانا ہے",
            "language": "urdu",
            "include_audio": "false",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["action"] == "open_form"
    assert data["form_data"] is not None
    assert data["session_id"] is not None
    assert data["matched_prototype"] == "domicile"
    assert "ڈومیسائل" in data["document_name"]
    assert data["language"] == "urdu"
    assert len(data["fields"]) >= 4
    assert "official_fee" in data
    assert data["audio_base64"] is None


@pytest.mark.parametrize(
    ("language", "status_code", "provider_status", "message_fragment"),
    [
        ("urdu", 503, "UNAVAILABLE", "اس وقت سروس"),
        ("sindhi", 429, "RESOURCE_EXHAUSTED", "هن وقت سروس"),
    ],
)
def test_discover_form_maps_upstream_retry_errors(
    client: TestClient,
    mock_gemini: MagicMock,
    language: str,
    status_code: int,
    provider_status: str,
    message_fragment: str,
):
    async def fail_discovery(*args, **kwargs):
        raise errors.APIError(
            status_code,
            {"error": {"code": status_code, "status": provider_status}},
        )

    mock_gemini.adiscover_form = fail_discovery
    response = client.post(
        "/api/discover-form",
        data={"user_text": "open domicile form", "language": language},
    )

    assert response.status_code == status_code
    assert message_fragment in response.json()["detail"]


def test_discover_form_endpoint_dynamic_form(client: TestClient, mock_gemini: MagicMock):
    """Test voice discovery dynamically creating a new Pakistani form schema."""
    mock_gemini.discover_form.return_value = FormDiscoveryResult(
        action="open_form",
        reply="آئیے یونین کونسل برتھ سرٹیفکیٹ فارم کھولتے ہیں۔",
        user_transcript_en="I need a birth certificate for my newborn child.",
        user_transcript_native="مجھے اپنے بچے کا برتھ سرٹیفکیٹ بنوانا ہے۔",
        matched_prototype=None,  # Dynamic form
        document_name_en="Union Council Birth Registration Certificate (Form-B)",
        document_name_native="یونین کونسل برتھ رجسٹریشن سرٹیفکیٹ (فارم بی)",
        document_type="Birth & Vital Statistics Registration",
        issuing_authority_en="Local Union Council / Municipal Corporation",
        issuing_authority_native="لوکل یونین کونسل / بلدیہ",
        official_fee_en="Official Fee: Rs. 100",
        official_fee_native="سرکاری فیس: 100 روپے",
        summary_en="Birth registration for issuance of legal birth certificate.",
        summary_native="بچے کی پیدائش کے قانونی اندراج کے لیے سرکاری درخواست۔",
        rules=[
            ExtractedRule(
                rule_en="Submit hospital birth slip or local midwife card.",
                rule_native="ہسپتال کی برتھ سلپ یا دائی کارڈ منسلک کریں۔",
                importance="critical",
            ),
            ExtractedRule(
                rule_en="Official fee is Rs. 100 only. Never pay bribes.",
                rule_native="سرکاری فیس صرف 100 روپے ہے۔ کوئی رشوت نہ دیں۔",
                importance="critical",
            ),
        ],
        fields=[
            ExtractedField(
                field_key="child_name",
                label_en="Child's Full Name",
                label_native="بچے کا نام",
                required=True,
            ),
            ExtractedField(
                field_key="date_of_birth",
                label_en="Date of Birth",
                label_native="تاریخ پیدائش",
                required=True,
            ),
            ExtractedField(
                field_key="father_cnic",
                label_en="Father's CNIC",
                label_native="والد کا شناختی کارڈ",
                required=True,
            ),
        ],
        first_prompt_en="Welcome! Let's register your newborn child. What is the baby's full name?",
        first_prompt_native="خوش آمدید! آئیے بچے کی پیدائش کا اندراج کرتے ہیں۔ سب سے پہلے بچے کا پورا نام بتائیں۔",
    )

    resp = client.post(
        "/api/discover-form",
        data={
            "user_text": "مجھے برتھ سرٹیفکیٹ بنوانا ہے",
            "language": "urdu",
            "include_audio": "false",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["action"] == "open_form"
    assert data["form_data"] is not None
    assert data["session_id"] is not None
    assert data["matched_prototype"] is None
    assert "برتھ رجسٹریشن" in data["document_name"]
    assert len(data["fields"]) == 3
    assert data["fields"][0]["field_key"] == "child_name"
    assert data["official_fee"] == "سرکاری فیس: 100 روپے"


def test_discover_form_endpoint_list_forms(client: TestClient, mock_gemini: MagicMock):
    """Test user asking what forms are available; action='list_forms' returns list without opening form."""
    list_reply = (
        "اسان وٽ هي چار اهم سرڪاري فارم موجود آهن:\n"
        "1. سنڌ ڊوميسائل ۽ پي آر سي\n"
        "2. بينظير ڪفالت / 8171 فارم\n"
        "3. صحت سهولت هيلٿ ڪارڊ\n"
        "4. زرعي ۽ ٻوڏ امداد فارم\n"
        "ان کان علاوه اوهان ڪنهن به ٻئي فارم جو نالو ٻڌائي سگهو ٿا."
    )
    mock_gemini.discover_form.return_value = FormDiscoveryResult(
        action="list_forms",
        reply=list_reply,
        user_transcript_native="ڪهڙا فارم موجود آهن؟",
        user_transcript_en="What forms are available?",
        form_data=None,
    )

    resp = client.post(
        "/api/discover-form",
        data={
            "user_text": "ڪهڙا فارم موجود آهن؟",
            "language": "sindhi",
            "include_audio": "false",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["action"] == "list_forms"
    assert data["form_data"] is None
    assert data.get("session_id") is None
    assert "سنڌ ڊوميسائل" in data["reply"]
    assert "بينظير ڪفالت" in data["reply"]
    assert "صحت سهولت" in data["reply"]
    assert "زرعي ۽ ٻوڏ" in data["reply"]


def test_discover_form_endpoint_general_help(client: TestClient, mock_gemini: MagicMock):
    """Test user greeting; action='general_help' returns polite assistance without opening form."""
    help_reply = "السلام علیکم! میں آپ کا ڈیجیٹل فارم اسسٹنٹ ہوں۔ آپ کو کون سا سرکاری فارم درکار ہے؟"
    mock_gemini.discover_form.return_value = FormDiscoveryResult(
        action="general_help",
        reply=help_reply,
        user_transcript_native="السلام علیکم",
        user_transcript_en="Hello / Peace be upon you",
        form_data=None,
    )

    resp = client.post(
        "/api/discover-form",
        data={
            "user_text": "السلام علیکم",
            "language": "urdu",
            "include_audio": "false",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["action"] == "general_help"
    assert data["form_data"] is None
    assert data.get("session_id") is None
    assert "السلام علیکم" in data["reply"]


def test_text_search_and_audio_discovery_mime_normalization(client: TestClient, mock_gemini: MagicMock):
    discovery = FormDiscoveryResult(
        action="general_help",
        reply="آپ کو کون سا فارم درکار ہے؟",
        reply_en="Which form do you need?",
        user_transcript_native="مجھے فارم چاہیے",
        user_transcript_en="I need a form",
        form_data=None,
    )
    calls = []

    async def record_discovery(**kwargs):
        calls.append(kwargs)
        return discovery

    mock_gemini.adiscover_form = record_discovery

    text_response = client.post(
        "/api/discover-form",
        data={"user_text": "مجھے فارم چاہیے", "language": "urdu"},
    )
    assert text_response.status_code == 200
    assert text_response.json()["action"] == "general_help"
    assert calls[0]["user_text"] == "مجھے فارم چاہیے"
    assert calls[0]["audio_bytes"] is None

    empty_audio_response = client.post(
        "/api/discover-form",
        data={"language": "urdu"},
        files={"audio": ("empty.webm", b"", "application/octet-stream")},
    )
    assert empty_audio_response.status_code == 200
    assert "لمبا بولیں" in empty_audio_response.json()["reply_native"]
    assert len(calls) == 1

    audio_response = client.post(
        "/api/discover-form",
        data={"language": "urdu"},
        files={"audio": ("request.m4a", b"a" * 600, "application/octet-stream")},
    )
    assert audio_response.status_code == 200
    assert calls[1]["audio_mime_type"] == "audio/mp4"
    assert calls[1]["audio_bytes"] == b"a" * 600


def test_short_voice_recording_returns_prompt_without_calling_gemini(
    client: TestClient, mock_gemini: MagicMock
):
    session_response = client.post(
        "/api/sample-document",
        json={"sample_type": "bisp", "language": "urdu", "include_audio": False},
    )
    assert session_response.status_code == 200
    session_id = session_response.json()["session_id"]

    response = client.post(
        "/api/voice-turn",
        data={"session_id": session_id, "language": "urdu"},
        files={"audio": ("short.webm", b"too short", "application/octet-stream")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["needs_clarification"] is True
    assert "لمبا بولیں" in data["reply_native"]
    mock_gemini.process_voice_turn.assert_not_called()

    empty_response = client.post(
        "/api/voice-turn",
        data={"session_id": session_id, "language": "urdu"},
        files={"audio": ("empty.webm", b"", "application/octet-stream")},
    )
    assert empty_response.status_code == 200
    assert empty_response.json()["needs_clarification"] is True
    mock_gemini.process_voice_turn.assert_not_called()


def test_analyze_document_decoupled_audio_and_sha256_caching(client: TestClient, mock_gemini: MagicMock):
    """Verify decoupled non-blocking audio response and SHA-256 document cache."""
    fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x02\x00\x00\x00\x02"
    mock_gemini.analyze_document.reset_mock()

    # Call 1: analyze-document with default include_audio=False
    resp1 = client.post(
        "/api/analyze-document",
        data={"language": "sindhi"},
        files={"file": ("cert.png", fake_png, "image/png")},
    )
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["session_id"] is not None
    # Audio is None because decoupled for instant UI rendering
    assert data1["audio_base64"] is None
    assert mock_gemini.analyze_document.call_count == 1

    # Call 2: re-upload exact same document -> should hit SQLite hash cache without calling Gemini
    resp2 = client.post(
        "/api/analyze-document",
        data={"language": "sindhi"},
        files={"file": ("cert_copy.png", fake_png, "image/png")},
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["session_id"] is not None
    assert data2["audio_base64"] is None
    # Gemini analyze_document was NOT called again!
    assert mock_gemini.analyze_document.call_count == 1

    # Voice turn with default include_audio=False -> audio_base64 is None
    turn_resp = client.post(
        "/api/voice-turn",
        data={
            "session_id": data1["session_id"],
            "user_text": "منهنجو نالو محمد علي آهي",
            "language": "sindhi",
        },
    )
    assert turn_resp.status_code == 200
    turn_data = turn_resp.json()
    assert turn_data["audio_base64"] is None
    assert turn_data["reply_native"] is not None


def test_speak_endpoint_bilingual(client: TestClient, mock_gemini: MagicMock):
    """Verify /api/speak accepts text in Urdu and Sindhi, returning audio_base64 cleanly."""
    mock_gemini.generate_speech.return_value = (b"AUDIO_BYTES_URDU", "audio/mpeg")
    resp_ur = client.post(
        "/api/speak",
        json={"text": "آپ کا فارم تیار ہے", "language": "urdu"},
    )
    assert resp_ur.status_code == 200
    data_ur = resp_ur.json()
    assert data_ur["success"] is True
    assert data_ur["mime_type"] == "audio/mpeg"
    assert data_ur["audio_base64"] is not None

    mock_gemini.generate_speech.return_value = (b"AUDIO_BYTES_SINDHI", "audio/mpeg")
    resp_sd = client.post(
        "/api/speak",
        json={"text": "توهان جو فارم تيار آهي", "language": "sindhi"},
    )
    assert resp_sd.status_code == 200
    data_sd = resp_sd.json()
    assert data_sd["success"] is True
    assert data_sd["mime_type"] == "audio/mpeg"
    assert data_sd["audio_base64"] is not None


def test_frontend_audio_discovery_playback_and_highlight():
    """Verify frontend code ensures audio playback on form discovery and handles autoplay gracefully."""
    app_js_path = Path(__file__).resolve().parent.parent / "frontend" / "app.js"
    styles_css_path = Path(__file__).resolve().parent.parent / "frontend" / "styles.css"

    app_js = app_js_path.read_text(encoding="utf-8")
    styles_css = styles_css_path.read_text(encoding="utf-8")

    # 1. speakText helper exists and handles /api/speak
    assert "async function speakText(text, lang)" in app_js
    assert 'fetch("/api/speak"' in app_js

    # 2. sendHomeDiscovery calls speakText on reply
    assert "speakText(replyText" in app_js
    assert 'homeTextSearchForm.addEventListener("submit"' in app_js
    assert "sendHomeDiscovery({ userText: val })" in app_js

    # 3. Autoplay blocked or failure adds .highlight class
    assert "homeListenBtn.classList.add(\"highlight\")" in app_js
    assert "console.warn" in app_js

    # 4. CSS contains .highlight styling for listen buttons
    assert ".home-listen-btn.highlight" in styles_css
    assert ".voice-toggle-btn.highlight" in styles_css


def test_speak_endpoint_echoes_sequence_and_form_id(client: TestClient, mock_gemini: MagicMock):
    """Verify /api/speak echoes request_seq, form_id, and session_id for race-condition prevention."""
    mock_gemini.generate_speech.return_value = (b"AUDIO_DATA", "audio/mpeg")
    resp = client.post(
        "/api/speak",
        json={
            "text": "ٽيسٽ آواز",
            "language": "sindhi",
            "request_seq": 42,
            "form_id": "sindh-domicile-prc",
            "session_id": "sess-abc-123",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["request_seq"] == 42
    assert data["form_id"] == "sindh-domicile-prc"
    assert data["session_id"] == "sess-abc-123"


def test_frontend_stale_audio_and_form_session_seq():
    """Verify frontend tracks monotonic requestSeq, formSessionSeq, and currentFormId to drop stale audio."""
    app_js_path = Path(__file__).resolve().parent.parent / "frontend" / "app.js"
    app_js = app_js_path.read_text(encoding="utf-8")

    assert "formSessionSeq: 0" in app_js
    assert "requestSeq: 0" in app_js
    assert "currentFormId: null" in app_js
    assert "currentSeq !== state.requestSeq" in app_js
    assert "currentForm !== state.currentFormId" in app_js


def test_frontend_safe_json_and_concise_prompt_playback():
    """Verify frontend uses safeReadJson, contentType checks, and speaks first_prompt_native directly."""
    app_js_path = Path(__file__).resolve().parent.parent / "frontend" / "app.js"
    app_js = app_js_path.read_text(encoding="utf-8")

    # 1. Safe JSON parser helper exists and is used
    assert "async function safeReadJson(response)" in app_js
    assert "const safeJsonParse = safeReadJson;" in app_js
    assert "await safeReadJson(resp)" in app_js
    assert 'contentType.startsWith("audio/")' in app_js

    # 2. Open form and sample document do not prepend summary_native to first_prompt_native
    assert "formSession.first_prompt_native || formSession.first_prompt_ur || formSession.summary_native" in app_js
    assert "data.first_prompt_native || data.first_prompt_ur || data.summary_native" in app_js
    assert "${data.summary_native} ${data.first_prompt_native}" not in app_js
    assert "${formSession.summary_native} ${formSession.first_prompt_native}" not in app_js



