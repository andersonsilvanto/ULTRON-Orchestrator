import builtins
import io
import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from app import cli
from app.main import app
from app.models_config import load_voice_config

AUTH_HEADERS = {"Authorization": "Bearer ultron-voice-test-key"}


@pytest.fixture(autouse=True)
def gateway_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_API_KEY", "ultron-voice-test-key")
    monkeypatch.setenv("VOICE_TTS_ENGINE", "edge_tts")
    monkeypatch.setenv("VOICE_TTS_NAME", "pt-BR-AntonioNeural")
    monkeypatch.setenv("VOICE_STT_ENGINE", "browser")


def test_ui_contains_ultron_hud_and_voice_controls() -> None:
    response = TestClient(app).get("/ui", headers=AUTH_HEADERS)

    assert response.status_code == 200
    assert "ULTRON — Multi-Agent Orchestrator" in response.text
    assert "HUD ULTRON · Voz &amp; Conversa" in response.text
    assert 'id="ultron-visualizer"' in response.text
    assert 'id="hud-mic"' in response.text
    assert "Falar com ULTRON" in response.text
    assert "Interromper Fala" in response.text
    assert "AGUARDANDO COMANDO" in response.text
    assert "ESCUTANDO VOCÊ..." in response.text
    assert "ANALISANDO NO ROTEADOR..." in response.text
    assert "ULTRON FALANDO..." in response.text
    assert 'EXECUTING_TOOL: "EXECUTANDO FERRAMENTA LOCAL..."' in response.text
    assert 'SEARCHING_MEMORY: "BUSCANDO MEMÓRIA LOCAL..."' in response.text
    assert "/api/assistant/status/" in response.text
    for color in ("#00f0ff", "#00ff88", "#ff3b3b", "#38bdf8"):
        assert color in response.text
    assert 'id="hud-continuous"' in response.text
    assert 'id="hud-tts"' in response.text
    assert "analyser.fftSize = 128" in response.text
    assert "getByteFrequencyData" in response.text
    assert "navigator.mediaDevices.getUserMedia" in response.text
    assert 'createMediaElementSource(activeAudio)' in response.text
    assert "/api/assistant/chat" in response.text
    assert "/api/voice/speak" in response.text


def test_voice_settings_use_expected_defaults_and_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert load_voice_config().model_dump() == {
        "tts_engine": "edge_tts",
        "tts_name": "pt-BR-AntonioNeural",
        "stt_engine": "browser",
    }

    monkeypatch.setenv("VOICE_TTS_ENGINE", "browser")
    monkeypatch.setenv("VOICE_TTS_NAME", "pt-BR-FranciscaNeural")
    monkeypatch.setenv("VOICE_STT_ENGINE", "faster_whisper")
    config = load_voice_config()
    assert config.tts_engine == "browser"
    assert config.tts_name == "pt-BR-FranciscaNeural"
    assert config.stt_engine == "faster_whisper"


def test_speak_streams_mocked_mp3_and_cleans_temporary_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temporary_audio = tmp_path / "ultron.mp3"
    synthesize = Mock()

    async def fake_synthesize(
        text: str,
        voice: str,
        destination: Path,
        *,
        data_class: str,
    ) -> None:
        synthesize(text, voice, data_class)
        destination.write_bytes(b"mock-mp3-data")

    monkeypatch.setattr("app.main.create_audio_temp_file", lambda suffix: temporary_audio)
    monkeypatch.setattr("app.main.synthesize_edge_tts", fake_synthesize)
    client = TestClient(app)
    response = client.post(
        "/api/voice/speak",
        headers=AUTH_HEADERS,
        json={
            "text": "Olá, ULTRON.",
            "voice": "pt-BR-AntonioNeural",
            "data_class": "public",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"
    assert response.content == b"mock-mp3-data"
    assert synthesize.call_args.args == (
        "Olá, ULTRON.",
        "pt-BR-AntonioNeural",
        "public",
    )
    assert not temporary_audio.exists()


def test_speak_requires_auth_and_rejects_empty_or_oversized_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synthesize = Mock()
    monkeypatch.setattr("app.main.synthesize_edge_tts", synthesize)
    client = TestClient(app)

    unauthorized = client.post(
        "/api/voice/speak",
        json={"text": "Hello", "data_class": "public"},
    )
    empty = client.post(
        "/api/voice/speak",
        headers=AUTH_HEADERS,
        json={"text": "   ", "data_class": "public"},
    )
    oversized = client.post(
        "/api/voice/speak",
        headers=AUTH_HEADERS,
        json={"text": "x" * 4001, "data_class": "public"},
    )

    assert unauthorized.status_code == 401
    assert empty.status_code == 400
    assert oversized.status_code == 400
    synthesize.assert_not_called()


def test_speak_blocks_non_public_text_from_edge_tts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temporary_audio = tmp_path / "private.mp3"
    import_attempts: list[str] = []
    real_import = builtins.__import__

    def watch_edge_tts_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "edge_tts":
            import_attempts.append(name)
            raise AssertionError("private text must not initialize Edge TTS")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("app.main.create_audio_temp_file", lambda suffix: temporary_audio)
    monkeypatch.setattr(builtins, "__import__", watch_edge_tts_import)
    response = TestClient(app).post(
        "/api/voice/speak",
        headers=AUTH_HEADERS,
        json={"text": "private text"},
    )

    assert response.status_code == 503
    assert response.json()["fallback"] == "Use browser speechSynthesis locally."
    assert import_attempts == []
    assert not temporary_audio.exists()


def test_speak_reports_missing_optional_engine_and_cleans_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temporary_audio = tmp_path / "missing-edge.mp3"
    real_import = builtins.__import__

    def without_edge_tts(name: str, *args: object, **kwargs: object) -> object:
        if name == "edge_tts":
            raise ImportError("optional package is unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("app.main.create_audio_temp_file", lambda suffix: temporary_audio)
    monkeypatch.setattr(builtins, "__import__", without_edge_tts)
    response = TestClient(app).post(
        "/api/voice/speak",
        headers=AUTH_HEADERS,
        json={"text": "public announcement", "data_class": "public"},
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "edge_tts_not_installed"
    assert response.json()["fallback"] == "Use the browser speechSynthesis API."
    assert not temporary_audio.exists()


def test_transcribe_uses_local_mock_and_removes_temporary_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_STT_ENGINE", "faster_whisper")
    temporary_audio = tmp_path / "ultron.wav"

    def fake_transcribe(path: Path) -> str:
        assert path.read_bytes() == b"wav-audio"
        return "transcrição local"

    monkeypatch.setattr("app.main.create_audio_temp_file", lambda suffix: temporary_audio)
    monkeypatch.setattr("app.main.transcribe_local_audio", fake_transcribe)
    response = TestClient(app).post(
        "/api/voice/transcribe",
        headers=AUTH_HEADERS,
        files={"audio": ("sample.wav", b"wav-audio", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "text": "transcrição local",
        "engine": "faster_whisper",
        "language": "pt",
    }
    assert not temporary_audio.exists()


def test_transcribe_fails_cleanly_without_local_engine_and_cleans_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_STT_ENGINE", "faster_whisper")
    temporary_audio = tmp_path / "missing-engine.webm"
    monkeypatch.setattr("app.main.create_audio_temp_file", lambda suffix: temporary_audio)
    real_import = builtins.__import__

    def without_faster_whisper(name: str, *args: object, **kwargs: object) -> object:
        if name == "faster_whisper":
            raise ImportError("optional package is unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_faster_whisper)
    response = TestClient(app).post(
        "/api/voice/transcribe",
        headers=AUTH_HEADERS,
        files={"audio": ("short.webm", b"webm-audio", "audio/webm")},
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "faster_whisper_not_installed"
    assert response.json()["fallback"] == "Use SpeechRecognition in the browser."
    assert not temporary_audio.exists()


def test_transcribe_requires_auth_and_supported_audio_type() -> None:
    client = TestClient(app)
    unauthorized = client.post(
        "/api/voice/transcribe",
        files={"audio": ("short.wav", b"wav", "audio/wav")},
    )
    unsupported = client.post(
        "/api/voice/transcribe",
        headers=AUTH_HEADERS,
        files={"audio": ("short.ogg", b"ogg", "audio/ogg")},
    )

    assert unauthorized.status_code == 401
    assert unsupported.status_code == 415


def test_cli_ultron_converses_and_confirms_pending_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GATEWAY_API_KEY", "ultron-cli-test-key")
    calls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer ultron-cli-test-key"
        payload = json.loads(request.content) if request.content else {}
        if request.url.path == "/api/assistant/chat":
            calls.append("chat")
            assert payload == {
                "session_id": "cli-session",
                "message": "Salve este fato.",
                "alias": "assistente",
                "data_class": "internal",
            }
            return httpx.Response(
                200,
                json={
                    "message": "Posso salvar após sua confirmação.",
                    "provider_used": "ollama",
                    "model_used": "llama3.1:8b",
                    "tools_executed": [
                        {
                            "tool_name": "get_system_datetime",
                            "status": "EXECUTADA",
                        }
                    ],
                    "pending_actions": [
                        {
                            "action_id": "action-123",
                            "tool_name": "save_memory_fact",
                            "description": "Salvar preferência",
                            "status": "AGUARDANDO_APROVACAO_HUMANA",
                        }
                    ],
                },
            )
        assert request.url.path == "/api/assistant/actions/action-123/confirm"
        assert payload == {"approved": True}
        calls.append("confirm")
        return httpx.Response(
            200,
            json={"action": {"status": "EXECUTADA"}},
        )

    output = io.StringIO()
    answers = iter(["Salve este fato.", "s", "/quit"])
    result = cli.main(
        [
            "ultron",
            "--session-id",
            "cli-session",
            "--alias",
            "assistente",
            "--data-class",
            "internal",
        ],
        transport=httpx.MockTransport(respond),
        output=output,
        input_fn=lambda prompt: next(answers),
    )

    assert result == 0
    assert calls == ["chat", "confirm"]
    assert "ULTRON — Multi-Agent Orchestrator" in output.getvalue()
    assert "ollama · llama3.1:8b" in output.getvalue()
    assert "Ferramenta get_system_datetime: EXECUTADA" in output.getvalue()
    assert "Ação EXECUTADA." in output.getvalue()
