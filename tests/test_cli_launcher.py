import io
import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from app import cli

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_API_KEY = "test-cli-key"


def _run_cli(
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    handler: httpx.MockTransport,
    *,
    input_values: list[str] | None = None,
) -> tuple[int, str]:
    monkeypatch.setenv("GATEWAY_API_KEY", TEST_API_KEY)
    output = io.StringIO()
    values = iter(input_values or [])

    def input_fn(prompt: str) -> str:
        del prompt
        return next(values)

    result = cli.main(
        args,
        transport=handler,
        output=output,
        input_fn=input_fn,
    )
    return result, output.getvalue()


def test_providers_command_uses_bearer_and_displays_health(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health/providers"
        assert request.headers["Authorization"] == f"Bearer {TEST_API_KEY}"
        return httpx.Response(
            200,
            json={
                "providers": [
                    {
                        "name": "ollama-local",
                        "provider": "ollama",
                        "model": "llama3.1:8b",
                        "status": "healthy",
                        "quota": {
                            "requests_per_minute": {"remaining": 8, "limit": 10},
                            "requests_per_day": {"remaining": 80, "limit": 100},
                        },
                    }
                ]
            },
        )

    code, output = _run_cli(
        monkeypatch,
        ["providers"],
        httpx.MockTransport(respond),
    )

    assert code == 0
    assert "ollama" in output
    assert "llama3.1:8b" in output
    assert "healthy" in output
    assert "8/10" in output
    assert "80/100" in output


def test_chat_command_sends_class_and_shows_responding_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == f"Bearer {TEST_API_KEY}"
        assert request.headers["X-Data-Class"] == "private"
        payload = json.loads(request.content)
        assert payload["model"] == "local"
        assert payload["messages"][0]["content"] == "hello"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "resposta local"}}]},
            headers={
                "X-Provider-Name": "ollama",
                "X-Provider-Model": "llama3.1:8b",
            },
        )

    code, output = _run_cli(
        monkeypatch,
        [
            "chat",
            "--alias",
            "local",
            "--data-class",
            "private",
            "--message",
            "hello",
        ],
        httpx.MockTransport(respond),
    )

    assert code == 0
    assert "ollama · llama3.1:8b" in output
    assert "resposta local" in output


def test_pipeline_command_sends_task_and_summarizes_all_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/pipeline/run"
        assert request.headers["Authorization"] == f"Bearer {TEST_API_KEY}"
        task = json.loads(request.content)["task_spec"]
        assert task["objective"] == "Implementar exemplo"
        assert task["allowed_files"] == ["app/example.py"]
        assert task["data_class"] == "internal"
        assert task["min_tier"] == "T2"
        return httpx.Response(
            200,
            json={
                "run_id": "run-123",
                "state": "AGUARDANDO_APROVACAO_HUMANA",
                "project_spec": {"technical_objective": "Exemplo"},
                "diffs": ["--- a/app/example.py\n+++ b/app/example.py\n"],
                "qa_report": {"passed": True, "execution_mode": "static_only"},
                "documentation_proposals": [
                    {
                        "doc_type": "final_4b",
                        "target_file": "README.md",
                    }
                ],
                "documentation_status": "pending_human_approval",
            },
        )

    code, output = _run_cli(
        monkeypatch,
        [
            "pipeline",
            "--objective",
            "Implementar exemplo",
            "--files",
            "app/example.py",
            "--tier",
            "T2",
            "--data-class",
            "internal",
        ],
        httpx.MockTransport(respond),
    )

    assert code == 0
    assert "Gate 1: ProjectSpec validada" in output
    assert "Gate 2: 1 diff(s) revisáveis" in output
    assert "Gate 3: aprovado (static_only)" in output
    assert "Gate 4: 1 proposta(s)" in output
    assert "python -m app.cli approve run-123" in output


def test_approve_command_sends_human_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/pipeline/runs/run-123/approve"
        assert request.headers["Authorization"] == f"Bearer {TEST_API_KEY}"
        payload = json.loads(request.content)
        assert payload == {
            "approved": False,
            "reviewer": "Anderson",
            "notes": "Precisa revisão",
        }
        return httpx.Response(
            200,
            json={"run_id": "run-123", "state": "REPROVADA"},
        )

    code, output = _run_cli(
        monkeypatch,
        [
            "approve",
            "run-123",
            "--decision",
            "reject",
            "--reviewer",
            "Anderson",
            "--notes",
            "Precisa revisão",
        ],
        httpx.MockTransport(respond),
    )

    assert code == 0
    assert "Run run-123: REPROVADA" in output


def test_interactive_mode_accepts_commands_and_quits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {TEST_API_KEY}"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}]},
            headers={"X-Provider-Name": "groq", "X-Provider-Model": "llama"},
        )

    code, output = _run_cli(
        monkeypatch,
        [],
        httpx.MockTransport(respond),
        input_values=[
            'chat --alias rapido --data-class public --message "hello world"',
            "quit",
        ],
    )

    assert code == 0
    assert "Gateway CLI interativo" in output
    assert "groq · llama" in output
    assert "ok" in output


def test_load_gateway_key_reads_explicit_env_file_only(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('GATEWAY_API_KEY="test-file-key"\n', encoding="utf-8")

    assert cli.load_gateway_key(env_file=env_file, environ={}) == "test-file-key"


def test_launcher_scripts_and_official_document_are_present() -> None:
    batch_path = PROJECT_ROOT / "scripts" / "iniciar_orquestradora.bat"
    powershell_path = PROJECT_ROOT / "scripts" / "iniciar_orquestradora.ps1"
    build_path = PROJECT_ROOT / "scripts" / "build_exe.ps1"
    distribution_doc = PROJECT_ROOT / "docs" / "desktop-distribution.md"
    document_path = (
        PROJECT_ROOT
        / "docs"
        / "Documento_Consolidado_Orquestradora_Multiagente_v3_2.pdf"
    )

    batch = batch_path.read_text(encoding="utf-8")
    powershell = powershell_path.read_text(encoding="utf-8")
    build = build_path.read_text(encoding="utf-8")
    distribution = distribution_doc.read_text(encoding="utf-8")
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    index = (PROJECT_ROOT / "docs" / "INDEX.md").read_text(encoding="utf-8")

    assert batch.startswith("@echo off")
    assert "iniciar_orquestradora.ps1" in batch
    assert "powershell.exe" in batch
    assert "GATEWAY_API_KEY=$gatewayKey" in powershell
    assert "RandomNumberGenerator" in powershell or "RNGCryptoServiceProvider" in powershell
    assert '"$gatewayUrl/health"' in powershell
    assert '$uiUrl = "$gatewayUrl/ui"' in powershell
    assert "Start-Process $uiUrl" in powershell
    assert "!docs/*.pdf" in gitignore
    assert "/build/" in gitignore
    assert "/dist/" in gitignore
    assert "*.spec" in gitignore
    assert "*.tmp" in gitignore
    assert "*.sqlite" in gitignore
    assert document_path.is_file()
    assert document_path.stat().st_size > 0
    assert "v3.2" in index
    assert "--onefile" in build
    assert "--windowed" in build
    assert "--clean" in build
    assert "--noconfirm" in build
    assert 'ULTRON-Orchestrator.exe' in build
    assert "webview.platforms.edgechromium" in build
    assert "webview.platforms.winforms" in build
    assert "copie somente esse executável" in distribution
    assert "PyWebView" in distribution

    powershell_executable = (
        shutil.which("powershell.exe")
        or shutil.which("pwsh")
        or r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
    )
    if not Path(powershell_executable).is_file():
        pytest.skip("PowerShell não está disponível para validar o parser.")

    for script_path in (powershell_path, build_path):
        escaped_path = str(script_path).replace("'", "''")
        parser_command = (
            "$tokens = $null; $errors = $null; "
            f"[System.Management.Automation.Language.Parser]::ParseFile('{escaped_path}', "
            "[ref]$tokens, [ref]$errors) | Out-Null; "
            "if ($errors.Count -gt 0) { "
            "$errors | ForEach-Object { Write-Error $_.Message }; exit 1 }"
        )
        result = subprocess.run(
            [
                powershell_executable,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                parser_command,
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert result.returncode == 0, result.stderr
