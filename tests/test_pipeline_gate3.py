import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from app.models_config import AliasConfig, ModelsConfig, ProviderConfig
from app.pipeline.contracts import (
    CheckFinding,
    CodeProposal,
    FileChangeProposal,
    PipelineRunRequest,
    ProjectSpec,
    QAReport,
    RunState,
    SandboxConfig,
    TaskSpec,
    TaskState,
)
from app.pipeline.gate3_qa import build_docker_command, execute_gate3
from app.pipeline.supervisor import PipelineSupervisor
from app.quota import ProviderQuotaManager
from app.resilience import ProviderHealthRegistry, ResilienceSettings


def _task(path: str = "src/candidate.py") -> TaskSpec:
    return TaskSpec(
        task_id="gate3-task",
        objective="Validate proposed changes safely",
        allowed_files=[path],
        acceptance_criteria=["Static checks pass"],
        data_class="public",
    )


def _project_spec(path: str = "src/candidate.py") -> ProjectSpec:
    return ProjectSpec(
        technical_objective="Validate the proposed change",
        files_involved=[path],
        acceptance_criteria=["The proposal passes QA"],
    )


def _proposal(path: str, content: str) -> CodeProposal:
    return CodeProposal(
        summary="Propose a safe change",
        changes=[
            FileChangeProposal(
                file_path=path,
                action="create",
                content=content,
                rationale="Provide a focused implementation",
            )
        ],
    )


def _response(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}]}


def _config() -> ModelsConfig:
    return ModelsConfig(
        aliases={
            "raciocinio": AliasConfig(
                min_tier="T1",
                candidates=["architect"],
            ),
            "rapido": AliasConfig(
                min_tier="T2",
                candidates=["coder"],
            ),
        },
        providers={
            "architect": ProviderConfig(
                provider="openai",
                model="architect-model",
                base_url="https://architect.invalid",
                tier="T1",
                data_classes=["public"],
                enabled=True,
                privacy_policy_approved=True,
            ),
            "coder": ProviderConfig(
                provider="openai",
                model="coder-model",
                base_url="https://coder.invalid",
                tier="T2",
                data_classes=["public"],
                enabled=True,
                privacy_policy_approved=True,
            ),
        },
    )


def _spec_response(path: str) -> dict[str, Any]:
    return _response(
        json.dumps(
            {
                "technical_objective": "Validate proposed code safely",
                "files_involved": [path],
                "input_contracts": ["TaskSpec"],
                "output_contracts": ["CodeProposal"],
                "acceptance_criteria": ["Static checks pass"],
                "risks": [],
                "open_questions": [],
                "functions": [],
            }
        )
    )


def _code_response(path: str, content: str) -> dict[str, Any]:
    return _response(
        json.dumps(
            {
                "summary": "Propose code for review",
                "changes": [
                    {
                        "file_path": path,
                        "action": "create",
                        "content": content,
                        "rationale": "Return a reviewable proposal",
                    }
                ],
                "test_notes": ["Review before applying"],
            }
        )
    )


def test_qa_contracts_and_mutable_defaults_are_independent() -> None:
    first_report = QAReport(
        passed=True,
        execution_mode="static_only",
        summary="Checks passed",
    )
    second_report = QAReport(
        passed=True,
        execution_mode="static_only",
        summary="Checks passed",
    )
    first_report.checks_executed.append("python_ast")
    assert second_report.checks_executed == []
    assert first_report.findings == []
    assert SandboxConfig().mode == "static_only"
    assert SandboxConfig().network_disabled is True
    assert SandboxConfig().timeout_seconds == 30
    assert SandboxConfig().memory_limit == "256m"
    assert SandboxConfig().cpu_limit == "0.5"
    assert SandboxConfig().image == "python:3.12-slim"

    first_request = PipelineRunRequest(task_spec=_task())
    second_request = PipelineRunRequest(task_spec=_task())
    first_request.sandbox_config.image = "python:3.13-slim"
    assert second_request.sandbox_config.image == "python:3.12-slim"

    finding = CheckFinding(
        tool="python_ast",
        file_path="src/candidate.py",
        severity="info",
        message="Syntax is valid.",
    )
    assert finding.line is None
    assert RunState(run_id="run-one", task_id="one").history == []
    assert RunState(run_id="run-two", task_id="two").history == []
    assert TaskState.EM_VALIDACAO.value == "EM_VALIDACAO"


def test_static_only_passes_valid_clean_python_without_execution() -> None:
    report = execute_gate3(
        _task(),
        _project_spec(),
        _proposal(
            "src/candidate.py",
            "def add(left: int, right: int) -> int:\n    return left + right\n",
        ),
    )

    assert report.passed is True
    assert report.execution_mode == "static_only"
    assert {"python_ast", "security_pattern_scan", "ruff"} <= set(
        report.checks_executed
    )
    assert report.findings == []
    assert "not executed" in report.summary


@pytest.mark.parametrize(
    ("content", "expected_tool"),
    [
        ("def broken(:\n    pass\n", "python_ast"),
        (
            "import subprocess\nsubprocess.run('echo safe', shell=True)\n",
            "security_pattern_scan",
        ),
        (
            "api_key = 'hardcoded-secret-123456'\n",
            "security_pattern_scan",
        ),
        (
            "value = eval('1 + 1')\n",
            "security_pattern_scan",
        ),
    ],
)
def test_static_only_blocks_syntax_and_forbidden_patterns(
    content: str,
    expected_tool: str,
) -> None:
    report = execute_gate3(
        _task(),
        _project_spec(),
        _proposal("src/candidate.py", content),
    )

    assert report.passed is False
    assert any(finding.tool == expected_tool for finding in report.findings)
    assert "hardcoded-secret-123456" not in report.model_dump_json()


def test_gate3_rejects_paths_outside_the_task_and_gate1_scope(
    tmp_path: Path,
) -> None:
    report = execute_gate3(
        _task(),
        _project_spec(),
        _proposal("../outside.py", "safe = True\n"),
        workspace_root=tmp_path,
    )

    assert report.passed is False
    assert report.findings[0].tool == "scope_validation"
    assert report.findings[0].file_path == "<proposal>"


def test_docker_command_and_execution_are_isolated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = SandboxConfig(mode="docker_isolated")
    isolated_workspace = tmp_path / ".gate3-sandbox-command-test"
    isolated_workspace.mkdir()
    command = build_docker_command(config, isolated_workspace)
    assert command[command.index("--network") + 1] == "none"
    assert "--read-only" in command
    assert command[command.index("--user") + 1] == "65534:65534"
    assert command[command.index("--memory") + 1] == "256m"
    assert command[command.index("--cpus") + 1] == "0.5"
    tmpfs = command[command.index("--tmpfs") + 1]
    assert tmpfs.startswith("/tmp:rw")
    assert "noexec" in tmpfs
    assert "nosuid" in tmpfs
    assert "--cap-drop" in command
    assert command[command.index("--security-opt") + 1] == "no-new-privileges"
    assert "--env" not in command
    assert "shell=True" not in command
    assert ".env" not in " ".join(command).casefold()
    assert "docker.sock" not in " ".join(command).casefold()
    with pytest.raises(ValueError):
        build_docker_command(config, Path.home())

    subprocess_calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        subprocess_calls.append((args, kwargs))
        stdout = "[]" if "ruff" in args else ""
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

    monkeypatch.setattr("app.pipeline.gate3_qa.shutil.which", lambda _: "docker")
    monkeypatch.setattr("app.pipeline.gate3_qa.subprocess.run", fake_run)

    report = execute_gate3(
        _task("tests/test_candidate.py"),
        _project_spec("tests/test_candidate.py"),
        _proposal(
            "tests/test_candidate.py",
            "import unittest\n\nclass CandidateTests(unittest.TestCase):\n"
            "    def test_example(self) -> None:\n        self.assertTrue(True)\n",
        ),
        config,
        workspace_root=tmp_path,
    )

    docker_command, docker_options = subprocess_calls[-1]
    mount = docker_command[docker_command.index("--mount") + 1]
    mount_source = Path(mount.split("source=", 1)[1].split(",target=", 1)[0])
    assert report.passed is True
    assert docker_options["shell"] is False
    assert "--network" in docker_command
    assert "--read-only" in docker_command
    assert docker_command[docker_command.index("--user") + 1] == "65534:65534"
    assert docker_command[docker_command.index("--memory") + 1] == "256m"
    assert docker_command[docker_command.index("--cpus") + 1] == "0.5"
    assert mount_source.resolve().parent == tmp_path.resolve()
    assert mount_source.resolve() != Path.home().resolve()
    assert ".env" not in mount.casefold()
    assert "docker.sock" not in mount.casefold()


@pytest.mark.parametrize(
    ("docker_available", "docker_return_code"),
    [(False, None), (True, 125)],
)
def test_docker_unavailable_fails_closed_without_host_execution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    docker_available: bool,
    docker_return_code: int | None,
) -> None:
    calls: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if "ruff" in args:
            return subprocess.CompletedProcess(args, 0, stdout="[]", stderr="")
        return subprocess.CompletedProcess(
            args,
            docker_return_code or 0,
            stdout="",
            stderr="daemon details must not be exposed",
        )

    monkeypatch.setattr(
        "app.pipeline.gate3_qa.shutil.which",
        lambda _: "docker" if docker_available else None,
    )
    monkeypatch.setattr("app.pipeline.gate3_qa.subprocess.run", fake_run)
    report = execute_gate3(
        _task("tests/test_candidate.py"),
        _project_spec("tests/test_candidate.py"),
        _proposal("tests/test_candidate.py", "import unittest\n"),
        SandboxConfig(mode="docker_isolated"),
        workspace_root=tmp_path,
    )

    assert report.passed is False
    assert report.execution_mode == "docker_isolated"
    assert "Docker" in report.summary
    assert "daemon details" not in report.model_dump_json()
    assert any(finding.tool.startswith("docker") for finding in report.findings)
    if not docker_available:
        assert not any("unittest" in call for call in calls)
    else:
        assert any(
            any("unittest" in argument or "pytest" in argument for argument in call)
            for call in calls
        )


def test_supervisor_blocks_failed_qa_and_does_not_persist_proposed_code(
    tmp_path: Path,
) -> None:
    secret_source = "api_key = 'hardcoded-secret-123456'\n"
    path = "src/private_candidate.py"
    supervisor = PipelineSupervisor(tmp_path / "runs")
    response = supervisor.run_initial_pipeline(
        _task(path),
        _config(),
        ProviderHealthRegistry(
            ResilienceSettings(),
            sleeper=lambda _: None,
            jitter=lambda low, high: low,
        ),
        ProviderQuotaManager(),
        workspace_root=tmp_path,
        gate1_completion_adapter=Mock(return_value=_spec_response(path)),
        gate2_completion_adapter=Mock(return_value=_code_response(path, secret_source)),
    )

    assert response.state is TaskState.FALHA_REQUER_CORRECAO
    assert response.qa_report is not None
    assert response.qa_report.passed is False
    assert "gate3_qa_failed" in response.diagnostics
    persisted = (tmp_path / "runs" / f"{response.run_id}.json").read_text(
        encoding="utf-8"
    )
    assert secret_source not in persisted
    assert "hardcoded-secret-123456" not in response.qa_report.model_dump_json()
