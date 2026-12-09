import argparse
import getpass
import json
import os
import shlex
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO
from urllib.parse import quote
from uuid import uuid4

import httpx
from typing_extensions import Self  # noqa: UP035

GATEWAY_URL = "http://127.0.0.1:8000"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"


class CLIConfigurationError(RuntimeError):
    pass


class GatewayRequestError(RuntimeError):
    pass


def load_gateway_key(
    env_file: Path = ENV_FILE,
    environ: dict[str, str] | None = None,
) -> str:
    environment = os.environ if environ is None else environ
    if environ is None:
        from app.secrets_manager import get_secret

        value = get_secret("gateway_token")
    else:
        value = environment.get("GATEWAY_API_KEY")
    if value is None:
        try:
            lines = env_file.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise CLIConfigurationError(
                "GATEWAY_API_KEY was not found in the environment or .env."
            ) from exc
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            name, candidate = stripped.split("=", 1)
            if name.strip() == "GATEWAY_API_KEY":
                value = candidate.strip()
                if (
                    len(value) >= 2
                    and value[0] == value[-1]
                    and value[0] in {"'", '"'}
                ):
                    value = value[1:-1]
                break

    if not value or value == "change-me":
        raise CLIConfigurationError(
            "Set a non-placeholder GATEWAY_API_KEY in .env before using the CLI."
        )
    return value


class GatewayClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = GATEWAY_URL,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30.0,
            transport=transport,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def providers(self) -> list[dict[str, object]]:
        payload = self._request("GET", "/health/providers")
        providers = payload.get("providers")
        if not isinstance(providers, list):
            raise GatewayRequestError("The provider status response is invalid.")
        return providers

    def chat(
        self,
        message: str,
        *,
        alias: str,
        data_class: str,
    ) -> tuple[str, str, str]:
        response = self._send(
            "POST",
            "/v1/chat/completions",
            json={
                "model": alias,
                "messages": [{"role": "user", "content": message}],
            },
            headers={"X-Data-Class": data_class},
        )
        payload = self._decode_response(response)
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise GatewayRequestError("The chat response contains no choices.")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise GatewayRequestError("The chat response choice is invalid.")
        message_data = choice.get("message")
        if not isinstance(message_data, dict):
            raise GatewayRequestError("The chat response message is invalid.")
        content = message_data.get("content")
        if not isinstance(content, str):
            content = json.dumps(
                message_data.get("tool_calls", []),
                ensure_ascii=False,
                indent=2,
            )
        return (
            content,
            response.headers.get("X-Provider-Name", "desconhecido"),
            response.headers.get("X-Provider-Model", "desconhecido"),
        )

    def run_pipeline(
        self,
        objective: str,
        files: list[str],
        *,
        tier: str,
        data_class: str,
    ) -> dict[str, object]:
        payload = self._request(
            "POST",
            "/pipeline/run",
            json={
                "task_spec": {
                    "task_id": f"cli-{os.urandom(8).hex()}",
                    "objective": objective,
                    "allowed_files": files,
                    "acceptance_criteria": [
                        "The objective is met and the relevant checks pass."
                    ],
                    "data_class": data_class,
                    "min_tier": tier,
                }
            },
        )
        return payload

    def approve(
        self,
        run_id: str,
        *,
        approved: bool,
        reviewer: str,
        notes: str = "",
    ) -> dict[str, object]:
        encoded_run_id = quote(run_id, safe="")
        return self._request(
            "POST",
            f"/pipeline/runs/{encoded_run_id}/approve",
            json={
                "approved": approved,
                "reviewer": reviewer,
                "notes": notes,
            },
        )

    def assistant_chat(
        self,
        message: str,
        *,
        session_id: str,
        alias: str,
        data_class: str,
    ) -> dict[str, object]:
        return self._request(
            "POST",
            "/api/assistant/chat",
            json={
                "session_id": session_id,
                "message": message,
                "alias": alias,
                "data_class": data_class,
            },
        )

    def confirm_assistant_action(
        self,
        action_id: str,
        *,
        approved: bool,
    ) -> dict[str, object]:
        encoded_action_id = quote(action_id, safe="")
        return self._request(
            "POST",
            f"/api/assistant/actions/{encoded_action_id}/confirm",
            json={"approved": approved},
        )

    def _request(
        self,
        method: str,
        path: str,
        **kwargs: object,
    ) -> dict[str, object]:
        return self._decode_response(self._send(method, path, **kwargs))

    def _send(self, method: str, path: str, **kwargs: object) -> httpx.Response:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise GatewayRequestError(
                "Could not connect to the local Gateway at 127.0.0.1:8000."
            ) from exc
        return response

    @staticmethod
    def _decode_response(response: httpx.Response) -> dict[str, object]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise GatewayRequestError(
                f"The Gateway returned an invalid response (HTTP {response.status_code})."
            ) from exc
        if response.is_error:
            message = None
            if isinstance(payload, dict):
                error = payload.get("error")
                if isinstance(error, dict) and isinstance(error.get("message"), str):
                    message = error["message"]
            raise GatewayRequestError(
                message or f"The Gateway returned HTTP {response.status_code}."
            )
        if not isinstance(payload, dict):
            raise GatewayRequestError("The Gateway response must be a JSON object.")
        return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="ULTRON — Multi-Agent Orchestrator · CLI local.",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("providers", help="Listar saúde, cotas e cooldown.")

    chat_parser = subparsers.add_parser("chat", help="Enviar mensagens ao Gateway.")
    chat_parser.add_argument(
        "--alias",
        choices=("rapido", "raciocinio", "local"),
        default="rapido",
    )
    chat_parser.add_argument(
        "--data-class",
        choices=("public", "internal", "private"),
        default="public",
    )
    chat_parser.add_argument("--message", help="Mensagem única; sem ela inicia o chat contínuo.")

    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Executar os Gates 1–4 para uma TaskSpec.",
    )
    pipeline_parser.add_argument("--objective", required=True)
    pipeline_parser.add_argument("--files", nargs="+", required=True)
    pipeline_parser.add_argument("--tier", choices=("T1", "T2", "T3"), default="T2")
    pipeline_parser.add_argument(
        "--data-class",
        choices=("public", "internal", "private"),
        default="internal",
    )

    approval_parser = subparsers.add_parser(
        "approve",
        help="Aprovar ou reprovar uma execução aguardando revisão Gate 4.",
    )
    approval_parser.add_argument("run_id")
    approval_parser.add_argument(
        "--decision",
        choices=("approve", "reject"),
        help="Omitir para escolher interativamente.",
    )
    approval_parser.add_argument("--reviewer", default=getpass.getuser())
    approval_parser.add_argument("--notes", default="")

    assistant_parser = subparsers.add_parser(
        "ultron",
        aliases=["assistant"],
        help="Conversar com ULTRON, memória e confirmação de ações.",
    )
    assistant_parser.add_argument("--session-id", default=None)
    assistant_parser.add_argument(
        "--alias",
        choices=("assistente", "jarvis", "rapido", "raciocinio", "local"),
        default="assistente",
    )
    assistant_parser.add_argument(
        "--data-class",
        choices=("public", "internal", "private"),
        default="internal",
    )
    return parser


def print_provider_table(
    providers: Sequence[dict[str, object]],
    output: TextIO,
) -> None:
    rows = [
        (
            str(provider.get("provider", provider.get("name", "unknown"))),
            str(provider.get("model", "unknown")),
            _provider_status(provider),
            _quota_remaining(provider, "requests_per_minute"),
            _quota_remaining(provider, "requests_per_day"),
            _cooldown(provider),
        )
        for provider in providers
    ]
    headers = ("PROVIDER", "MODEL", "STATUS", "RPM LEFT", "RPD LEFT", "COOLDOWN")
    widths = [
        max([len(headers[index]), *(len(row[index]) for row in rows)])
        for index in range(len(headers))
    ]
    output.write("  ".join(value.ljust(widths[index]) for index, value in enumerate(headers)) + "\n")
    output.write("  ".join("-" * width for width in widths) + "\n")
    output.writelines(
        "  ".join(value.ljust(widths[index]) for index, value in enumerate(row))
        + "\n"
        for row in rows
    )


def _provider_status(provider: dict[str, object]) -> str:
    if provider.get("availability") == "missing_credentials":
        return "missing_credentials"
    return str(provider.get("status", "unknown"))


def _quota_remaining(provider: dict[str, object], window: str) -> str:
    quota = provider.get("quota")
    if not isinstance(quota, dict):
        return "—"
    values = quota.get(window)
    if not isinstance(values, dict):
        return "—"
    return f"{values.get('remaining', '—')}/{values.get('limit', '—')}"


def _cooldown(provider: dict[str, object]) -> str:
    try:
        seconds = float(provider.get("cooldown_seconds_remaining", 0))
    except (TypeError, ValueError):
        return "—"
    return f"{seconds:.1f}s" if seconds > 0 else "—"


def print_pipeline_summary(payload: dict[str, object], output: TextIO) -> None:
    run_id = payload.get("run_id", "unknown")
    state = payload.get("state", "unknown")
    project_spec = payload.get("project_spec")
    diffs = payload.get("diffs")
    qa_report = payload.get("qa_report")
    proposals = payload.get("documentation_proposals")
    output.write(f"Run: {run_id} · estado: {state}\n")
    output.write(
        "Gate 1: "
        + ("ProjectSpec validada" if isinstance(project_spec, dict) else "não concluído")
        + "\n"
    )
    output.write(
        "Gate 2: "
        + (
            f"{len(diffs)} diff(s) revisáveis"
            if isinstance(diffs, list) and diffs
            else "sem diffs"
        )
        + "\n"
    )
    if isinstance(qa_report, dict):
        output.write(
            f"Gate 3: {'aprovado' if qa_report.get('passed') else 'reprovado'} "
            f"({qa_report.get('execution_mode', 'unknown')})\n"
        )
    else:
        output.write("Gate 3: não executado\n")
    proposal_count = len(proposals) if isinstance(proposals, list) else 0
    output.write(
        f"Gate 4: {proposal_count} proposta(s) · "
        f"{payload.get('documentation_status', 'not_started')}\n"
    )
    if isinstance(proposals, list):
        for proposal in proposals:
            if isinstance(proposal, dict):
                output.write(
                    f"  - {proposal.get('doc_type', 'document')} → "
                    f"{proposal.get('target_file', 'sem arquivo')}\n"
                )
    if isinstance(diffs, list):
        for index, diff in enumerate(diffs, start=1):
            if isinstance(diff, str) and diff:
                output.write(f"\nDiff Gate 2 #{index}:\n{diff}")
                if not diff.endswith("\n"):
                    output.write("\n")
    if payload.get("documentation_status") == "pending_human_approval":
        output.write(
            f"\nDecisão: python -m app.cli approve {run_id}\n"
        )


def _run_chat_session(
    client: GatewayClient,
    *,
    alias: str,
    data_class: str,
    output: TextIO,
    input_fn: Callable[[str], str],
) -> int:
    output.write("Chat contínuo iniciado. Digite /quit para sair.\n")
    while True:
        try:
            message = input_fn("Você> ")
        except EOFError:
            return 0
        if message.strip().casefold() in {"/quit", "/exit", "quit", "exit"}:
            return 0
        if not message.strip():
            continue
        try:
            answer, provider, model = client.chat(
                message,
                alias=alias,
                data_class=data_class,
            )
        except GatewayRequestError as exc:
            output.write(f"Erro: {exc}\n")
            continue
        output.write(f"[{provider} · {model}]\n{answer}\n")


def _run_ultron_session(
    client: GatewayClient,
    *,
    session_id: str,
    alias: str,
    data_class: str,
    output: TextIO,
    input_fn: Callable[[str], str],
) -> int:
    output.write(
        f"ULTRON — Multi-Agent Orchestrator · sessão {session_id}\n"
        "Digite /quit para sair. Ações sensíveis aguardam confirmação [s/N].\n"
    )
    while True:
        try:
            message = input_fn("Você> ")
        except EOFError:
            return 0
        if message.strip().casefold() in {"/quit", "/exit", "quit", "exit"}:
            return 0
        if not message.strip():
            continue
        try:
            response = client.assistant_chat(
                message,
                session_id=session_id,
                alias=alias,
                data_class=data_class,
            )
        except GatewayRequestError as exc:
            output.write(f"Erro: {exc}\n")
            continue

        provider = response.get("provider_used", "desconhecido")
        model = response.get("model_used", "desconhecido")
        answer = response.get("message", "")
        output.write(f"[ULTRON · {provider} · {model}]\n{answer}\n")
        tools = response.get("tools_executed", [])
        if isinstance(tools, list):
            for tool in tools:
                if isinstance(tool, dict):
                    output.write(
                        f"Ferramenta {tool.get('tool_name', 'desconhecida')}: "
                        f"{tool.get('status', 'desconhecido')}\n"
                    )

        pending_actions = response.get("pending_actions", [])
        if not isinstance(pending_actions, list):
            continue
        for action in pending_actions:
            if not isinstance(action, dict):
                continue
            action_id = action.get("action_id")
            if not isinstance(action_id, str):
                continue
            output.write(
                f"Ação pendente: {action.get('description', action.get('tool_name', 'ação'))}\n"
            )
            try:
                choice = input_fn("Confirmar ação? [s/N] ")
            except EOFError:
                choice = ""
            approved = choice.strip().casefold() in {"s", "sim"}
            try:
                result = client.confirm_assistant_action(
                    action_id,
                    approved=approved,
                )
            except GatewayRequestError as exc:
                output.write(f"Erro ao registrar decisão: {exc}\n")
                continue
            output.write(
                f"Ação {result.get('action', {}).get('status', 'desconhecido')}.\n"
                if isinstance(result.get("action"), dict)
                else "Decisão registrada.\n"
            )


def _prompt_approval(
    input_fn: Callable[[str], str],
) -> bool | None:
    while True:
        try:
            choice = input_fn("Decisão [a]provar / [r]eprovar / [c]ancelar: ")
        except EOFError:
            return None
        normalized = choice.strip().casefold()
        if normalized in {"a", "aprovar", "approve"}:
            return True
        if normalized in {"r", "reprovar", "reject"}:
            return False
        if normalized in {"c", "cancelar", "cancel", ""}:
            return None


def _dispatch(
    args: argparse.Namespace,
    client: GatewayClient,
    output: TextIO,
    input_fn: Callable[[str], str],
) -> int:
    if args.command == "providers":
        print_provider_table(client.providers(), output)
        return 0
    if args.command == "chat":
        if args.message is None:
            return _run_chat_session(
                client,
                alias=args.alias,
                data_class=args.data_class,
                output=output,
                input_fn=input_fn,
            )
        answer, provider, model = client.chat(
            args.message,
            alias=args.alias,
            data_class=args.data_class,
        )
        output.write(f"[{provider} · {model}]\n{answer}\n")
        return 0
    if args.command == "pipeline":
        payload = client.run_pipeline(
            args.objective,
            args.files,
            tier=args.tier,
            data_class=args.data_class,
        )
        print_pipeline_summary(payload, output)
        return 0
    if args.command == "approve":
        approved = (
            args.decision == "approve"
            if args.decision is not None
            else _prompt_approval(input_fn)
        )
        if approved is None:
            output.write("Decisão cancelada; nenhuma alteração foi enviada.\n")
            return 0
        payload = client.approve(
            args.run_id,
            approved=approved,
            reviewer=args.reviewer,
            notes=args.notes,
        )
        output.write(
            f"Run {payload.get('run_id', args.run_id)}: "
            f"{payload.get('state', 'unknown')}.\n"
        )
        return 0
    if args.command in {"ultron", "assistant"}:
        return _run_ultron_session(
            client,
            session_id=args.session_id or uuid4().hex,
            alias=args.alias,
            data_class=args.data_class,
            output=output,
            input_fn=input_fn,
        )
    return 0


def _run_interactive(
    parser: argparse.ArgumentParser,
    client: GatewayClient,
    output: TextIO,
    input_fn: Callable[[str], str],
) -> int:
    output.write(
        "ULTRON — Multi-Agent Orchestrator · Gateway CLI interativo. "
        "Comandos: providers, chat, pipeline, "
        "approve, ultron, help, quit.\n"
    )
    while True:
        try:
            line = input_fn("blueprint> ")
        except EOFError:
            return 0
        try:
            tokens = shlex.split(line)
        except ValueError as exc:
            output.write(f"Comando inválido: {exc}\n")
            continue
        if not tokens:
            continue
        if tokens[0].casefold() in {"quit", "exit"}:
            return 0
        if tokens[0].casefold() == "help":
            parser.print_help(file=output)
            continue
        try:
            args = parser.parse_args(tokens)
            _dispatch(args, client, output, input_fn)
        except SystemExit:
            continue
        except GatewayRequestError as exc:
            output.write(f"Erro: {exc}\n")


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    output: TextIO | None = None,
    input_fn: Callable[[str], str] = input,
) -> int:
    output_stream = output or sys.stdout
    parser = build_parser()
    arguments = list(sys.argv[1:] if argv is None else argv)
    parsed_arguments = parser.parse_args(arguments) if arguments else None
    try:
        api_key = load_gateway_key()
    except CLIConfigurationError as exc:
        print(f"Configuração: {exc}", file=sys.stderr)
        return 2

    with GatewayClient(api_key, transport=transport) as client:
        if parsed_arguments is None:
            return _run_interactive(parser, client, output_stream, input_fn)
        try:
            return _dispatch(parsed_arguments, client, output_stream, input_fn)
        except GatewayRequestError as exc:
            print(f"Erro: {exc}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
