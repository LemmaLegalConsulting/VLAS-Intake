#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import re
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

from dotenv import load_dotenv
from openai import AsyncAzureOpenAI, AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

CLIENT_PYTHON_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CLIENT_PYTHON_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(CLIENT_PYTHON_DIR))

from scenarios import SCRIPTS_FILE, build_caller_system_prompt, load_scripts
from test_manager import TestRunner

from intake_bot.bot import _build_conversational_llm, open_development_classifier
from intake_bot.models.classifier import ClassificationResponse
from intake_bot.nodes.nodes import NodeDependencies
from intake_bot.nodes.validator import IntakeValidator
from intake_bot.services.dialpad import SMS
from intake_bot.testing.text_pipeline import TextSession, TextTurnResult

DEFAULT_CALLER_MODEL = "gpt-4.1-mini"
DEFAULT_MAX_TURNS = 80
DEFAULT_TEXT_FLUSH_TIMEOUT_SECS = 30.0
DEFAULT_CALLER_RETRY_ATTEMPTS = 4
DEFAULT_SCENARIO_ATTEMPTS = 3
DEFAULT_RESULTS_FILE = PROJECT_ROOT / "logs" / "text_client_results.json"
DEFAULT_STATE_FILE = PROJECT_ROOT / "logs" / "text_flow_manager_state.json"


def _build_text_bot_llm(model: str | None = None) -> Any:
    """Build the text-test bot with the same provider as the production bot."""
    return _build_conversational_llm(model=model)


class Caller(Protocol):
    async def reply(self, assistant_text: Sequence[str]) -> str: ...


class FixtureCaller:
    """Fixed replies with question assertions; never invents a caller fallback."""

    def __init__(self, steps: Sequence[dict[str, Any]]):
        self.steps = list(steps)
        self.index = 0

    async def reply(self, assistant_text: Sequence[str]) -> str:
        content = "\n".join(assistant_text)
        candidate = self.index
        while candidate < len(self.steps):
            step = self.steps[candidate]
            if re.search(step["expect"], content, re.IGNORECASE):
                self.index = candidate + 1
                return step["reply"]
            if not step.get("optional", False):
                raise RuntimeError(
                    f"Bot question did not match fixture step {candidate + 1}: {step['expect']}"
                )
            candidate += 1
        raise RuntimeError("Caller fixture exhausted before the checkpoint completed")

    def assert_complete(self) -> None:
        """Reject reaching the stop node before required caller replies were used."""
        for index in range(self.index, len(self.steps)):
            if not self.steps[index].get("optional", False):
                raise RuntimeError(
                    f"Checkpoint completed before required fixture step {index + 1}"
                )


class AutomatedCaller:
    """Generate the automated caller's next text reply with a chat model."""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        system_prompt: str,
    ):
        self.client = client
        self.model = model
        self.messages: list[ChatCompletionMessageParam] = [
            cast(
                ChatCompletionMessageParam, {"role": "system", "content": system_prompt}
            )
        ]

    @staticmethod
    def _is_assistant_echo(reply: str, assistant_text: str) -> bool:
        def normalize(value: str) -> str:
            return " ".join(value.lower().strip(" .!?").split())

        return normalize(reply) == normalize(assistant_text)

    @staticmethod
    def _is_bot_like_reply(reply: str) -> bool:
        normalized = " ".join(reply.lower().split())
        if "?" in reply:
            return True
        return any(
            phrase in normalized
            for phrase in (
                "please provide",
                "welcome to virginia legal aid society",
                "you have already chosen",
                "i can only help with the intake process",
                "let me continue",
                "i'll continue",
                "i will continue",
                "next question",
                "next step",
                "move on to the next",
                "move to the next",
                "i have recorded that",
            )
        )

    async def reply(self, assistant_text: Sequence[str]) -> str:
        content = "\n".join(text.strip() for text in assistant_text if text.strip())
        if not content:
            raise RuntimeError("The intake bot produced no text for the caller")

        if os.getenv("TEXT_CLIENT_CALLER_DEBUG") == "1":
            print(
                f"CALLER_DEBUG_BOT messages={len(self.messages)} content={content!r}",
                flush=True,
            )
        self.messages.append(
            cast(ChatCompletionMessageParam, {"role": "assistant", "content": content})
        )
        for attempt in range(DEFAULT_CALLER_RETRY_ATTEMPTS):
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=list(self.messages),
                temperature=0.0,
            )
            reply = (response.choices[0].message.content or "").strip()
            if not reply:
                raise RuntimeError("The caller model returned an empty reply")
            echo = self._is_assistant_echo(reply, content)
            bot_like = self._is_bot_like_reply(reply)
            if os.getenv("TEXT_CLIENT_CALLER_DEBUG") == "1":
                print(
                    f"CALLER_DEBUG attempt={attempt + 1} echo={echo} "
                    f"bot_like={bot_like} reply={reply!r}",
                    flush=True,
                )
            if not echo and not bot_like:
                self.messages.append(
                    cast(ChatCompletionMessageParam, {"role": "user", "content": reply})
                )
                return reply
            if attempt + 1 < DEFAULT_CALLER_RETRY_ATTEMPTS:
                self.messages.append(
                    cast(
                        ChatCompletionMessageParam,
                        {
                            "role": "developer",
                            "content": (
                                "The previous output was not a caller reply. Do not "
                                "repeat or ask the intake bot anything. Answer the "
                                "assistant's latest message directly using the "
                                "scenario facts, in one short caller response. "
                                "Follow any exact response instruction in the "
                                "scenario."
                            ),
                        },
                    )
                )

        raise RuntimeError("The caller model did not produce a caller reply")


class AzureCaller(AutomatedCaller):
    """Generate the automated caller's next text reply with Azure OpenAI."""

    def __init__(
        self,
        *,
        client: AsyncAzureOpenAI,
        model: str,
        system_prompt: str,
    ):
        super().__init__(client=client, model=model, system_prompt=system_prompt)


class OpenAICompatibleCaller(AutomatedCaller):
    """Generate caller replies from a local OpenAI-compatible server."""

    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        model: str,
        system_prompt: str,
    ):
        super().__init__(client=client, model=model, system_prompt=system_prompt)


class StubCaseTypeClassifier:
    """Accept every case description and return the scenario's expected code.

    This is an evaluation-only shim for environments where the Azure classifier
    is unavailable. The category result is excluded from scored state validation.
    """

    def __init__(self, legal_problem_code: str):
        self.legal_problem_code = legal_problem_code
        self.calls = 0

    async def classify(
        self, *, problem_description: str, language: str = "English"
    ) -> ClassificationResponse:
        self.calls += 1
        return ClassificationResponse(
            legal_problem_code=self.legal_problem_code,
            confidence=1.0,
            is_eligible=True,
            follow_up_questions=[],
        )


@dataclass
class RecordingSMS:
    """Record referral SMS requests without making an external request."""

    accepted: bool = False
    is_configured: bool = True
    messages: list[dict[str, str]] = field(default_factory=list)

    async def send(self, phone_number: str, message: str) -> dict[str, Any]:
        self.messages.append({"phone_number": phone_number, "message": message})
        return {"status": "simulated", "accepted": self.accepted}


@dataclass(frozen=True)
class TextScenarioResult:
    script_name: str
    call_id: str
    turn_count: int
    state: dict[str, Any]
    assistant_transcript: tuple[str, ...]
    uncommitted_assistant_text: str = ""


class TextScenarioError(RuntimeError):
    """An evaluation failure with the last observable conversation attached."""

    def __init__(
        self, stage: str, partial_result: TextScenarioResult, cause: Exception
    ):
        super().__init__(f"{stage}: {type(cause).__name__}: {cause}")
        self.stage = stage
        self.partial_result = partial_result


async def run_text_scenario(
    script_name: str,
    *,
    bot_llm: Any,
    caller: Caller,
    call_id: str,
    caller_phone_number: str,
    node_dependencies: NodeDependencies | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    session_factory: Callable[..., TextSession] = TextSession,
    event_sink: Callable[[dict[str, Any]], None] | None = None,
) -> TextScenarioResult:
    """Run one scenario, retaining partial evidence even when a turn fails."""
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1")

    transcript: list[str] = []
    async with session_factory(
        llm=bot_llm,
        node_dependencies=node_dependencies,
        call_id=call_id,
        caller_phone_number=caller_phone_number,
        flush_timeout_secs=DEFAULT_TEXT_FLUSH_TIMEOUT_SECS,
    ) as session:
        turn_count = 0
        turn = TextTurnResult("", (), {}, None)
        stage = "bot"
        try:
            turn = await session.start()
            while True:
                transcript.extend(turn.assistant_text)
                if event_sink:
                    event_sink(
                        {
                            "event": "bot_turn",
                            "call_id": call_id,
                            "turn": turn_count,
                            "node": getattr(turn, "current_node", None),
                            "assistant_text": turn.assistant_text,
                            "state": turn.state,
                        }
                    )
                if response_error := getattr(turn, "error", None):
                    stage = "bot"
                    raise RuntimeError(response_error)
                if session.finished:
                    break
                if turn_count >= max_turns:
                    stage = "turn_limit"
                    raise RuntimeError(
                        f"Scenario '{script_name}' exceeded max_turns={max_turns}"
                    )
                stage = (
                    "bot"
                    if not any(t.strip() for t in turn.assistant_text)
                    else "caller"
                )
                if stage == "bot":
                    raise RuntimeError("The intake bot produced no text for the caller")
                caller_text = await caller.reply(turn.assistant_text)
                if not caller_text.strip():
                    raise RuntimeError("The caller model returned an empty reply")
                if event_sink:
                    event_sink(
                        {
                            "event": "caller_turn",
                            "call_id": call_id,
                            "turn": turn_count,
                            "text": caller_text,
                        }
                    )
                stage = "bot"
                turn_count += 1
                turn = await session.send_user_turn(caller_text)
        except Exception as exc:
            # The latest committed state can be newer than the last completed turn.
            manager = getattr(session, "flow_manager", None)
            state = copy.deepcopy(manager.state if manager is not None else turn.state)
            emitted = tuple(getattr(session, "assistant_transcript", transcript))
            uncommitted = getattr(session, "uncommitted_assistant_text", "")
            partial = TextScenarioResult(
                script_name, call_id, turn_count, state, emitted, uncommitted
            )
            if event_sink:
                event_sink(
                    {
                        "event": "failure",
                        "call_id": call_id,
                        "stage": stage,
                        "error": str(exc),
                        "assistant_transcript": emitted,
                        "uncommitted_assistant_text": uncommitted,
                        "state": state,
                        "turn": turn_count,
                    }
                )
            raise TextScenarioError(stage, partial, exc) from exc

    return TextScenarioResult(
        script_name=script_name,
        call_id=call_id,
        turn_count=turn_count,
        state=turn.state,
        assistant_transcript=tuple(transcript),
    )


async def _read_interactive_input(prompt: str) -> str:
    """Read console input without blocking the pipeline event loop."""
    return await asyncio.to_thread(input, prompt)


async def run_interactive_session(
    *,
    bot_llm: Any,
    call_id: str,
    caller_phone_number: str,
    node_dependencies: NodeDependencies | None = None,
    input_reader: Callable[[str], Awaitable[str]] | None = None,
    output_writer: Callable[[str], None] = print,
    session_factory: Callable[..., TextSession] = TextSession,
) -> TextScenarioResult:
    """Run an intake session using caller responses entered at the console."""
    reader = input_reader or _read_interactive_input
    transcript: list[str] = []

    async with session_factory(
        llm=bot_llm,
        node_dependencies=node_dependencies,
        call_id=call_id,
        caller_phone_number=caller_phone_number,
        flush_timeout_secs=DEFAULT_TEXT_FLUSH_TIMEOUT_SECS,
    ) as session:
        turn: TextTurnResult = await session.start()
        turn_count = 0
        while True:
            transcript.extend(turn.assistant_text)
            for text in turn.assistant_text:
                output_writer(f"Bot: {text}")

            if session.finished:
                break

            try:
                caller_text = await reader("You: ")
            except EOFError:
                output_writer("[input closed]")
                break

            command = caller_text.strip().lower()
            if command in {"/quit", "/exit"}:
                output_writer("[session closed]")
                break
            if not caller_text.strip():
                output_writer("[please enter a response]")
                continue

            turn = await session.send_user_turn(caller_text)
            turn_count += 1

    return TextScenarioResult(
        script_name="interactive",
        call_id=call_id,
        turn_count=turn_count,
        state=turn.state,
        assistant_transcript=tuple(transcript),
    )


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"The {name} environment variable must be set")
    return value


def _new_call_id(script_name: str) -> str:
    return f"text-test-{script_name}-{uuid.uuid4().hex[:10]}"


def _scenario_phone_number(script_config: dict[str, Any], fallback: str) -> str:
    expected_state = script_config.get("expected_state", {})
    phone = expected_state.get("phone", {}) if isinstance(expected_state, dict) else {}
    configured = phone.get("phone_number") if isinstance(phone, dict) else None
    return str(configured).strip() if configured else fallback


def _azure_endpoint() -> str:
    endpoint = os.getenv("AZURE_LLM_ENDPOINT") or os.getenv("AZURE_CHATGPT_ENDPOINT")
    if not endpoint:
        raise ValueError("AZURE_LLM_ENDPOINT or AZURE_CHATGPT_ENDPOINT must be set")
    return endpoint


def _build_azure_client() -> AsyncAzureOpenAI:
    api_version = (
        os.getenv("AZURE_LLM_API_VERSION")
        or os.getenv("AZURE_OPENAI_API_VERSION")
        or "2024-09-01-preview"
    )
    return AsyncAzureOpenAI(
        api_key=_required_env("AZURE_API_KEY"),
        azure_endpoint=_azure_endpoint(),
        api_version=api_version,
    )


def _build_local_client() -> AsyncOpenAI:
    base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL") or os.getenv(
        "OMLX_BASE_URL", "http://127.0.0.1:8000/v1"
    )
    api_key = (
        os.getenv("OPENAI_COMPATIBLE_API_KEY")
        or os.getenv("OMLX_API_KEY")
        or "sk-no-key-required"
    )
    return AsyncOpenAI(api_key=api_key, base_url=base_url)


def _expected_case_code(script_config: dict[str, Any]) -> str:
    expected_state = script_config.get("expected_state")
    case_type = (
        expected_state.get("case_type") if isinstance(expected_state, dict) else None
    )
    code = case_type.get("legal_problem_code") if isinstance(case_type, dict) else None
    return str(code) if code else ""


def _scored_state(state: dict[str, Any], *, stub_case_type: bool) -> dict[str, Any]:
    scored = copy.deepcopy(state)
    if stub_case_type:
        scored.pop("case_type", None)
    return scored


def _write_state_snapshot(
    state_file: Path, call_id: str, state: dict[str, Any]
) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    snapshots: dict[str, Any] = {}
    if state_file.exists():
        try:
            snapshots = json.loads(state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            snapshots = {}
    snapshots[call_id] = state
    state_file.write_text(
        json.dumps(snapshots, indent=2, ensure_ascii=True), encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run scripts.yml scenarios against the intake bot text pipeline"
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--script", help="Run one named scripts.yml scenario")
    selection.add_argument("--all", action="store_true", help="Run all scenarios")
    selection.add_argument(
        "--interactive",
        "--chat",
        action="store_true",
        help="Chat with the intake bot using responses entered at the console",
    )
    parser.add_argument(
        "--caller-provider",
        choices=("azure", "local"),
        default="azure",
        help="Automated caller provider (default: azure)",
    )
    parser.add_argument(
        "--caller-model",
        default=None,
        help=(
            "Automated caller model. Azure defaults to "
            f"{DEFAULT_CALLER_MODEL}; local defaults to the configured "
            "OpenAI-compatible model."
        ),
    )
    parser.add_argument(
        "--stub-case-type",
        action="store_true",
        help=(
            "Accept every case description using the script's expected legal "
            "problem code; exclude case_type from scored validation."
        ),
    )
    parser.add_argument(
        "--bot-model",
        default=None,
        help="Override the intake bot model (Azure deployment or local OMLX model)",
    )
    parser.add_argument(
        "--phone",
        default="8665345243",
        help="Caller phone number (default: 8665345243)",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help=f"Maximum caller turns per scenario (default: {DEFAULT_MAX_TURNS})",
    )
    parser.add_argument(
        "--scripts-file",
        type=lambda value: Path(value).resolve(),
        default=SCRIPTS_FILE,
        help="Path to scripts.yml",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=DEFAULT_RESULTS_FILE,
        help="TestManager result output path",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_STATE_FILE,
        help="Text FlowManager state output path",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip expected-state comparison",
    )
    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Continue running scenarios after one fails",
    )
    parser.add_argument(
        "--scenario-attempts",
        type=int,
        default=DEFAULT_SCENARIO_ATTEMPTS,
        help=(
            "Attempts per scenario to tolerate transient caller-model or "
            "network failures (default: 3)"
        ),
    )
    return parser


async def _run_one_from_cli(
    args: argparse.Namespace,
    scripts: dict[str, Any],
    script_name: str,
) -> bool:
    if script_name not in scripts:
        raise ValueError(f"Script '{script_name}' not found in scripts.yml")
    script_config = scripts[script_name]
    if not isinstance(script_config, dict):
        raise TypeError(f"Script '{script_name}' has invalid format")

    caller_prompt = build_caller_system_prompt(script_name, scripts, text_mode=True)
    if args.caller_provider == "local":
        caller_model = (
            args.caller_model
            or os.getenv("OPENAI_COMPATIBLE_MODEL")
            or os.getenv("OMLX_MODEL", "gemma-4-26b-a4b-it-8bit")
        )
        caller = OpenAICompatibleCaller(
            client=_build_local_client(),
            model=caller_model,
            system_prompt=caller_prompt,
        )
    else:
        caller_model = args.caller_model or os.getenv(
            "AZURE_CALLER_MODEL", DEFAULT_CALLER_MODEL
        )
        caller = AzureCaller(
            client=_build_azure_client(),
            model=caller_model,
            system_prompt=caller_prompt,
        )
    bot_llm = _build_text_bot_llm(args.bot_model)
    classifier = (
        StubCaseTypeClassifier(_expected_case_code(script_config))
        if args.stub_case_type
        else None
    )
    call_id = _new_call_id(script_name)
    turns_file = args.results_file.with_suffix(".turns.jsonl")
    turns_file.parent.mkdir(parents=True, exist_ok=True)

    def save_event(event: dict[str, Any]) -> None:
        with turns_file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=True) + "\n")

    try:
        async with open_development_classifier(
            bot_llm, stubbed=args.stub_case_type
        ) as gemma_classifier:
            result = await run_text_scenario(
                script_name,
                bot_llm=bot_llm,
                caller=caller,
                call_id=call_id,
                caller_phone_number=_scenario_phone_number(script_config, args.phone),
                node_dependencies=NodeDependencies(
                    validator=IntakeValidator(
                        gemma_classifier or cast(Any, classifier)
                    ),
                    sms_service=cast(SMS, RecordingSMS()),
                ),
                max_turns=args.max_turns,
                event_sink=save_event,
            )
    except TextScenarioError as exc:
        _write_state_snapshot(args.state_file, call_id, exc.partial_result.state)
        raise
    _write_state_snapshot(args.state_file, call_id, result.state)

    if args.no_validate:
        print(f"PASS {script_name} ({result.turn_count} turns; validation skipped)")
        return True

    test_runner = TestRunner(
        results_file=args.results_file,
        flow_manager_state_file=args.state_file,
        scripts_file=args.scripts_file,
    )
    expected_state = script_config.get("expected_state")
    if args.stub_case_type and isinstance(expected_state, dict):
        expected_state = _scored_state(expected_state, stub_case_type=True)
    passed, mismatches = await test_runner.validate_state(
        call_id=call_id,
        script_name=script_name,
        actual_state=_scored_state(result.state, stub_case_type=args.stub_case_type),
        expected_state=expected_state,
    )
    status = "PASS" if passed else "FAIL"
    category_note = " [case_type stubbed, not scored]" if args.stub_case_type else ""
    print(f"{status} {script_name} ({result.turn_count} turns){category_note}")
    for mismatch in mismatches[:5]:
        print(f"  {mismatch.get('path', 'root')}: {mismatch.get('issue', 'unknown')}")
    return passed


async def _run_interactive_from_cli(args: argparse.Namespace) -> bool:
    bot_llm = _build_text_bot_llm(args.bot_model)
    call_id = f"text-interactive-{uuid.uuid4().hex[:10]}"
    async with open_development_classifier(bot_llm) as classifier:
        result = await run_interactive_session(
            bot_llm=bot_llm,
            call_id=call_id,
            caller_phone_number=args.phone,
            node_dependencies=NodeDependencies(
                validator=IntakeValidator(classifier),
                sms_service=cast(SMS, RecordingSMS()),
            ),
        )
    _write_state_snapshot(args.state_file, call_id, result.state)
    print(f"State saved to {args.state_file} under call id {call_id}")
    return True


async def _run(args: argparse.Namespace) -> int:
    load_dotenv(os.getenv("INTAKE_BOT_ENV_FILE") or None, override=True)
    if args.scenario_attempts < 1:
        raise ValueError("--scenario-attempts must be at least 1")
    if args.interactive:
        try:
            return 0 if await _run_interactive_from_cli(args) else 1
        except Exception as exc:  # noqa: BLE001 - report interactive session failures
            print(f"ERROR interactive: {type(exc).__name__}: {exc}")
            return 1

    scripts = load_scripts(args.scripts_file)
    script_names = [args.script] if args.script else list(scripts)
    failures = 0

    for script_name in script_names:
        scenario_passed = False
        for attempt in range(args.scenario_attempts):
            try:
                scenario_passed = await _run_one_from_cli(args, scripts, script_name)
            except Exception as exc:  # noqa: BLE001 - isolate scenario failures
                print(
                    f"ERROR {script_name} attempt {attempt + 1}/"
                    f"{args.scenario_attempts}: {type(exc).__name__}: {exc}"
                )
            if scenario_passed:
                break
            if attempt + 1 < args.scenario_attempts:
                print(f"RETRY {script_name} ({attempt + 1}/{args.scenario_attempts})")

        if not scenario_passed:
            failures += 1
            if not args.continue_on_failure:
                break

    return 1 if failures else 0


def main() -> None:
    raise SystemExit(asyncio.run(_run(build_parser().parse_args())))


if __name__ == "__main__":
    main()
