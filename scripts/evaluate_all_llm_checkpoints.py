"""Evaluate all-LLM intake checkpoints with fixed, question-checked callers.

Loads ``INTAKE_BOT_ENV_FILE`` when set, otherwise the repo ``.env`` file. No caller
model or legal classifier is invoked. Fixtures contain synthetic facts, and every
failed turn is retained in the output rather than repaired by the caller harness.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, cast

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "client" / "python"))
sys.path.insert(0, str(ROOT / "src"))

from scenarios import load_scripts
from text_client import FixtureCaller, _build_text_bot_llm

from intake_bot.bot import AllLLMService
from intake_bot.nodes import nodes
from intake_bot.people import PeopleRegistry
from intake_bot.testing.text_pipeline import TextSession


def checkpoint_state(fixture: dict[str, Any]) -> dict[str, Any]:
    registry = PeopleRegistry()
    registry.register_caller(first="Avery", last="Example")
    if fixture.get("excluded"):
        registry.register_dv_excluded(fixture["excluded"], "spouse")
    for person in fixture.get("household", []):
        registry.register_household_member(
            name=person.get("name", ""),
            relationship=person["relationship"],
            name_status=person.get("name_status"),
        )
    return {
        "language": {"language": fixture.get("language", "English")},
        "names": {
            "names": [{"first": "Avery", "last": "Example", "type": "Legal Name"}]
        },
        "people": registry.to_state(),
        "household_members": {"members": registry.to_household_members()},
        "household_composition": fixture.get(
            "counts", {"number_of_adults": 1, "number_of_children": 0}
        ),
        "case_type": {
            "case_description": fixture.get("case_description", "A family legal issue.")
        },
    }


def mismatches(
    expected: Any, actual: Any, path: str = "", exact_paths: tuple[str, ...] = ()
) -> list[str]:
    if (
        path not in exact_paths
        and isinstance(expected, dict)
        and isinstance(actual, dict)
    ):
        errors = []
        for key, value in expected.items():
            field = f"{path}.{key}".lstrip(".")
            if field in exact_paths and key not in actual:
                errors.append(f"{field}: missing key")
            else:
                errors.extend(mismatches(value, actual.get(key), field, exact_paths))
        return errors
    if (
        path not in exact_paths
        and isinstance(expected, list)
        and isinstance(actual, list)
        and len(expected) == len(actual)
    ):
        return [
            error
            for index, (expected_item, actual_item) in enumerate(
                zip(expected, actual, strict=True)
            )
            for error in mismatches(
                expected_item, actual_item, f"{path}[{index}]", exact_paths
            )
        ]
    if expected != actual:
        return [f"{path}: expected {expected!r}, got {actual!r}"]
    return []


async def evaluate(
    name: str, fixture: dict[str, Any], timeout: float
) -> dict[str, Any]:
    llm = _build_text_bot_llm()
    if not isinstance(llm, AllLLMService):
        raise TypeError("Checkpoint evaluation requires AllLLMService")
    caller = FixtureCaller(fixture["steps"])
    initial = getattr(nodes, "node_" + fixture["initial_node"])()
    turns = []
    dispatched_tools: list[str] = []

    @llm.event_handler("on_function_calls_started")
    async def _capture_tools(_service, calls):
        dispatched_tools.extend(call.function_name for call in calls)

    result: dict[str, Any] = {"name": name, "caller": "fixed-fixture", "turns": turns}
    started = time.monotonic()
    async with TextSession(
        llm=cast(Any, llm),
        initial_node=initial,
        call_id=f"checkpoint-{name}",
        flush_timeout_secs=timeout,
    ) as session:
        session.flow_manager.state.update(checkpoint_state(fixture))
        try:
            async with asyncio.timeout(timeout):
                turn = await session.start()
                while True:
                    turns.append(
                        {"node": turn.current_node, "assistant": turn.assistant_text}
                    )
                    if turn.error:
                        raise RuntimeError(turn.error)
                    if turn.current_node == fixture["stop_node"]:
                        caller.assert_complete()
                        break
                    reply = await caller.reply(turn.assistant_text)
                    step = fixture["steps"][caller.index - 1]
                    turns[-1]["caller"] = reply
                    dispatched_tools.clear()
                    turn = await session.send_user_turn(reply)
                    turns[-1]["tools_after_reply"] = dispatched_tools.copy()
                    forbidden = set(step.get("forbid_tools", ())).intersection(
                        dispatched_tools
                    )
                    if forbidden:
                        turns.append(
                            {
                                "node": turn.current_node,
                                "assistant": turn.assistant_text,
                            }
                        )
                        raise RuntimeError(
                            f"Forbidden tools after fixture step {caller.index}: {', '.join(sorted(forbidden))}"
                        )
                    after_errors = mismatches(
                        step.get("expected_after", {}), turn.state
                    )
                    if after_errors:
                        turns.append(
                            {
                                "node": turn.current_node,
                                "assistant": turn.assistant_text,
                            }
                        )
                        raise RuntimeError(
                            f"State after fixture step {caller.index}: {'; '.join(after_errors)}"
                        )
            errors = mismatches(
                fixture["expected"],
                turn.state,
                exact_paths=tuple(fixture.get("exact_paths", ())),
            )
            final_text = "\n".join(turn.assistant_text)
            if (pattern := fixture.get("expect_final")) and not re.search(
                pattern, final_text, re.IGNORECASE
            ):
                errors.append(f"Final assistant turn did not match: {pattern}")
            if (pattern := fixture.get("reject_final")) and re.search(
                pattern, final_text, re.IGNORECASE
            ):
                errors.append(
                    f"Final assistant turn matched forbidden wording: {pattern}"
                )
            result.update(outcome="FAIL" if errors else "PASS", mismatches=errors)
        except Exception as exc:  # noqa: BLE001 - retain failed checkpoint evidence
            result.update(outcome="ERROR", error=f"{type(exc).__name__}: {exc}")
        finally:
            result["state"] = copy.deepcopy(session.flow_manager.state)
            result["assistant_transcript"] = session.assistant_transcript
            result["uncommitted_assistant_text"] = session.uncommitted_assistant_text
            result["seconds"] = round(time.monotonic() - started, 3)
    return result


async def run(args: argparse.Namespace) -> int:
    env = os.getenv("INTAKE_BOT_ENV_FILE")
    load_dotenv(env or (ROOT / ".env"), override=True)
    fixtures = load_scripts(args.fixtures)
    selected = args.only or list(fixtures)
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for repeat in range(args.repeats):
        for name in selected:
            result = await evaluate(name, fixtures[name], args.timeout)
            result["repeat"] = repeat + 1
            results.append(result)
            args.output.write_text(
                json.dumps(results, indent=2, ensure_ascii=True) + "\n"
            )
            print(
                f"{result['outcome']} {name} repeat={repeat + 1} {result['seconds']}s",
                flush=True,
            )
    return int(any(result["outcome"] != "PASS" for result in results))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixtures", type=Path, default=ROOT / "client/python/intake_checkpoints.yml"
    )
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout <= 0:
        parser.error("repeats and timeout must be positive")
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
