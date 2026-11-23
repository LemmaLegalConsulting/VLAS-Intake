"""Compare streamed Gemma 4 26B-A4B on AWS Bedrock Mantle: default, priority, and flex."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import dotenv
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

from scripts.mantle_eval_cases import Case, cases

DEFAULT_MODEL = "google.gemma-4-26b-a4b"
COMPARISON_KEYS = {
    "priority": "priority_vs_default_requested_tiers",
    "flex": "flex_vs_default_requested_tiers",
}
SERVICE_TIERS = ("default", *COMPARISON_KEYS)


@dataclass(frozen=True)
class Arm:
    tier: str
    model_id: str = DEFAULT_MODEL

    @property
    def name(self) -> str:
        return f"mantle-{self.tier}"

    @property
    def control(self) -> dict[str, Any]:
        return {"transport": "provider_default", "service_tier": self.tier}


def model_arms(
    model_id: str = DEFAULT_MODEL, tiers: tuple[str, ...] = SERVICE_TIERS
) -> tuple[Arm, ...]:
    return tuple(Arm(tier, model_id) for tier in tiers)


def arm_request(arm: Arm, case: Case, max_tokens: int) -> dict[str, Any]:
    return {
        "model": arm.model_id,
        "messages": [dict(message) for message in case.messages],
        "tools": case.tools,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "service_tier": arm.tier,
    }


def score(case: Case, calls: list[dict[str, str]], text: str) -> tuple[bool, str]:
    if case.expected_tool is None:
        # Checks abstention, NOT clarification quality or output language.
        passed = not calls and bool(text.strip())
        return passed, "clarification shape only; human review required"
    if len(calls) != 1 or calls[0]["name"] != case.expected_tool:
        return False, f"expected one {case.expected_tool} call"
    try:
        arguments = json.loads(calls[0]["arguments"])
    except (TypeError, ValueError):
        return False, "invalid argument JSON"
    if (
        not isinstance(arguments, dict)
        or arguments.keys() != case.expected_arguments.keys()
    ):
        return False, "argument keys differ from expected"
    for key, expected in case.expected_arguments.items():
        actual = arguments[key]
        # JSON booleans must not pass as integers (False == 0 in Python).
        if type(actual) is not type(expected):
            return False, f"wrong type for {key}"
        if key == "receivers":
            if not all(isinstance(item, str) for item in actual) or sorted(
                actual
            ) != sorted(expected):
                return False, f"wrong value for {key}"
        elif actual != expected:
            return False, f"wrong value for {key}"
    return True, "exact arguments"


async def run_case(
    client: AsyncOpenAI,
    arm: Arm,
    case: Case,
    max_tokens: int,
    timeout: float = 60,
    *,
    request: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if request is None:
        request = arm_request(arm, case, max_tokens)
    row: dict[str, Any] = {
        "variant": arm.name,
        "model": arm.model_id,
        "thinking_control": arm.control,
        "language": case.language,
        "case": case.name,
        "expected_tool": case.expected_tool,
        "expected_arguments": case.expected_arguments,
        "request_sha256": hashlib.sha256(
            json.dumps(request, sort_keys=True).encode()
        ).hexdigest(),
        "ok": False,
        "passed": False,
        "finish_reason": None,
        "truncated": False,
        "first_chunk_ms": None,
        "ttft_ms": None,
        "first_text_ms": None,
        "total_ms": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "cached_prompt_tokens": None,
        "reported_service_tier": None,
        "tool_calls": [],
        "text": "",
    }
    started = time.perf_counter()
    calls: dict[int, dict[str, str]] = {}
    text_parts = []
    try:
        async with (
            asyncio.timeout(timeout),
            await client.chat.completions.create(**request) as stream,
        ):
            async for chunk in stream:
                elapsed = round((time.perf_counter() - started) * 1000, 1)
                if row["first_chunk_ms"] is None:
                    row["first_chunk_ms"] = elapsed
                tier = getattr(chunk, "service_tier", None)
                if tier:
                    row["reported_service_tier"] = tier
                if chunk.usage:
                    prompt_details = getattr(chunk.usage, "prompt_tokens_details", None)
                    row["cached_prompt_tokens"] = getattr(
                        prompt_details, "cached_tokens", None
                    )
                    row["prompt_tokens"] = chunk.usage.prompt_tokens
                    row["completion_tokens"] = chunk.usage.completion_tokens
                    details = getattr(chunk.usage, "completion_tokens_details", None)
                    row["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)
                for choice in chunk.choices:
                    if choice.finish_reason:
                        row["finish_reason"] = choice.finish_reason
                    delta = choice.delta
                    if delta.content:
                        text_parts.append(delta.content)
                        if row["first_text_ms"] is None:
                            row["first_text_ms"] = elapsed
                    output = bool(delta.content)
                    for call in delta.tool_calls or []:
                        entry = calls.setdefault(
                            call.index, {"name": "", "arguments": ""}
                        )
                        if call.function:
                            name = call.function.name or ""
                            arguments = call.function.arguments or ""
                            output = output or bool(name or arguments)
                            entry["name"] += name
                            entry["arguments"] += arguments
                    if output and row["ttft_ms"] is None:
                        row["ttft_ms"] = elapsed
        row["ok"] = True
    except Exception as error:  # noqa: BLE001 - retain failed arms in denominators
        # Avoid persisting provider exception bodies, which can contain credentials.
        row["error"] = type(error).__name__
        row["http_status"] = getattr(error, "status_code", None)
    row["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
    row["tool_calls"] = [calls[index] for index in sorted(calls)]
    row["text"] = "".join(text_parts)
    row["truncated"] = row["finish_reason"] == "length"
    row["successful_termination"] = row["finish_reason"] in ("stop", "tool_calls")
    passed, validation = score(case, row["tool_calls"], row["text"])
    row["passed"] = row["ok"] and row["successful_termination"] and passed
    row["validation"] = (
        validation
        if row["successful_termination"]
        else f"unsuccessful termination: {row['finish_reason']}"
    )
    return row


def percentile(values: list[float], fraction: float) -> float | None:
    """Nearest-rank percentile; meaningful tail estimates require many samples."""
    if not values:
        return None
    return round(sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)], 1)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for variant, language in sorted({(r["variant"], r["language"]) for r in rows}):
        group = [
            r for r in rows if (r["variant"], r["language"]) == (variant, language)
        ]
        valid = [r for r in group if r["passed"]]
        tool_rows = [r for r in group if r["expected_tool"] is not None]
        total = [r["total_ms"] for r in valid]
        ttft = [r["ttft_ms"] for r in valid if r["ttft_ms"] is not None]
        summaries.append(
            {
                "variant": variant,
                "language": language,
                "runs": len(group),
                "passed": len(valid),
                "pass_rate": round(len(valid) / len(group), 4),
                "tool_argument_accuracy": round(
                    sum(r["passed"] for r in tool_rows) / len(tool_rows), 4
                )
                if tool_rows
                else None,
                "api_errors": sum(not r["ok"] for r in group),
                "truncated": sum(r["truncated"] for r in group),
                "unsuccessful_termination": sum(
                    r["ok"] and not r["successful_termination"] for r in group
                ),
                "over_5s": sum(r["total_ms"] > 5000 for r in group),
                "valid_p50_ttft_ms": percentile(ttft, 0.5),
                "valid_p95_ttft_ms": percentile(ttft, 0.95),
                "valid_p50_total_ms": percentile(total, 0.5),
                "valid_p95_total_ms": percentile(total, 0.95),
                "valid_mean_total_ms": round(statistics.mean(total), 1)
                if total
                else None,
            }
        )
    return summaries


def selected_cases(smoke: bool) -> list[Case]:
    fixtures = cases()
    if not smoke:
        return fixtures
    return [
        next(
            c
            for c in fixtures
            if c.language == language and bool(c.expected_tool) == tool
        )
        for language in ("en", "es")
        for tool in (True, False)
    ]


def schedule(
    fixtures: list[Case],
    runs: int,
    seed: int,
    model_id: str = DEFAULT_MODEL,
    tiers: tuple[str, ...] = SERVICE_TIERS,
) -> Iterator[tuple[Arm, Case, int]]:
    arms = model_arms(model_id, tiers)
    rng = random.Random(seed)
    pairs = [(case, repeat) for case in fixtures for repeat in range(1, runs + 1)]
    rng.shuffle(pairs)
    for case, repeat in pairs:
        for arm in rng.sample(arms, k=len(arms)):
            yield arm, case, repeat


def comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summaries = summarize(rows) + summarize(
        [{**row, "language": "all"} for row in rows]
    )
    for summary in summaries:
        group = [
            row
            for row in rows
            if row["variant"] == summary["variant"]
            and summary["language"] in ("all", row["language"])
        ]
        completed = [
            row for row in group if row["ok"] and row["successful_termination"]
        ]
        summary["completed"] = len(completed)
        for metric in ("ttft_ms", "first_text_ms", "total_ms"):
            values = [row[metric] for row in completed if row[metric] is not None]
            summary[f"completed_{metric}_samples"] = len(values)
            for label, fraction in (("p50", 0.5), ("p95", 0.95)):
                summary[f"completed_{label}_{metric}"] = percentile(values, fraction)
        summary["http_errors"] = dict(
            Counter(str(r["http_status"]) for r in group if not r["ok"])
        )
        summary["reported_tiers"] = dict(
            Counter(r["reported_service_tier"] or "missing" for r in group if r["ok"])
        )
        for metric in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens"):
            values = [row[metric] for row in group if row[metric] is not None]
            summary[f"{metric}_reported_requests"] = len(values)
            summary[f"{metric}_sum"] = sum(values) if values else None

    default_rows = {
        (r["language"], r["case"], r["repeat"]): r
        for r in rows
        if r["variant"] == "mantle-default"
    }
    report: dict[str, Any] = {"summary": summaries}
    variants = {row["variant"] for row in rows}
    for tier, key in COMPARISON_KEYS.items():
        if not default_rows or f"mantle-{tier}" not in variants:
            continue
        both_passed = []
        for row in rows:
            if row["variant"] != f"mantle-{tier}" or not row["passed"]:
                continue
            baseline = default_rows.get((row["language"], row["case"], row["repeat"]))
            if baseline and baseline["passed"]:
                both_passed.append((baseline, row))
        paired: dict[str, Any] = {"both_passed": len(both_passed)}
        for metric in ("ttft_ms", "total_ms"):
            deltas = [
                baseline[metric] - candidate[metric]
                for baseline, candidate in both_passed
                if baseline[metric] is not None and candidate[metric] is not None
            ]
            paired[f"{metric}_samples"] = len(deltas)
            paired[f"median_saved_{metric}"] = (
                round(statistics.median(deltas), 1) if deltas else None
            )
        report[key] = paired
    return report


def make_plan(args: argparse.Namespace, fixtures: list[Case]) -> dict[str, Any]:
    arms = model_arms(args.model, args.tiers)
    return {
        "schema_version": 2,
        "started_at": datetime.now(UTC).isoformat(),
        "aws_region": args.region,
        "model": args.model,
        "seed": args.seed,
        "runs_per_case": args.runs,
        "timeout_seconds": args.timeout,
        "fixtures": [asdict(case) for case in fixtures],
        "request_count": len(fixtures) * args.runs * len(arms),
        "arms": {
            arm.name: {
                k: v
                for k, v in arm_request(arm, fixtures[0], args.max_tokens).items()
                if k not in ("messages", "tools")
            }
            for arm in arms
        },
        "limitations": [
            "Sequential client, shuffled within matched case/repeat blocks; no warmup or retries. Includes connection and provider cache effects.",
            "Only the AWS service_tier changes between arms; reasoning uses provider defaults.",
            "TTFT is first text or tool name/argument delta, not headers, reasoning-only deltas, or first audio.",
            "Clarification scores test abstention and nonempty text only; inspect raw replies for correctness and language.",
            "Missing returned service tier means unverified, not proof of fallback or of successful prioritization.",
        ],
    }


async def evaluate(
    args: argparse.Namespace,
    aws_key: str,
    *,
    aws_project: str | None = None,
) -> dict[str, Any]:
    fixtures = selected_cases(args.smoke)
    report = make_plan(args, fixtures)
    rows = report["results"] = []
    journal = args.output.with_suffix(".jsonl")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() or journal.exists():
        raise SystemExit(
            "Output or JSONL journal already exists; choose a new --output."
        )
    async with AsyncExitStack() as stack:
        aws = await stack.enter_async_context(
            AsyncOpenAI(
                api_key=aws_key,
                project=aws_project,
                base_url=f"https://bedrock-mantle.{args.region}.api.aws/openai/v1",
                max_retries=0,
                timeout=args.timeout,
                http_client=DefaultAsyncHttpxClient(
                    follow_redirects=False, trust_env=False, timeout=args.timeout
                ),
            )
        )
        # Keep ambient OpenAI org/project headers off AWS unless explicitly supplied.
        aws.project = aws_project
        aws.organization = None
        with (
            journal.open("x", encoding="utf-8") as handle,
            args.output.open("x", encoding="utf-8") as output,
        ):
            output.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            output.flush()
            for index, (arm, case, repeat) in enumerate(
                schedule(fixtures, args.runs, args.seed, args.model, args.tiers), 1
            ):
                row = await run_case(
                    aws,
                    arm,
                    case,
                    args.max_tokens,
                    args.timeout,
                    request=arm_request(arm, case, args.max_tokens),
                )
                row.update(
                    sequence=index, repeat=repeat, requested_service_tier=arm.tier
                )
                rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                status = (
                    "pass"
                    if row["passed"]
                    else row.get("http_status") or row.get("error") or "FAIL"
                )
                print(
                    f"{index}/{report['request_count']} {arm.name} {case.language}/{case.name}: {status} ({row['total_ms']}ms)",
                    flush=True,
                )
    report.update(comparison(rows), completed_at=datetime.now(UTC).isoformat())
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--region",
        default=os.getenv("AWS_REGION")
        or os.getenv("AWS_DEFAULT_REGION")
        or "us-east-2",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("BEDROCK_LLM_MODEL") or DEFAULT_MODEL,
    )
    parser.add_argument(
        "--tier",
        dest="tiers",
        action="append",
        choices=SERVICE_TIERS,
        help="Run only this tier (repeat to select multiple; default: all tiers)",
    )
    parser.add_argument("--runs", type=int)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("logs/mantle_gemma_eval.json")
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One tool and one clarification case per language",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show plan without loading credentials or making requests",
    )
    parser.add_argument(
        "--aws-openai-env",
        action="store_true",
        help="Use AWS's OPENAI_API_KEY, OPENAI_BASE_URL and OPENAI_PROJECT_ID setup instead of AWS_BEARER_TOKEN_BEDROCK",
    )
    args = parser.parse_args()
    args.tiers = tuple(dict.fromkeys(args.tiers)) if args.tiers else SERVICE_TIERS
    if args.runs is None:
        args.runs = 1 if args.smoke else 3
    if (
        args.runs < 1
        or args.max_tokens < 1
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        parser.error("runs, max-tokens and timeout must be positive")
    if args.output.suffix != ".json" or not re.fullmatch(
        r"[a-z]{2}(?:-[a-z0-9]+)+-\d+", args.region
    ):
        parser.error("use an AWS region name and an output ending in .json")
    if args.dry_run:
        print(
            json.dumps(
                make_plan(args, selected_cases(args.smoke)),
                indent=2,
                ensure_ascii=False,
            )
        )
        return
    dotenv.load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    aws_project = None
    if args.aws_openai_env:
        host = f"https://bedrock-mantle.{args.region}.api.aws"
        configured_url = os.getenv("OPENAI_BASE_URL", "").rstrip("/")
        if configured_url not in (f"{host}/v1", f"{host}/openai/v1"):
            parser.error("OPENAI_BASE_URL must be the AWS Mantle URL matching --region")
        aws_key = os.getenv("OPENAI_API_KEY")
        aws_project = os.getenv("OPENAI_PROJECT_ID")
        if not aws_key or not aws_project:
            parser.error("set AWS's OPENAI_API_KEY and OPENAI_PROJECT_ID")
    else:
        aws_key = os.getenv("AWS_BEARER_TOKEN_BEDROCK")
        aws_project = os.getenv("BEDROCK_PROJECT_ID", "").strip() or "default"
        if not aws_key:
            parser.error(
                "AWS_BEARER_TOKEN_BEDROCK is not set in the environment or project .env"
            )
    report = asyncio.run(evaluate(args, aws_key, aws_project=aws_project))
    paired = {key: report[key] for key in COMPARISON_KEYS.values() if key in report}
    print(json.dumps(paired or report["summary"], indent=2))
    print(f"Report: {args.output}")
    if any(
        not any(row["variant"] == arm.name and row["ok"] for row in report["results"])
        for arm in model_arms(args.model, args.tiers)
    ):
        raise SystemExit(
            "At least one arm returned no successful streams; check the report before comparing tiers."
        )


if __name__ == "__main__":
    main()
