"""Compare streamed Gemma 4 26B-A4B on Cloudflare and Bedrock Mantle."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import AsyncExitStack
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

import dotenv
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

from scripts.benchmark_cloudflare_llm import (
    Variant,
    percentile,
    request_for,
    run_case,
    summarize,
)
from scripts.cloudflare_eval_cases import Case, cases


class Arm(Variant):
    @property
    def name(self) -> str:
        return self.model if self.tier else "cloudflare"

    @property
    def model_id(self) -> str:
        return super().model_id if self.tier is None else "google.gemma-4-26b-a4b"

    @property
    def tier(self) -> str | None:
        return (
            self.model.removeprefix("mantle-")
            if self.model.startswith("mantle-")
            else None
        )

    @property
    def control(self) -> dict[str, Any]:
        return {"transport": "provider_default"}


ARMS = (
    Arm("gemma-4", "default"),
    Arm("mantle-default", "default"),
    Arm("mantle-priority", "default"),
)


def arm_request(arm: Arm, case: Case, max_tokens: int) -> dict[str, Any]:
    request = request_for(arm, case, max_tokens)
    # Do not pass Cloudflare's provider-specific Chat Completions extension to AWS.
    # Neither provider gets an explicit reasoning override in this comparison.
    del request["extra_body"]
    if arm.tier is not None:
        request["service_tier"] = arm.tier
    return request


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
    fixtures: list[Case], runs: int, seed: int
) -> Iterator[tuple[Arm, Case, int]]:
    rng = random.Random(seed)
    pairs = [(case, repeat) for case in fixtures for repeat in range(1, runs + 1)]
    rng.shuffle(pairs)
    for case, repeat in pairs:
        for arm in rng.sample(ARMS, k=len(ARMS)):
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

    standard = {
        (r["language"], r["case"], r["repeat"]): r
        for r in rows
        if r["variant"] == "mantle-default"
    }
    both_passed = []
    for row in rows:
        if row["variant"] != "mantle-priority" or not row["passed"]:
            continue
        baseline = standard.get((row["language"], row["case"], row["repeat"]))
        if baseline and baseline["passed"]:
            both_passed.append((baseline, row))
    paired = {"both_passed": len(both_passed)}
    for metric in ("ttft_ms", "total_ms"):
        deltas = [
            baseline[metric] - priority[metric]
            for baseline, priority in both_passed
            if baseline[metric] is not None and priority[metric] is not None
        ]
        paired[f"{metric}_samples"] = len(deltas)
        paired[f"median_saved_{metric}"] = round(median(deltas), 1) if deltas else None
    return {"summary": summaries, "priority_vs_default_requested_tiers": paired}


def make_plan(args: argparse.Namespace, fixtures: list[Case]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "started_at": datetime.now(UTC).isoformat(),
        "aws_region": args.region,
        "seed": args.seed,
        "runs_per_case": args.runs,
        "timeout_seconds": args.timeout,
        "fixtures": [asdict(case) for case in fixtures],
        "request_count": len(fixtures) * args.runs * len(ARMS),
        "arms": {
            arm.name: {
                k: v
                for k, v in arm_request(arm, fixtures[0], args.max_tokens).items()
                if k not in ("messages", "tools")
            }
            for arm in ARMS
        },
        "limitations": [
            "Sequential clients, shuffled within matched case/repeat blocks; no warmup or retries. Includes connection and provider cache effects.",
            "Reasoning uses provider defaults, which may differ; only the AWS request tier changes within the AWS comparison.",
            "TTFT is first text or tool name/argument delta, not headers, reasoning-only deltas, or first audio.",
            "Clarification scores test abstention and nonempty text only; inspect raw replies for correctness and language.",
            "Missing returned service tier means unverified, not proof of fallback or of successful prioritization.",
        ],
    }


async def evaluate(
    args: argparse.Namespace,
    aws_key: str,
    cf_key: str,
    account: str,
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
        cf = await stack.enter_async_context(
            AsyncOpenAI(
                api_key=cf_key,
                base_url=f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1",
                max_retries=0,
                timeout=args.timeout,
                http_client=DefaultAsyncHttpxClient(
                    follow_redirects=False, trust_env=False, timeout=args.timeout
                ),
            )
        )
        # The SDK inherits these even with explicit API keys. Keep the AWS
        # project off Cloudflare requests, and don't send an OpenAI org.
        aws.project = aws_project
        aws.organization = cf.organization = cf.project = None
        with (
            journal.open("x", encoding="utf-8") as handle,
            args.output.open("x", encoding="utf-8") as output,
        ):
            output.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            output.flush()
            for index, (arm, case, repeat) in enumerate(
                schedule(fixtures, args.runs, args.seed), 1
            ):
                row = await run_case(
                    aws if arm.tier else cf,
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
        or "us-east-1",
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
        if not aws_key:
            parser.error(
                "AWS_BEARER_TOKEN_BEDROCK is not set in the environment or project .env"
            )
    cf_key = os.getenv("CLOUDFLARE_API_TOKEN") or os.getenv("CLOUDFLARE_AUTH_TOKEN")
    account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
    if not cf_key or not re.fullmatch(r"[a-fA-F0-9]{32}", account):
        parser.error("set CLOUDFLARE_API_TOKEN and a valid CLOUDFLARE_ACCOUNT_ID")
    report = asyncio.run(
        evaluate(args, aws_key, cf_key, account, aws_project=aws_project)
    )
    print(json.dumps(report["priority_vs_default_requested_tiers"], indent=2))
    print(f"Report: {args.output}")
    if any(
        not any(row["variant"] == arm.name and row["ok"] for row in report["results"])
        for arm in ARMS
    ):
        raise SystemExit(
            "At least one arm returned no successful streams; check the report before comparing tiers."
        )


if __name__ == "__main__":
    main()
