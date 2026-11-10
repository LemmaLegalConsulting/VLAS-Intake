"""Run the identical Cloudflare EN/ES intake microbenchmark on loopback oMLX Gemma.

Usage: uv run python -m scripts.benchmark_local_gemma --runs 3
Live runs load project .env for OMLX_BASE_URL, OMLX_API_KEY and OMLX_MODEL
without printing credentials. Explicit CLI flags override URL/model defaults.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import ipaddress
import json
import math
import os
import random
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import dotenv
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

from scripts.benchmark_cloudflare_llm import Variant, request_for, run_case, summarize
from scripts.cloudflare_eval_cases import cases

MODEL = "gemma-4-26b-a4b-it-6bit"


class LocalVariant(Variant):
    @property
    def model_id(self) -> str:
        return self.model

    @property
    def control(self) -> dict[str, Any]:
        return {
            "transport": "chat_template_kwargs.enable_thinking",
            "value": False,
            "verification": "requested_omlx_template_setting_not_independently_verified",
        }


def local_url(value: str) -> str:
    """Never send credentials or synthetic inference to a non-loopback endpoint."""
    parsed = urlsplit(value)
    if parsed.hostname == "localhost":
        loopback = True
    else:
        try:
            loopback = ipaddress.ip_address(parsed.hostname or "").is_loopback
        except ValueError:
            loopback = False
    if (
        parsed.scheme not in ("http", "https")
        or not loopback
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path.rstrip("/") != "/v1"
    ):
        raise argparse.ArgumentTypeError(
            "base-url must be a loopback http(s) URL ending in /v1, without credentials/query/fragment"
        )
    return value.rstrip("/")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        type=local_url,
        default=os.environ.get("OMLX_BASE_URL") or "http://127.0.0.1:8000/v1",
    )
    parser.add_argument("--model", default=os.environ.get("OMLX_MODEL") or MODEL)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("logs/local_gemma_6bit_eval.json")
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (
        args.runs < 1
        or args.max_tokens < 1
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        parser.error("runs, max-tokens and timeout must be positive")
    if not args.model.startswith("gemma-"):
        parser.error("this runner only supports Gemma models")
    if args.output.suffix != ".json":
        parser.error("output must end in .json")
    return args


def make_plan(args: argparse.Namespace) -> dict[str, Any]:
    fixtures = [asdict(case) for case in cases()]
    variant = LocalVariant(args.model, "off")
    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "backend": "local-omlx",
        "base_url": args.base_url,
        "model": args.model,
        "variant": variant.name,
        "thinking_control": variant.control,
        "runs_per_case": args.runs,
        "max_tokens": args.max_tokens,
        "timeout_seconds": args.timeout,
        "retries": 0,
        "seed": args.seed,
        "request_count": len(fixtures) * args.runs,
        "fixtures_sha256": hashlib.sha256(
            json.dumps(fixtures, sort_keys=True).encode()
        ).hexdigest(),
        "fixtures": fixtures,
        "request_controls": {
            key: value
            for key, value in request_for(variant, cases()[0], args.max_tokens).items()
            if key not in ("messages", "tools")
        },
        "limitations": [
            "Same fixtures, exact scorer, stream assembly and successful-termination rules as Cloudflare evaluation; only backend/model change.",
            "Thinking off is explicitly requested; absent reasoning output alone does not prove its enforcement.",
            "Only the requested local model is evaluated; preflight verifies it is listed, not its weight revision, bit depth or serving template.",
            "Includes first-request and cache effects; no warmup, no hidden retries. Local and historical cloud timings are not a controlled hardware comparison.",
            "Clarification passes are structural; bilingual quality and reasoning leakage require manual review.",
            "Small synthetic microbenchmark, not a quantization-only ablation or production approval.",
        ],
    }


async def evaluate(args: argparse.Namespace, api_key: str) -> dict[str, Any]:
    # Validate even programmatic invocations before creating a client or journal.
    local_url(args.base_url)
    if args.output.exists() or args.output.with_suffix(".jsonl").exists():
        raise ValueError("output or journal already exists; choose a new --output")
    report = make_plan(args)
    report["results"] = []
    variant = LocalVariant(args.model, "off")
    schedule = [
        (case, repeat) for case in cases() for repeat in range(1, args.runs + 1)
    ]
    random.Random(args.seed).shuffle(schedule)
    # Ignore proxy environment settings and do not follow redirects off loopback.
    async with AsyncOpenAI(
        api_key=api_key,
        base_url=args.base_url,
        max_retries=0,
        timeout=args.timeout,
        http_client=DefaultAsyncHttpxClient(
            trust_env=False, follow_redirects=False, timeout=args.timeout
        ),
    ) as client:
        inventory = await client.models.list()
        ids = [model.id for model in inventory.data]
        if args.model not in ids:
            raise ValueError(
                f"requested model {args.model!r} not listed by local oMLX; no inference run"
            )
        report["model_list_verified"] = True
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Write the plan before starting, preserving configuration for interrupted runs.
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        with args.output.with_suffix(".jsonl").open("x", encoding="utf-8") as journal:
            for index, (case, repeat) in enumerate(schedule, 1):
                row = await run_case(
                    client, variant, case, args.max_tokens, args.timeout
                )
                row["repeat"] = repeat
                row["sequence"] = index
                report["results"].append(row)
                journal.write(json.dumps(row, ensure_ascii=False) + "\n")
                journal.flush()
                print(
                    f"{index}/{len(schedule)} {case.language}/{case.name}: {'pass' if row['passed'] else 'FAIL'} {row['total_ms']}ms",
                    flush=True,
                )
    report["summary"] = summarize(report["results"])
    report["completed_at"] = datetime.now(UTC).isoformat()
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    args = parse_args()
    if args.dry_run:
        print(json.dumps(make_plan(args), indent=2, ensure_ascii=False))
        return
    dotenv.load_dotenv(
        dotenv_path=Path(__file__).resolve().parents[1] / ".env", override=False
    )
    # Reparse after dotenv loading so URL/model defaults honor OMLX_*; explicit
    # CLI flags still take precedence and URL validation precedes any request.
    args = parse_args()
    # Deliberately do not use hosted/cloud credentials or hosted endpoint defaults.
    api_key = os.environ.get("OMLX_API_KEY") or "sk-no-key-required"
    try:
        report = asyncio.run(evaluate(args, api_key))
    except Exception as error:  # noqa: BLE001 - don't print credential-bearing provider bodies
        raise SystemExit(
            f"Local evaluation stopped ({type(error).__name__}); verify oMLX is running, OMLX_API_KEY is set, model is listed, and output paths are unused."
        ) from None
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
