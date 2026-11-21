"""Compare Cloudflare intake models, thinking settings, and EN/ES routing policies."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import dotenv
from openai import AsyncOpenAI

from scripts.cloudflare_eval_cases import Case, cases

MODELS = {
    "gpt-oss-20b": "@cf/openai/gpt-oss-20b",
    "gpt-oss-120b": "@cf/openai/gpt-oss-120b",
    "gemma-4": "@cf/google/gemma-4-26b-a4b-it",
    "phonellm": "@cf/daily-co/phonellm-mini-alpha-2",
}
LEVELS = {
    "gpt-oss-20b": ("low", "medium", "high"),
    "gpt-oss-120b": ("low", "medium", "high"),
    "gemma-4": ("off", "on"),
    "phonellm": ("off", "on"),
}


@dataclass(frozen=True)
class Variant:
    model: str
    thinking: str
    effort_transport: str = "system"

    @property
    def model_id(self) -> str:
        return MODELS[self.model]

    @property
    def name(self) -> str:
        return f"{self.model}:{self.thinking}"

    @property
    def languages(self) -> tuple[str, ...]:
        return ("en",) if self.model == "phonellm" else ("en", "es")

    @property
    def control(self) -> dict[str, Any]:
        if self.model.startswith("gpt-oss"):
            return {
                "transport": self.effort_transport,
                "value": self.thinking,
                "verification": "owner_documented_cf_mapping_unverified"
                if self.effort_transport == "system"
                else "cf_request_field_unverified",
            }
        return {
            "transport": "chat_template_kwargs.enable_thinking",
            "value": self.thinking == "on",
            "verification": "cf_schema_documented_not_live_verified",
        }


def build_variants(
    models: list[str], profile: str, overrides: list[str], effort_transport: str
) -> list[Variant]:
    selections = {
        model: list(LEVELS[model])
        if profile == "full" and model != "phonellm"
        else [LEVELS[model][0]]
        for model in models
    }
    seen = set()
    for override in overrides:
        model, separator, levels = override.partition("=")
        values = levels.split(",")
        if (
            not separator
            or model not in selections
            or model in seen
            or len(set(values)) != len(values)
            or not all(value in LEVELS[model] for value in values)
        ):
            raise ValueError(
                f"Invalid --thinking {override!r}; use a selected MODEL=LEVEL[,LEVEL] "
                "once per model. GPT-OSS: low/medium/high; Gemma/PhoneLLM: off/on."
            )
        seen.add(model)
        selections[model] = values
    return [
        Variant(model, level, effort_transport)
        for model, levels in selections.items()
        for level in levels
    ]


def request_for(variant: Variant, case: Case, max_tokens: int) -> dict[str, Any]:
    messages = [dict(message) for message in case.messages]
    request: dict[str, Any] = {
        "model": variant.model_id,
        "messages": messages,
        "tools": case.tools,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if variant.model.startswith("gpt-oss"):
        if variant.effort_transport == "system":
            messages[0]["content"] = (
                f"Reasoning: {variant.thinking}\n\n" + messages[0]["content"]
            )
        else:
            request["reasoning_effort"] = variant.thinking
    else:
        request["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": variant.thinking == "on"}
        }
    return request


def score(case: Case, calls: list[dict[str, str]], text: str) -> tuple[bool, str]:
    if case.expected_tool is None:
        # This checks abstention, NOT clarification quality or output language.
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
    variant: Variant,
    case: Case,
    max_tokens: int,
    timeout: float = 60,
    *,
    request: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if request is None:
        request = request_for(variant, case, max_tokens)
    row: dict[str, Any] = {
        "variant": variant.name,
        "model": variant.model_id,
        "thinking_control": variant.control,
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


def routing_comparison(
    rows: list[dict[str, Any]], variants: list[Variant], english_weight: float
) -> list[dict[str, Any]]:
    """Compare same-checkpoint policies to independently selected language models.

    Same-checkpoint policies may use different thinking settings by language.
    No ranking/winner: traffic weights, quality thresholds and latency budgets are
    product choices, not facts that can be inferred from a small synthetic suite.
    """
    summaries = {(r["variant"], r["language"]): r for r in summarize(rows)}
    policies = []
    for en in variants:
        for es in variants:
            if (en.name, "en") not in summaries or (es.name, "es") not in summaries:
                continue
            english, spanish = summaries[en.name, "en"], summaries[es.name, "es"]
            # Only compare complete, matched case/repetition sets across languages.
            en_coverage = {
                (r["case"], r["repeat"])
                for r in rows
                if r["variant"] == en.name and r["language"] == "en"
            }
            es_coverage = {
                (r["case"], r["repeat"])
                for r in rows
                if r["variant"] == es.name and r["language"] == "es"
            }
            if en_coverage != es_coverage:
                continue
            means = (english["valid_mean_total_ms"], spanish["valid_mean_total_ms"])
            policies.append(
                {
                    "policy": "shared_model"
                    if en.model == es.model
                    else "separate_models",
                    "english": en.name,
                    "spanish": es.name,
                    "english_pass_rate": english["pass_rate"],
                    "spanish_pass_rate": spanish["pass_rate"],
                    "weighted_pass_rate": round(
                        english_weight * english["pass_rate"]
                        + (1 - english_weight) * spanish["pass_rate"],
                        4,
                    ),
                    "weighted_valid_mean_total_ms": round(
                        english_weight * means[0] + (1 - english_weight) * means[1], 1
                    )
                    if all(value is not None for value in means)
                    else None,
                    "english_valid_p95_total_ms": english["valid_p95_total_ms"],
                    "spanish_valid_p95_total_ms": spanish["valid_p95_total_ms"],
                }
            )
    return policies


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("quick", "full"), default="quick")
    parser.add_argument("--model", choices=list(MODELS), action="append")
    parser.add_argument(
        "--thinking", action="append", default=[], metavar="MODEL=LEVEL[,LEVEL]"
    )
    parser.add_argument(
        "--gpt-effort-transport",
        choices=("system", "reasoning_effort"),
        default="system",
    )
    parser.add_argument(
        "--languages", nargs="+", choices=("en", "es"), default=["en", "es"]
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--english-weight", type=float, default=0.5)
    parser.add_argument("--account-id", default=os.environ.get("CLOUDFLARE_ACCOUNT_ID"))
    parser.add_argument(
        "--output", type=Path, default=Path("logs/cloudflare_llm_eval.json")
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print matrix and request controls without credentials or inference",
    )
    args = parser.parse_args(argv)
    if (
        args.runs < 1
        or args.max_tokens < 1
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        parser.error("runs, max-tokens and timeout must be positive")
    if not 0 <= args.english_weight <= 1:
        parser.error("english-weight must be between 0 and 1")
    if args.output.suffix != ".json":
        parser.error(
            "output must end in .json (a separate .jsonl journal is also written)"
        )
    args.model = list(dict.fromkeys(args.model or MODELS))
    args.languages = list(dict.fromkeys(args.languages))
    try:
        args.variants = build_variants(
            args.model, args.profile, args.thinking, args.gpt_effort_transport
        )
    except ValueError as error:
        parser.error(str(error))
    if not any(set(v.languages) & set(args.languages) for v in args.variants):
        parser.error("no selected model supports the requested languages")
    return args


def make_plan(args: argparse.Namespace) -> dict[str, Any]:
    fixtures = cases()
    selected = [case for case in fixtures if case.language in args.languages]
    arms = [
        {
            "name": variant.name,
            "model": MODELS[variant.model],
            "thinking_control": variant.control,
            "request_controls": {
                key: value
                for key, value in request_for(
                    variant, selected[0], args.max_tokens
                ).items()
                if key not in ("messages", "tools")
            },
            "system_prefix": f"Reasoning: {variant.thinking}"
            if variant.model.startswith("gpt-oss")
            and variant.effort_transport == "system"
            else None,
            "languages": [
                language for language in args.languages if language in variant.languages
            ],
            "requests": sum(case.language in variant.languages for case in selected)
            * args.runs,
        }
        for variant in args.variants
    ]
    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "profile": args.profile,
        "runs_per_case": args.runs,
        "max_tokens": args.max_tokens,
        "timeout_seconds": args.timeout,
        "retries": 0,
        "seed": args.seed,
        "english_weight": args.english_weight,
        "fixtures_sha256": hashlib.sha256(
            json.dumps([asdict(case) for case in fixtures], sort_keys=True).encode()
        ).hexdigest(),
        "fixtures": [asdict(case) for case in selected],
        "variants": arms,
        "request_count": sum(arm["requests"] for arm in arms),
        "skipped": [
            {
                "variant": variant.name,
                "language": language,
                "reason": "English-only baseline",
            }
            for variant in args.variants
            for language in args.languages
            if language not in variant.languages
        ],
        "limitations": [
            "Requested thinking settings are not proof of effective provider settings; GPT-OSS Cloudflare mapping needs live verification.",
            "TTFT is first nonempty content or tool name/argument delta; separate reasoning fields, roles and call IDs are excluded. Inline reasoning in content would count; inspect raw text. This is not necessarily speakable audio.",
            "Latency percentiles include only passed responses; failures, truncation and >5s counts retain all attempts.",
            "Clarification cases score only no tool plus nonempty text; language, fluency and clarification correctness require human review.",
            "Synthetic text/tool microbenchmark, not end-to-end speech, production prompts, tool execution, or routing implementation.",
            "No automatic winner: compare per-language quality, tail latency and manual review under your own acceptance thresholds.",
        ],
    }


async def evaluate(args: argparse.Namespace, api_key: str) -> dict[str, Any]:
    report = make_plan(args)
    report["results"] = []
    schedule = [
        (variant, case, repeat)
        for variant in args.variants
        for case in cases()
        if case.language in args.languages and case.language in variant.languages
        for repeat in range(1, args.runs + 1)
    ]
    random.Random(args.seed).shuffle(schedule)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Preserve each attempt if a long evaluation is interrupted; never store auth.
    journal = args.output.with_suffix(".jsonl")
    if args.output.exists() or journal.exists():
        raise ValueError(
            "Output or JSONL journal already exists; choose a new --output path"
        )
    async with (
        AsyncOpenAI(
            api_key=api_key,
            base_url=f"https://api.cloudflare.com/client/v4/accounts/{args.account_id}/ai/v1",
            timeout=args.timeout,
            max_retries=0,
        ) as client,
    ):
        with journal.open("x", encoding="utf-8") as handle:
            for index, (variant, case, repeat) in enumerate(schedule, 1):
                row = await run_case(
                    client, variant, case, args.max_tokens, args.timeout
                )
                row["repeat"] = repeat
                row["sequence"] = index
                report["results"].append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    f"{index}/{len(schedule)} {variant.name} {case.language}/{case.name}: {'pass' if row['passed'] else 'FAIL'} {row['total_ms']}ms",
                    flush=True,
                )
    report["summary"] = summarize(report["results"])
    report["routing_comparison"] = routing_comparison(
        report["results"], args.variants, args.english_weight
    )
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
    args.account_id = args.account_id or os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    api_key = (
        os.environ.get("CLOUDFLARE_API_TOKEN")
        or os.environ.get("CLOUDFLARE_AUTH_TOKEN")
        or os.environ.get("OPENAI_COMPATIBLE_API_KEY")
    )
    if not args.account_id or not api_key:
        raise SystemExit(
            "Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN (or CLOUDFLARE_AUTH_TOKEN / OPENAI_COMPATIBLE_API_KEY). No local-key fallback."
        )
    report = asyncio.run(evaluate(args, api_key))
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
