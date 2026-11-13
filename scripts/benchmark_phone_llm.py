#!/usr/bin/env python3
"""Benchmark OpenAI-compatible local models with fixed intake tool-call cases."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI


@dataclass(frozen=True)
class Variant:
    name: str
    base_url: str
    model: str


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    messages: tuple[dict[str, str], ...]
    tool: dict[str, Any]
    expected_tool: str
    required_arguments: tuple[str, ...]


def parse_variant(value: str) -> Variant:
    parts = value.split("|", 2)
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError(
            "variants must use NAME|BASE_URL|MODEL, e.g. "
            "phonellm-6bit|http://127.0.0.1:8000/v1|phonellm-alpha-1-mlx-6Bit"
        )
    return Variant(name=parts[0], base_url=parts[1], model=parts[2])


def function_tool(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def benchmark_cases() -> tuple[BenchmarkCase, ...]:
    system = (
        "You are a concise voice intake assistant. Follow the current step only. "
        "Use exactly one available function when the caller has supplied the required "
        "answer. Do not explain the function call."
    )
    household_context = (
        "Household members already confirmed: Victoria Lynn Rodriguez (caller); "
        "Michael (son); Sophie (daughter)."
    )
    return (
        BenchmarkCase(
            name="language",
            messages=(
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": "Would you like to continue in English or Spanish? English.",
                },
            ),
            tool=function_tool(
                "record_language",
                "Record the caller's explicit language choice.",
                {"language": {"type": "string", "enum": ["English", "Spanish"]}},
                ["language"],
            ),
            expected_tool="record_language",
            required_arguments=("language",),
        ),
        BenchmarkCase(
            name="phone_type",
            messages=(
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": "What type of phone number is this: mobile, home, work, or other? It's a mobile.",
                },
            ),
            tool=function_tool(
                "record_phone_type",
                "Record the caller's phone type.",
                {
                    "phone_type": {
                        "type": "string",
                        "enum": ["mobile", "home", "work", "other"],
                    }
                },
                ["phone_type"],
            ),
            expected_tool="record_phone_type",
            required_arguments=("phone_type",),
        ),
        BenchmarkCase(
            name="boolean",
            messages=(
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": "Please say yes or no. Are you experiencing domestic violence? No.",
                },
            ),
            tool=function_tool(
                "record_domestic_violence",
                "Record whether the caller is experiencing domestic violence.",
                {"is_experiencing": {"type": "boolean"}},
                ["is_experiencing"],
            ),
            expected_tool="record_domestic_violence",
            required_arguments=("is_experiencing",),
        ),
        BenchmarkCase(
            name="income_receivers",
            messages=(
                {"role": "system", "content": f"{system} {household_context}"},
                {
                    "role": "user",
                    "content": (
                        "Which members of your household receive income or benefits? "
                        "Victoria and Michael receive income."
                    ),
                },
            ),
            tool=function_tool(
                "record_income_who_receives",
                "Record which household members receive income or benefits.",
                {
                    "receivers": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "no_one_receives": {"type": "boolean"},
                },
                ["receivers"],
            ),
            expected_tool="record_income_who_receives",
            required_arguments=("receivers",),
        ),
        BenchmarkCase(
            name="income_no_one",
            messages=(
                {"role": "system", "content": f"{system} {household_context}"},
                {
                    "role": "user",
                    "content": (
                        "Which members of your household receive income or benefits? "
                        "No one in my household has income."
                    ),
                },
            ),
            tool=function_tool(
                "record_income_who_receives",
                "Record which household members receive income or benefits.",
                {
                    "receivers": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "no_one_receives": {"type": "boolean"},
                },
                ["no_one_receives"],
            ),
            expected_tool="record_income_who_receives",
            required_arguments=("no_one_receives",),
        ),
        BenchmarkCase(
            name="income_packet",
            messages=(
                {"role": "system", "content": f"{system} {household_context}"},
                {
                    "role": "user",
                    "content": (
                        "What income or benefits do you receive, and how much and how "
                        "often? I get $1,200 a month from my job."
                    ),
                },
            ),
            tool=function_tool(
                "record_income_source",
                "Record one income source for a household member.",
                {
                    "category": {"type": "string"},
                    "amount": {"type": "integer"},
                    "period": {"type": "string"},
                    "recipient_name": {"type": "string"},
                },
                ["category", "amount", "period"],
            ),
            expected_tool="record_income_source",
            required_arguments=("category", "amount", "period"),
        ),
        BenchmarkCase(
            name="income_ss_clarification",
            messages=(
                {"role": "system", "content": f"{system} {household_context}"},
                {"role": "user", "content": "I get Social Security, $800 a month."},
                {
                    "role": "assistant",
                    "content": "Is that Social Security retirement, disability, or SSI?",
                },
                {"role": "user", "content": "Retirement."},
            ),
            tool=function_tool(
                "record_income_source",
                "Record one income source for a household member.",
                {
                    "category": {"type": "string"},
                    "amount": {"type": "integer"},
                    "period": {"type": "string"},
                    "recipient_name": {"type": "string"},
                },
                ["category", "amount", "period"],
            ),
            expected_tool="record_income_source",
            required_arguments=("category", "amount", "period"),
        ),
        BenchmarkCase(
            name="assets_presence",
            messages=(
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": (
                        "Do you have any countable assets, such as money in bank "
                        "accounts, investments, or other property? "
                        "No, nothing like that."
                    ),
                },
            ),
            tool=function_tool(
                "record_assets_presence",
                "Record whether the household has countable assets.",
                {"has_countable_assets": {"type": "boolean"}},
                ["has_countable_assets"],
            ),
            expected_tool="record_assets_presence",
            required_arguments=("has_countable_assets",),
        ),
        BenchmarkCase(
            name="income_correction",
            messages=(
                {"role": "system", "content": f"{system} {household_context}"},
                {
                    "role": "assistant",
                    "content": (
                        "Here is what I have: you receive $1,200 a month from "
                        "Employment. Is that correct?"
                    ),
                },
                {
                    "role": "user",
                    "content": "Change my job income to $950 a month.",
                },
            ),
            tool=function_tool(
                "record_income_correction",
                "Apply one targeted correction to the income summary.",
                {
                    "person_name": {"type": "string"},
                    "category": {"type": "string"},
                    "amount": {"type": "integer"},
                    "period": {"type": "string"},
                    "remove": {"type": "boolean"},
                },
                ["person_name", "category"],
            ),
            expected_tool="record_income_correction",
            required_arguments=("person_name", "category"),
        ),
    )


def validate_tool_calls(
    tool_calls: list[dict[str, Any]], case: BenchmarkCase
) -> tuple[bool, str]:
    if len(tool_calls) != 1:
        return False, f"expected one tool call, got {len(tool_calls)}"

    call = tool_calls[0]
    if call.get("name") != case.expected_tool:
        return False, f"expected {case.expected_tool}, got {call.get('name')}"

    try:
        arguments = json.loads(call.get("arguments", ""))
    except (TypeError, json.JSONDecodeError):
        return False, "tool arguments were not valid JSON"

    if not isinstance(arguments, dict):
        return False, "tool arguments were not an object"
    missing = [key for key in case.required_arguments if key not in arguments]
    if missing:
        return False, f"missing arguments: {', '.join(missing)}"
    return True, "ok"


async def run_case(
    client: AsyncOpenAI,
    variant: Variant,
    case: BenchmarkCase,
    disable_thinking: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    first_chunk_at: float | None = None
    first_output_at: float | None = None
    text_parts: list[str] = []
    tool_calls: dict[int, dict[str, str]] = {}
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    request_kwargs: dict[str, Any] = {
        "model": variant.model,
        "messages": list(case.messages),
        "tools": [case.tool],
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if disable_thinking:
        request_kwargs["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": False}
        }

    try:
        stream = await client.chat.completions.create(**request_kwargs)
        async for chunk in stream:
            if first_chunk_at is None:
                first_chunk_at = time.perf_counter()
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                prompt_tokens = usage.prompt_tokens
                completion_tokens = usage.completion_tokens

            for choice in chunk.choices:
                delta = choice.delta
                # Role-only events and generated call IDs are not model output.
                # Tool requests may never contain prose, so count their first
                # function-name/argument fragment as output too.
                if first_output_at is None and (
                    delta.content
                    or any(
                        call.function
                        and (call.function.name or call.function.arguments)
                        for call in delta.tool_calls or []
                    )
                ):
                    first_output_at = time.perf_counter()
                if delta.content:
                    text_parts.append(delta.content)
                for tool_call in delta.tool_calls or []:
                    index = tool_call.index or 0
                    entry = tool_calls.setdefault(
                        index, {"id": "", "name": "", "arguments": ""}
                    )
                    if tool_call.id:
                        entry["id"] += tool_call.id
                    if tool_call.function and tool_call.function.name:
                        entry["name"] += tool_call.function.name
                    if tool_call.function and tool_call.function.arguments:
                        entry["arguments"] += tool_call.function.arguments

        finished = time.perf_counter()
        call_list = [tool_calls[index] for index in sorted(tool_calls)]
        valid, validation = validate_tool_calls(call_list, case)
        return {
            "variant": variant.name,
            "case": case.name,
            "ok": True,
            "valid_tool_call": valid,
            "validation": validation,
            "tool_calls": call_list,
            "text": "".join(text_parts),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "first_chunk_ms": round((first_chunk_at - started) * 1000, 1)
            if first_chunk_at is not None
            else None,
            "ttft_ms": round((first_output_at - started) * 1000, 1)
            if first_output_at is not None
            else None,
            "total_ms": round((finished - started) * 1000, 1),
        }
    except Exception as error:  # noqa: BLE001 - benchmark records provider failures
        return {
            "variant": variant.name,
            "case": case.name,
            "ok": False,
            "valid_tool_call": False,
            "validation": f"{type(error).__name__}: {error}",
            "tool_calls": [],
            "text": "",
            "prompt_tokens": None,
            "completion_tokens": None,
            "first_chunk_ms": None,
            "ttft_ms": None,
            "total_ms": round((time.perf_counter() - started) * 1000, 1),
        }


def summarize(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    groups = sorted({(result["variant"], result["case"]) for result in results})
    for variant, case in groups:
        group = [
            result
            for result in results
            if result["variant"] == variant and result["case"] == case
        ]
        valid = [result for result in group if result["valid_tool_call"]]
        ttft = [result["ttft_ms"] for result in group if result["ttft_ms"] is not None]
        first_chunk = [
            result["first_chunk_ms"]
            for result in group
            if result.get("first_chunk_ms") is not None
        ]
        total = [
            result["total_ms"] for result in group if result["total_ms"] is not None
        ]
        prompt_tokens = [
            result["prompt_tokens"]
            for result in group
            if result["prompt_tokens"] is not None
        ]
        completion_tokens = [
            result["completion_tokens"]
            for result in group
            if result["completion_tokens"] is not None
        ]
        summaries.append(
            {
                "variant": variant,
                "case": case,
                "runs": len(group),
                "valid_tool_call_rate": round(len(valid) / len(group), 3),
                "mean_first_chunk_ms": round(statistics.mean(first_chunk), 1)
                if first_chunk
                else None,
                "mean_ttft_ms": round(statistics.mean(ttft), 1) if ttft else None,
                "mean_total_ms": round(statistics.mean(total), 1) if total else None,
                "prompt_tokens": round(statistics.mean(prompt_tokens), 1)
                if prompt_tokens
                else None,
                "completion_tokens": round(statistics.mean(completion_tokens), 1)
                if completion_tokens
                else None,
            }
        )
    return summaries


async def benchmark(
    variants: list[Variant], runs: int, disable_thinking: bool, api_key: str
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for variant in variants:
        client = AsyncOpenAI(api_key=api_key, base_url=variant.base_url)
        try:
            for case in benchmark_cases():
                for _ in range(runs):
                    results.append(
                        await run_case(client, variant, case, disable_thinking)
                    )
        finally:
            await client.close()

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "runs_per_case": runs,
        "disable_thinking": disable_thinking,
        "ttft_definition": "Client-observed time to first nonempty text or tool function-name/argument delta; excludes role-only events and call IDs. Includes network and service queueing.",
        "variants": [asdict(variant) for variant in variants],
        "summary": summarize(results),
        "results": results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        type=parse_variant,
        action="append",
        required=True,
        help="NAME|BASE_URL|MODEL; repeat for each model/backend variant",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_COMPATIBLE_API_KEY")
        or os.environ.get("OMLX_API_KEY")
        or "sk-no-key-required",
        help="API key (defaults to OPENAI_COMPATIBLE_API_KEY, then OMLX_API_KEY)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("logs/phone_llm_benchmark.json")
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_false",
        dest="disable_thinking",
        help="Do not send the provider-specific disable-thinking hint",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be at least 1")
    report = asyncio.run(
        benchmark(args.variant, args.runs, args.disable_thinking, args.api_key)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
