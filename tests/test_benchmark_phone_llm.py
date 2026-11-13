import argparse
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletionChunk

from scripts import benchmark_phone_llm
from scripts.benchmark_phone_llm import (
    benchmark_cases,
    parse_variant,
    validate_tool_calls,
)


def test_parse_variant_requires_name_url_and_model():
    assert parse_variant("six-bit|http://127.0.0.1:8000/v1|phone-model").model == (
        "phone-model"
    )
    with pytest.raises(argparse.ArgumentTypeError):
        parse_variant("missing-parts")


def test_benchmark_cases_cover_bounded_tool_choices():
    assert [case.name for case in benchmark_cases()] == [
        "language",
        "phone_type",
        "boolean",
        "income_receivers",
        "income_no_one",
        "income_packet",
        "income_ss_clarification",
        "assets_presence",
        "income_correction",
    ]


def test_validate_tool_calls_checks_expected_name_and_arguments():
    case = benchmark_cases()[0]
    valid, message = validate_tool_calls(
        [
            {
                "name": "record_language",
                "arguments": '{"language":"English"}',
            }
        ],
        case,
    )
    assert valid is True
    assert message == "ok"

    valid, message = validate_tool_calls([], case)
    assert valid is False
    assert "expected one tool call" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("output_kind", ["tool", "text", "none"])
async def test_stream_latency_ignores_role_and_empty_tool_events(
    monkeypatch, output_kind
):
    clock = [0.0]
    monkeypatch.setattr(benchmark_phone_llm.time, "perf_counter", lambda: clock[0])
    events = [
        (0.05, {"role": "assistant"}),
        (0.10, {"tool_calls": [{"index": 0, "id": "call-1", "type": "function"}]}),
    ]
    if output_kind == "tool":
        events.extend(
            [
                (
                    0.20,
                    {
                        "tool_calls": [
                            {"index": 0, "function": {"name": "record_language"}}
                        ]
                    },
                ),
                (
                    0.25,
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": '{"language":"English"}'},
                            }
                        ]
                    },
                ),
            ]
        )
    elif output_kind == "text":
        events.append((0.20, {"content": "Hello"}))
    events.append((0.30, {}))

    async def create(**kwargs):
        async def stream():
            for at, delta in events:
                clock[0] = at
                yield ChatCompletionChunk(
                    id="test",
                    created=0,
                    model="test",
                    object="chat.completion.chunk",
                    choices=[{"index": 0, "delta": delta}],
                )

        return stream()

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    result = await benchmark_phone_llm.run_case(
        client,
        parse_variant("test|http://localhost/v1|test"),
        benchmark_cases()[0],
        disable_thinking=True,
    )

    assert result["ok"] is True
    assert result["first_chunk_ms"] == 50.0
    assert result["ttft_ms"] == (None if output_kind == "none" else 200.0)
    assert result["total_ms"] == 300.0
    if output_kind == "tool":
        assert result["valid_tool_call"] is True


def test_benchmark_prefers_provider_neutral_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "hosted-test-key")
    monkeypatch.setenv("OMLX_API_KEY", "local-test-key")
    monkeypatch.setattr(
        "sys.argv",
        ["benchmark_phone_llm.py", "--variant", "test|http://localhost/v1|test"],
    )

    assert benchmark_phone_llm.parse_args().api_key == "hosted-test-key"
