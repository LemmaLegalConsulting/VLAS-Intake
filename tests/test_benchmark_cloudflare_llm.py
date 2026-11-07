import json

import httpx
import pytest
from dotenv.main import load_dotenv
from openai import AsyncOpenAI

from scripts import benchmark_cloudflare_llm as evaluation
from scripts.cloudflare_eval_cases import cases


@pytest.mark.parametrize("source", ["dotenv", "shell", "cli"])
def test_main_loads_project_dotenv_without_overriding_shell_or_cli(
    tmp_path, monkeypatch, source
):
    # Only this synthetic file is read, never the real project .env.
    (tmp_path / ".env").write_text(
        "CLOUDFLARE_ACCOUNT_ID=file-account\nCLOUDFLARE_API_TOKEN=file-token\n"
    )
    monkeypatch.setattr(
        evaluation,
        "__file__",
        str(tmp_path / "scripts" / "benchmark_cloudflare_llm.py"),
    )
    monkeypatch.setattr(evaluation.dotenv, "load_dotenv", load_dotenv)
    monkeypatch.setattr(evaluation.os, "environ", evaluation.os.environ.copy())
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    expected_account, expected_token = "file-account", "file-token"
    argv = ["benchmark_cloudflare_llm"]
    if source in ("shell", "cli"):
        monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "shell-account")
        monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "shell-token")
        expected_account, expected_token = "shell-account", "shell-token"
    if source == "cli":
        argv.extend(["--account-id", "cli-account"])
        expected_account = "cli-account"
    monkeypatch.setattr("sys.argv", argv)
    observed = []

    async def evaluate(args, api_key):
        observed.append((args.account_id, api_key))
        return {"summary": []}

    monkeypatch.setattr(evaluation, "evaluate", evaluate)
    evaluation.main()
    assert observed == [(expected_account, expected_token)]


def test_dry_run_does_not_load_dotenv(monkeypatch, capsys):
    def unexpected_load(**kwargs):
        pytest.fail("dry-run must not read any .env file")

    monkeypatch.setattr(evaluation.dotenv, "load_dotenv", unexpected_load)
    monkeypatch.setattr("sys.argv", ["benchmark_cloudflare_llm", "--dry-run"])
    evaluation.main()
    assert json.loads(capsys.readouterr().out)["request_count"] == 273


def fixture(name="language", language="en"):
    return next(c for c in cases() if c.name == name and c.language == language)


def test_default_matrix_and_full_thinking_sweep():
    quick = evaluation.make_plan(evaluation.parse_args(["--dry-run"]))
    assert [v["name"] for v in quick["variants"]] == [
        "gpt-oss-20b:low",
        "gpt-oss-120b:low",
        "gemma-4:off",
        "phonellm:off",
    ]
    assert quick["request_count"] == 273
    assert quick["skipped"] == [
        {"variant": "phonellm:off", "language": "es", "reason": "English-only baseline"}
    ]
    full = evaluation.make_plan(evaluation.parse_args(["--profile", "full"]))
    assert len(full["variants"]) == 9
    assert full["request_count"] == 663
    assert len(full["fixtures_sha256"]) == 64


@pytest.mark.parametrize(
    "arguments",
    [
        ["--thinking", "gpt-oss-20b=off"],
        ["--thinking", "gemma-4=low"],
        ["--thinking", "phonellm="],
        ["--thinking", "phonellm=off,off"],
        ["--thinking", "gemma-4=off", "--thinking", "gemma-4=on"],
        ["--model", "phonellm", "--thinking", "gemma-4=off"],
        ["--model", "phonellm", "--languages", "es"],
        ["--runs", "0"],
        ["--max-tokens", "0"],
        ["--timeout", "nan"],
        ["--english-weight", "1.1"],
        ["--output", "report.jsonl"],
    ],
)
def test_invalid_configuration_fails_before_inference(arguments):
    with pytest.raises(SystemExit):
        evaluation.parse_args(arguments)


def test_overrides_replace_profile_levels_and_preserve_order():
    args = evaluation.parse_args(
        [
            "--profile",
            "full",
            "--model",
            "gpt-oss-120b",
            "--model",
            "gemma-4",
            "--thinking",
            "gpt-oss-120b=high,low",
            "--thinking",
            "gemma-4=off",
        ]
    )
    assert [v.name for v in args.variants] == [
        "gpt-oss-120b:high",
        "gpt-oss-120b:low",
        "gemma-4:off",
    ]


def test_fixtures_are_paired_and_spanish_uses_canonical_arguments():
    english = {c.name: c for c in cases() if c.language == "en"}
    spanish = {c.name: c for c in cases() if c.language == "es"}
    assert english.keys() == spanish.keys()
    assert len(english) == 13
    assert "Gano mil doscientos" in spanish["income_packet"].messages[-1]["content"]
    assert spanish["income_packet"].expected_arguments == {
        "category": "Employment",
        "amount": 1200,
        "period": "monthly",
        "recipient_name": "Victoria Lynn Rodriguez",
    }
    assert spanish["language"].expected_arguments == {"language": "Spanish"}
    assert spanish["citizenship_unrelated"].expected_tool is None
    assert english["income_packet"].tools == spanish["income_packet"].tools


@pytest.mark.parametrize(
    "arguments",
    [
        '{"is_experiencing":true}',
        '{"is_experiencing":"false"}',
        '{"is_experiencing":0}',
        "{}",
        "[]",
        "null",
        "broken",
        '{"is_experiencing":false,"extra":1}',
    ],
)
def test_wrong_values_types_and_extra_arguments_fail(arguments):
    passed, _ = evaluation.score(
        fixture("domestic_violence"),
        [{"name": "record_domestic_violence", "arguments": arguments}],
        "",
    )
    assert not passed


def test_exact_values_and_unordered_receiver_lists():
    assert evaluation.score(
        fixture("domestic_violence"),
        [
            {
                "name": "record_domestic_violence",
                "arguments": '{"is_experiencing":false}',
            }
        ],
        "",
    )[0]
    case = fixture("income_receivers")
    assert evaluation.score(
        case,
        [
            {
                "name": "record_income_who_receives",
                "arguments": '{"receivers":["Michael","Victoria Lynn Rodriguez"],"no_one_receives":false}',
            }
        ],
        "",
    )[0]
    assert not evaluation.score(
        case,
        [
            {
                "name": "record_income_who_receives",
                "arguments": '{"receivers":[1,"Michael"],"no_one_receives":false}',
            }
        ],
        "",
    )[0]
    assert evaluation.score(fixture("missing_amount"), [], "¿Cuánto gana?")[0]
    assert not evaluation.score(fixture("missing_amount"), [], "")[0]


def sse_response(deltas, finish_reason="tool_calls"):
    chunks = []
    for delta in deltas:
        chunks.append(
            {
                "id": "test",
                "created": 0,
                "model": "test",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        )
    chunks.append(
        {
            "id": "test",
            "created": 0,
            "model": "test",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
                "completion_tokens_details": {"reasoning_tokens": 30},
            },
        }
    )
    return (
        "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        + "data: [DONE]\n\n"
    )


def language_deltas():
    return [
        {"role": "assistant"},
        {"reasoning_content": "reasoning event, not a speakable token"},
        {"tool_calls": [{"index": 0, "id": "call-1", "type": "function"}]},
        {"tool_calls": [{"index": 0, "function": {"name": "record_"}}]},
        {
            "tool_calls": [
                {
                    "index": 0,
                    "function": {"name": "language", "arguments": '{"language":'},
                }
            ]
        },
        {"tool_calls": [{"index": 0, "function": {"arguments": '"English"}'}}]},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,thinking,transport,field",
    [
        ("gpt-oss-20b", "low", "system", None),
        ("gpt-oss-120b", "high", "reasoning_effort", "high"),
        ("gemma-4", "off", "system", False),
        ("gemma-4", "on", "system", True),
        ("phonellm", "off", "system", False),
    ],
)
async def test_sdk_sends_model_specific_thinking_controls(
    model, thinking, transport, field
):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            text=sse_response(language_deltas()),
            headers={"content-type": "text/event-stream"},
        )

    async with AsyncOpenAI(
        api_key="test-token",
        base_url="https://test.invalid/ai/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_retries=0,
    ) as client:
        result = await evaluation.run_case(
            client, evaluation.Variant(model, thinking, transport), fixture(), 2048
        )
    request = requests[0]
    assert request["model"] == evaluation.MODELS[model]
    if model.startswith("gpt-oss"):
        assert "chat_template_kwargs" not in request
        if transport == "system":
            assert request["messages"][0]["content"].startswith("Reasoning: low\n\n")
            assert "reasoning_effort" not in request
        else:
            assert request["reasoning_effort"] == field
            assert not request["messages"][0]["content"].startswith("Reasoning:")
        assert "unverified" in result["thinking_control"]["verification"]
    else:
        assert request["chat_template_kwargs"] == {"enable_thinking": field}
        assert "reasoning_effort" not in request
    assert result["passed"]
    assert result["tool_calls"] == [
        {"name": "record_language", "arguments": '{"language":"English"}'}
    ]
    assert result["reasoning_tokens"] == 30
    assert result["finish_reason"] == "tool_calls"
    assert "test-token" not in json.dumps(result)


@pytest.mark.asyncio
async def test_latency_ignores_roles_ids_and_reasoning(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(evaluation.time, "perf_counter", lambda: clock[0])
    data = sse_response(language_deltas()).split("\n\n")

    class TimedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for index, chunk in enumerate(data):
                clock[0] = (index + 1) / 10
                yield (chunk + "\n\n").encode()

    async with AsyncOpenAI(
        api_key="test",
        base_url="https://test.invalid",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    stream=TimedStream(),
                    headers={"content-type": "text/event-stream"},
                )
            )
        ),
    ) as client:
        result = await evaluation.run_case(
            client, evaluation.Variant("gpt-oss-20b", "low"), fixture(), 2048
        )
    assert result["first_chunk_ms"] == 100
    assert result["ttft_ms"] == 400
    assert result["first_text_ms"] is None
    assert result["passed"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        "truncated",
        "http",
        "empty",
        "timeout",
        "unfinished_tool",
        "unfinished_clarification",
        "content_filter",
    ],
)
async def test_failed_attempts_are_recorded_without_secret_bodies(failure):
    case = (
        fixture("missing_amount")
        if failure == "unfinished_clarification"
        else fixture()
    )

    async def handler(request):
        if failure == "http":
            return httpx.Response(400, json={"error": {"message": "secret-test-token"}})
        if failure == "timeout":
            import asyncio

            await asyncio.sleep(1)
        deltas = [] if failure == "empty" else language_deltas()
        if failure == "unfinished_clarification":
            deltas = [{"content": "How much"}]
        finish_reason = {
            "truncated": "length",
            "unfinished_tool": None,
            "unfinished_clarification": None,
            "content_filter": "content_filter",
        }.get(failure, "stop")
        return httpx.Response(
            200,
            text=sse_response(deltas, finish_reason),
            headers={"content-type": "text/event-stream"},
        )

    async with AsyncOpenAI(
        api_key="test",
        base_url="https://test.invalid",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ) as client:
        result = await evaluation.run_case(
            client, evaluation.Variant("gemma-4", "off"), case, 2048, timeout=0.02
        )
    assert not result["passed"]
    assert "secret-test-token" not in json.dumps(result)
    if failure == "http":
        assert result["error"] == "BadRequestError"
        assert result["http_status"] == 400
    if failure == "timeout":
        assert result["error"] == "TimeoutError"
    if failure == "truncated":
        assert result["truncated"]
    if failure in ("unfinished_tool", "unfinished_clarification", "content_filter"):
        assert result["ok"]
        assert not result["successful_termination"]
        assert "unsuccessful termination" in result["validation"]
    summary = evaluation.summarize([result])[0]
    assert summary["pass_rate"] == 0
    assert summary["valid_p50_total_ms"] is None


@pytest.mark.asyncio
async def test_evaluation_writes_auditable_report_and_matched_routing_policies(
    tmp_path, monkeypatch
):
    def handler(request):
        body = json.loads(request.content)
        # Only language cases succeed: known, independent numerator = 1/13 per language.
        language = (
            "Spanish"
            if "Speak Spanish" in body["messages"][0]["content"]
            else "English"
        )
        deltas = [
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "function": {
                            "name": "record_language",
                            "arguments": json.dumps({"language": language}),
                        },
                    }
                ]
            }
        ]
        return httpx.Response(
            200,
            text=sse_response(deltas),
            headers={"content-type": "text/event-stream"},
        )

    def make_client(**kwargs):
        assert kwargs["max_retries"] == 0
        return AsyncOpenAI(
            **kwargs,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )

    monkeypatch.setattr(evaluation, "AsyncOpenAI", make_client)
    args = evaluation.parse_args(
        [
            "--model",
            "gemma-4",
            "--model",
            "phonellm",
            "--runs",
            "1",
            "--account-id",
            "test-account",
            "--output",
            str(tmp_path / "report.json"),
        ]
    )
    report = await evaluation.evaluate(args, "secret-token")
    assert len(report["results"]) == 39
    assert report["request_count"] == 39
    assert len(report["routing_comparison"]) == 2
    assert {r["policy"] for r in report["routing_comparison"]} == {
        "shared_model",
        "separate_models",
    }
    assert all(r["pass_rate"] == 0.0769 for r in report["summary"])
    assert report["results"][0]["sequence"] == 1
    assert len(args.output.with_suffix(".jsonl").read_text().splitlines()) == 39
    assert "secret-token" not in args.output.read_text()
    assert json.loads(args.output.read_text())["schema_version"] == 1
    with pytest.raises(ValueError, match="already exists"):
        await evaluation.evaluate(args, "secret-token")
    # An interrupted language arm must not enter policy comparison.
    partial = report["results"][:-1]
    dropped = report["results"][-1]
    policies = evaluation.routing_comparison(partial, args.variants, 0.5)
    assert all(
        dropped["variant"]
        != policy["english" if dropped["language"] == "en" else "spanish"]
        for policy in policies
    )
