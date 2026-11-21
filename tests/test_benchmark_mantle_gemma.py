import json
from argparse import Namespace

import httpx
import pytest

from scripts import benchmark_mantle_gemma as bench


def test_smoke_plan_matches_case_and_repeat_across_arms(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv", ["bench", "--region", "us-east-1", "--smoke", "--dry-run"]
    )
    bench.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["request_count"] == 12
    assert plan["aws_region"] == "us-east-1"
    assert set(plan["arms"]) == {"cloudflare", "mantle-default", "mantle-priority"}
    default = plan["arms"]["mantle-default"]
    assert default["service_tier"] == "default"
    assert plan["arms"]["mantle-priority"] == {**default, "service_tier": "priority"}
    assert "service_tier" not in plan["arms"]["cloudflare"]

    fixtures = bench.selected_cases(True)
    assert {(case.language, bool(case.expected_tool)) for case in fixtures} == {
        ("en", True),
        ("en", False),
        ("es", True),
        ("es", False),
    }
    schedule = list(bench.schedule(fixtures, 2, 42))
    assert schedule == list(bench.schedule(fixtures, 2, 42))
    for offset in range(0, len(schedule), 3):
        block = schedule[offset : offset + 3]
        assert (
            len({(case.language, case.name, repeat) for _, case, repeat in block}) == 1
        )
        assert {arm for arm, _, _ in block} == set(bench.ARMS)


@pytest.mark.asyncio
async def test_live_runner_sends_tiers_and_records_results_with_mock_transport(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_PROJECT_ID", "ambient-project")
    monkeypatch.setenv("OPENAI_ORG_ID", "ambient-org")

    def transport(request):
        assert "OpenAI-Organization" not in request.headers
        body = json.loads(request.content)
        tier = body.get("service_tier")
        if tier:
            assert request.url.host == "bedrock-mantle.us-east-1.api.aws"
            assert request.url.path == "/openai/v1/chat/completions"
            assert body["model"] == "google.gemma-4-26b-a4b"
            assert request.headers["Authorization"] == "Bearer aws-test"
            assert request.headers["OpenAI-Project"] == "aws-project"
        else:
            assert request.url.host == "api.cloudflare.com"
            assert body["model"] == "@cf/google/gemma-4-26b-a4b-it"
            assert request.headers["Authorization"] == "Bearer cf-test"
            assert "OpenAI-Project" not in request.headers
        assert "chat_template_kwargs" not in body
        if tier == "priority":
            return httpx.Response(429, json={"error": {"message": "DO NOT LOG ME"}})
        chunk = {
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "Please clarify."},
                    "finish_reason": "stop",
                }
            ]
        }
        if tier:
            chunk["service_tier"] = tier
        return httpx.Response(
            200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        )

    monkeypatch.setattr(
        bench,
        "DefaultAsyncHttpxClient",
        lambda **_: httpx.AsyncClient(transport=httpx.MockTransport(transport)),
    )
    args = Namespace(
        smoke=True,
        region="us-east-1",
        seed=42,
        runs=1,
        max_tokens=200,
        timeout=2,
        output=tmp_path / "run.json",
    )
    report = await bench.evaluate(
        args, "aws-test", "cf-test", "a" * 32, aws_project="aws-project"
    )
    assert len(report["results"]) == 12
    overall = {s["variant"]: s for s in report["summary"] if s["language"] == "all"}
    assert overall["mantle-default"]["reported_tiers"] == {"default": 4}
    assert overall["mantle-default"]["passed"] == 2
    assert overall["mantle-default"]["completed_ttft_ms_samples"] == 4
    assert overall["mantle-priority"]["http_errors"] == {"429": 4}
    assert report["priority_vs_default_requested_tiers"]["both_passed"] == 0
    assert report["priority_vs_default_requested_tiers"]["median_saved_ttft_ms"] is None
    assert "DO NOT LOG ME" not in args.output.read_text()
    assert len(args.output.with_suffix(".jsonl").read_text().splitlines()) == 12
