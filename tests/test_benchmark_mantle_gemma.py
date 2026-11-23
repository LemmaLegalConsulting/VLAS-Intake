import json
from argparse import Namespace

import httpx
import pytest

from scripts import benchmark_mantle_gemma as bench


def test_smoke_plan_matches_case_and_repeat_across_mantle_tiers(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv", ["bench", "--region", "us-east-1", "--smoke", "--dry-run"]
    )
    bench.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["request_count"] == 12
    assert plan["aws_region"] == "us-east-1"
    assert plan["model"] == "google.gemma-4-26b-a4b"
    assert set(plan["arms"]) == {"mantle-default", "mantle-priority", "mantle-flex"}
    default = plan["arms"]["mantle-default"]
    assert default["service_tier"] == "default"
    for tier in ("priority", "flex"):
        assert plan["arms"][f"mantle-{tier}"] == {**default, "service_tier": tier}

    fixtures = bench.selected_cases(True)
    assert {(case.language, bool(case.expected_tool)) for case in fixtures} == {
        ("en", True),
        ("en", False),
        ("es", True),
        ("es", False),
    }
    schedule = list(bench.schedule(fixtures, 2, 42))
    assert schedule == list(bench.schedule(fixtures, 2, 42))
    assert len(schedule) == 24
    for offset in range(0, len(schedule), 3):
        block = schedule[offset : offset + 3]
        assert (
            len({(case.language, case.name, repeat) for _, case, repeat in block}) == 1
        )
        assert {arm for arm, _, _ in block} == set(bench.model_arms())


def test_flex_only_plan(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["bench", "--tier", "flex", "--smoke", "--dry-run"])
    bench.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["request_count"] == 4
    assert set(plan["arms"]) == {"mantle-flex"}


@pytest.mark.asyncio
@pytest.mark.parametrize("tiers", [bench.SERVICE_TIERS, ("flex",)])
async def test_runner_with_mock_transport(tmp_path, monkeypatch, tiers):
    monkeypatch.setenv("OPENAI_PROJECT_ID", "ambient-project")
    monkeypatch.setenv("OPENAI_ORG_ID", "ambient-org")

    def transport(request):
        assert "OpenAI-Organization" not in request.headers
        assert request.url.host == "bedrock-mantle.us-east-1.api.aws"
        assert request.url.path == "/openai/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer aws-test"
        assert request.headers["OpenAI-Project"] == "aws-project"
        body = json.loads(request.content)
        assert body["model"] == "google.gemma-4-26b-a4b"
        assert "chat_template_kwargs" not in body
        tier = body["service_tier"]
        assert tier in tiers
        if tier == "priority":
            return httpx.Response(429, json={"error": {"message": "DO NOT LOG ME"}})
        chunk = {
            "service_tier": tier,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "Please clarify."},
                    "finish_reason": "stop",
                }
            ],
        }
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
        tiers=tiers,
        region="us-east-1",
        model="google.gemma-4-26b-a4b",
        seed=42,
        runs=1,
        max_tokens=200,
        timeout=2,
        output=tmp_path / "run.json",
    )
    report = await bench.evaluate(args, "aws-test", aws_project="aws-project")
    request_count = 4 * len(tiers)
    assert len(report["results"]) == request_count
    overall = {s["variant"]: s for s in report["summary"] if s["language"] == "all"}
    assert set(overall) == {f"mantle-{tier}" for tier in tiers}
    assert overall["mantle-flex"]["reported_tiers"] == {"flex": 4}
    assert overall["mantle-flex"]["passed"] == 2
    if "default" in tiers:
        assert overall["mantle-default"]["reported_tiers"] == {"default": 4}
        assert overall["mantle-default"]["passed"] == 2
        assert overall["mantle-default"]["completed_ttft_ms_samples"] == 4
        assert overall["mantle-priority"]["http_errors"] == {"429": 4}
        priority = report["priority_vs_default_requested_tiers"]
        assert priority["both_passed"] == 0
        assert priority["median_saved_ttft_ms"] is None
        flex = report["flex_vs_default_requested_tiers"]
        assert (
            flex["both_passed"]
            == flex["ttft_ms_samples"]
            == flex["total_ms_samples"]
            == 2
        )
        assert flex["median_saved_ttft_ms"] is not None
    else:
        assert not any(key.endswith("_vs_default_requested_tiers") for key in report)
    assert "DO NOT LOG ME" not in args.output.read_text()
    assert (
        len(args.output.with_suffix(".jsonl").read_text().splitlines()) == request_count
    )
