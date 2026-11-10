import json
from pathlib import Path

import httpx2 as httpx
import pytest

from scripts import benchmark_cloudflare_llm as cloud
from scripts import benchmark_local_gemma as local
from scripts.cloudflare_eval_cases import cases


def test_local_requests_match_cloudflare_except_model():
    args = local.parse_args(["--dry-run"])
    plan = local.make_plan(args)
    assert plan["request_count"] == 78
    assert (
        plan["fixtures_sha256"]
        == cloud.make_plan(cloud.parse_args([]))["fixtures_sha256"]
    )
    for case in cases():
        hosted = cloud.request_for(cloud.Variant("gemma-4", "off"), case, 2048)
        request = local.request_for(local.LocalVariant(local.MODEL, "off"), case, 2048)
        assert request.pop("model") == "gemma-4-26b-a4b-it-6bit"
        hosted.pop("model")
        assert request == hosted
    assert plan["thinking_control"]["value"] is False
    assert "cf_schema" not in plan["thinking_control"]["verification"]


@pytest.mark.parametrize(
    "url",
    [
        "https://api.cloudflare.com/v1",
        "http://0.0.0.0:8000/v1",
        "http://user:secret@localhost:8000/v1",
        "http://localhost:8000/v1?token=secret",
        "http://localhost:8000/v1#secret",
        "file:///v1",
        "http://localhost:8000/other",
    ],
)
def test_reject_nonlocal_or_secret_bearing_urls(url):
    with pytest.raises(SystemExit):
        local.parse_args(["--base-url", url])


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:8000/v1", "http://localhost:8000/v1/", "http://[::1]:8000/v1"],
)
def test_loopback_urls(url):
    assert local.parse_args(["--base-url", url]).base_url == url.rstrip("/")


@pytest.mark.asyncio
@pytest.mark.parametrize("listed", [True, False])
async def test_local_evaluation_preserves_scoring_and_artifacts(
    tmp_path, monkeypatch, listed
):
    requests = []

    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {
                            "id": local.MODEL if listed else "other-model",
                            "object": "model",
                            "created": 0,
                            "owned_by": "test",
                        }
                    ],
                },
            )
        body = json.loads(request.content)
        requests.append(body)
        assert body["model"] == local.MODEL
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["temperature"] == 0
        language = (
            "Spanish"
            if "Speak Spanish" in body["messages"][0]["content"]
            else "English"
        )
        # Only the language case succeeds; independent known numerator = 3/39.
        chunk = {
            "id": "test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": local.MODEL,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {
                                    "name": "record_language",
                                    "arguments": json.dumps({"language": language}),
                                },
                            }
                        ]
                    },
                }
            ],
        }
        return httpx.Response(
            200,
            text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    original = local.DefaultAsyncHttpxClient

    def client(**kwargs):
        assert kwargs["trust_env"] is False
        assert kwargs["follow_redirects"] is False
        return original(**kwargs, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(local, "DefaultAsyncHttpxClient", client)
    args = local.parse_args(["--output", str(tmp_path / "local.json")])
    if not listed:
        with pytest.raises(ValueError, match="not listed"):
            await local.evaluate(args, "secret-test-key")
        assert not requests
        assert not args.output.exists()
        return
    report = await local.evaluate(args, "secret-test-key")
    assert len(requests) == 78
    assert report["model_list_verified"]
    assert [s["passed"] for s in report["summary"]] == [3, 3]
    assert [s["runs"] for s in report["summary"]] == [39, 39]
    assert len(args.output.with_suffix(".jsonl").read_text().splitlines()) == 78
    assert "secret-test-key" not in args.output.read_text()
    assert json.loads(args.output.read_text())["summary"] == report["summary"]
    with pytest.raises(ValueError, match="already exists"):
        await local.evaluate(args, "secret-test-key")


@pytest.mark.parametrize("cli_override", [False, True])
def test_main_reads_only_local_credentials_without_displaying_them(
    monkeypatch, capsys, cli_override
):
    loads = []
    monkeypatch.delenv("OMLX_BASE_URL", raising=False)
    monkeypatch.delenv("OMLX_MODEL", raising=False)

    def load(**kwargs):
        loads.append(kwargs)
        monkeypatch.setenv("OMLX_BASE_URL", "http://localhost:9999/v1")
        monkeypatch.setenv("OMLX_MODEL", "gemma-test-6bit")

    monkeypatch.setattr(local.dotenv, "load_dotenv", load)
    monkeypatch.setenv("OMLX_API_KEY", "local-secret")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "hosted-secret")
    argv = ["local_gemma"]
    if cli_override:
        argv += ["--base-url", "http://127.0.0.1:8888/v1", "--model", local.MODEL]
    monkeypatch.setattr("sys.argv", argv)
    observed = []

    async def evaluate(args, key):
        observed.append((args.base_url, args.model, key))
        return {"summary": []}

    monkeypatch.setattr(local, "evaluate", evaluate)
    local.main()
    expected = (
        ("http://127.0.0.1:8888/v1", local.MODEL, "local-secret")
        if cli_override
        else ("http://localhost:9999/v1", "gemma-test-6bit", "local-secret")
    )
    assert observed == [expected]
    assert loads == [
        {
            "dotenv_path": Path(local.__file__).resolve().parents[1] / ".env",
            "override": False,
        }
    ]
    assert "secret" not in capsys.readouterr().out


def test_dry_run_never_loads_credentials(monkeypatch, capsys):
    monkeypatch.setattr(
        local.dotenv, "load_dotenv", lambda **kwargs: pytest.fail("dry run read dotenv")
    )
    monkeypatch.setattr("sys.argv", ["local_gemma", "--dry-run"])
    local.main()
    assert json.loads(capsys.readouterr().out)["request_count"] == 78
