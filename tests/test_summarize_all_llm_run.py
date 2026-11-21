import json

from scripts.summarize_all_llm_run import summarize_run


def test_summary_counts_requests_and_rejections_not_repeated_conversation_history(
    tmp_path,
):
    metadata = {
        "event": "end",
        "request_id": "r1",
        "call_id": "text-test-demo-123",
        "status": "complete",
    }
    (tmp_path / "run.log").write_text(
        "2026-11-14 12:00:00.000 | INFO | request - Conversational LLM request: call_id=text-test-demo-123 model=gemma\n"
        "2026-11-14 12:00:01.000 | INFO | response - llm_response_metadata "
        + json.dumps(metadata)
        + "\n"
        "2026-11-14 12:00:01.001 | WARNING | tool - AllLLM tool rejection: invalid arguments\n"
        "2026-11-14 12:00:01.002 | DEBUG | context - Generating response with history: AllLLM tool rejection: invalid arguments\n"
        "PASS demo (3 turns)\n"
    )
    (tmp_path / "results.json").write_text(
        json.dumps(
            {"text-test-demo-123": {"script": "demo", "passed": True, "mismatches": []}}
        )
    )
    report = summarize_run(tmp_path)
    assert report["model_requests"] == 1
    assert report["explicit_tool_rejections"] == 1
    assert report["scored_passes"] == 1
    assert report["request_latency_seconds"]["median"] == 1.0
