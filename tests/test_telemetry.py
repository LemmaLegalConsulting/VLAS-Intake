import json

import pytest

from intake_bot.models.intake_flow_result import (
    IntakeFlowResult,
    LanguageResult,
    Status,
)
from intake_bot.nodes.utils import convert_and_log_result
from intake_bot.telemetry import TelemetryRecorder, get_telemetry


class _FakeFlowManager:
    def __init__(self, telemetry: TelemetryRecorder | None = None):
        self.state: dict = {}
        if telemetry is not None:
            self._telemetry = telemetry


def test_recorder_tracks_steps_validations_repairs_and_fallbacks():
    recorder = TelemetryRecorder(call_id="call-1")

    recorder.record_step("record_language")
    recorder.record_step("record_phone_number")
    recorder.record_step("record_phone_number")
    recorder.record_validation("phone", True)
    recorder.record_validation("phone", False)
    recorder.record_repair("phone")
    recorder.record_fallback("referral")

    snapshot = recorder.snapshot()

    assert snapshot["call_id"] == "call-1"
    assert snapshot["steps"] == {"record_language": 1, "record_phone_number": 2}
    assert snapshot["validations"] == {"phone:success": 1, "phone:error": 1}
    assert snapshot["repairs"] == {"phone": 1}
    assert snapshot["fallbacks"] == {"referral": 1}
    assert snapshot["last_step"] == "record_phone_number"
    assert snapshot["completed"] is False


def test_recorder_completion_requires_terminal_step():
    recorder = TelemetryRecorder()

    recorder.record_step("record_address")
    assert recorder.record_completion() is False

    recorder.record_step("complete_intake")
    assert recorder.record_completion() is True
    assert recorder.snapshot()["completed"] is True


def test_recorder_turn_latency_summary():
    recorder = TelemetryRecorder()

    recorder.record_turn_latency(1.23456)
    recorder.record_turn_latency(2.0)

    summary = recorder.snapshot()["turn_latency_seconds"]
    assert summary == {"count": 2, "mean": 1.618, "max": 2.0}


def test_recorder_logs_json_without_transcript_content(monkeypatch):
    captured: list[str] = []

    def fake_info(message, payload):
        captured.append(payload)

    monkeypatch.setattr("intake_bot.telemetry.logger.info", fake_info)
    recorder = TelemetryRecorder(call_id="call-2")

    recorder.record_validation("income", False)

    logged = json.loads(captured[0])
    assert logged["event"] == "validation"
    assert logged["subject"] == "income"
    assert logged["outcome"] == "error"
    assert "transcript" not in logged
    assert "text" not in logged


@pytest.mark.asyncio
async def test_convert_and_log_result_records_validation_and_repair():
    recorder = TelemetryRecorder(call_id="call-3")
    flow_manager = _FakeFlowManager(recorder)

    async def success_handler(flow_manager):
        return LanguageResult(status=Status.SUCCESS, language="English"), None

    wrapped_success = convert_and_log_result("language")(success_handler)
    await wrapped_success(flow_manager)
    assert recorder.snapshot()["validations"]["language:success"] == 1

    async def failure_handler(flow_manager):
        return IntakeFlowResult(status=Status.ERROR, error="bad"), None

    wrapped_failure = convert_and_log_result("phone")(failure_handler)
    result, _ = await wrapped_failure(flow_manager)
    snapshot = recorder.snapshot()
    assert result["status"] == Status.ERROR
    assert snapshot["validations"]["phone:error"] == 1
    assert snapshot["repairs"] == {"phone": 1}


def test_get_telemetry_ignores_other_attributes():
    flow_manager = _FakeFlowManager()

    assert get_telemetry(flow_manager) is None
    flow_manager._telemetry = "not-a-recorder"
    assert get_telemetry(flow_manager) is None


def test_recorder_records_extraction_sources():
    recorder = TelemetryRecorder()

    recorder.record_extraction("deterministic", "record_language")
    recorder.record_extraction("model")

    snapshot = recorder.snapshot()
    assert snapshot["extractions"] == {
        "deterministic:record_language": 1,
        "model": 1,
    }
