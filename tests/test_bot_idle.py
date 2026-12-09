import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import EndFrame, TTSSpeakFrame

from intake_bot.bot import (
    AdaptiveIdleTimeout,
    AllLLMService,
    IdleRetryHandler,
    StateContextFlowManager,
    TranscriptHandler,
    _bedrock_mantle_base_url,
    _build_conversational_llm,
    open_case_classifier,
    schedule_flow_initialization,
)
from intake_bot.utils.node_prompts import NodePrompts


@pytest.mark.asyncio
async def test_schedule_flow_initialization_runs_outside_callback():
    initialized = asyncio.Event()

    async def initialize(node):
        initialized.set()

    flow_manager = SimpleNamespace(initialize=initialize)
    task = schedule_flow_initialization(
        flow_manager, {"id": "record_language"}, "test-call"
    )

    assert not task.done()
    await asyncio.wait_for(initialized.wait(), timeout=1.0)
    await task


@pytest.mark.asyncio
async def test_schedule_flow_initialization_waits_for_pipeline_start():
    initialized = asyncio.Event()
    pipeline_started = asyncio.Event()

    async def initialize(node):
        initialized.set()

    flow_manager = SimpleNamespace(
        initialize=initialize,
        _pipeline_ready_event=pipeline_started,
    )
    task = schedule_flow_initialization(
        flow_manager, {"id": "record_language"}, "test-call"
    )

    await asyncio.sleep(0)
    assert not initialized.is_set()
    pipeline_started.set()
    await asyncio.wait_for(initialized.wait(), timeout=1.0)
    await task


def test_conversational_llm_builds_bedrock_mantle_gemma_defaults(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-bedrock-key")

    llm = _build_conversational_llm()

    assert isinstance(llm, AllLLMService)
    assert llm._settings.model == "google.gemma-4-26b-a4b"
    assert llm._service_tier == "default"
    assert not llm._settings.extra
    assert llm._intake_chat_target is not None
    assert (
        llm._intake_chat_target.base_url
        == "https://bedrock-mantle.us-east-2.api.aws/openai/v1"
    )
    assert llm._intake_chat_target.service_tier == "default"
    assert llm._intake_chat_target.project == "default"
    assert llm._client.project == "default"


def test_conversational_llm_respects_region_model_and_service_tier_envvars(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-bedrock-key")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("BEDROCK_LLM_MODEL", "google.gemma-4-31b")
    monkeypatch.setenv("BEDROCK_SERVICE_TIER", "priority")
    monkeypatch.setenv("BEDROCK_PROJECT_ID", "vlas-prod-billing")

    llm = _build_conversational_llm()

    assert llm._settings.model == "google.gemma-4-31b"
    assert llm._service_tier == "priority"
    assert llm._intake_chat_target is not None
    assert (
        llm._intake_chat_target.base_url
        == "https://bedrock-mantle.us-west-2.api.aws/openai/v1"
    )
    assert llm._intake_chat_target.service_tier == "priority"
    assert llm._intake_chat_target.project == "vlas-prod-billing"
    assert llm._client.project == "vlas-prod-billing"


def test_bedrock_mantle_base_url_rejects_wrong_mantle_path(monkeypatch):
    monkeypatch.setenv(
        "BEDROCK_MANTLE_BASE_URL", "https://bedrock-mantle.us-east-1.api.aws/v1"
    )

    with pytest.raises(ValueError, match="/openai/v1"):
        _bedrock_mantle_base_url()


@pytest.mark.asyncio
async def test_open_case_classifier_inherits_mantle_target_and_service_tier(
    monkeypatch,
):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-bedrock-key")
    monkeypatch.setenv("BEDROCK_SERVICE_TIER", "priority")
    llm = _build_conversational_llm()

    async with open_case_classifier(llm) as classifier:
        assert classifier is not None
        assert classifier._chat._model == "google.gemma-4-26b-a4b"
        assert classifier._chat._service_tier == "priority"


def test_idle_retry_handler_progresses_through_prompts():
    handler = IdleRetryHandler()
    prompts = NodePrompts()

    first = handler.next_frames("English")
    second = handler.next_frames("English")
    third = handler.next_frames("English")

    assert len(first) == 1
    assert isinstance(first[0], TTSSpeakFrame)
    assert first[0].text == prompts.get_spoken_prompt("idle_retry_first", "English")

    assert len(second) == 1
    assert isinstance(second[0], TTSSpeakFrame)
    assert second[0].text == prompts.get_spoken_prompt("idle_retry_second", "English")

    assert len(third) == 2
    assert isinstance(third[0], TTSSpeakFrame)
    assert third[0].text == prompts.get_spoken_prompt("idle_retry_goodbye", "English")
    assert isinstance(third[1], EndFrame)


def test_idle_retry_handler_reset_restarts_sequence():
    handler = IdleRetryHandler()
    prompts = NodePrompts()

    handler.next_frames("English")
    handler.reset()

    frames = handler.next_frames("English")

    assert len(frames) == 1
    assert isinstance(frames[0], TTSSpeakFrame)
    assert frames[0].text == prompts.get_spoken_prompt("idle_retry_first", "English")


def test_idle_retry_handler_uses_spanish_goodbye():
    handler = IdleRetryHandler()
    prompts = NodePrompts()

    handler.next_frames("Spanish")
    handler.next_frames("Spanish")
    frames = handler.next_frames("Spanish")

    assert len(frames) == 2
    assert isinstance(frames[0], TTSSpeakFrame)
    assert frames[0].text == prompts.get_spoken_prompt("idle_retry_goodbye", "Spanish")
    assert isinstance(frames[1], EndFrame)


def test_adaptive_idle_timeout_keeps_base_for_short_turns():
    policy = AdaptiveIdleTimeout(
        base_timeout_secs=15.0,
        max_timeout_secs=25.0,
        words_per_extra_second=12.0,
    )

    assert policy.timeout_for_content("Yes.") == 15.0


def test_adaptive_idle_timeout_extends_for_long_turns():
    policy = AdaptiveIdleTimeout(
        base_timeout_secs=15.0,
        max_timeout_secs=25.0,
        words_per_extra_second=12.0,
    )

    long_prompt = " ".join(["word"] * 60)

    assert policy.timeout_for_content(long_prompt) == 20.0


def test_adaptive_idle_timeout_respects_maximum():
    policy = AdaptiveIdleTimeout(
        base_timeout_secs=15.0,
        max_timeout_secs=25.0,
        words_per_extra_second=12.0,
    )

    very_long_prompt = " ".join(["word"] * 240)

    assert policy.timeout_for_content(very_long_prompt) == 25.0


@pytest.mark.asyncio
async def test_transcript_handler_ignores_blank_assistant_turn():
    handler = TranscriptHandler()
    handler.save_transcript_message = AsyncMock()

    await handler.on_assistant_transcript(
        None,
        SimpleNamespace(content="   ", timestamp="2026-05-20T22:10:00.000+00:00"),
    )

    handler.save_transcript_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_state_context_actions_run_after_context_update(monkeypatch):
    events = []
    flow_manager = object.__new__(StateContextFlowManager)
    flow_manager._initialized = True
    flow_manager.readback_turns = SimpleNamespace(reset=lambda: None)
    flow_manager._state = {}
    flow_manager._llm = SimpleNamespace()

    async def base_set_node(_self, _node_id, node_config, *, via=None):
        events.append(("context", node_config["pre_actions"], via))

    async def execute_actions(*, pre_actions=None, post_actions=None):
        events.append(("actions", pre_actions, post_actions))

    monkeypatch.setattr("pipecat.flows.manager.FlowManager._set_node", base_set_node)
    flow_manager._register_action_from_config = lambda action: None
    flow_manager._execute_actions = execute_actions
    action = {"type": "function", "handler": object()}

    await flow_manager.set_node_from_config(
        {"pre_actions": [action], "post_context_actions": [action]}
    )

    assert events == [("context", [], None), ("actions", [action], None)]


def test_state_context_flow_manager_builds_all_llm_context_message():
    flow_manager = object.__new__(StateContextFlowManager)
    flow_manager._state = {
        "call_id": "abc123",
        "tts_voice": "flux-alexis-en",
        "language": {"language": "English"},
        "domestic_violence": {"is_experiencing": False},
        "case_type": {
            "case_description": "Eviction notice",
            "legal_problem_code": "63 Private Landlord/Tenant",
        },
        "_internal": {"skip": True},
    }

    message = flow_manager._build_state_context_message()

    assert message is not None
    assert message["role"] == "developer"
    assert "Confirmed intake facts and current draft." in message["content"]

    payload = json.loads(message["content"].splitlines()[-1])
    assert payload["language"] == {"language": "English"}
    assert payload["domestic_violence"] == {"is_experiencing": False}
    assert payload["case_type"] == {"case_description": "Eviction notice"}
    assert "call_id" not in payload
    assert "tts_voice" not in payload


@pytest.mark.parametrize(
    ("raw_phone", "expected_present"),
    [
        ("", False),
        ("anonymous", False),
        ("8665345243", True),
        ("+14345550126", True),
    ],
)
def test_state_context_message_filters_invalid_scalar_phone(
    raw_phone, expected_present
):
    flow_manager = object.__new__(StateContextFlowManager)
    flow_manager._state = {"phone": raw_phone}

    message = flow_manager._build_state_context_message()

    assert message is not None
    payload = json.loads(message["content"].splitlines()[-1])
    assert ("phone" in payload) is expected_present
