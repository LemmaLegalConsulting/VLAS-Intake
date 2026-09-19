import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import EndFrame, TTSSpeakFrame

from intake_bot.bot import (
    AdaptiveIdleTimeout,
    IdleRetryHandler,
    PhoneLLMService,
    StateContextFlowManager,
    TranscriptHandler,
    _build_conversational_llm,
    _build_openai_compatible_settings,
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


def test_conversational_llm_provider_selects_phone_llm(monkeypatch):
    monkeypatch.setenv("CONVERSATIONAL_LLM_PROVIDER", "phonellm")
    monkeypatch.setenv("OMLX_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("OMLX_MODEL", "test-phone-model")

    llm = _build_conversational_llm()

    assert isinstance(llm, PhoneLLMService)
    assert llm._settings.model == "test-phone-model"


def test_conversational_llm_provider_selects_azure(monkeypatch):
    from pipecat.services.azure.llm import AzureLLMService

    monkeypatch.setenv("CONVERSATIONAL_LLM_PROVIDER", "azure")
    monkeypatch.setenv("AZURE_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_LLM_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_LLM_MODEL", "gpt-4.1")

    llm = _build_conversational_llm()

    assert isinstance(llm, AzureLLMService)


def test_openai_compatible_settings_put_chat_template_args_in_extra_body():
    settings = _build_openai_compatible_settings()

    assert settings.extra == {
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
    }


def test_openai_compatible_settings_can_omit_chat_template_args(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_DISABLE_THINKING", "false")

    settings = _build_openai_compatible_settings()

    assert not settings.extra


def test_openai_compatible_settings_prefer_neutral_env_aliases(monkeypatch):
    monkeypatch.setenv("OMLX_MODEL", "omlx-model")
    monkeypatch.setenv("OPENAI_COMPATIBLE_MODEL", "other-stack-model")

    assert _build_openai_compatible_settings().model == "other-stack-model"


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

    async def base_set_node(_self, _node_id, node_config):
        events.append(("context", node_config["pre_actions"]))

    async def execute_actions(*, pre_actions=None, post_actions=None):
        events.append(("actions", pre_actions, post_actions))

    monkeypatch.setattr("pipecat.flows.manager.FlowManager._set_node", base_set_node)
    flow_manager._register_action_from_config = lambda action: None
    flow_manager._execute_actions = execute_actions
    action = {"type": "function", "handler": object()}

    await flow_manager.set_node_from_config(
        {"pre_actions": [action], "post_context_actions": [action]}
    )

    assert events == [("context", []), ("actions", [action], None)]


@pytest.mark.asyncio
async def test_phone_prompt_profile_compacts_role_and_task_messages(monkeypatch):
    captured = {}
    flow_manager = object.__new__(StateContextFlowManager)
    flow_manager._llm_prompt_profile = "phone_llm"
    flow_manager._phone_llm_role_message = "compact role"
    flow_manager._llm = SimpleNamespace()
    flow_manager._flow_context_ready_event = asyncio.Event()
    flow_manager._current_node = None
    flow_manager._state = {}
    flow_manager._context_strategy = SimpleNamespace(strategy=None)
    flow_manager._flow_context_ready_event.clear()

    async def base_update(
        _self, role_message, role_messages, task_messages, functions, strategy
    ):
        captured.update(
            role_message=role_message,
            role_messages=role_messages,
            task_messages=task_messages,
            functions=functions,
            strategy=strategy,
        )

    monkeypatch.setattr(
        "pipecat.flows.manager.FlowManager._update_llm_context", base_update
    )

    await flow_manager._update_llm_context(
        "long GPT role",
        None,
        [{"role": "system", "content": "step instructions"}],
        SimpleNamespace(standard_tools=[SimpleNamespace(name="record_language")]),
    )

    assert captured["role_message"] == "compact role"
    assert captured["task_messages"] == [
        {"role": "user", "content": "step instructions"}
    ]
    assert flow_manager._flow_context_ready_event.is_set()
    assert flow_manager._phone_llm_active_tool_names == frozenset({"record_language"})
    assert flow_manager._llm._phone_llm_active_tool_names == frozenset(
        {"record_language"}
    )


def test_state_context_flow_manager_builds_trimmed_state_message():
    flow_manager = object.__new__(StateContextFlowManager)
    flow_manager._state = {
        "call_id": "abc123",
        "tts_voice": "aura-2-mars-en",
        "language": {"language": "English"},
        "domestic_violence": {"is_experiencing": False},
        "income": {"monthly_amount": 0, "listing": {}, "notes": ""},
        "assets": {"listing": [], "receives_benefits": False},
        "_internal": {"skip": True},
    }

    message = flow_manager._build_state_context_message()

    assert message is not None
    assert message["role"] == "developer"
    assert "Caller data collected so far." in message["content"]

    payload = json.loads(message["content"].splitlines()[-1])
    assert payload == {
        "language": {"language": "English"},
        "domestic_violence": {"is_experiencing": False},
        "income": {"monthly_amount": 0},
        "assets": {"receives_benefits": False},
    }
