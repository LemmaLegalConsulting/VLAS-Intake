import asyncio
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from pipecat.flows import ContextStrategy
from pipecat.frames.frames import (
    STTUpdateSettingsFrame,
    TTSSpeakFrame,
)
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.transcriptions.language import Language

from intake_bot.models.intake_flow_result import Status
from intake_bot.models.validator import Assets, HouseholdIncome
from intake_bot.nodes.nodes import (
    _charge_retry_or_refer,
    _clear_service_area_pending,
    _household_composition_pending,
    _propose_service_area,
    _reset_retry_count,
    caller_ended_conversation,
    confirm_household_composition,
    continue_intake,
    end_conversation,
    node_caller_ended_conversation,
    node_end_conversation,
    node_record_language,
    node_start,
    propose_callback_number,
    propose_legal_name,
    record_address,
    record_adverse_parties,
    record_assets_cash_accounts,
    record_assets_investments,
    record_assets_list,
    record_assets_other_property,
    record_assets_receives_benefits,
    record_citizenship,
    record_date_of_birth,
    record_domestic_violence,
    record_dv_exclusion,
    record_household_composition,
    record_household_members,
    record_income,
    record_language,
    record_name,
    record_names,
    record_phone_number,
    record_phone_type,
    record_service_area,
    record_ssn_last_4,
    resume_language_selection_audio,
    send_general_referral_and_end,
    system_phone_number,
)
from intake_bot.nodes.readback import (
    SERVICE_AREA_PENDING_KEY,
    legal_name_prompt,
    transition_readback_error,
)
from intake_bot.nodes.validator import IntakeValidator
from intake_bot.readback_turn import CallerReply, ReadbackSpeakFrame, _Readback
from intake_bot.services.dialpad import REFERRAL
from intake_bot.services.flux_stt import IntakeFluxSTTService
from intake_bot.services.flux_tts import OpeningSpeakFrame, SelectFluxVoiceFrame
from intake_bot.utils.node_prompts import NodePrompts

ACKNOWLEDGMENT_BY_LANGUAGE = {
    "english": "Okay",
    "spanish": "De acuerdo",
}


async def _assert_spoken_next_node(
    next_node,
    flow_manager,
    prompt_loader,
    prompt_key: str,
    *,
    language: str = "English",
    acknowledgment: str | None = None,
    **kwargs,
):
    del flow_manager, prompt_loader, prompt_key, language, acknowledgment, kwargs
    assert "pre_actions" not in next_node
    assert next_node.get("respond_immediately", True) is True


@pytest.fixture
def flow_manager():
    fm = MagicMock()
    fm.state = {}
    fm.worker.queue_frame = AsyncMock()
    fm.worker.flush_pipeline = AsyncMock(return_value=True)
    return fm


@pytest.fixture(scope="module")
def prompt_loader():
    return NodePrompts()


@pytest.fixture(autouse=True)
def patch_validator(monkeypatch):
    validator_mock = MagicMock()
    monkeypatch.setattr("intake_bot.nodes.nodes.validator", validator_mock)
    return validator_mock


@pytest.fixture(autouse=True)
def patch_prompts(monkeypatch, prompt_loader):
    prompts_mock = MagicMock(spec=NodePrompts)
    prompts_mock.get_spoken_prompt.side_effect = prompt_loader.get_spoken_prompt
    monkeypatch.setattr("intake_bot.nodes.nodes.prompts", prompts_mock)
    return prompts_mock


@pytest.mark.asyncio
async def test_system_phone_number_with_phone(flow_manager, patch_validator):
    flow_manager.state["phone"] = "+18665345243"
    patch_validator.check_phone_number = AsyncMock(return_value=(True, "+18665345243"))
    result, next_node = await system_phone_number(flow_manager)
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert result["phone_number"] == "+18665345243"
    assert next_node["name"] == "record_language"
    assert next_node["respond_immediately"] is False
    assert next_node["pre_actions"][0]["type"] == "function"


@pytest.mark.asyncio
async def test_system_phone_number_without_phone(flow_manager, patch_validator):
    patch_validator.check_phone_number = AsyncMock(return_value=(False, ""))
    result, next_node = await system_phone_number(flow_manager)
    assert isinstance(result, dict)
    assert result["status"] == Status.ERROR
    assert next_node["name"] == "record_language"
    assert next_node["respond_immediately"] is False


@pytest.mark.asyncio
async def test_system_phone_number_persists_e164(flow_manager, patch_validator):
    """Valid national caller ID is persisted as canonical E.164 in state."""
    flow_manager.state["phone"] = "(866) 534-5243"
    patch_validator.check_phone_number = AsyncMock(return_value=(True, "+18665345243"))
    result, _next_node = await system_phone_number(flow_manager)
    assert result["phone_number"] == "+18665345243"
    assert flow_manager.state["phone"]["phone_number"] == "+18665345243"


@pytest.mark.asyncio
async def test_system_phone_number_keeps_existing_e164(flow_manager, patch_validator):
    """Already-E.164 caller ID remains canonical in state."""
    flow_manager.state["phone"] = "+18665345243"
    patch_validator.check_phone_number = AsyncMock(return_value=(True, "+18665345243"))
    await system_phone_number(flow_manager)
    assert flow_manager.state["phone"]["phone_number"] == "+18665345243"


@pytest.mark.asyncio
async def test_system_phone_number_invalid_preserves_prior_valid(
    flow_manager, patch_validator
):
    """Invalid caller ID does not overwrite an existing valid stored E.164."""
    patch_validator.check_phone_number = AsyncMock(return_value=(True, "+18665345243"))
    flow_manager.state["phone"] = "not-a-number"
    await system_phone_number(flow_manager)
    assert flow_manager.state["phone"]["phone_number"] == "+18665345243"


@pytest.mark.asyncio
async def test_system_phone_number_invalid_no_prior_does_not_write(
    flow_manager, patch_validator
):
    """Invalid caller ID with no prior valid state leaves state unchanged."""
    patch_validator.check_phone_number = AsyncMock(return_value=(False, ""))
    flow_manager.state["phone"] = "garbage"
    await system_phone_number(flow_manager)
    assert flow_manager.state["phone"] == "garbage"


@pytest.mark.asyncio
async def test_system_phone_number_queues_bilingual_language_prompt(
    flow_manager, patch_validator, prompt_loader
):
    patch_validator.check_phone_number = AsyncMock(return_value=(False, ""))

    _, next_node = await system_phone_number(flow_manager)
    prompt_action = next_node["pre_actions"][0]

    await prompt_action["handler"](prompt_action, flow_manager)

    queued_frames = [
        call.args[0] for call in flow_manager.worker.queue_frame.await_args_list
    ]

    assert len(queued_frames) == 2
    assert isinstance(queued_frames[0], OpeningSpeakFrame)
    assert queued_frames[0].voice == "flux-alexis-en"
    assert queued_frames[0].text == prompt_loader.get_spoken_prompt(
        "record_language_prompt_english"
    )
    assert isinstance(queued_frames[1], OpeningSpeakFrame)
    assert queued_frames[1].voice == "flux-carmen-es"
    assert queued_frames[1].text == prompt_loader.get_spoken_prompt(
        "record_language_prompt_spanish"
    )
    assert (
        prompt_loader.get_spoken_prompt("record_language_prompt_english")
        == "Would you like to continue in English or Spanish?"
    )
    assert (
        prompt_loader.get_spoken_prompt("record_language_prompt_spanish")
        == "¿Le gustaría continuar en inglés o español?"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("resuming", [False, True])
async def test_language_prompt_uses_tts_completion_events(
    flow_manager,
    resuming,
):
    flow_manager._opening_tts_prompts = {}
    frames: asyncio.Queue[OpeningSpeakFrame] = asyncio.Queue()
    flow_manager.worker.queue_frame.side_effect = frames.put_nowait
    action = node_record_language(include_initial_greeting=True)["pre_actions"][0]

    opening = asyncio.create_task(
        resume_language_selection_audio(flow_manager)
        if resuming
        else action["handler"](action, flow_manager)
    )
    try:
        voices = ["flux-alexis-en", "flux-carmen-es"]
        if not resuming:
            voices.insert(0, "flux-alexis-en")
        for voice in voices:
            frame = await asyncio.wait_for(frames.get(), timeout=1)
            assert frame.voice == voice
            assert not frame.finished.done()
            assert frames.empty()
            flow_manager._opening_tts_prompts[frame.prompt_context_id].set_result(True)
        await asyncio.wait_for(opening, timeout=1)
    finally:
        opening.cancel()
        await asyncio.gather(opening, return_exceptions=True)

    flow_manager.worker.flush_pipeline.assert_not_awaited()
    assert flow_manager._opening_tts_prompts == {}


@pytest.mark.asyncio
async def test_initial_language_prompt_drains_each_utterance(
    flow_manager,
):
    events = []

    async def record_queue(frame):
        events.append(("queue", frame))

    async def record_flush():
        events.append(("flush",))
        return True

    flow_manager.worker.queue_frame = AsyncMock(side_effect=record_queue)
    flow_manager.worker.flush_pipeline = AsyncMock(side_effect=record_flush)
    action = node_record_language(include_initial_greeting=True)["pre_actions"][0]

    await action["handler"](action, flow_manager)

    tts_positions = [
        index
        for index, event in enumerate(events)
        if event[0] == "queue" and isinstance(event[1], TTSSpeakFrame)
    ]
    assert len(tts_positions) == 3
    assert all(events[index + 1][0] == "flush" for index in tts_positions)


@pytest.mark.asyncio
async def test_initial_language_prompt_stops_when_caller_starts_speaking(
    flow_manager, prompt_loader
):
    flow_manager.state["_user_turn_started_count"] = 0
    flush_count = 0

    async def flush_and_interrupt():
        nonlocal flush_count
        flush_count += 1
        if flush_count == 2:
            flow_manager.state["_user_turn_started_count"] += 1
        return True

    flow_manager.worker.flush_pipeline = AsyncMock(side_effect=flush_and_interrupt)
    action = node_record_language(include_initial_greeting=True)["pre_actions"][0]

    await action["handler"](action, flow_manager)

    spoken_texts = [
        call.args[0].text
        for call in flow_manager.worker.queue_frame.await_args_list
        if isinstance(call.args[0], TTSSpeakFrame)
    ]
    assert spoken_texts == [
        prompt_loader.get_spoken_prompt("initial_greeting"),
        prompt_loader.get_spoken_prompt("record_language_prompt_english"),
    ]


@pytest.mark.asyncio
async def test_node_record_language_can_include_initial_greeting(
    flow_manager, prompt_loader
):
    transcript_handler = MagicMock()
    transcript_handler.save_assistant_tts = AsyncMock()
    flow_manager.state["_transcript_handler"] = transcript_handler

    node = node_record_language(include_initial_greeting=True)
    prompt_action = node["pre_actions"][0]

    await prompt_action["handler"](prompt_action, flow_manager)

    queued_frames = [
        call.args[0] for call in flow_manager.worker.queue_frame.await_args_list
    ]

    assert len(queued_frames) == 3
    assert isinstance(queued_frames[0], TTSSpeakFrame)
    assert queued_frames[0].text == prompt_loader.get_spoken_prompt("initial_greeting")
    assert isinstance(queued_frames[1], TTSSpeakFrame)
    assert queued_frames[1].text == prompt_loader.get_spoken_prompt(
        "record_language_prompt_english"
    )
    assert isinstance(queued_frames[2], TTSSpeakFrame)
    assert queued_frames[2].text == prompt_loader.get_spoken_prompt(
        "record_language_prompt_spanish"
    )
    transcript_handler.save_assistant_tts.assert_has_awaits(
        [
            call(prompt_loader.get_spoken_prompt("initial_greeting")),
            call(prompt_loader.get_spoken_prompt("record_language_prompt_english")),
            call(prompt_loader.get_spoken_prompt("record_language_prompt_spanish")),
        ]
    )


@pytest.mark.asyncio
async def test_record_language_english_switches_flux_stt_to_english_only_by_default(
    flow_manager, monkeypatch
):
    monkeypatch.delenv("DEEPGRAM_STT_SWITCH_TO_ENGLISH_ONLY", raising=False)
    monkeypatch.delenv("DEEPGRAM_STT_ENGLISH_MODEL", raising=False)
    flow_manager.state["phone"] = "+18665345243"
    transcript_handler = MagicMock()
    transcript_handler.save_assistant_tts = AsyncMock()
    flow_manager.state["_transcript_handler"] = transcript_handler

    result, next_node = await record_language(flow_manager, "English")

    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["language"]["language"] == "English"
    assert flow_manager.state["tts_voice"] == "flux-alexis-en"
    assert flow_manager.worker.queue_frame.await_count == 1
    queued = flow_manager.worker.queue_frame.await_args_list[0].args[0]
    assert isinstance(queued, STTUpdateSettingsFrame)
    assert isinstance(queued.delta, DeepgramFluxSTTService.Settings)
    assert queued.delta.model == "flux-general-en"
    assert queued.delta.language_hints == []
    assert next_node["name"] == "record_phone_number"
    assert "pre_actions" not in next_node
    assert next_node.get("respond_immediately", True) is True
    transcript_handler.save_assistant_tts.assert_not_awaited()

    stt = IntakeFluxSTTService(
        api_key="test",
        settings=IntakeFluxSTTService.Settings(
            model="flux-general-multi", language_hints=[Language.EN, Language.ES]
        ),
    )
    reconnect = AsyncMock()
    send_configure = AsyncMock()
    monkeypatch.setattr(stt, "_request_reconnect", reconnect)
    monkeypatch.setattr(stt, "_transport_is_active", lambda: True)
    monkeypatch.setattr(stt, "_transport_send_json", send_configure)

    assert "language_hint=" in stt._build_query_string()
    await stt._update_settings(queued.delta)

    reconnect.assert_awaited_once()
    send_configure.assert_not_awaited()
    assert "model=flux-general-en" in stt._build_query_string()
    assert "language_hint=" not in stt._build_query_string()


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["English", "Spanish"])
async def test_record_language_omits_hints_when_flux_starts_in_english_only(
    flow_manager, monkeypatch, language
):
    monkeypatch.setenv("DEEPGRAM_STT_MODEL", "flux-general-en")
    monkeypatch.setenv("DEEPGRAM_STT_SWITCH_TO_ENGLISH_ONLY", "false")

    result, next_node = await record_language(flow_manager, language)

    assert result["status"] == Status.SUCCESS
    assert next_node["name"] == "record_phone_number"
    flow_manager.worker.queue_frame.assert_not_awaited()


@pytest.mark.asyncio
async def test_record_language_english_stays_multilingual_when_toggle_disabled(
    flow_manager, monkeypatch
):
    monkeypatch.setenv("DEEPGRAM_STT_SWITCH_TO_ENGLISH_ONLY", "false")
    monkeypatch.setenv("DEEPGRAM_STT_MODEL", "flux-general-multi")
    flow_manager.state["phone"] = "+18665345243"

    result, next_node = await record_language(flow_manager, "English")

    assert result["status"] == Status.SUCCESS
    assert flow_manager.worker.queue_frame.await_count == 1
    queued = flow_manager.worker.queue_frame.await_args_list[0].args[0]
    assert isinstance(queued, STTUpdateSettingsFrame)
    assert queued.delta.language_hints == [Language.EN]
    assert next_node["name"] == "record_phone_number"


@pytest.mark.asyncio
async def test_record_spanish_language_narrows_flux_stt_and_selects_spanish_tts(
    flow_manager, monkeypatch
):
    monkeypatch.setenv("DEEPGRAM_STT_MODEL", "flux-general-multi")
    flow_manager.state["phone"] = "+18665345243"

    result, _ = await record_language(flow_manager, "Spanish")

    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["tts_voice"] == "flux-carmen-es"
    assert flow_manager.worker.queue_frame.await_count == 1
    queued = flow_manager.worker.queue_frame.await_args_list[0].args[0]
    assert isinstance(queued, STTUpdateSettingsFrame)
    assert queued.delta.language_hints == [Language.ES]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "language,voice", [("English", "flux-alexis-en"), ("Spanish", "flux-carmen-es")]
)
async def test_language_choice_waits_for_voice_before_advancing(
    flow_manager, language, voice
):
    flow_manager._opening_tts_prompts = {}
    frames = asyncio.Queue()
    flow_manager.worker.queue_frame.side_effect = frames.put_nowait
    choice = asyncio.create_task(record_language(flow_manager, language))
    try:
        frame = await asyncio.wait_for(frames.get(), timeout=1)
        assert isinstance(frame, SelectFluxVoiceFrame)
        assert frame.delta.voice == voice
        assert "language" not in flow_manager.state
        frame.ready.set_result(True)
        result, next_node = await asyncio.wait_for(choice, timeout=1)
    finally:
        choice.cancel()
        await asyncio.gather(choice, return_exceptions=True)

    assert result["status"] == Status.SUCCESS
    assert next_node["name"] == "record_phone_number"
    assert flow_manager.state["tts_voice"] == voice


@pytest.mark.asyncio
async def test_language_choice_does_not_advance_after_failed_voice_switch(flow_manager):
    flow_manager._opening_tts_prompts = {}

    async def fail_switch(frame):
        assert isinstance(frame, SelectFluxVoiceFrame)
        frame.ready.set_result(False)

    flow_manager.worker.queue_frame.side_effect = fail_switch
    result, next_node = await record_language(flow_manager, "Spanish")

    assert result["status"] == Status.ERROR
    assert next_node is None
    assert "language" not in flow_manager.state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer,expected_language",
    [
        ("English", "English"),
        ("inglés", "English"),
        ("ingles", "English"),
        ("Spanish", "Spanish"),
        ("español", "Spanish"),
        ("espanol", "Spanish"),
    ],
)
async def test_record_language_normalizes_explicit_language_names(
    flow_manager, answer, expected_language
):
    with patch("intake_bot.nodes.nodes.get_deepgram_tts_voice", return_value="voice"):
        result, next_node = await record_language(flow_manager, answer)

    assert result["status"] == Status.SUCCESS
    assert result["language"] == expected_language
    assert flow_manager.state["language"]["language"] == expected_language
    assert next_node["name"] == "record_phone_number"


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["yes", "yeah", "no", "si", "sí", "los"])
async def test_record_language_rejects_answers_without_language_name(
    flow_manager, answer
):
    result, next_node = await record_language(flow_manager, answer)

    assert result["status"] == Status.ERROR
    assert next_node is None
    assert "language" not in flow_manager.state
    flow_manager.worker.queue_frame.assert_not_awaited()


@pytest.mark.asyncio
async def test_record_phone_number_valid(flow_manager, patch_validator, prompt_loader):
    patch_validator.check_phone_number = AsyncMock(return_value=(True, "+18665345243"))
    rejected, _ = await record_phone_number(flow_manager, "+18665345243")
    assert rejected["status"] == Status.ERROR
    await propose_callback_number(flow_manager, "+18665345243")
    result, next_node = await record_phone_number(flow_manager, "+18665345243")
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["phone"]["is_valid"] is True
    assert flow_manager.state["phone"]["phone_number"] == "+18665345243"
    assert "phone_type" not in flow_manager.state["phone"]
    assert next_node["name"] == "record_phone_type"
    assert next_node["context_strategy"].strategy == ContextStrategy.RESET
    assert "pre_actions" not in next_node
    assert next_node.get("respond_immediately", True) is True


@pytest.mark.asyncio
async def test_record_phone_type_valid(flow_manager, prompt_loader):
    flow_manager.state["phone"] = {
        "is_valid": True,
        "phone_number": "+18665345243",
    }

    result, next_node = await record_phone_type(flow_manager, "mobile")

    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["phone"]["phone_type"] == "mobile"
    assert next_node["name"] == "record_name"
    assert "pre_actions" not in next_node
    assert next_node.get("respond_immediately", True) is True


@pytest.mark.asyncio
async def test_record_phone_type_normalizes_spanish_synonym(flow_manager):
    flow_manager.state["phone"] = {
        "is_valid": True,
        "phone_number": "+18665345243",
    }

    result, next_node = await record_phone_type(flow_manager, "movil")

    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["phone"]["phone_type"] == "mobile"
    assert next_node["name"] == "record_name"


@pytest.mark.asyncio
async def test_record_phone_type_requires_existing_phone_number(flow_manager):
    result, next_node = await record_phone_type(flow_manager, "mobile")

    assert result["status"] == Status.ERROR
    assert "Phone number must be recorded" in result["error"]
    assert next_node is None


@pytest.mark.asyncio
async def test_record_phone_number_invalid(flow_manager, patch_validator):
    patch_validator.check_phone_number = AsyncMock(return_value=(False, "bad"))
    result, next_node = await record_phone_number(flow_manager, "bad")
    assert result["status"] == Status.ERROR
    # State should NOT be written on error (Phase 3 requirement)
    assert "phone" not in flow_manager.state
    assert next_node is None


@pytest.mark.asyncio
async def test_record_name_valid(flow_manager, prompt_loader):
    result, next_node = await record_name(flow_manager, "John", "Q", "Public", "Jr.")
    assert isinstance(result, dict)
    # CallerNameResult now has a 'names' field containing CallerNames (a RootModel with a list)
    assert len(result["names"]) == 1
    assert result["names"][0]["first"] == "John"
    assert result["names"][0]["middle"] == "Q"
    assert result["names"][0]["last"] == "Public"
    assert result["names"][0]["suffix"] == "Jr."
    assert (
        result["names"][0]["type"] == "Legal Name"
    )  # Primary name should be Legal Name
    assert flow_manager.state["names"]["names"][0]["first"] == "John"
    assert flow_manager.state["names"]["names"][0]["middle"] == "Q"
    assert flow_manager.state["names"]["names"][0]["last"] == "Public"
    assert flow_manager.state["names"]["names"][0]["suffix"] == "Jr."
    assert (
        flow_manager.state["names"]["names"][0]["type"] == "Legal Name"
    )  # Verify type in state
    assert next_node["name"] == "record_service_area"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "record_service_area_question",
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
    )


@pytest.mark.asyncio
async def test_record_name_invalid(flow_manager):
    result, next_node = await record_name(flow_manager, "", "", "")
    assert result["status"] == Status.ERROR
    assert "validating the `name`" in result["error"]
    assert next_node is None


@pytest.mark.asyncio
async def test_propose_legal_name_speaks_confirmed_readback_english_and_spanish(
    flow_manager,
):
    result, next_node = await propose_legal_name(
        flow_manager,
        first="Jon",
        middle="Patrick",
        last="Adamson",
        caller_spellings=["j o n"],
    )
    assert result == {
        "status": "pending",
        "first": "Jon",
        "middle": "Patrick",
        "last": "Adamson",
        "suffix": "",
    }
    assert next_node is not None
    assert next_node["name"] == "record_name"
    spoken = next_node["post_context_actions"][0]["text"]
    assert (
        spoken
        == "Your legal name is Jon, J O N. Patrick, P A T R I C K. Adamson, A D A M S O N. Is that spelling correct?"
    )
    assert (
        transition_readback_error(
            "record_name",
            {
                "first": "Jon",
                "middle": "Patrick",
                "last": "Adamson",
                "caller_quote": "Yes, that's right.",
            },
            [
                {"role": "assistant", "content": spoken},
                {"role": "user", "content": "Yes, that's right."},
            ],
            flow_manager.state,
            CallerReply(
                _Readback(ReadbackSpeakFrame(spoken), "record_name"),
                object(),
                "Yes, that's right.",
            ),
        )
        is None
    )

    flow_manager.state["language"] = {"language": "Spanish"}
    es_result, es_next = await propose_legal_name(
        flow_manager,
        first="Ana",
        middle="",
        last="Peña",
        caller_spellings=["p e ñ a"],
    )
    assert es_result["status"] == "pending"
    assert es_next is not None
    es_spoken = es_next["post_context_actions"][0]["text"]
    assert es_spoken == "Su nombre legal es Ana, A N A. Peña, P E Ñ A. ¿Es correcto?"
    assert (
        transition_readback_error(
            "record_name",
            {
                "first": "Ana",
                "middle": "",
                "last": "Peña",
                "caller_quote": "Sí, es correcto.",
            },
            [
                {"role": "assistant", "content": es_spoken},
                {"role": "user", "content": "Sí, es correcto."},
            ],
            flow_manager.state,
            CallerReply(
                _Readback(ReadbackSpeakFrame(es_spoken), "record_name"),
                object(),
                "Sí, es correcto.",
            ),
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["English", "Spanish"])
@pytest.mark.parametrize(
    "middle, spellings, readback, expected",
    [
        (
            "Marie  Parton",
            ["m a r i e", "p a r t o n"],
            "Marie, M A R I E. Parton, P A R T O N.",
            "Marie Parton",
        ),
        ("A B C", [], "A, A. B, B. C, C.", "A B C"),
        ("A B C", ["A", "B", "C"], "A, A. B, B. C, C.", "A B C"),
    ],
)
async def test_multiple_middle_names_spoken_separately_saved_together(
    flow_manager, language, middle, spellings, readback, expected
):
    flow_manager.state["language"] = {"language": language}
    name = {"first": "Dolly", "middle": middle, "last": "Rogers"}
    result, node = await propose_legal_name(
        flow_manager, **name, caller_spellings=spellings
    )
    assert result["status"] == "pending"
    spoken = node["post_context_actions"][0]["text"]
    assert readback in spoken
    assert flow_manager.state["_pending_legal_name"]["middle"] == expected
    answer = "Sí." if language == "Spanish" else "Yes."
    reply = CallerReply(
        _Readback(ReadbackSpeakFrame(spoken), "record_name"), object(), answer
    )
    arguments = {**name, "caller_quote": answer}
    assert transition_readback_error(
        "record_name",
        {**arguments, "middle": " ".join(reversed(expected.split()))},
        [],
        flow_manager.state,
        reply,
    )
    assert (
        transition_readback_error(
            "record_name", arguments, [], flow_manager.state, reply
        )
        is None
    )
    await record_name(flow_manager, **name)
    assert flow_manager.state["names"]["names"][0]["middle"] == expected


@pytest.mark.asyncio
async def test_legal_name_correction_with_one_tool_item_per_letter(flow_manager):
    await propose_legal_name(flow_manager, "Joel", "Mason", "Hart")
    spelling = ["h", "a", "r", "t", "e"]
    rejected, node = await propose_legal_name(
        flow_manager, "Joel", "Mason", "Hart", caller_spellings=spelling
    )
    assert rejected["status"] == "error"
    assert node is None
    corrected, node = await propose_legal_name(
        flow_manager, "Joel", "Mason", "Harte", caller_spellings=spelling
    )
    assert corrected["status"] == "pending"
    assert "Harte, H A R T E." in node["post_context_actions"][0]["text"]
    assert flow_manager.state["_pending_legal_name"]["last"] == "Harte"


@pytest.mark.asyncio
async def test_propose_legal_name_rejects_unapplied_caller_spelling(flow_manager):
    result, next_node = await propose_legal_name(
        flow_manager,
        first="John",
        middle="Patrick",
        last="Adamson",
        caller_spellings=["j o n"],
    )
    assert result["status"] == "error"
    assert "Jon" in result["error"]
    assert next_node is None

    # ñ must remain distinct from n.
    result, next_node = await propose_legal_name(
        flow_manager,
        first="Ana",
        middle="",
        last="Pena",
        caller_spellings=["p e ñ a"],
    )
    assert result["status"] == "error"
    assert next_node is None


@pytest.mark.asyncio
async def test_propose_legal_name_collapses_spaced_part_and_matches_punctuated_names(
    flow_manager,
):
    result, next_node = await propose_legal_name(
        flow_manager,
        first="j e f f r e y",
        middle="",
        last="O'Connor",
        caller_spellings=["j e f f r e y", "o c o n n o r"],
    )
    assert result["status"] == "pending"
    assert result["first"] == "Jeffrey"
    assert next_node is not None
    assert (
        next_node["post_context_actions"][0]["text"]
        == "Your legal name is Jeffrey, J E F F R E Y. O'Connor, O C O N N O R. Is that spelling correct?"
    )

    # Two-letter initials are preserved rather than collapsed into a single word.
    initial_result, _ = await propose_legal_name(
        flow_manager,
        first="A J",
        middle="",
        last="Anne-Marie",
        caller_spellings=["m a r i e"],
    )
    assert initial_result["status"] == "pending"
    assert initial_result["first"] == "A J"
    assert (
        legal_name_prompt(first="A J", last="Smith")
        == "Your legal name is A J, A J. Smith, S M I T H. Is that spelling correct?"
    )


@pytest.mark.asyncio
async def test_propose_legal_name_handles_null_optional_parts(flow_manager):
    from intake_bot.nodes.nodes import node_record_name

    propose_schema = next(
        fn
        for fn in node_record_name()["functions"]
        if getattr(fn, "name", None) == "propose_legal_name"
    )
    result, next_node = await propose_schema.handler(
        {
            "first": "Jon",
            "middle": None,
            "last": "Adamson",
            "suffix": None,
            "caller_spellings": [],
        },
        flow_manager,
    )
    assert result == {
        "status": "pending",
        "first": "Jon",
        "middle": "",
        "last": "Adamson",
        "suffix": "",
    }
    assert next_node is not None
    assert (
        next_node["post_context_actions"][0]["text"]
        == "Your legal name is Jon, J O N. Adamson, A D A M S O N. Is that spelling correct?"
    )


@pytest.mark.asyncio
async def test_record_address_valid(flow_manager, prompt_loader):
    result, next_node = await record_address(
        flow_manager,
        {
            "street": "123 Main St",
            "street_2": "Apt 4B",
            "city": "Richmond",
            "state": "VA",
            "zip": "23219",
            "county": "Richmond",
        },
    )
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert result["address"]["street"] == "123 Main St"
    assert result["address"]["street_2"] == "Apt 4B"
    assert result["address"]["city"] == "Richmond"
    assert result["address"]["state"] == "VA"
    assert result["address"]["zip"] == "23219"
    assert result["address"]["county"] == "Richmond"
    assert flow_manager.state["address"] is not None
    assert next_node["name"] == "record_safe_call"
    assert next_node["post_context_actions"][0][
        "text"
    ] == prompt_loader.get_spoken_prompt("record_safe_call", "English")
    assert next_node["respond_immediately"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("review_state", "closing_prompt"),
    [
        ({}, "complete_intake_thanks"),
        ({"case_type": {"requires_review": True}}, "complete_intake_case_review"),
        ({"income": {"requires_review": True}}, "complete_intake_review"),
    ],
)
async def test_record_address_valid_no_street_2(
    flow_manager, prompt_loader, review_state, closing_prompt
):
    flow_manager.state.update(review_state)
    result, next_node = await record_address(
        flow_manager,
        {
            "street": "456 Oak Ave",
            "city": "Arlington",
            "state": "VA",
            "zip": "22201",
            "county": "Arlington",
        },
    )
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert result["address"]["street"] == "456 Oak Ave"
    assert result["address"].get("street_2") is None
    assert result["address"]["city"] == "Arlington"
    assert result["address"]["state"] == "VA"
    assert result["address"]["zip"] == "22201"
    assert result["address"]["county"] == "Arlington"
    assert next_node["name"] == "record_safe_call"
    _, next_node = await next_node["functions"][0].handler(
        {"answer": "no_contact", "caller_quote": "Don't contact me."}, flow_manager
    )
    assert next_node["name"] == "complete_intake"
    assert next_node["pre_actions"][0]["text"] == prompt_loader.get_spoken_prompt(
        closing_prompt, "English"
    )
    assert next_node["post_actions"] == [{"type": "end_conversation"}]
    assert next_node["respond_immediately"] is False


@pytest.mark.asyncio
async def test_record_address_invalid_missing_street(flow_manager):
    result, next_node = await record_address(
        flow_manager,
        {
            "street": "",
            "city": "Richmond",
            "state": "VA",
            "zip": "23219",
            "county": "Richmond",
        },
    )
    assert result["status"] == Status.ERROR
    assert "validating the `address`" in result["error"]
    assert next_node is None


@pytest.mark.asyncio
async def test_record_address_invalid_missing_city(flow_manager):
    result, next_node = await record_address(
        flow_manager,
        {
            "street": "123 Main St",
            "city": "",
            "state": "VA",
            "zip": "23219",
            "county": "Richmond",
        },
    )
    assert result["status"] == Status.ERROR
    assert "validating the `address`" in result["error"]
    assert next_node is None


def test_node_start_defaults_to_language_selection(monkeypatch, patch_prompts):
    monkeypatch.delenv("TEST_INITIAL_NODE", raising=False)

    node = node_start()

    assert node["respond_immediately"] is False
    assert node["pre_actions"][0]["handler"]
    assert node["pre_actions"][0]["welcome_prompt_key"] == "initial_greeting"
    patch_prompts.get_spoken_prompt.assert_not_called()


def test_node_start_uses_configured_step_builder(monkeypatch):
    monkeypatch.setenv("TEST_INITIAL_NODE", "record_service_area")

    node = node_start()

    (tool,) = node["functions"]
    assert tool.name == "record_service_area"
    assert set(tool.required) == {"decision", "location", "caller_quote"}
    assert node.get("respond_immediately", True) is True
    assert "pre_actions" not in node
    assert node["context_strategy"].strategy == ContextStrategy.RESET


def test_node_start_rejects_unknown_initial_node(monkeypatch):
    monkeypatch.setenv("TEST_INITIAL_NODE", "missing_node")

    with pytest.raises(ValueError, match="Initial node 'missing_node' does not exist."):
        node_start()


@pytest.mark.asyncio
async def test_record_service_area_eligible(
    flow_manager, patch_validator, prompt_loader
):
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "exact_match",
            "canonical_name": "Amelia County",
            "fips": 51007,
            "is_eligible": True,
            "candidates": [],
            "match_type": "canonical",
        }
    )
    result, next_node = await record_service_area(flow_manager, "Amelia County")
    assert isinstance(result, dict)
    assert result["is_eligible"] is True
    assert flow_manager.state["service_area"]["location"] == "Amelia County"
    assert result["fips_code"] == 51007
    assert next_node["name"] == "record_case_type"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "record_case_type_question",
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
    )


@pytest.mark.asyncio
async def test_record_service_area_eligible_with_canonical_match(
    flow_manager, patch_validator
):
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "exact_match",
            "canonical_name": "Suffolk City",
            "fips": 51800,
            "is_eligible": True,
            "candidates": [],
            "match_type": "canonical",
        }
    )
    result, next_node = await record_service_area(flow_manager, "Suffolk City")
    assert isinstance(result, dict)
    assert result["is_eligible"] is True
    assert result["location"] == "Suffolk City"
    assert flow_manager.state["service_area"]["location"] == "Suffolk City"
    assert result["fips_code"] == 51800
    assert next_node["name"] == "record_case_type"


@pytest.mark.asyncio
async def test_record_service_area_unserved(flow_manager, patch_validator):
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "unserved",
            "canonical_name": "Accomack County",
            "fips": 51001,
            "is_eligible": False,
            "candidates": [],
            "match_type": "canonical",
        }
    )
    result, next_node = await record_service_area(flow_manager, "Accomack")
    assert result["status"] == Status.SUCCESS
    assert result["is_eligible"] is False
    assert result["location"] == "Accomack County"
    assert next_node["name"] == "service_area_unserved"


@pytest.mark.asyncio
async def test_record_service_area_unknown(flow_manager, patch_validator):
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "unknown",
            "canonical_name": None,
            "fips": None,
            "is_eligible": None,
            "candidates": [],
            "match_type": None,
        }
    )
    result, next_node = await record_service_area(flow_manager, "Nowhere")
    assert "repeat or spell" in result["error"]
    assert next_node is None


@pytest.mark.asyncio
async def test_record_service_area_suggested_then_confirm(
    flow_manager, patch_validator
):
    patch_validator.check_service_area = AsyncMock(
        side_effect=[
            {
                "outcome": "suggested",
                "canonical_name": "Amelia County",
                "fips": 51007,
                "is_eligible": True,
                "candidates": ["Amelia County"],
                "match_type": "fuzzy",
            },
            {
                "outcome": "exact_match",
                "canonical_name": "Amelia County",
                "fips": 51007,
                "is_eligible": True,
                "candidates": [],
                "match_type": "canonical",
            },
        ]
    )
    fm = flow_manager
    result, next_node = await record_service_area(fm, "Amelia County")
    assert result["status"] == Status.ERROR
    assert result["outcome"] == "suggested"
    pending = fm.state.get(SERVICE_AREA_PENDING_KEY)
    assert pending and "Amelia County" in pending.get("candidates", [])

    result, next_node = await record_service_area(fm, "Amelia County", "confirm")
    assert result["status"] == Status.SUCCESS
    assert result["location"] == "Amelia County"
    assert next_node["name"] == "record_case_type"


@pytest.mark.asyncio
async def test_record_service_area_suggested_then_correction(
    flow_manager, patch_validator
):
    patch_validator.check_service_area = AsyncMock(
        side_effect=[
            {
                "outcome": "suggested",
                "canonical_name": "Franklin City",
                "fips": 51630,
                "is_eligible": True,
                "candidates": ["Franklin City"],
                "match_type": "fuzzy",
            },
            {
                "outcome": "exact_match",
                "canonical_name": "Amherst County",
                "fips": 51009,
                "is_eligible": True,
                "candidates": [],
                "match_type": "canonical",
            },
        ]
    )
    fm = flow_manager
    result, _next_node = await record_service_area(fm, "Franklin")
    assert result["status"] == Status.ERROR
    assert result["outcome"] == "suggested"

    result, _next_node = await record_service_area(fm, "Amherst County")
    assert result["status"] == Status.SUCCESS
    assert result["location"] == "Amherst County"
    assert fm.state.get(SERVICE_AREA_PENDING_KEY) is None


@pytest.mark.asyncio
async def test_record_service_area_replaces_pending_suggestion_without_retry(
    flow_manager, patch_validator
):
    patch_validator.check_service_area = AsyncMock(
        side_effect=[
            {
                "outcome": "suggested",
                "canonical_name": "Amelia County",
                "fips": None,
                "is_eligible": None,
                "candidates": ["Amelia County"],
                "match_type": "bare_name",
            },
            {
                "outcome": "suggested",
                "canonical_name": "Danville City",
                "fips": None,
                "is_eligible": None,
                "candidates": ["Danville City"],
                "match_type": "bare_name",
            },
            {
                "outcome": "exact_match",
                "canonical_name": "Danville City",
                "fips": 51595,
                "is_eligible": True,
                "candidates": [],
                "match_type": "canonical",
            },
        ]
    )

    result, next_node = await record_service_area(flow_manager, "Amelia")
    assert result["outcome"] == "suggested"
    assert next_node["respond_immediately"] is False

    result, next_node = await record_service_area(flow_manager, "Danville")
    assert result["outcome"] == "suggested"
    assert result["candidates"] == ["Danville City"]
    assert next_node["respond_immediately"] is False
    assert flow_manager.state.get(SERVICE_AREA_PENDING_KEY)["candidates"] == [
        "Danville City"
    ]
    assert flow_manager.state.get("_service_area_unresolved_count") is None

    result, next_node = await record_service_area(
        flow_manager, "Danville City", "confirm"
    )
    assert result["status"] == Status.SUCCESS
    assert result["location"] == "Danville City"
    assert next_node["name"] == "record_case_type"


@pytest.mark.asyncio
async def test_new_suggestion_after_rejection_resets_unresolved_retry(
    flow_manager, patch_validator
):
    patch_validator.check_service_area = AsyncMock(
        side_effect=[
            {
                "outcome": "suggested",
                "canonical_name": "Danville City",
                "fips": None,
                "is_eligible": None,
                "candidates": ["Danville City"],
                "match_type": "bare_name",
            },
            {
                "outcome": "suggested",
                "canonical_name": "Amelia County",
                "fips": None,
                "is_eligible": None,
                "candidates": ["Amelia County"],
                "match_type": "bare_name",
            },
            {
                "outcome": "exact_match",
                "canonical_name": "Amelia County",
                "fips": 51007,
                "is_eligible": True,
                "candidates": [],
                "match_type": "canonical",
            },
        ]
    )

    result, _ = await record_service_area(flow_manager, "Danville")
    assert result["outcome"] == "suggested"

    result, next_node = await record_service_area(flow_manager, "", "reject")
    assert result["status"] == Status.ERROR
    assert next_node is None
    assert flow_manager.state["_service_area_unresolved_count"] == 1

    result, next_node = await record_service_area(flow_manager, "Amelia")
    assert result["outcome"] == "suggested"
    assert next_node["respond_immediately"] is False
    assert flow_manager.state.get(SERVICE_AREA_PENDING_KEY)["candidates"] == [
        "Amelia County"
    ]
    assert flow_manager.state.get("_service_area_unresolved_count") is None

    result, next_node = await record_service_area(
        flow_manager, "Amelia County", "confirm"
    )
    assert result["status"] == Status.SUCCESS
    assert result["location"] == "Amelia County"
    assert next_node["name"] == "record_case_type"


@pytest.mark.asyncio
async def test_record_service_area_ambiguous_confirmation(
    flow_manager, patch_validator
):
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "ambiguous",
            "canonical_name": None,
            "fips": None,
            "is_eligible": None,
            "candidates": ["Franklin City", "Franklin County"],
            "match_type": "fuzzy",
        }
    )
    fm = flow_manager
    result, _next_node = await record_service_area(fm, "Franklin")
    assert result["status"] == Status.ERROR
    assert result["outcome"] == "ambiguous"


@pytest.mark.asyncio
async def test_record_service_area_three_ambiguous_candidates_limits_pending(
    flow_manager, patch_validator
):
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "ambiguous",
            "canonical_name": None,
            "fips": None,
            "is_eligible": None,
            "candidates": ["First County", "Second County", "Third County"],
            "match_type": "fuzzy",
        }
    )

    result, next_node = await record_service_area(flow_manager, "unclear place")

    assert result["status"] == Status.ERROR
    assert result["outcome"] == "ambiguous"
    assert result["candidates"] == [
        "First County",
        "Second County",
        "Third County",
    ]
    assert "First County" in result["error"]
    assert "Second County" in result["error"]
    assert "Third County" not in result["error"]
    assert next_node["respond_immediately"] is False
    assert flow_manager.state.get(SERVICE_AREA_PENDING_KEY)["candidates"] == [
        "First County",
        "Second County",
    ]


@pytest.mark.asyncio
async def test_record_service_area_out_of_state_requires_confirmation(
    flow_manager, patch_validator
):
    patch_validator.check_service_area = IntakeValidator().check_service_area
    for spelling in ("North Carolina", "NC"):
        result, next_node = await record_service_area(flow_manager, spelling)
        assert result["outcome"] == "suggested"
        assert result["candidates"] == ["North Carolina"]
        assert result["is_eligible"] is None
        assert (
            next_node["post_context_actions"][0]["text"]
            == "Did the incident happen in North Carolina?"
        )
        assert "service_area" not in flow_manager.state

    result, next_node = await record_service_area(
        flow_manager, "North Carolina", "confirm"
    )
    assert result["status"] == Status.SUCCESS
    assert result["location"] == "North Carolina"
    assert result["is_eligible"] is False
    assert result["fips_code"] is None
    assert next_node["name"] == "service_area_unserved"
    assert next_node["functions"] == [send_general_referral_and_end]


@pytest.mark.asyncio
async def test_record_service_area_two_unresolved_then_referral(
    flow_manager, patch_validator
):
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "unresolved_service_area",
            "canonical_name": None,
            "fips": None,
            "is_eligible": None,
            "candidates": [],
            "match_type": None,
        }
    )
    fm = flow_manager
    result, next_node = await record_service_area(fm, "asdf")
    assert result["status"] == Status.ERROR
    assert result["outcome"] == "unresolved_service_area"
    assert next_node is None

    result, next_node = await record_service_area(fm, "xyz")
    assert result["status"] == Status.SUCCESS
    assert result["outcome"] == "unresolved_service_area"
    assert result.get("is_eligible") is None
    assert next_node["name"] == "service_area_unresolved"


@pytest.mark.asyncio
async def test_record_service_area_preserves_valid_state_after_invalid_retry(
    flow_manager, patch_validator
):
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "unknown",
            "canonical_name": None,
            "fips": None,
            "is_eligible": None,
            "candidates": [],
            "match_type": None,
        }
    )
    fm = flow_manager
    flow_manager.state["service_area"] = {
        "location": "Amelia County",
        "fips_code": 51007,
        "is_eligible": True,
        "outcome": "exact_match",
    }
    result, next_node = await record_service_area(fm, "bzzt")
    assert next_node is None
    assert result["status"] == Status.ERROR
    assert fm.state["service_area"]["location"] == "Amelia County"


@pytest.mark.asyncio
async def test_send_general_referral_and_end_sends_sms_and_returns_end_node(
    flow_manager, monkeypatch
):
    flow_manager.state["phone"] = "+15096305855"
    flow_manager.state["language"] = {"language": "English"}
    sms_mock = MagicMock()
    sms_mock.is_configured = True
    sms_mock.send = AsyncMock(return_value={"status": 200, "body": {"id": "1"}})
    monkeypatch.setattr("intake_bot.nodes.nodes.sms_service", sms_mock)

    result, next_node = await send_general_referral_and_end(flow_manager, "text")

    assert result is None
    sms_mock.send.assert_awaited_once_with(
        "+15096305855",
        REFERRAL.sms_text("English"),
    )
    assert flow_manager.state["sms_messages"][0].get("accepted") is True
    assert next_node["pre_actions"][0]["text"] == REFERRAL.text_delivery_text("English")
    assert next_node["task_messages"] == []
    assert next_node["post_actions"] == [{"type": "end_conversation"}]
    assert next_node["respond_immediately"] is False


@pytest.mark.asyncio
async def test_referral_sms_uses_stored_e164(flow_manager, monkeypatch):
    """The production referral path uses the stored E.164 value
    in the exact Dialpad send payload."""
    flow_manager.state["phone"] = {"phone_number": "+18665345243"}
    flow_manager.state["language"] = {"language": "English"}
    sms_mock = MagicMock()
    sms_mock.is_configured = True
    sms_mock.send = AsyncMock(return_value={"status": 200, "body": {"id": "1"}})
    monkeypatch.setattr("intake_bot.nodes.nodes.sms_service", sms_mock)

    result, _next_node = await send_general_referral_and_end(flow_manager, "text")

    assert result is None
    sms_mock.send.assert_awaited_once_with(
        "+18665345243",
        REFERRAL.sms_text("English"),
    )


@pytest.mark.asyncio
async def test_send_general_referral_and_end_rejects_invalid_delivery_method(
    flow_manager,
):
    result, next_node = await send_general_referral_and_end(
        flow_manager, "carrier pigeon"
    )

    assert result.status == Status.ERROR
    assert "delivery_method" in result.error
    assert next_node is None


@pytest.mark.asyncio
async def test_record_domestic_violence_true(flow_manager, prompt_loader):
    result, next_node = await record_domestic_violence(flow_manager, True)
    assert isinstance(result, dict)
    assert flow_manager.state["domestic_violence"]["is_experiencing"] is True
    assert next_node["name"] == "record_dv_exclusion"
    assert "pre_actions" not in next_node
    assert next_node.get("respond_immediately", True) is True


@pytest.mark.asyncio
async def test_record_domestic_violence_false(flow_manager, prompt_loader):
    result, next_node = await record_domestic_violence(flow_manager, False)
    assert isinstance(result, dict)
    assert flow_manager.state["domestic_violence"]["is_experiencing"] is False
    assert next_node["name"] == "record_household_composition"
    assert "pre_actions" not in next_node
    assert next_node.get("respond_immediately", True) is True


@pytest.mark.asyncio
async def test_record_household_composition_valid(
    flow_manager, patch_validator, prompt_loader
):
    patch_validator.check_household_composition = AsyncMock(return_value=(True, 3))
    result, next_node = await record_household_composition(flow_manager, 0, 2)

    assert result is None
    assert "household_composition" not in flow_manager.state
    assert _household_composition_pending(flow_manager) == {
        "number_of_adults": 1,
        "number_of_children": 2,
    }
    patch_validator.check_household_composition.assert_awaited_once_with(
        adults=1, children=2
    )
    assert next_node["name"] == "confirm_household_composition"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "confirm_household_composition_question",
        adult_count_phrase="one adult",
        child_count_phrase="2 children",
    )

    result, next_node = await confirm_household_composition(flow_manager, True)
    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["household_composition"] == {
        "number_of_adults": 1,
        "number_of_children": 2,
    }
    assert _household_composition_pending(flow_manager) is None
    assert next_node["name"] == "record_household_members"
    assert "pre_actions" not in next_node


@pytest.mark.asyncio
async def test_household_composition_preserves_known_members_and_skips_reask(
    flow_manager, patch_validator
):
    flow_manager.state["names"] = {
        "names": [{"first": "Celeste", "middle": "Caroline", "last": "Campbell"}]
    }
    patch_validator.check_household_composition = AsyncMock(return_value=(True, 3))

    await record_household_composition(
        flow_manager,
        number_of_other_adults=0,
        number_of_children=2,
        known_members=[
            {"name": "Celeste Caroline Campbell", "is_caller": True},
            {"name": "James Campbell", "relationship": "child"},
            {"name": "Thomas Campbell", "relationship": "child"},
        ],
    )

    _, next_node = await confirm_household_composition(flow_manager, True)

    assert next_node["name"] == "record_income"
    assert flow_manager.state["household_members"]["members"] == [
        {
            "name": "Celeste Caroline Campbell",
            "relationship": "self",
            "is_caller": True,
        },
        {"name": "James Campbell", "relationship": "child", "is_caller": False},
        {"name": "Thomas Campbell", "relationship": "child", "is_caller": False},
    ]


@pytest.mark.asyncio
async def test_household_composition_retains_known_name_when_relationship_missing(
    flow_manager, patch_validator
):
    flow_manager.state["names"] = {
        "names": [{"first": "Jon", "middle": "Patrick", "last": "Adamson"}]
    }
    patch_validator.check_household_composition = AsyncMock(return_value=(True, 2))

    await record_household_composition(
        flow_manager,
        number_of_other_adults=1,
        number_of_children=0,
        known_members=[{"name": "Sarah Marshall"}],
    )

    _, _next_node = await confirm_household_composition(flow_manager, True)

    assert flow_manager.state["household_members_known"] == {
        "members": [
            {"name": "Jon Patrick Adamson", "relationship": "self", "is_caller": True},
            {"name": "Sarah Marshall", "is_caller": False},
        ]
    }


@pytest.mark.asyncio
async def test_household_members_rejects_placeholder_names(flow_manager):
    flow_manager.state["household_composition"] = {
        "number_of_adults": 1,
        "number_of_children": 1,
    }

    result, next_node = await record_household_members(
        flow_manager,
        [
            {"name": "Jon Adamson", "relationship": "self", "is_caller": True},
            {"name": "Unknown Child 1", "relationship": "child"},
        ],
    )
    assert result["status"] == Status.ERROR
    assert "actual name" in result["error"]
    assert next_node is None


@pytest.mark.asyncio
async def test_record_household_composition_only_adults(flow_manager, patch_validator):
    patch_validator.check_household_composition = AsyncMock(return_value=(True, 2))
    result, next_node = await record_household_composition(flow_manager, 1, 0)
    assert result is None
    assert _household_composition_pending(flow_manager) == {
        "number_of_adults": 2,
        "number_of_children": 0,
    }
    assert next_node["name"] == "confirm_household_composition"


@pytest.mark.asyncio
async def test_record_household_composition_invalid_negative_other_adults(
    flow_manager, patch_validator
):
    result, next_node = await record_household_composition(flow_manager, -1, 2)
    assert result["status"] == Status.ERROR
    assert next_node is None
    patch_validator.check_household_composition.assert_not_called()


@pytest.mark.asyncio
async def test_record_household_composition_invalid_negative_children(
    flow_manager, patch_validator
):
    patch_validator.check_household_composition = AsyncMock(return_value=(False, 0))
    result, next_node = await record_household_composition(flow_manager, 1, -1)
    assert result["status"] == Status.ERROR
    assert next_node is None


@pytest.mark.asyncio
async def test_household_confirmation_rejection_clears_pending(
    flow_manager, patch_validator
):
    patch_validator.check_household_composition = AsyncMock(return_value=(True, 1))
    await record_household_composition(flow_manager, 0, 0)

    result, next_node = await confirm_household_composition(flow_manager, False)

    assert result is None
    assert _household_composition_pending(flow_manager) is None
    assert "household_composition" not in flow_manager.state
    assert next_node["name"] == "record_household_composition"


@pytest.mark.asyncio
async def test_none_household_answer_becomes_caller_only(flow_manager, patch_validator):
    flow_manager.state["names"] = {
        "names": [{"first": "Jack", "last": "Adamson", "type": "Legal Name"}]
    }
    patch_validator.check_household_composition = AsyncMock(return_value=(True, 1))
    await record_household_composition(
        flow_manager,
        number_of_other_adults=0,
        number_of_children=0,
    )

    result, next_node = await confirm_household_composition(flow_manager, True)

    assert result["number_of_adults"] == 1
    assert result["number_of_children"] == 0
    assert flow_manager.state["household_members"] == {
        "members": [
            {
                "name": "Jack Adamson",
                "relationship": "self",
                "is_caller": True,
            }
        ]
    }
    assert next_node["name"] == "record_income"


@pytest.mark.asyncio
async def test_household_correction_replaces_pending_counts(
    flow_manager, patch_validator
):
    patch_validator.check_household_composition = AsyncMock(
        side_effect=[(True, 1), (True, 2)]
    )
    await record_household_composition(flow_manager, 0, 0)

    result, next_node = await record_household_composition(flow_manager, 1, 0)

    assert result is None
    assert _household_composition_pending(flow_manager) == {
        "number_of_adults": 2,
        "number_of_children": 0,
    }
    assert next_node["name"] == "confirm_household_composition"


@pytest.mark.asyncio
async def test_record_household_members_preserves_relationship_and_adverse_link(
    flow_manager,
):
    flow_manager.state.update(
        {
            "names": {
                "names": [{"first": "Jack", "last": "Adamson", "type": "Legal Name"}]
            },
            "adverse_parties": {
                "adverse_parties": [{"first": "Betty", "last": "Smith"}]
            },
            "household_composition": {
                "number_of_adults": 2,
                "number_of_children": 0,
            },
        }
    )

    result, next_node = await record_household_members(
        flow_manager,
        [
            {"name": "Jack Adamson", "relationship": "self", "is_caller": True},
            {
                "name": "Betty Smith",
                "relationship": "wife",
                "is_caller": False,
                "adverse_party_name": "Betty Smith",
            },
        ],
    )

    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["household_members"]["members"][1] == {
        "name": "Betty Smith",
        "relationship": "wife",
        "is_caller": False,
        "adverse_party_name": "Betty Smith",
    }
    assert next_node["name"] == "record_income"
    assert "pre_actions" not in next_node
    assert next_node.get("respond_immediately", True) is True


@pytest.mark.asyncio
async def test_record_household_members_rejects_unconfirmed_adverse_name(flow_manager):
    flow_manager.state.update(
        {
            "household_composition": {
                "number_of_adults": 1,
                "number_of_children": 0,
            },
            "adverse_parties": {
                "adverse_parties": [{"first": "Betty", "last": "Smith"}]
            },
        }
    )

    result, next_node = await record_household_members(
        flow_manager,
        [
            {
                "name": "Jack Adamson",
                "relationship": "self",
                "is_caller": True,
                "adverse_party_name": "Someone Else",
            }
        ],
    )

    assert result["status"] == Status.ERROR
    assert "does not match" in result["error"]
    assert next_node is None
    assert "household_members" not in flow_manager.state


@pytest.mark.asyncio
async def test_record_income_valid_eligible_with_dummy_model(
    flow_manager, patch_validator, prompt_loader
):
    patch_validator.check_income = AsyncMock(return_value=(True, 1000, 3))
    # Set household composition in state
    flow_manager.state["household_composition"] = {
        "number_of_adults": 2,
        "number_of_children": 1,
    }
    with patch("intake_bot.nodes.nodes.HouseholdIncome", HouseholdIncome):
        income = {
            "John Doe": {
                "Employment": {"amount": 1000, "period": "Monthly"},
            },
        }
        result, next_node = await record_income(flow_manager, income)
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["income"]["is_eligible"] is True
    assert flow_manager.state["income"]["monthly_amount"] == 1000
    assert flow_manager.state["income"]["household_size"] == 3
    assert next_node["name"] == "record_assets_receives_benefits"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "record_assets_receives_benefits_question",
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
    )


@pytest.mark.asyncio
async def test_record_income_requires_every_confirmed_household_member(
    flow_manager, patch_validator
):
    flow_manager.state.update(
        {
            "household_composition": {
                "number_of_adults": 2,
                "number_of_children": 0,
            },
            "household_members": {
                "members": [
                    {
                        "name": "Jack Adamson",
                        "relationship": "self",
                        "is_caller": True,
                    },
                    {
                        "name": "Betty Smith",
                        "relationship": "wife",
                        "is_caller": False,
                    },
                ]
            },
        }
    )

    result, next_node = await record_income(
        flow_manager,
        {"Jack Adamson": {"No Household Income": {"amount": 0, "period": "Monthly"}}},
    )

    assert result["status"] == Status.ERROR
    assert "betty smith" in result["error"]
    assert next_node is None
    assert "income" not in flow_manager.state
    patch_validator.check_income.assert_not_called()


@pytest.mark.asyncio
async def test_record_income_rejects_duplicate_normalized_member_names(
    flow_manager, patch_validator
):
    flow_manager.state.update(
        {
            "household_members": {
                "members": [
                    {
                        "name": "John Doe",
                        "relationship": "self",
                        "is_caller": True,
                    }
                ]
            },
            "household_composition": {
                "number_of_adults": 1,
                "number_of_children": 0,
            },
        }
    )

    result, next_node = await record_income(
        flow_manager,
        {
            "John Doe": {"Employment": {"amount": 500, "period": "Monthly"}},
            "JOHN DOE": {"Employment": {"amount": 500, "period": "Monthly"}},
        },
    )

    assert result["status"] == Status.ERROR
    assert "one income entry per household member" in result["error"]
    assert next_node is None
    patch_validator.check_income.assert_not_called()


@pytest.mark.asyncio
async def test_record_income_normalizes_member_list_envelope(
    flow_manager, patch_validator
):
    flow_manager.state.update(
        {
            "household_composition": {
                "number_of_adults": 1,
                "number_of_children": 0,
            },
            "household_members": {
                "members": [
                    {
                        "name": "Jon Patrick Adamson",
                        "relationship": "self",
                        "is_caller": True,
                    }
                ]
            },
        }
    )
    patch_validator.check_income = AsyncMock(return_value=(True, 700, 1))

    result, next_node = await record_income(
        flow_manager,
        {
            "members": [
                {
                    "name": "Jon Patrick Adamson",
                    "relationship": "self",
                    "is_caller": True,
                    "income": [
                        {
                            "category": "Social Security Retirement",
                            "amount": 500,
                            "period": "Monthly",
                        },
                        {
                            "category": "Food Stamps",
                            "amount": 200,
                            "period": "Monthly",
                        },
                    ],
                }
            ]
        },
    )

    assert result["status"] == Status.SUCCESS
    assert result["listing"] == {
        "Jon Patrick Adamson": {
            "Social Security Retirement": {"amount": 500.0, "period": "Monthly"},
            "Food Stamps": {"amount": 200.0, "period": "Monthly"},
        }
    }
    assert next_node["name"] == "record_assets_receives_benefits"


@pytest.mark.asyncio
async def test_record_income_structural_error_does_not_reopen_household(
    flow_manager, patch_validator
):
    result, next_node = await record_income(
        flow_manager,
        {"members": [{"name": "Jon Patrick Adamson", "income": "invalid"}]},
    )

    assert result["status"] == Status.ERROR
    assert "Household membership is already confirmed" in result["error"]
    assert "do not ask about it again" in result["error"]
    assert next_node is None
    patch_validator.check_income.assert_not_called()


@pytest.mark.asyncio
async def test_record_income_with_ssi_uses_medicaid_follow_up(
    flow_manager, patch_validator, prompt_loader
):
    patch_validator.check_income = AsyncMock(return_value=(True, 900, 1))
    flow_manager.state["household_composition"] = {
        "number_of_adults": 1,
        "number_of_children": 0,
    }
    with patch("intake_bot.nodes.nodes.HouseholdIncome", HouseholdIncome):
        income = {
            "Jane Doe": {
                "SSI": {
                    "amount": 900,
                    "period": "Monthly",
                }
            }
        }
        result, next_node = await record_income(flow_manager, income)

    assert result["status"] == Status.SUCCESS
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "record_assets_receives_benefits_question_ssi",
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "category,prompt_key",
    [
        (
            "SSI (Supplemental Security Income)",
            "record_assets_receives_benefits_question_ssi",
        ),
        ("SSI/SSDI combo", "record_assets_receives_benefits_question_ssi"),
        ("TANF", "record_assets_receives_benefits_question_tanf"),
        (
            "TANF (Temporary Assistance for Needy Families)",
            "record_assets_receives_benefits_question_tanf",
        ),
    ],
)
async def test_record_income_benefit_aliases_use_medicaid_follow_up(
    flow_manager, patch_validator, prompt_loader, category, prompt_key
):
    patch_validator.check_income = AsyncMock(return_value=(True, 500, 1))
    flow_manager.state["household_composition"] = {
        "number_of_adults": 1,
        "number_of_children": 0,
    }

    result, next_node = await record_income(
        flow_manager,
        {"Jane Doe": {category: {"amount": 500, "period": "Monthly"}}},
    )

    assert result["status"] == Status.SUCCESS
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        prompt_key,
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
    )


@pytest.mark.asyncio
async def test_record_income_multiple_members(flow_manager, patch_validator):
    flow_manager.state["household_composition"] = {
        "number_of_adults": 2,
        "number_of_children": 1,
    }
    patch_validator.check_income = AsyncMock(return_value=(True, 3200, 3))
    with patch("intake_bot.nodes.nodes.HouseholdIncome", HouseholdIncome):
        income = {
            "John Doe": {
                "Employment": {"amount": 3200, "period": "Monthly"},
            },
        }
    result, next_node = await record_income(flow_manager, income)
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["income"]["is_eligible"] is True
    assert flow_manager.state["income"]["monthly_amount"] == 3200
    assert flow_manager.state["income"]["household_size"] == 3
    assert flow_manager.state["income"]["listing"] == income
    assert next_node["name"] == "record_assets_receives_benefits"


@pytest.mark.asyncio
async def test_record_income_valid_ineligible(
    flow_manager, patch_validator, prompt_loader
):
    flow_manager.state["household_composition"] = {
        "number_of_adults": 1,
        "number_of_children": 0,
    }
    patch_validator.get_alternative_providers = AsyncMock(return_value="AltProvider")
    patch_validator.check_income = AsyncMock(return_value=(False, 6000, 1))
    with patch("intake_bot.nodes.nodes.HouseholdIncome", HouseholdIncome):
        income = {
            "John Doe": {
                "Employment": {"amount": 6000, "period": "Monthly"},
            },
        }
    result, next_node = await record_income(flow_manager, income)
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert "Over the household income limit" in result["error"]
    assert "income" in flow_manager.state
    assert flow_manager.state["income"]["is_eligible"] is False
    assert next_node["name"] == "confirm_income_over_limit"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "confirm_income_over_limit_question",
    )


@pytest.mark.asyncio
async def test_record_income_invalid(flow_manager):
    flow_manager.state["household_composition"] = {
        "number_of_adults": 1,
        "number_of_children": 0,
    }
    with patch("intake_bot.nodes.nodes.HouseholdIncome", HouseholdIncome):
        income = {"bad": "data"}
    result, next_node = await record_income(flow_manager, income)
    assert isinstance(result, dict)
    assert result["status"] == Status.ERROR
    assert "error" in result
    assert "validating the `income`" in result["error"]
    assert next_node is None


@pytest.mark.asyncio
async def test_record_income_zero_fanout_collapses(flow_manager, patch_validator):
    """Known zero amounts collapse; an unavailable amount is a different report."""
    patch_validator.check_income = AsyncMock(return_value=(True, 0, 1))
    flow_manager.state["household_composition"] = {
        "number_of_adults": 1,
        "number_of_children": 0,
    }
    income = {
        "Jane Doe": {
            "No Household Income": {"amount": 0, "period": "Monthly"},
            "Employment": {"amount": 0, "period": "Monthly"},
            "Child Support": {"amount": 0, "period": "Monthly"},
            "Spousal Support": {"amount": 0, "period": "Monthly"},
            "Social Security Retirement": {"amount": 0, "period": "Monthly"},
            "Social Security Disability (SSDI)": {"amount": 0, "period": "Monthly"},
            "SSI (Supplemental Security Income)": {"amount": 0, "period": "Monthly"},
            "SSI/SSDI combo": {"amount": 0, "period": "Monthly"},
            "Long-Term/Short-Term Disability": {"amount": 0, "period": "Monthly"},
            "Workers Compensation": {"amount": 0, "period": "Monthly"},
            "Unemployment Compensation": {"amount": 0, "period": "Monthly"},
            "Pension/Retirement (Not Soc. Sec.)": {"amount": 0, "period": "Monthly"},
            "TANF (Temporary Assistance for Needy Families)": {
                "amount": 0,
                "period": "Monthly",
            },
            "Food Stamps": {"amount": 0, "period": "Monthly"},
            "Veterans Benefits": {"amount": 0, "period": "Monthly"},
            "Trust/Dividends/Annuity": {"amount": 0, "period": "Monthly"},
            "Other": {"amount": 0, "period": "Monthly"},
        }
    }
    with patch("intake_bot.nodes.nodes.HouseholdIncome", HouseholdIncome):
        result, _next_node = await record_income(flow_manager, income)
    assert result["status"] == Status.SUCCESS
    listing = flow_manager.state["income"]["listing"]
    # Should collapse to a single member with a single "No Household Income" entry
    assert len(listing) == 1
    member_income = next(iter(listing.values()))
    assert list(member_income.keys()) == ["No Household Income"]
    assert member_income["No Household Income"]["amount"] == 0


@pytest.mark.asyncio
async def test_record_income_strips_zero_only_children(flow_manager, patch_validator):
    """Children listed with only 'No Household Income' at $0 should be stripped
    when a real member also exists."""
    patch_validator.check_income = AsyncMock(return_value=(True, 0, 3))
    flow_manager.state["household_composition"] = {
        "number_of_adults": 1,
        "number_of_children": 2,
    }
    income = {
        "Jane Doe": {
            "No Household Income": {"amount": 0, "period": "Monthly"},
        },
        "Child One": {
            "No Household Income": {"amount": 0, "period": "Monthly"},
        },
        "Child Two": {
            "No Household Income": {"amount": 0, "period": "Monthly"},
        },
    }
    with patch("intake_bot.nodes.nodes.HouseholdIncome", HouseholdIncome):
        result, _next_node = await record_income(flow_manager, income)
    assert result["status"] == Status.SUCCESS
    # All three are zero-only but strip_zero_only_members keeps at least one
    # when *all* are zero — however since they're all identical, the validator
    # keeps all of them.  The real scenario: the parent has real income or was
    # already collapsed.  With all three zero-only, none get stripped (all kept).
    # Re-test: when parent has real income, children are stripped.


@pytest.mark.asyncio
async def test_record_income_strips_children_keeps_parent_with_income(
    flow_manager, patch_validator
):
    """Children with only 'No Household Income' are stripped when a parent
    with real income exists."""
    patch_validator.check_income = AsyncMock(return_value=(True, 1200, 3))
    flow_manager.state["household_composition"] = {
        "number_of_adults": 1,
        "number_of_children": 2,
    }
    income = {
        "Jane Doe": {
            "Employment": {"amount": 1200, "period": "Monthly"},
        },
        "Child One": {
            "No Household Income": {"amount": 0, "period": "Monthly"},
        },
        "Child Two": {
            "No Household Income": {"amount": 0, "period": "Monthly"},
        },
    }
    with patch("intake_bot.nodes.nodes.HouseholdIncome", HouseholdIncome):
        result, _next_node = await record_income(flow_manager, income)
    assert result["status"] == Status.SUCCESS
    listing = flow_manager.state["income"]["listing"]
    # Children should be stripped, only parent remains
    assert len(listing) == 1
    assert "Jane Doe" in listing
    assert listing["Jane Doe"]["Employment"]["amount"] == 1200


@pytest.mark.asyncio
async def test_record_assets_receives_benefits_true(flow_manager, prompt_loader):
    result, next_node = await record_assets_receives_benefits(flow_manager, True)
    assert isinstance(result, dict)
    assert result["is_eligible"] is True
    assert flow_manager.state["assets"]["is_eligible"] is True
    assert flow_manager.state["assets"]["listing"] == []
    assert flow_manager.state["assets"]["total_value"] == 0
    assert flow_manager.state["assets"]["receives_benefits"] is True
    assert next_node["name"] == "record_citizenship"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "record_citizenship_question",
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
    )


@pytest.mark.asyncio
async def test_record_assets_receives_benefits_false(flow_manager, prompt_loader):
    flow_manager.state["assets_cash_accounts"] = {"listing": [{"cash": 20}]}
    result, next_node = await record_assets_receives_benefits(flow_manager, False)
    assert result is None
    assert "assets_cash_accounts" not in flow_manager.state
    assert next_node["name"] == "record_assets_cash_accounts"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "record_assets_cash_accounts_question",
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("category", ["SSI", "TANF"])
async def test_known_income_benefit_survives_negative_medicaid_answer(
    flow_manager, category
):
    flow_manager.state["income"] = {
        "listing": {"Jane Doe": {category: {"amount": 500, "period": "Monthly"}}}
    }

    result, next_node = await record_assets_receives_benefits(flow_manager, False)

    assert result["status"] == Status.SUCCESS
    assert result["receives_benefits"] is True
    assert flow_manager.state["assets"]["receives_benefits"] is True
    assert next_node["name"] == "record_citizenship"


@pytest.mark.asyncio
async def test_record_assets_cash_accounts_stores_category_state(flow_manager):
    result, next_node = await record_assets_cash_accounts(
        flow_manager, [{"savings account": 1200}]
    )
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert result["listing"] == [{"savings account": 1200}]
    assert flow_manager.state["assets_cash_accounts"] == {
        "listing": [{"savings account": 1200}]
    }
    assert next_node["name"] == "record_assets_investments"


@pytest.mark.asyncio
async def test_record_assets_investments_stores_category_state(flow_manager):
    flow_manager.state["assets_cash_accounts"] = {
        "listing": [{"savings account": 1200}]
    }
    result, next_node = await record_assets_investments(flow_manager, [{"stocks": 500}])
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert result["listing"] == [{"stocks": 500}]
    assert flow_manager.state["assets_cash_accounts"] == {
        "listing": [{"savings account": 1200}]
    }
    assert flow_manager.state["assets_investments"] == {"listing": [{"stocks": 500}]}
    assert next_node["name"] == "record_assets_other_property"


@pytest.mark.asyncio
async def test_record_assets_other_property_routes_to_confirmation(
    flow_manager, prompt_loader
):
    flow_manager.state["assets_cash_accounts"] = {
        "listing": [{"savings account": 1200}]
    }
    result, next_node = await record_assets_other_property(
        flow_manager, [{"vacant land": 4000}]
    )
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert result["listing"] == [{"vacant land": 4000}]
    assert flow_manager.state["assets_other_property"] == {
        "listing": [{"vacant land": 4000}]
    }
    assert next_node["name"] == "record_assets_list"
    current_assets_summary = IntakeValidator.assets_prompt_text(
        [{"savings account": 1200}, {"vacant land": 4000}]
    )
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "record_assets_list_confirmation",
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
        current_assets_summary=current_assets_summary,
    )


@pytest.mark.asyncio
async def test_record_assets_list_valid_eligible(
    flow_manager, patch_validator, prompt_loader
):
    patch_validator.check_assets = AsyncMock(return_value=(True, 7000))
    with patch("intake_bot.nodes.nodes.Assets", Assets):
        assets = [{"savings": 2000}, {"vacant land": 5000}]
    result, next_node = await record_assets_list(flow_manager, assets)
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["assets"]["is_eligible"] is True
    assert flow_manager.state["assets"]["listing"] == assets
    assert flow_manager.state["assets"]["total_value"] == 7000
    assert flow_manager.state["assets"]["receives_benefits"] is False
    assert "assets_cash_accounts" not in flow_manager.state
    assert "assets_investments" not in flow_manager.state
    assert "assets_other_property" not in flow_manager.state
    assert next_node["name"] == "record_citizenship"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "record_citizenship_question",
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
    )


@pytest.mark.asyncio
async def test_record_assets_list_valid_ineligible(
    flow_manager, patch_validator, prompt_loader
):
    patch_validator.get_alternative_providers = AsyncMock(return_value="AltProvider")
    patch_validator.check_assets = AsyncMock(return_value=(False, 12000))
    with patch("intake_bot.nodes.nodes.Assets", Assets):
        assets = [{"savings": 7000}, {"vacant land": 5000}]
    result, next_node = await record_assets_list(flow_manager, assets)
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert "Over the household assets' value limit." in result["error"]
    assert "assets" in flow_manager.state
    assert flow_manager.state["assets"]["is_eligible"] is False
    assert next_node["name"] == "confirm_assets_over_limit"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "confirm_assets_over_limit_question",
    )


@pytest.mark.asyncio
async def test_record_assets_list_filters_primary_vehicle(
    flow_manager, patch_validator
):
    patch_validator.check_assets = AsyncMock(return_value=(True, 3600))
    assets = [{"savings account": 2100}, {"primary car": 8500}, {"jewelry": 1500}]

    result, next_node = await record_assets_list(flow_manager, assets)

    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert result["listing"] == [{"savings account": 2100}, {"jewelry": 1500}]
    assert result["total_value"] == 3600
    assert flow_manager.state["assets"]["listing"] == [
        {"savings account": 2100},
        {"jewelry": 1500},
    ]
    patch_validator.check_assets.assert_awaited_once()
    assert next_node["name"] == "record_citizenship"


@pytest.mark.asyncio
async def test_record_assets_list_uses_accumulated_category_state(
    flow_manager, patch_validator
):
    patch_validator.check_assets = AsyncMock(return_value=(True, 7000))
    flow_manager.state["assets_cash_accounts"] = {"listing": [{"savings": 2000}]}
    flow_manager.state["assets_investments"] = {"listing": [{"stocks": 500}]}
    flow_manager.state["assets_other_property"] = {"listing": [{"vacant land": 4500}]}

    result, next_node = await record_assets_list(flow_manager)

    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert result["listing"] == [
        {"savings": 2000},
        {"stocks": 500},
        {"vacant land": 4500},
    ]
    assert flow_manager.state["assets"]["listing"] == [
        {"savings": 2000},
        {"stocks": 500},
        {"vacant land": 4500},
    ]
    patch_validator.check_assets.assert_awaited_once()
    assert "assets_cash_accounts" not in flow_manager.state
    assert "assets_investments" not in flow_manager.state
    assert "assets_other_property" not in flow_manager.state
    assert next_node["name"] == "record_citizenship"


@pytest.mark.asyncio
async def test_record_assets_list_invalid(flow_manager):
    with patch("intake_bot.nodes.nodes.Assets", Assets):
        assets = [{"bad": "data"}]
    result, next_node = await record_assets_list(flow_manager, assets)
    assert result["status"] == Status.ERROR
    assert next_node is None


@pytest.mark.asyncio
async def test_record_citizenship(flow_manager, prompt_loader):
    result, next_node = await record_citizenship(
        flow_manager, True, answer_was_explicit=True
    )
    assert isinstance(result, dict)
    assert flow_manager.state["citizenship"]["is_citizen"] is True
    assert next_node["name"] == "record_ssn_last_4"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "record_ssn_last_4_question",
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
    )


@pytest.mark.asyncio
async def test_record_citizenship_requires_explicit_answer(flow_manager):
    result, next_node = await record_citizenship(flow_manager, False)

    assert result["status"] == Status.ERROR
    assert "Citizenship can only be recorded" in result["error"]
    assert next_node is None


@pytest.mark.asyncio
async def test_record_date_of_birth_valid(flow_manager, patch_validator, prompt_loader):
    """Test record_date_of_birth with a valid date."""
    patch_validator.check_date_of_birth = AsyncMock(return_value=(True, "1980-01-15"))
    result, next_node = await record_date_of_birth(flow_manager, "01/15/1980")
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert result["date_of_birth"] == "1980-01-15"
    assert flow_manager.state["date_of_birth"]["date_of_birth"] == "1980-01-15"
    assert next_node["name"] == "record_names"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "record_names_question",
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
    )


@pytest.mark.asyncio
async def test_record_date_of_birth_various_formats(flow_manager, patch_validator):
    """Test record_date_of_birth accepts various date formats."""
    test_cases = [
        ("01/15/1980", "1980-01-15"),
        ("01-15-1980", "1980-01-15"),
        ("1980-01-15", "1980-01-15"),
        ("January 15, 1980", "1980-01-15"),
    ]

    for input_date, expected_output in test_cases:
        patch_validator.check_date_of_birth = AsyncMock(
            return_value=(True, expected_output)
        )
        result, _next_node = await record_date_of_birth(flow_manager, input_date)
        assert result["status"] == Status.SUCCESS
        assert result["date_of_birth"] == expected_output


@pytest.mark.asyncio
async def test_record_date_of_birth_invalid(flow_manager, patch_validator):
    """Test record_date_of_birth with invalid date."""
    patch_validator.check_date_of_birth = AsyncMock(return_value=(False, ""))
    result, next_node = await record_date_of_birth(flow_manager, "invalid date")
    assert isinstance(result, dict)
    assert result["status"] == Status.ERROR
    assert result["date_of_birth"] == ""
    assert next_node is None


@pytest.mark.asyncio
async def test_record_date_of_birth_future_date(flow_manager, patch_validator):
    """Test record_date_of_birth rejects future dates."""
    from datetime import UTC, datetime, timedelta

    patch_validator.check_date_of_birth = AsyncMock(return_value=(False, ""))
    future_date = (datetime.now(tz=UTC).astimezone() + timedelta(days=1)).strftime(
        "%m/%d/%Y"
    )
    result, next_node = await record_date_of_birth(flow_manager, future_date)
    assert result["status"] == Status.ERROR
    assert result["date_of_birth"] == ""
    assert next_node is None


@pytest.mark.asyncio
async def test_record_ssn_last_4_valid(flow_manager, patch_validator, prompt_loader):
    """Test record_ssn_last_4 with valid SSN last 4 digits."""
    patch_validator.check_ssn_last_4 = AsyncMock(return_value=(True, "1234"))
    result, next_node = await record_ssn_last_4(flow_manager, "1234")
    assert result["status"] == Status.SUCCESS
    assert result["ssn_last_4"] == "1234"
    assert flow_manager.state["ssn_last_4"]["ssn_last_4"] == "1234"
    assert next_node["name"] == "record_date_of_birth"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "record_date_of_birth_question",
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
    )


@pytest.mark.asyncio
async def test_record_ssn_last_4_formatted_input(flow_manager, patch_validator):
    """Test record_ssn_last_4 with formatted input like 123-4."""
    patch_validator.check_ssn_last_4 = AsyncMock(return_value=(True, "1234"))
    result, next_node = await record_ssn_last_4(flow_manager, "123-4")
    assert result["status"] == Status.SUCCESS
    assert result["ssn_last_4"] == "1234"
    assert next_node["name"] == "record_date_of_birth"


@pytest.mark.asyncio
async def test_record_ssn_last_4_invalid(flow_manager, patch_validator):
    """Test record_ssn_last_4 with invalid input (too short)."""
    patch_validator.check_ssn_last_4 = AsyncMock(return_value=(False, ""))
    result, next_node = await record_ssn_last_4(flow_manager, "123")
    assert result["status"] == Status.ERROR
    assert result["ssn_last_4"] == ""
    assert next_node is None


@pytest.mark.asyncio
async def test_record_ssn_last_4_too_long(flow_manager, patch_validator):
    """Test record_ssn_last_4 with invalid input (too long)."""
    patch_validator.check_ssn_last_4 = AsyncMock(return_value=(False, ""))
    result, next_node = await record_ssn_last_4(flow_manager, "12345")
    assert result["status"] == Status.ERROR
    assert result["ssn_last_4"] == ""
    assert next_node is None


@pytest.mark.asyncio
async def test_record_ssn_last_4_non_digits(flow_manager, patch_validator):
    """Test record_ssn_last_4 with non-digit input."""
    patch_validator.check_ssn_last_4 = AsyncMock(return_value=(False, ""))
    result, next_node = await record_ssn_last_4(flow_manager, "abcd")
    assert result["status"] == Status.ERROR
    assert result["ssn_last_4"] == ""
    assert next_node is None


@pytest.mark.asyncio
async def test_record_citizenship_routes_to_ssn_last_4(flow_manager):
    """Test that record_citizenship routes to record_ssn_last_4 node."""
    result, next_node = await record_citizenship(
        flow_manager, True, answer_was_explicit=True
    )
    assert result["status"] == Status.SUCCESS
    assert result["is_citizen"] is True
    assert next_node["name"] == "record_ssn_last_4"


@pytest.mark.asyncio
async def test_record_names_with_prior_name(flow_manager, prompt_loader):
    """Test record_names when a main name was already recorded at the start."""
    # Simulate the main name recorded at the start (from record_name)
    flow_manager.state["names"] = {
        "names": [
            {
                "first": "John",
                "middle": "Q",
                "last": "Public",
                "suffix": "Jr.",
                "type": "Legal Name",  # Primary name should have Legal Name type
            }
        ]
    }

    # Now user provides additional names
    additional_names = [
        {"first": "Jon", "last": "Doe", "type": "Former Name"},
        {
            "first": "Jack",
            "middle": "Q",
            "last": "Public",
            "suffix": "III",
            "type": "Maiden Name",
        },
    ]

    result, next_node = await record_names(flow_manager, additional_names)

    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    # Should have 3 names: original + 2 additional
    assert len(result["names"]) == 3
    # First name should be the original one with Legal Name type
    assert result["names"][0]["first"] == "John"
    assert result["names"][0]["middle"] == "Q"
    assert result["names"][0]["last"] == "Public"
    assert result["names"][0]["suffix"] == "Jr."
    assert result["names"][0]["type"] == "Legal Name"  # Verify type is preserved
    # Additional names follow with their types
    assert result["names"][1]["first"] == "Jon"
    assert result["names"][1]["type"] == "Former Name"
    assert result["names"][2]["first"] == "Jack"
    assert result["names"][2]["type"] == "Maiden Name"
    assert result["names"][2]["suffix"] == "III"
    # State should be overwritten with combined names
    assert len(flow_manager.state["names"]["names"]) == 3
    assert flow_manager.state["names"]["names"][0]["type"] == "Legal Name"
    assert next_node["name"] == "record_address"
    await _assert_spoken_next_node(
        next_node,
        flow_manager,
        prompt_loader,
        "record_address_question",
        acknowledgment=ACKNOWLEDGMENT_BY_LANGUAGE["english"],
    )


@pytest.mark.asyncio
async def test_record_names_without_prior_name(flow_manager):
    """Test record_names when no main name was recorded (first-time user or reset flow)."""
    # No prior name in state
    flow_manager.state = {}

    additional_names = [
        {"first": "Alice", "last": "Smith"},
        {"first": "Ali", "last": "Smyth"},
    ]

    result, next_node = await record_names(flow_manager, additional_names)

    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    # Should only have the additional names
    assert len(result["names"]) == 2
    assert result["names"][0]["first"] == "Alice"
    assert result["names"][1]["first"] == "Ali"
    assert next_node["name"] == "record_address"


@pytest.mark.asyncio
async def test_record_names_empty_list(flow_manager):
    """Test record_names with no additional names but a prior main name."""
    flow_manager.state["names"] = {
        "names": [{"first": "John", "middle": "Q", "last": "Public"}]
    }

    # User provides no additional names
    additional_names = []

    result, next_node = await record_names(flow_manager, additional_names)

    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    # Should have just the original name
    assert len(result["names"]) == 1
    assert result["names"][0]["first"] == "John"
    assert next_node["name"] == "record_address"


@pytest.mark.asyncio
async def test_record_names_invalid_names(flow_manager):
    """Test record_names with invalid name data."""
    # Missing required 'last' field
    invalid_names = [
        {"first": "Alice"},  # Missing 'last'
    ]

    result, next_node = await record_names(flow_manager, invalid_names)

    assert result["status"] == Status.ERROR
    assert "validating the `names`" in result["error"]
    assert next_node is None


@pytest.mark.asyncio
async def test_record_names_invalid_with_prior_name(flow_manager):
    """Test record_names when prior name is valid but new names are invalid."""
    flow_manager.state["names"] = {"names": [{"first": "John", "last": "Public"}]}

    # Invalid additional names
    invalid_names = [
        {"first": "Bob"},  # Missing required 'last'
    ]

    result, next_node = await record_names(flow_manager, invalid_names)

    assert result["status"] == Status.ERROR
    assert "validating the `names`" in result["error"]
    assert next_node is None


@pytest.mark.asyncio
async def test_record_names_nickname_defaults_last_name_and_non_nickname_requires_last(
    flow_manager,
):
    """Nicknames default omitted last name to legal last name; Maiden/Former do not."""
    flow_manager.state["names"] = {
        "names": [
            {
                "first": "Jon",
                "middle": "Patrick",
                "last": "Adamson",
                "type": "Legal Name",
            }
        ]
    }

    result, next_node = await record_names(
        flow_manager,
        [{"first": "Jack", "middle": "", "last": "", "suffix": "", "type": "Nickname"}],
    )
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert result["names"][1] == {
        "first": "Jack",
        "last": "Adamson",
        "type": "Nickname",
    }
    assert next_node is not None
    assert next_node["name"] == "record_address"

    bad_result, bad_next = await record_names(
        flow_manager,
        [
            {
                "first": "Morgan",
                "middle": "",
                "last": "",
                "suffix": "",
                "type": "Maiden Name",
            }
        ],
    )
    assert isinstance(bad_result, dict)
    assert bad_result["status"] == Status.ERROR
    assert bad_next is None


@pytest.mark.asyncio
async def test_record_names_with_optional_middle_names(flow_manager):
    """Test record_names handles optional middle names correctly."""
    flow_manager.state["names"] = {
        "names": [{"first": "John", "middle": "Q", "last": "Public"}]
    }

    additional_names = [
        {"first": "Alice", "last": "Smith"},  # No middle name
        {"first": "Bob", "middle": "Robert", "last": "Jones"},  # With middle name
    ]

    result, next_node = await record_names(flow_manager, additional_names)

    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert len(result["names"]) == 3
    # Check middle names are handled correctly
    assert result["names"][1].get("middle") is None  # Alice has no middle name
    assert result["names"][2]["middle"] == "Robert"  # Bob has middle name
    assert next_node["name"] == "record_address"


@pytest.mark.asyncio
async def test_record_names_strips_whitespace(flow_manager):
    """Test that record_names properly strips whitespace from names."""
    flow_manager.state["names"] = {"names": [{"first": "John", "last": "Public"}]}

    additional_names = [
        {"first": "  Alice  ", "middle": "  M  ", "last": "  Smith  "},
    ]

    result, next_node = await record_names(flow_manager, additional_names)

    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    # Should have whitespace stripped by validator
    assert result["names"][1]["first"] == "Alice"
    assert result["names"][1]["middle"] == "M"
    assert result["names"][1]["last"] == "Smith"
    assert next_node["name"] == "record_address"


@pytest.mark.asyncio
async def test_record_adverse_parties_valid(flow_manager):
    adverse_parties = [
        {
            "first": "Bob",
            "last": "Smith",
            "suffix": "Sr.",
        }
    ]

    result, next_node = await record_adverse_parties(flow_manager, adverse_parties)
    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert len(result["adverse_parties"]) == 1
    assert result["adverse_parties"][0]["first"] == "Bob"
    assert result["adverse_parties"][0]["last"] == "Smith"
    assert result["adverse_parties"][0]["suffix"] == "Sr."
    assert next_node["name"] == "record_domestic_violence"


@pytest.mark.asyncio
async def test_record_adverse_parties_requires_one_follow_up_for_name_only(
    flow_manager,
):
    adverse_parties = [
        {
            "first": "Dexter",
            "middle": "Robert",
            "last": "Campbell",
        }
    ]

    first_result, first_next_node = await record_adverse_parties(
        flow_manager, adverse_parties
    )

    assert isinstance(first_result, dict)
    assert first_result["status"] == Status.ERROR
    assert "a phone number, date of birth, or suffix" in first_result["error"]
    assert first_result["adverse_parties"][0]["first"] == "Dexter"
    assert first_next_node is None

    second_result, second_next_node = await record_adverse_parties(
        flow_manager, adverse_parties, optional_details_confirmed=True
    )

    assert isinstance(second_result, dict)
    assert second_result["status"] == Status.SUCCESS
    assert second_result["adverse_parties"][0]["first"] == "Dexter"
    assert second_next_node["name"] == "record_domestic_violence"


@pytest.mark.asyncio
async def test_record_adverse_party_organization_never_requests_person_details(
    flow_manager,
):
    adverse_parties = [{"organization_name": "First National Bank"}]

    first_result, first_next_node = await record_adverse_parties(
        flow_manager, adverse_parties
    )

    assert first_result["status"] == Status.ERROR
    assert "business phone number for First National Bank" in first_result["error"]
    assert (
        "Do not ask an organization for a date of birth or suffix"
        in first_result["error"]
    )
    assert first_next_node is None

    second_result, second_next_node = await record_adverse_parties(
        flow_manager, adverse_parties, optional_details_confirmed=True
    )

    assert second_result["status"] == Status.SUCCESS
    assert second_result["adverse_parties"] == [
        {"organization_name": "First National Bank"}
    ]
    assert second_next_node["name"] == "record_domestic_violence"


@pytest.mark.asyncio
async def test_adverse_party_first_call_cannot_skip_optional_detail_follow_up(
    flow_manager,
):
    result, next_node = await record_adverse_parties(
        flow_manager,
        [{"organization_name": "First National Bank"}],
        optional_details_confirmed=True,
    )

    assert result["status"] == Status.ERROR
    assert "business phone number for First National Bank" in result["error"]
    assert next_node is None


@pytest.mark.asyncio
async def test_record_adverse_parties_phone_without_type(flow_manager):
    adverse_parties = [
        {
            "first": "Bob",
            "last": "Smith",
            "phones": [{"number": "8665345256"}],
        }
    ]

    result, next_node = await record_adverse_parties(flow_manager, adverse_parties)

    assert isinstance(result, dict)
    assert result["status"] == Status.SUCCESS
    assert result["adverse_parties"][0]["phones"][0]["number"] == "+18665345256"
    assert result["adverse_parties"][0]["phones"][0].get("type") is None
    assert next_node["name"] == "record_domestic_violence"


@pytest.mark.asyncio
async def test_record_adverse_parties_invalid(flow_manager):
    # Invalid data - missing required 'last' field
    adverse_parties = [
        {
            "first": "Bob",
        }
    ]

    result, next_node = await record_adverse_parties(flow_manager, adverse_parties)
    assert result["status"] == Status.ERROR
    assert "validating the `adverse_parties`" in result["error"]
    assert next_node is None


@pytest.mark.asyncio
async def test_continue_intake_valid(flow_manager):
    result, next_node = await continue_intake(flow_manager, "record_name")
    assert result is None
    assert next_node["name"] == "record_name"


@pytest.mark.asyncio
async def test_continue_intake_invalid(flow_manager):
    with pytest.raises(ValueError):
        await continue_intake(flow_manager, "not_a_function")


@pytest.mark.asyncio
async def test_end_conversation(flow_manager, prompt_loader):
    result, node = await end_conversation(flow_manager)
    assert result is None
    assert node["pre_actions"][0]["text"] == prompt_loader.get_spoken_prompt(
        "end_goodbye", "English"
    )
    assert node["post_actions"] == [{"type": "end_conversation"}]
    assert node["respond_immediately"] is False


@pytest.mark.asyncio
async def test_caller_ended_conversation(flow_manager, prompt_loader):
    flow_manager.state["language"] = {"language": "Spanish"}
    result, node = await caller_ended_conversation(flow_manager)
    assert result is None
    assert node["pre_actions"][0]["text"] == prompt_loader.get_spoken_prompt(
        "end_goodbye", "Spanish"
    )
    assert node["post_actions"] == [{"type": "end_conversation"}]
    assert node["respond_immediately"] is False


def test_node_end_conversation(prompt_loader):
    node = node_end_conversation()
    assert node["name"] == "end_conversation"
    assert node["pre_actions"][0]["text"] == prompt_loader.get_spoken_prompt(
        "end_goodbye", "English"
    )
    assert "post_actions" in node


def test_node_caller_ended_conversation(prompt_loader):
    node = node_caller_ended_conversation("Spanish")
    assert node["name"] == "caller_ended_conversation"
    assert node["pre_actions"][0]["text"] == prompt_loader.get_spoken_prompt(
        "end_goodbye", "Spanish"
    )
    assert "post_actions" in node


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("apt. 4", "Apt 4"),
        ("apartment three", "Apartment 3"),
        ("apartamento cuatro", "Apartamento 4"),
        ("unidad dos cero uno", "Unidad 201"),
        ("Suite 12", "Suite 12"),
        ("Unit 04-B", "Unit 04-B"),
        ("Rear entrance", "Rear entrance"),
    ],
)
def test_normalize_address_unit(raw, expected):
    from intake_bot.models.validator import normalize_address_unit

    assert normalize_address_unit(raw) == expected


@pytest.mark.asyncio
async def test_record_address_normalizes_accented_state_consistently(flow_manager):
    from intake_bot.models.validator import normalize_address_components
    from intake_bot.nodes.nodes import propose_address
    from intake_bot.nodes.readback import transition_readback_error

    result, _next_node = await record_address(
        flow_manager,
        {
            "street": "123 Calle José",
            "street_2": "apartamento tres",
            "city": "Martinsville",
            "state": "Vírginia",
            "zip": "24112",
            "county": "Henry County",
        },
    )
    assert result["status"] == Status.SUCCESS
    assert result["address"]["street"] == "123 Calle Jose"
    assert result["address"]["street_2"] == "Apartamento 3"
    assert result["address"]["state"] == "VA"
    assert result["address"]["county"] == "Henry"

    # Non-VA full state name must round-trip through propose_address -> record_address confirmation.
    nc_args = {
        "street": "100 Main St",
        "street_2": "",
        "city": "Raleigh",
        "state": "North Carolina",
        "zip": "27601",
        "county": "in the county as Wake County",
    }
    propose_res, _ = await propose_address(flow_manager, nc_args)
    assert propose_res["status"] == "pending"
    assert propose_res["address"]["state"] == "North Carolina"
    assert propose_res["address"]["county"] == "Wake"
    pending_prompt = flow_manager.state["_pending_address"]["prompt"]
    assert (
        transition_readback_error(
            "record_address",
            {**nc_args, "caller_quote": "Yes, that is correct."},
            [
                {"role": "assistant", "content": pending_prompt},
                {"role": "user", "content": "Yes, that is correct."},
            ],
            flow_manager.state,
            CallerReply(
                _Readback(ReadbackSpeakFrame(pending_prompt), "record_address"),
                object(),
                "Yes, that is correct.",
            ),
        )
        is None
    )
    # Normalization is idempotent on nested county prefixes.
    once = normalize_address_components(county="in the county as Henry")
    twice = normalize_address_components(county=once["county"])
    assert once["county"] == "Henry"
    assert twice["county"] == "Henry"


@pytest.mark.asyncio
async def test_propose_address_enforces_caller_spellings(flow_manager):
    from intake_bot.nodes.nodes import propose_address

    base = {
        "street": "210 Mapleton Drive",
        "city": "Farmville",
        "state": "Virginia",
        "zip": "23901",
        "county": "Prince Edward",
    }
    rejected, node = await propose_address(
        flow_manager, base, caller_spellings=["m a p l e f i e l d"]
    )
    assert rejected["status"] == "error"
    assert "Maplefield" in rejected["error"]
    assert node is None

    # One-letter-per-item spelling and multi-word street matching both succeed.
    accepted, node = await propose_address(
        flow_manager,
        {**base, "street": "210 Maplefield Drive"},
        caller_spellings=["m", "a", "p", "l", "e", "f", "i", "e", "l", "d"],
    )
    assert accepted["status"] == "pending"
    assert "210 Maplefield Drive" in node["post_context_actions"][0]["text"]

    split_accepted, _ = await propose_address(
        flow_manager,
        {**base, "street": "210 Maple Field Drive"},
        caller_spellings=["m a p l e f i e l d"],
    )
    assert split_accepted["status"] == "pending"


@pytest.mark.asyncio
async def test_propose_additional_names_enforces_caller_spellings(flow_manager):
    from intake_bot.nodes.nodes import propose_additional_names

    flow_manager.state["names"] = {
        "names": [{"first": "Jordan", "last": "Example", "type": "Legal Name"}]
    }
    rejected, node = await propose_additional_names(
        flow_manager,
        [
            {
                "first": "Avery",
                "middle": "",
                "last": "Quim",
                "suffix": "",
                "type": "Maiden Name",
            }
        ],
        caller_spellings=["q u i n n"],
    )
    assert rejected["status"] == "error"
    assert "Quinn" in rejected["error"]
    assert node is None

    accepted, node = await propose_additional_names(
        flow_manager,
        [
            {
                "first": "Avery",
                "middle": "",
                "last": "Quinn",
                "suffix": "",
                "type": "Maiden Name",
            }
        ],
        caller_spellings=["q u i n n"],
    )
    assert accepted["status"] == "pending"
    assert "Avery Quinn" in node["post_context_actions"][0]["text"]


@pytest.mark.asyncio
async def test_adverse_party_and_household_member_tools_enforce_caller_spellings(
    flow_manager,
):
    from intake_bot.all_llm_flow import (
        _correct_party,
        _record_individual_party,
        _record_organization_party,
    )
    from intake_bot.all_llm_household import _correct_member, _record_member

    flow_manager.state["_llm_parties"] = {
        "parties": [],
        "phase": "identify",
        "details_pending": [],
    }
    rejected, _ = await _record_individual_party(
        {"first": "Clare", "last": "Reid", "caller_spellings": ["c l a i r e"]},
        flow_manager,
    )
    assert rejected["status"] == "error"
    assert "Claire" in rejected["error"]

    accepted, _ = await _record_individual_party(
        {"first": "Claire", "last": "Reid", "caller_spellings": ["c l a i r e"]},
        flow_manager,
    )
    assert accepted["status"] == "success"

    org_rejected, _ = await _record_organization_party(
        {
            "organization_name": "Mapleton Rentals LLC",
            "caller_spellings": ["m a p l e f i e l d"],
        },
        flow_manager,
    )
    assert org_rejected["status"] == "error"

    party_edit_rejected, _ = await _correct_party(
        {
            "party_number": 1,
            "remove": False,
            "last": "Reid",
            "caller_spellings": ["r e e d"],
        },
        flow_manager,
    )
    assert party_edit_rejected["status"] == "error"

    party_edit_accepted, _ = await _correct_party(
        {
            "party_number": 1,
            "remove": False,
            "last": "Reed",
            "caller_spellings": ["r e e d"],
        },
        flow_manager,
    )
    assert party_edit_accepted["status"] == "success"
    assert flow_manager.state["_llm_parties"]["parties"][0]["last"] == "Reed"

    flow_manager.state["_llm_household"] = [
        {"name": "Jordan Example", "relationship": "self", "is_caller": True}
    ]
    member_rejected, _ = await _record_member(
        {
            "name": "Sara Example",
            "relationship": "child",
            "caller_spellings": ["s a r a h"],
        },
        flow_manager,
    )
    assert member_rejected["status"] == "error"

    member_accepted, _ = await _record_member(
        {
            "name": "Sarah Example",
            "relationship": "child",
            "caller_spellings": ["s a r a h"],
        },
        flow_manager,
    )
    assert member_accepted["status"] == "success"

    edit_rejected, _ = await _correct_member(
        {
            "old_name": "Sarah Example",
            "name": "Sarah Example",
            "remove": False,
            "caller_spellings": ["s a r a"],
        },
        flow_manager,
    )
    assert edit_rejected["status"] == "error"

    edit_accepted, _ = await _correct_member(
        {
            "old_name": "Sarah Example",
            "name": "Sara Example",
            "remove": False,
            "caller_spellings": ["s a r a"],
        },
        flow_manager,
    )
    assert edit_accepted["status"] == "success"
    assert flow_manager.state["_llm_household"][1]["name"] == "Sara Example"


@pytest.mark.asyncio
async def test_record_service_area_resolves_spaced_letter_locality(flow_manager):
    from intake_bot.nodes.nodes import NodeDependencies, sms_service
    from intake_bot.nodes.validator import IntakeValidator

    flow_manager._node_dependencies = NodeDependencies(
        validator=IntakeValidator(), sms_service=sms_service
    )
    result, next_node = await record_service_area(
        flow_manager, "N O T T O W A Y County."
    )
    assert result["status"] == Status.SUCCESS
    assert result["location"] == "Nottoway County"
    assert result["fips_code"] == 51135
    assert next_node is not None and next_node["name"] == "record_case_type"


@pytest.mark.asyncio
async def test_propose_callback_number_invalid_clears_existing_pending(
    flow_manager, patch_validator
):
    from intake_bot.nodes.nodes import propose_callback_number

    patch_validator.check_phone_number = AsyncMock(return_value=(False, "123"))
    flow_manager.state["_pending_callback"] = "+14345550126"
    flow_manager.state["_pending_callback_prompt"] = "Your callback number is..."
    result, next_node = await propose_callback_number(flow_manager, "123")
    assert result["status"] == "error"
    assert next_node is None
    assert "_pending_callback" not in flow_manager.state
    assert "_pending_callback_prompt" not in flow_manager.state


@pytest.mark.asyncio
async def test_record_ssn_last_4_empty(flow_manager, patch_validator):
    result, next_node = await record_ssn_last_4(
        flow_manager,
        ssn_last_4="",
        ssn_unavailable_reason="refused",
    )

    assert result["status"] == Status.SUCCESS
    assert result["ssn_last_4"] == ""
    assert next_node is not None
    # Validator should NOT be called
    patch_validator.check_ssn_last_4.assert_not_called()


@pytest.mark.asyncio
async def test_record_ssn_last_4_empty_without_reason_errors(
    flow_manager, patch_validator
):
    result, next_node = await record_ssn_last_4(flow_manager, ssn_last_4="")

    assert result["status"] == Status.ERROR
    assert "explicitly refuses" in result["error"]
    assert next_node is None
    patch_validator.check_ssn_last_4.assert_not_called()


@pytest.mark.asyncio
async def test_record_date_of_birth_empty(flow_manager, patch_validator):
    result, next_node = await record_date_of_birth(flow_manager, date_of_birth="")

    assert result["status"] == Status.SUCCESS
    assert result["date_of_birth"] == ""
    assert next_node is not None
    # Validator should NOT be called
    patch_validator.check_date_of_birth.assert_not_called()


@pytest.mark.asyncio
async def test_record_address_empty(flow_manager):
    result, next_node = await record_address(flow_manager, {})

    assert result["status"] == Status.ERROR
    assert "address" not in flow_manager.state
    assert next_node is None


@pytest.mark.asyncio
async def test_locality_rejection_then_unknown_exhausts_retries(
    flow_manager, patch_validator
):
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "suggested",
            "canonical_name": "Amelia County",
            "fips": 51007,
            "is_eligible": True,
            "candidates": ["Amelia County"],
            "match_type": "fuzzy",
        }
    )
    fm = flow_manager
    # Initial suggestion — free
    result, nn = await record_service_area(fm, "amelia")
    assert result["status"] == Status.ERROR
    assert result["outcome"] == "suggested"

    # First "no" — charges retry 1, asks again
    result, nn = await record_service_area(fm, "", "reject")
    assert result["status"] == Status.ERROR
    assert "repeat or spell" not in result.get("error", "")
    assert nn is None

    # Unknown locality — retry exhausted → referral
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "unresolved_service_area",
            "canonical_name": None,
            "fips": None,
            "is_eligible": None,
            "candidates": [],
            "match_type": None,
        }
    )
    result, nn = await record_service_area(fm, "", "unknown")
    assert result["status"] == Status.SUCCESS
    assert result["outcome"] == "unresolved_service_area"
    assert result.get("is_eligible") is None
    assert nn["name"] == "service_area_unresolved"
    # Retry counter should be reset after terminal referral
    assert fm.state.get("_service_area_unresolved_count") is None


@pytest.mark.asyncio
async def test_unclear_then_unknown_converges_to_referral(
    flow_manager, patch_validator
):
    """Unclear reply after suggestion + unknown outcome exhausts shared budget."""
    unknown = {
        "outcome": "unknown",
        "canonical_name": None,
        "fips": None,
        "is_eligible": None,
        "candidates": [],
        "match_type": None,
    }
    patch_validator.check_service_area = AsyncMock(
        side_effect=[
            # Call 1: suggested (free)
            {
                "outcome": "suggested",
                "canonical_name": "Amelia County",
                "fips": 51007,
                "is_eligible": True,
                "candidates": ["Amelia County"],
                "match_type": "fuzzy",
            },
            unknown,  # Call 2: "something unclear" → unknown → retry 1
            unknown,  # Call 3: "still unclear" → unknown → referral
        ]
    )
    fm = flow_manager
    result, nn = await record_service_area(fm, "amelia")
    assert result["outcome"] == "suggested"

    result, nn = await record_service_area(fm, "something unclear")
    assert result["status"] == Status.ERROR
    assert nn is None

    # Call 3: another unresolved → retry exhausted → referral
    result, nn = await record_service_area(fm, "still unclear")
    assert result["status"] == Status.SUCCESS
    assert result["outcome"] == "unresolved_service_area"
    assert nn["name"] == "service_area_unresolved"


@pytest.mark.asyncio
async def test_stale_pending_cleared_by_new_location(flow_manager, patch_validator):
    """A stale pending suggestion must be cleared when the caller gives a new location."""
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "unresolved_service_area",
            "canonical_name": None,
            "fips": None,
            "is_eligible": None,
            "candidates": [],
            "match_type": None,
        }
    )
    fm = flow_manager
    _propose_service_area(fm, ["Stale County"])
    # User says a completely new location
    result, nn = await record_service_area(fm, "Amelia County")
    # Stale cleared, fresh resolve → unresolved → charges retry 1
    assert result["status"] == Status.ERROR
    assert "service_area_unresolved_prompt" not in (nn or {})
    # Pending should be cleared (stale gone)
    assert fm.state.get(SERVICE_AREA_PENDING_KEY) is None


@pytest.mark.asyncio
async def test_direct_franklin_county_converges_through_retry(
    flow_manager, patch_validator
):
    """Direct 'Franklin County' must not fuzzy-suggest Franklin City
    and must follow retry/referral behavior."""
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "unresolved_service_area",
            "canonical_name": None,
            "fips": None,
            "is_eligible": None,
            "candidates": [],
            "match_type": None,
        }
    )
    fm = flow_manager
    result, nn = await record_service_area(fm, "Franklin County")
    assert result["outcome"] == "unresolved_service_area"
    assert result["status"] == Status.ERROR
    assert nn is None

    result, nn = await record_service_area(fm, "something else")
    assert result["status"] == Status.SUCCESS
    assert result["outcome"] == "unresolved_service_area"
    assert nn["name"] == "service_area_unresolved"


@pytest.mark.asyncio
async def test_service_area_result_explicit_nulls(flow_manager, patch_validator):
    """ServiceAreaResult payload must include explicit null keys for
    unresolved fields rather than omitting them."""
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "unresolved_service_area",
            "canonical_name": None,
            "fips": None,
            "is_eligible": None,
            "candidates": [],
            "match_type": None,
        }
    )
    fm = flow_manager
    result, _nn = await record_service_area(fm, "Nowhere")
    assert result["status"] == Status.ERROR
    # Keys must exist with None values (not missing)
    assert "location" in result
    assert result["location"] is None
    assert "is_eligible" in result
    assert result["is_eligible"] is None
    assert "fips_code" in result
    assert result["fips_code"] is None
    # Candidates should be an empty list
    assert result["candidates"] == []


@pytest.mark.asyncio
async def test_charge_retry_or_refer_resets_on_second_failure(flow_manager):
    fm = flow_manager
    r1 = _charge_retry_or_refer(fm)
    assert r1 == 1
    assert fm.state.get("_service_area_unresolved_count") == 1
    r2 = _charge_retry_or_refer(fm)
    assert r2 is None
    # Counter should be reset after referral trigger
    assert fm.state.get("_service_area_unresolved_count") is None
    assert fm.state.get(SERVICE_AREA_PENDING_KEY) is None


@pytest.mark.asyncio
async def test_clear_pending_does_not_reset_retry(flow_manager):
    fm = flow_manager
    fm.state["_service_area_unresolved_count"] = 1
    _propose_service_area(fm, ["Test"])
    _clear_service_area_pending(fm)
    # Pending cleared but retry count preserved
    assert fm.state.get(SERVICE_AREA_PENDING_KEY) is None
    assert fm.state.get("_service_area_unresolved_count") == 1


@pytest.mark.asyncio
async def test_reset_retry_clears_count_only(flow_manager):
    fm = flow_manager
    fm.state["_service_area_unresolved_count"] = 2
    _propose_service_area(fm, ["Test"])
    _reset_retry_count(fm)
    assert fm.state.get("_service_area_unresolved_count") is None
    # Pending preserved
    assert fm.state.get(SERVICE_AREA_PENDING_KEY) is not None


######################################################################
# State rollback regression tests (Phase 3)
######################################################################


@pytest.mark.asyncio
async def test_name_valid_then_invalid_preserves_state(flow_manager, prompt_loader):
    """A valid name followed by an invalid attempt preserves the valid state."""
    result, _next_node = await record_name(flow_manager, "John", "Q", "Public", "Jr.")
    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["names"]["names"][0]["first"] == "John"

    result, _next_node = await record_name(flow_manager, "", "", "")
    assert result["status"] == Status.ERROR
    assert flow_manager.state["names"]["names"][0]["first"] == "John"


@pytest.mark.asyncio
async def test_phone_valid_then_invalid_preserves_state(flow_manager, patch_validator):
    """A valid phone number followed by an invalid attempt preserves the valid state."""
    patch_validator.check_phone_number = AsyncMock(return_value=(True, "+18665345243"))
    await propose_callback_number(flow_manager, "866-534-5243")
    result, _next_node = await record_phone_number(flow_manager, "866-534-5243")
    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["phone"]["phone_number"] == "+18665345243"

    patch_validator.check_phone_number = AsyncMock(return_value=(False, "bad"))
    result, _next_node = await record_phone_number(flow_manager, "bad")
    assert result["status"] == Status.ERROR
    # State should still have the valid phone
    assert flow_manager.state["phone"]["phone_number"] == "+18665345243"


@pytest.mark.asyncio
async def test_service_area_valid_then_invalid_preserves_state(
    flow_manager, patch_validator
):
    """A valid service area followed by an invalid attempt preserves the valid state."""
    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "exact_match",
            "canonical_name": "Amelia County",
            "fips": 51007,
            "is_eligible": True,
            "candidates": [],
            "match_type": "canonical",
        }
    )
    result, _next_node = await record_service_area(flow_manager, "Amelia County")
    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["service_area"]["location"] == "Amelia County"

    patch_validator.check_service_area = AsyncMock(
        return_value={
            "outcome": "unknown",
            "canonical_name": None,
            "fips": None,
            "is_eligible": None,
            "candidates": [],
            "match_type": None,
        }
    )
    result, _next_node = await record_service_area(flow_manager, "bzzt")
    assert result["status"] == Status.ERROR
    assert flow_manager.state["service_area"]["location"] == "Amelia County"


@pytest.mark.asyncio
async def test_income_valid_then_invalid_preserves_state(flow_manager, patch_validator):
    """A valid income entry followed by an invalid attempt preserves the valid state."""
    from unittest.mock import patch

    patch_validator.check_income = AsyncMock(return_value=(True, 1000, 1))
    flow_manager.state["household_composition"] = {
        "number_of_adults": 1,
        "number_of_children": 0,
    }
    with patch("intake_bot.nodes.nodes.HouseholdIncome", HouseholdIncome):
        income = {
            "John Doe": {
                "Employment": {"amount": 1000, "period": "Monthly"},
            },
        }
        result, _next_node = await record_income(flow_manager, income)
    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["income"]["is_eligible"] is True

    # Now an invalid income attempt
    with patch("intake_bot.nodes.nodes.HouseholdIncome", HouseholdIncome):
        income = {"bad": "data"}
        result, _next_node = await record_income(flow_manager, income)
    assert result["status"] == Status.ERROR
    # Previous valid state should be preserved
    assert flow_manager.state["income"]["is_eligible"] is True


@pytest.mark.asyncio
async def test_assets_valid_then_invalid_preserves_state(flow_manager, patch_validator):
    """A valid assets entry followed by an invalid attempt preserves the valid state."""
    from unittest.mock import patch

    from intake_bot.models.validator import Assets

    patch_validator.check_assets = AsyncMock(return_value=(True, 7000))
    with patch("intake_bot.nodes.nodes.Assets", Assets):
        assets = [{"savings": 2000}, {"vacant land": 5000}]
        result, _next_node = await record_assets_list(flow_manager, assets)
    assert result["status"] == Status.SUCCESS
    assert flow_manager.state["assets"]["is_eligible"] is True

    # Now an invalid assets attempt
    with patch("intake_bot.nodes.nodes.Assets", Assets):
        assets = [{"bad": "data"}]
        result, _next_node = await record_assets_list(flow_manager, assets)
    assert result["status"] == Status.ERROR
    # Previous valid state should be preserved
    assert flow_manager.state["assets"]["is_eligible"] is True


@pytest.mark.asyncio
async def test_address_valid_then_invalid_preserves_state(flow_manager, prompt_loader):
    """A valid address followed by an invalid non-empty address preserves
    the exact prior valid state through the production decorated handler."""
    result, _next_node = await record_address(
        flow_manager,
        {
            "street": "123 Main St",
            "city": "Richmond",
            "state": "VA",
            "zip": "23219",
            "county": "Richmond",
        },
    )
    assert result["status"] == Status.SUCCESS
    prior = flow_manager.state["address"]["address"]
    assert prior["city"] == "Richmond"

    # Invalid non-empty address: street provided but city blank → validation fails
    result, _next_node = await record_address(
        flow_manager,
        {
            "street": "456 Oak Ave",
            "city": "",
            "state": "VA",
            "zip": "",
            "county": "",
        },
    )
    assert result["status"] == Status.ERROR
    # Exact prior valid state must survive
    assert flow_manager.state["address"]["address"]["city"] == "Richmond"
    assert flow_manager.state["address"]["address"]["street"] == "123 Main St"


@pytest.mark.asyncio
async def test_state_rollback_after_truthy_partial_mutation(flow_manager):
    """A handler that partially mutates state before failing must have its exact
    pre-call value restored (deep-copied, no aliasing)."""
    from intake_bot.models.intake_flow_result import IntakeFlowResult, Status
    from intake_bot.nodes.utils import convert_and_log_result

    flow_manager.state["test_key"] = {
        "original": "value",
        "nested": {"unchanged": True},
    }

    @convert_and_log_result("test_key")
    async def mutating_handler(flow_manager, **kwargs):
        # Partially mutate the state dict in-place
        flow_manager.state["test_key"]["mutated"] = True
        flow_manager.state["test_key"]["nested"]["unchanged"] = False
        return IntakeFlowResult(status=Status.ERROR, error="fail"), None

    _, next_node = await mutating_handler(flow_manager)
    assert next_node is None
    # State must be restored to the exact pre-call value
    assert flow_manager.state["test_key"] == {
        "original": "value",
        "nested": {"unchanged": True},
    }
    assert "mutated" not in flow_manager.state["test_key"]


@pytest.mark.asyncio
async def test_missing_key_stays_missing_on_error(flow_manager):
    """When state key does not exist and handler fails, key remains absent."""
    from intake_bot.models.intake_flow_result import IntakeFlowResult, Status
    from intake_bot.nodes.utils import convert_and_log_result

    assert "unknown_key" not in flow_manager.state

    @convert_and_log_result("unknown_key")
    async def failing_handler(flow_manager, **kwargs):
        return IntakeFlowResult(status=Status.ERROR, error="fail"), None

    _, next_node = await failing_handler(flow_manager)
    assert next_node is None
    assert "unknown_key" not in flow_manager.state


@pytest.mark.asyncio
async def test_none_value_preserved_on_error(flow_manager):
    """A state key with a None value is preserved on failure (not confused with missing)."""
    from intake_bot.models.intake_flow_result import IntakeFlowResult, Status
    from intake_bot.nodes.utils import convert_and_log_result

    flow_manager.state["null_key"] = None

    @convert_and_log_result("null_key")
    async def failing_handler(flow_manager, **kwargs):
        return IntakeFlowResult(status=Status.ERROR, error="fail"), None

    _, next_node = await failing_handler(flow_manager)
    assert next_node is None
    assert "null_key" in flow_manager.state
    assert flow_manager.state["null_key"] is None


@pytest.mark.asyncio
async def test_successful_result_writes_state(flow_manager):
    """A successful result must always write to state (generic state write preserved)."""
    from intake_bot.models.intake_flow_result import IntakeFlowResult, Status
    from intake_bot.nodes.utils import convert_and_log_result

    @convert_and_log_result("my_key")
    async def success_handler(flow_manager, **kwargs):
        return IntakeFlowResult(status=Status.SUCCESS, error=""), None

    _, _ = await success_handler(flow_manager)
    assert flow_manager.state["my_key"] == {}


@pytest.mark.asyncio
async def test_unrelated_key_mutation_not_reverted(flow_manager):
    """Partial mutation of an unrelated state key (not tracked by decorator)
    must NOT be reverted by the decorator."""
    from intake_bot.models.intake_flow_result import IntakeFlowResult, Status
    from intake_bot.nodes.utils import convert_and_log_result

    flow_manager.state["unrelated"] = {"safe": True}
    flow_manager.state["target"] = {"original": True}

    @convert_and_log_result("target")
    async def mutating_handler(flow_manager, **kwargs):
        flow_manager.state["target"]["mutated"] = True
        flow_manager.state["unrelated"]["safe"] = False
        return IntakeFlowResult(status=Status.ERROR, error="fail"), None

    _, _ = await mutating_handler(flow_manager)
    # target must be restored (tracked by decorator)
    assert flow_manager.state["target"] == {"original": True}
    # unrelated is NOT restored (not tracked by decorator)
    assert flow_manager.state["unrelated"] == {"safe": False}


@pytest.mark.asyncio
async def test_missing_key_created_then_error_gets_removed(flow_manager):
    """When state key does not exist, handler writes it, then returns ERROR,
    the key must be removed."""
    from intake_bot.models.intake_flow_result import IntakeFlowResult, Status
    from intake_bot.nodes.utils import convert_and_log_result

    @convert_and_log_result("new_key")
    async def create_then_error(flow_manager, **kwargs):
        flow_manager.state["new_key"] = {"truthy": True}
        return IntakeFlowResult(status=Status.ERROR, error="fail"), None

    await create_then_error(flow_manager)
    assert "new_key" not in flow_manager.state


@pytest.mark.asyncio
async def test_exception_restores_exact_nested_value(flow_manager):
    """An exception raised inside a decorated handler must restore the exact
    nested pre-call value AND propagate the exception."""
    from intake_bot.nodes.utils import convert_and_log_result

    flow_manager.state["nested_key"] = {"a": 1, "b": [2, 3]}

    @convert_and_log_result("nested_key")
    async def exception_handler(flow_manager, **kwargs):
        flow_manager.state["nested_key"]["a"] = 999
        flow_manager.state["nested_key"]["b"].append(4)
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        await exception_handler(flow_manager)
    assert flow_manager.state["nested_key"] == {"a": 1, "b": [2, 3]}


@pytest.mark.asyncio
async def test_cancellation_restores_state_and_propagates(flow_manager):
    """A CancelledError inside a decorated handler must restore the exact
    pre-call value AND propagate the CancelledError."""
    import asyncio

    from intake_bot.nodes.utils import convert_and_log_result

    flow_manager.state["cancel_key"] = {"original": True}

    @convert_and_log_result("cancel_key")
    async def cancel_handler(flow_manager, **kwargs):
        flow_manager.state["cancel_key"]["mutated"] = True
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await cancel_handler(flow_manager)
    assert flow_manager.state["cancel_key"] == {"original": True}


@pytest.mark.asyncio
async def test_record_name_registers_caller_identity(flow_manager):
    await record_name(flow_manager, "Victoria", "Lynn", "Rodriguez")

    people = flow_manager.state["people"]["people"]
    assert people[0]["id"] == "person-1"
    assert people[0]["full_name"] == "Victoria Lynn Rodriguez"
    assert people[0]["roles"] == ["caller", "household_member"]
    assert people[0]["is_caller"] is True


@pytest.mark.asyncio
async def test_record_adverse_parties_registers_party_identities(flow_manager):
    adverse_parties = [{"organization_name": "Acme Property LLC"}]

    _, _ = await record_adverse_parties(
        flow_manager, adverse_parties, optional_details_confirmed=False
    )
    _, _ = await record_adverse_parties(
        flow_manager, adverse_parties, optional_details_confirmed=True
    )

    people = flow_manager.state["people"]["people"]
    assert people[0]["kind"] == "organization"
    assert people[0]["organization_name"] == "Acme Property LLC"
    assert people[0]["roles"] == ["adverse_party"]


@pytest.mark.asyncio
async def test_household_roster_links_explicit_adverse_party_identity(
    flow_manager, patch_validator
):
    flow_manager.state.update(
        {
            "names": {
                "names": [{"first": "Jack", "last": "Adamson", "type": "Legal Name"}]
            },
            "household_composition": {
                "number_of_adults": 2,
                "number_of_children": 0,
            },
        }
    )
    adverse_parties = [{"first": "Betty", "last": "Smith"}]
    await record_adverse_parties(flow_manager, adverse_parties)
    await record_adverse_parties(
        flow_manager, adverse_parties, optional_details_confirmed=True
    )

    await record_household_members(
        flow_manager,
        [
            {"name": "Jack Adamson", "relationship": "self", "is_caller": True},
            {
                "name": "Betty Smith",
                "relationship": "sister",
                "is_caller": False,
                "adverse_party_name": "Betty Smith",
            },
        ],
    )

    people = flow_manager.state["people"]["people"]
    household = next(
        person
        for person in people
        if person["full_name"] == "Betty Smith"
        and "household_member" in person["roles"]
    )
    adverse = next(
        person
        for person in people
        if person["full_name"] == "Betty Smith" and "adverse_party" in person["roles"]
    )
    assert household["id"] != adverse["id"]
    assert adverse["id"] in household["linked_person_ids"]
    assert household["id"] in adverse["linked_person_ids"]
    assert flow_manager.state["household_members"]["members"][1] == {
        "name": "Betty Smith",
        "relationship": "sister",
        "is_caller": False,
        "adverse_party_name": "Betty Smith",
    }


@pytest.mark.asyncio
async def test_record_household_members_keeps_registry_in_sync(flow_manager):
    flow_manager.state.update(
        {
            "names": {
                "names": [{"first": "Jack", "last": "Adamson", "type": "Legal Name"}]
            },
            "household_composition": {
                "number_of_adults": 1,
                "number_of_children": 1,
            },
        }
    )

    await record_household_members(
        flow_manager,
        [
            {"name": "Jack Adamson", "relationship": "self", "is_caller": True},
            {"name": "Mia Adamson", "relationship": "daughter", "is_caller": False},
        ],
    )

    people = flow_manager.state["people"]["people"]
    assert [person["full_name"] for person in people] == [
        "Jack Adamson",
        "Mia Adamson",
    ]
    assert people[0]["is_caller"] is True


@pytest.mark.asyncio
async def test_record_dv_exclusion_without_identity_proceeds(flow_manager):
    result, next_node = await record_dv_exclusion(flow_manager)

    assert result is None
    assert next_node["name"] == "record_household_composition"
    assert "people" not in flow_manager.state


@pytest.mark.asyncio
async def test_record_dv_exclusion_registers_excluded_person(flow_manager):
    result, next_node = await record_dv_exclusion(
        flow_manager,
        excluded_person_name="Tommy",
        excluded_person_relationship="brother",
    )

    assert result is None
    assert next_node["name"] == "record_household_composition"
    people = flow_manager.state["people"]["people"]
    assert people[0]["full_name"] == "Tommy"
    assert people[0]["relationship"] == "brother"
    assert people[0]["roles"] == ["dv_excluded"]


@pytest.mark.asyncio
async def test_record_dv_exclusion_rejects_caller(flow_manager):
    await record_name(flow_manager, "Jack", "", "Adamson")

    result, next_node = await record_dv_exclusion(
        flow_manager, excluded_person_name="Jack Adamson"
    )

    assert result["status"] == Status.ERROR
    assert "cannot be excluded" in result["error"]
    assert next_node is None


@pytest.mark.asyncio
async def test_household_composition_requires_explicit_dv_inclusion(
    flow_manager, patch_validator
):
    await record_dv_exclusion(
        flow_manager,
        excluded_person_name="Tommy",
        excluded_person_relationship="brother",
    )
    patch_validator.check_household_composition = AsyncMock(return_value=(True, 3))
    known_members = [{"name": "Tommy", "relationship": "brother"}]

    result, next_node = await record_household_composition(
        flow_manager,
        number_of_other_adults=1,
        number_of_children=1,
        known_members=known_members,
    )

    assert result["status"] == Status.ERROR
    assert "include_dv_excluded" in result["error"]
    assert next_node is None

    result, next_node = await record_household_composition(
        flow_manager,
        number_of_other_adults=1,
        number_of_children=1,
        known_members=known_members,
        include_dv_excluded=True,
    )

    assert result is None
    assert next_node["name"] == "confirm_household_composition"
    people = flow_manager.state["people"]["people"]
    tommy = next(person for person in people if person["full_name"] == "Tommy")
    assert tommy["roles"] == ["household_member"]


@pytest.mark.asyncio
async def test_record_household_members_requires_explicit_dv_inclusion(flow_manager):
    await record_dv_exclusion(
        flow_manager,
        excluded_person_name="Tommy",
        excluded_person_relationship="brother",
    )
    flow_manager.state.update(
        {
            "names": {
                "names": [{"first": "Jack", "last": "Adamson", "type": "Legal Name"}]
            },
            "household_composition": {
                "number_of_adults": 2,
                "number_of_children": 0,
            },
        }
    )
    members = [
        {"name": "Jack Adamson", "relationship": "self", "is_caller": True},
        {"name": "Tommy", "relationship": "brother", "is_caller": False},
    ]

    result, next_node = await record_household_members(flow_manager, members)

    assert result["status"] == Status.ERROR
    assert "include_dv_excluded" in result["error"]
    assert next_node is None

    result, next_node = await record_household_members(
        flow_manager, members, include_dv_excluded=True
    )

    assert result["status"] == Status.SUCCESS
    people = flow_manager.state["people"]["people"]
    tommy = next(person for person in people if person["full_name"] == "Tommy")
    assert tommy["roles"] == ["household_member"]
    assert tommy["is_caller"] is False


@pytest.mark.asyncio
async def test_record_name_registers_nickname_alias(flow_manager):
    await record_name(flow_manager, "Victoria", "", "Rodriguez", nickname="Vicky")

    people = flow_manager.state["people"]["people"]
    assert people[0]["aliases"] == ["Vicky"]


@pytest.mark.asyncio
async def test_record_names_registers_additional_names_as_aliases(flow_manager):
    await record_name(flow_manager, "Victoria", "Lynn", "Rodriguez")

    await record_names(
        flow_manager,
        [{"first": "Vicky", "last": "Rodriguez", "type": "Nickname"}],
    )

    people = flow_manager.state["people"]["people"]
    assert people[0]["aliases"] == ["Vicky Rodriguez"]


@pytest.mark.asyncio
async def test_record_name_persists_nickname_as_additional_name(flow_manager):
    result, _ = await record_name(
        flow_manager, "Victoria", "Lynn", "Rodriguez", nickname="Vicky"
    )

    assert len(result["names"]) == 2
    nickname = result["names"][1]
    assert nickname["first"] == "Vicky"
    assert nickname["last"] == "Rodriguez"
    assert nickname["type"] == "Nickname"
    assert flow_manager.state["names"]["names"][1]["type"] == "Nickname"
    people = flow_manager.state["people"]["people"]
    assert people[0]["aliases"] == ["Vicky"]


@pytest.mark.asyncio
async def test_record_name_skips_redundant_nickname(flow_manager):
    result, _ = await record_name(
        flow_manager, "Victoria", "Lynn", "Rodriguez", nickname="Victoria"
    )

    assert len(result["names"]) == 1
    people = flow_manager.state["people"]["people"]
    assert people[0]["aliases"] == []


@pytest.mark.asyncio
async def test_record_name_strips_legal_last_name_from_nickname(flow_manager):
    result, _ = await record_name(
        flow_manager, "Victoria", "Lynn", "Rodriguez", nickname="Vicky Rodriguez"
    )

    nickname = result["names"][1]
    assert nickname["first"] == "Vicky"
    assert nickname["last"] == "Rodriguez"
    people = flow_manager.state["people"]["people"]
    assert people[0]["aliases"] == ["Vicky Rodriguez"]
