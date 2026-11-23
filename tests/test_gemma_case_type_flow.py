"""Offline, fixed-reply checks through both conversational tool dispatch paths."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
    TranscriptionFrame,
    UserIdleTimeoutUpdateFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    UserWaitingTimeoutUpdateFrame,
)

from intake_bot.bot import AllLLMService, IdleRetryHandler, register_waiting_reassurance
from intake_bot.nodes.case_type import ANSWER_TOOL, CORRECTION_TOOL, ISSUE_TOOL
from intake_bot.nodes.nodes import NodeDependencies, node_record_case_type
from intake_bot.nodes.validator import IntakeValidator
from intake_bot.services.gemma_classifier import GemmaCaseClassifier
from intake_bot.services.legalserver import _build_matter_payload, _intake_review_text
from intake_bot.testing.text_pipeline import TextSession
from intake_bot.utils.node_prompts import NodePrompts
from tests.fixtures.tool_stream import chunk, replay_client, tool_response
from tests.fixtures.tool_stream import tool as tool_delta


def speak(text):
    return [chunk({"content": text}), chunk(finish_reason="stop")]


def tool(name, **args):
    return tool_response(name=name, arguments=args)[1:]


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["English", "Spanish"])
@pytest.mark.parametrize(
    "scenario",
    [
        "match",
        "clarify",
        "unclear",
        "reconfirm",
        "timeout",
        "exclusion",
        "correction",
        "refusal",
        "off_topic",
        "duplicate",
        "no_extra_question",
    ],
)
async def test_case_type_interview(language, scenario):
    spanish = language == "Spanish"
    issue = (
        "Tengo un problema con mi arrendador."
        if spanish
        else "I have a problem with my landlord."
    )
    answer = "La vivienda es privada." if spanish else "It's a private rental."
    question = "¿Es un alquiler privado?" if spanish else "Is this a private rental?"
    if scenario == "reconfirm":
        issue = "Quiero una pizza." if spanish else "I want a pizza."
        answer = "No necesito ayuda legal." if spanish else "I don't need legal help."
        question = (
            "¿Qué ayuda legal busca, si es que necesita alguna?"
            if spanish
            else "What legal help, if any, are you looking for?"
        )
    elif scenario == "unclear":
        answer = "No sé." if spanish else "I don't know."
    elif scenario == "correction":
        answer = (
            "No es eso. Ahora necesito ayuda con la bancarrota."
            if spanish
            else "That's not it. I need help with bankruptcy instead."
        )
    elif scenario == "refusal":
        answer = "Prefiero no responder." if spanish else "I'd rather not answer."
    elif scenario == "off_topic":
        answer = "Ayer llovió." if spanish else "It rained yesterday."
    elif scenario == "match":
        issue = (
            "Mi arrendador privado quiere desalojarme."
            if spanish
            else "My private landlord is evicting me."
        )
    elif scenario == "exclusion":
        issue = (
            "Me acusan de un delito."
            if spanish
            else "I'm being prosecuted for a crime."
        )

    first_replies = {
        "match": '{"choice":"Private Landlord/Tenant"}',
        "timeout": TimeoutError(),
        "exclusion": '{"choice":"Criminal Defense"}',
        "reconfirm": '{"choice":"no_legal_issue"}',
    }
    follow_replies = {
        "clarify": '{"choice":"Private Landlord/Tenant"}',
        "unclear": '{"choice":"needs_clarification"}',
        "reconfirm": '{"choice":"no_legal_issue"}',
        "correction": '{"choice":"Bankruptcy/Debtor Relief"}',
        "refusal": '{"choice":"Private Landlord/Tenant"}',
        "off_topic": '{"choice":"needs_clarification"}',
        "duplicate": '{"choice":"Private Landlord/Tenant"}',
        "no_extra_question": '{"choice":"Private Landlord/Tenant"}',
    }
    responses = [first_replies.get(scenario, '{"choice":"needs_clarification"}')]
    if scenario in follow_replies:
        if scenario != "reconfirm":
            responses.append(json.dumps({"question": question}))
        responses.append(follow_replies[scenario])

    chat = AsyncMock(side_effect=responses)
    conversational = [tool(ISSUE_TOOL, case_description="Invented summary")]
    if scenario == "duplicate":
        conversational.append(
            [
                chunk(
                    {
                        "tool_calls": [
                            tool_delta(
                                0, id="answer-one", name=ANSWER_TOOL, arguments="{}"
                            ),
                            tool_delta(
                                1, id="answer-two", name=ANSWER_TOOL, arguments="{}"
                            ),
                        ]
                    }
                ),
                chunk(finish_reason="tool_calls"),
            ]
        )
    elif scenario == "no_extra_question":
        conversational.append(speak("Can you please repeat everything?"))
    elif scenario in follow_replies:
        conversational.append(
            tool(
                CORRECTION_TOOL if scenario == "correction" else ANSWER_TOOL,
                caller_text="Invented answer",
            )
        )
    next_question = (
        "¿Quién está del otro lado de este asunto legal?"
        if spanish
        else "Who is on the other side of this legal issue?"
    )
    conversational.append(speak(next_question))

    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(*conversational) as (client, _):
        llm._client = client
        async with TextSession(
            llm=llm,
            initial_node=node_record_case_type(),
            flush_timeout_secs=2,
            node_dependencies=NodeDependencies(
                IntakeValidator(GemmaCaseClassifier(chat)), Mock()
            ),
        ) as session:
            session.flow_manager.state.update(
                {
                    "language": {"language": language},
                    "names": {"names": [{"first": "Unrelated", "last": "Person"}]},
                }
            )
            opening = await session.start()
            assert opening.assistant_text == (
                NodePrompts().get_spoken_prompt("record_case_type_question", language),
            )
            turn = await session.send_user_turn(issue)
            if scenario in follow_replies:
                assert turn.error is None
                assert turn.current_node == "clarify_case_type"
                assert turn.assistant_text == (question,)
                assert "case_type" not in turn.state
                turn = await session.send_user_turn(answer)

    assert turn.error is None
    assert turn.current_node == "record_adverse_parties"
    assert len(turn.assistant_text) == 1
    assert turn.assistant_text[0] != question
    assert chat.await_count == len(responses)
    calls = [json.loads(call.args[1]) for call in chat.await_args_list]
    assert calls[0] == {"language": "es" if spanish else "en", "description": issue}
    case = turn.state["case_type"]
    assert case["case_description"] == (answer if scenario == "correction" else issue)
    if scenario in follow_replies:
        if scenario == "correction":
            assert calls[-1] == {**calls[0], "description": answer}
        else:
            assert calls[-1] == {
                **calls[0],
                "follow_up_question": question,
                "caller_answer": answer,
            }
    if scenario in ("match", "clarify", "correction", "duplicate", "no_extra_question"):
        assert case["legal_problem_code"] == (
            "01 Bankruptcy/Debtor Relief"
            if scenario == "correction"
            else "63 Private Landlord/Tenant"
        )
    else:
        assert case["is_eligible"] is None
        assert case["requires_review"] is True
        assert (
            case["review_reason"]
            == {
                "unclear": "still_unclear",
                "reconfirm": "no_legal_issue",
                "timeout": "classifier_unavailable",
                "exclusion": "potential_exclusion",
                "refusal": "still_unclear",
                "off_topic": "still_unclear",
            }[scenario]
        )
        if scenario == "timeout":
            assert case["classifier_failure"] == "timeout"
        if scenario in ("unclear", "reconfirm"):
            assert case["clarification_answer"] == answer
        payload = _build_matter_payload(
            json.loads(
                json.dumps(
                    {
                        **turn.state,
                        "address": {"address": {"city": "Richmond", "state": "VA"}},
                    }
                )
            )
        )
        assert payload["case_disposition"] == "Incomplete Intake"
        assert "legal_problem_code" not in payload and "rejection_reason" not in payload
        review_note = _intake_review_text(turn.state)
        assert f"Case type requires review: {case['review_reason']}." in review_note
        if scenario == "timeout":
            assert "Classifier failure: timeout." in review_note


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["match", "timeout", "interruption", "empty_turn"])
async def test_classifier_work_does_not_consume_caller_idle_retries(scenario):
    entered_classifier = asyncio.Event()
    finish_classifier = asyncio.Event()
    idle_reminder = asyncio.Event()
    idle_frames = []
    user_muted = asyncio.Event()
    blank_turn = asyncio.Event()
    idle_retry = IdleRetryHandler()
    idle_timeout = 0.1
    issue = "My private landlord is evicting me."
    next_question = "Who is on the other side of this legal issue?"

    async def classify(*args):
        entered_classifier.set()
        await finish_classifier.wait()
        if scenario == "timeout":
            raise TimeoutError
        return '{"choice":"Private Landlord/Tenant"}'

    chat = AsyncMock(side_effect=classify)
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(tool(ISSUE_TOOL), speak(next_question)) as (
        client,
        requests,
    ):
        llm._client = client
        async with TextSession(
            llm=llm,
            initial_node=node_record_case_type(),
            node_dependencies=NodeDependencies(
                IntakeValidator(GemmaCaseClassifier(chat)), Mock()
            ),
        ) as session:
            user = session.context_aggregator.user()

            @user.event_handler("on_user_mute_started")
            async def mark_muted(aggregator):
                user_muted.set()

            @user.event_handler("on_user_turn_stopped")
            async def capture_blank_turn(aggregator, strategy, message):
                if not message.content:
                    blank_turn.set()

            @user.event_handler("on_user_turn_idle")
            async def queue_idle_reminder(aggregator):
                frames = idle_retry.next_frames("English")
                idle_frames.extend(frames)
                await session.worker.queue_frames(frames)
                idle_reminder.set()

            opening = await session.start()
            assert opening.assistant_text == (
                "In a few words, please describe the issue you need help with.",
            )
            await session.worker.queue_frame(UserIdleTimeoutUpdateFrame(idle_timeout))
            turn_task = asyncio.create_task(session.send_user_turn(issue))
            try:
                await asyncio.wait_for(entered_classifier.wait(), timeout=2)
                instructions = " ".join(
                    message.get("content", "") for message in requests[0]["messages"]
                )
                assert "Do not look up a category" in instructions
                assert "ASYNC TOOLS:" in instructions
                assert ISSUE_TOOL in [
                    tool["function"]["name"] for tool in requests[0]["tools"]
                ]
                if scenario == "interruption":
                    # Transport input is muted during the call. Exercise an
                    # interruption that actually reaches the LLM service.
                    await llm.queue_frame(InterruptionFrame())
                if scenario == "empty_turn":
                    await asyncio.wait_for(user_muted.wait(), timeout=2)
                    await session.worker.queue_frames(
                        [UserStartedSpeakingFrame(), UserStoppedSpeakingFrame()]
                    )
                # No audio transport in this harness; supply the speaking edge
                # that would otherwise arm caller idle detection.
                await session.worker.queue_frame(BotStoppedSpeakingFrame())
                assert await session.worker.flush_pipeline(timeout=2)
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(
                        idle_reminder.wait(), timeout=3 * idle_timeout
                    )
                assert not idle_frames
                assert not blank_turn.is_set()
                assert chat.await_count == 1
                assert len(requests) == 1

                finish_classifier.set()
                turn = await turn_task
                assert turn.assistant_text == (next_question,)
                assert turn.state["case_type"]["case_description"] == issue
                if scenario == "timeout":
                    assert turn.state["case_type"]["classifier_failure"] == "timeout"
                else:
                    assert turn.state["case_type"]["legal_problem_code"] == (
                        "63 Private Landlord/Tenant"
                    )
                assert not idle_frames
                await session.worker.queue_frame(BotStoppedSpeakingFrame())
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(
                        idle_reminder.wait(), timeout=idle_timeout / 2
                    )
                await asyncio.wait_for(idle_reminder.wait(), timeout=2)
                assert len(idle_frames) == 1
                assert idle_frames[0].text == NodePrompts().get_spoken_prompt(
                    "idle_retry_first", "English"
                )
                if scenario == "empty_turn":
                    # Once unmuted, a blank final transcript reaches the
                    # separate empty-turn event without another model run.
                    await session.worker.queue_frames(
                        [
                            UserStartedSpeakingFrame(),
                            TranscriptionFrame(
                                text=" ", user_id="caller", timestamp="", finalized=True
                            ),
                            UserStoppedSpeakingFrame(),
                        ]
                    )
                    await asyncio.wait_for(blank_turn.wait(), timeout=2)
                    assert len(requests) == 2
                    assert chat.await_count == 1
            finally:
                if not turn_task.done():
                    turn_task.cancel()
                await asyncio.gather(turn_task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "reassurance"),
    [
        ("English", "One moment, please."),
        ("Spanish", "Un momento, por favor."),
    ],
)
async def test_waiting_reassurance_speaks_once_without_another_model_run(
    language, reassurance
):
    started = asyncio.Event()
    release = asyncio.Event()
    waited_again = asyncio.Event()
    waiting_events = 0
    issue = (
        "Mi arrendador quiere desalojarme."
        if language == "Spanish"
        else "My landlord is evicting me."
    )
    next_question = (
        "¿Quién está del otro lado de este asunto legal?"
        if language == "Spanish"
        else "Who is on the other side of this legal issue?"
    )

    async def classify(*args):
        started.set()
        await release.wait()
        return '{"choice":"Private Landlord/Tenant"}'

    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(tool(ISSUE_TOOL), speak(next_question)) as (
        client,
        requests,
    ):
        llm._client = client
        async with TextSession(
            llm=llm,
            initial_node=node_record_case_type(),
            node_dependencies=NodeDependencies(
                IntakeValidator(GemmaCaseClassifier(AsyncMock(side_effect=classify))),
                Mock(),
            ),
        ) as session:
            session.flow_manager.state["language"] = {"language": language}

            async def speak_reassurance(frame):
                assert frame.append_to_context is False
                await session.worker.queue_frames(
                    [frame, BotStartedSpeakingFrame(), BotStoppedSpeakingFrame()]
                )

            user = session.context_aggregator.user()
            register_waiting_reassurance(user, lambda: language, speak_reassurance)

            @user.event_handler("on_user_waiting")
            async def count_waiting_event(aggregator):
                nonlocal waiting_events
                waiting_events += 1
                if waiting_events == 2:
                    waited_again.set()

            opening = await session.start()
            assert opening.assistant_text == (
                NodePrompts().get_spoken_prompt("record_case_type_question", language),
            )
            await session.worker.queue_frame(UserWaitingTimeoutUpdateFrame(0.05))
            turn_task = asyncio.create_task(session.send_user_turn(issue))
            try:
                await asyncio.wait_for(started.wait(), timeout=2)
                await asyncio.wait_for(waited_again.wait(), timeout=2)
                assert await session.worker.flush_pipeline(timeout=2)
                assert session.assistant_transcript.count(reassurance) == 1
                assert len(requests) == 1
                release.set()
                turn = await turn_task
                assert turn.assistant_text == (reassurance, next_question)
                assert turn.state["case_type"]["case_description"] == issue
            finally:
                if not turn_task.done():
                    turn_task.cancel()
                await asyncio.gather(turn_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_correction_clears_a_previously_saved_code_even_if_classifier_is_unavailable():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    chat = AsyncMock(
        side_effect=['{"choice":"Private Landlord/Tenant"}', TimeoutError()]
    )
    first = "My private landlord is evicting me."
    replacement = "Actually, I called about the wrong thing. I need help with unpaid wages instead."
    opening = speak("Who is on the other side of this legal issue?")
    responses = [
        tool(ISSUE_TOOL, case_description=first),
        opening,
        tool(CORRECTION_TOOL, case_description=replacement),
        opening,
    ]
    async with replay_client(*responses) as (client, _):
        llm._client = client
        async with TextSession(
            llm=llm,
            initial_node=node_record_case_type(),
            flush_timeout_secs=2,
            node_dependencies=NodeDependencies(
                IntakeValidator(GemmaCaseClassifier(chat)), Mock()
            ),
        ) as session:
            await session.start()
            assert (await session.send_user_turn(first)).state["case_type"][
                "legal_problem_code"
            ] == "63 Private Landlord/Tenant"
            corrected = await session.send_user_turn(replacement)
    assert corrected.error is None
    assert corrected.current_node == "record_adverse_parties"
    assert corrected.state["case_type"] == {
        "case_description": replacement,
        "is_eligible": None,
        "requires_review": True,
        "review_reason": "classifier_unavailable",
        "classifier_failure": "timeout",
    }
    assert chat.await_count == 2


def test_pending_case_type_does_not_erase_an_independent_screening_result():
    payload = _build_matter_payload(
        {
            "names": {"names": [{"first": "Avery", "last": "Example"}]},
            "address": {"address": {"city": "Richmond", "state": "VA"}},
            "income": {"is_eligible": False},
            "case_type": {
                "requires_review": True,
                "is_eligible": None,
                "legal_problem_code": "63 Private Landlord/Tenant",
            },
        }
    )
    assert payload["case_disposition"] == "Rejected"
    assert payload["rejection_reason"] == {"lookup_value_name": "Over Income"}
    assert "legal_problem_code" not in payload


def test_unresolved_service_area_is_not_marked_out_of_service_area():
    unresolved = _build_matter_payload(
        {
            "names": {"names": [{"first": "Avery", "last": "Example"}]},
            "service_area": {
                "outcome": "unresolved_service_area",
                "is_eligible": None,
            },
        }
    )
    assert unresolved is not None
    assert unresolved["rejection_reason"] == {"lookup_value_name": "Other"}

    unserved = _build_matter_payload(
        {
            "names": {"names": [{"first": "Avery", "last": "Example"}]},
            "service_area": {
                "location": "North Carolina",
                "outcome": "unserved",
                "is_eligible": False,
            },
        }
    )
    assert unserved is not None
    assert unserved["rejection_reason"] == {"lookup_value_name": "Out of Service Area"}
