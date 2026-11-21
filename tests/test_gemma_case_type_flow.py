"""Offline, fixed-reply checks through both conversational tool dispatch paths."""

import json
from unittest.mock import AsyncMock, Mock

import pytest

from intake_bot.bot import AllLLMService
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
