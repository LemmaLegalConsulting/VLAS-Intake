"""Fault injection at the caller-stop settlement boundary."""

import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

from intake_bot.bot import AllLLMService
from intake_bot.nodes.case_type import _clarification_node
from intake_bot.nodes.nodes import (
    node_record_adverse_parties,
    node_record_assets_receives_benefits,
    node_record_case_type,
    node_record_citizenship,
    node_record_date_of_birth,
    node_record_income,
    node_record_ssn_last_4,
)
from intake_bot.nodes.validator import IntakeValidator
from intake_bot.services.gemma_classifier import (
    Matched,
    NoLegalIssue,
    Unavailable,
)
from intake_bot.services.legalserver import _intake_review_text
from intake_bot.testing.text_pipeline import (
    ScriptedFunctionCall,
    ScriptedLLMResponse,
    ScriptedLLMService,
    TextSession,
)
from tests.test_all_llm_income_transitions import spoken


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "conditional",
    [
        "Only if you are done, please hang up.",
        "Yes, once you have my address, please hang up.",
        "Sí, una vez que tenga mi dirección. Cuelgue, por favor.",
        "Yes, as soon as you have my address, please hang up.",
        "Sí, tan pronto como tenga mi dirección, cuelgue por favor.",
    ],
)
async def test_conditional_reply_during_stop_clarification_is_not_consent(conditional):
    question = "Do you receive Medicaid, SSI, or TANF?"
    llm = ScriptedLLMService([ScriptedLLMResponse(text=question)])
    async with TextSession(
        llm=llm, initial_node=node_record_assets_receives_benefits()
    ) as session:
        initial = await session.start()
        await session.send_user_turn("Maybe I should hang up.")
        turn = await session.send_user_turn(conditional)
        assert turn.assistant_text == ("Do you want me to end the call?",)
        assert turn.state == initial.state
        assert not session.finished
        stopped = await session.send_user_turn("Please hang up.")
        assert stopped.assistant_text == ("Goodbye.",)
        assert session.finished


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "propose_candidate"),
    [
        ("Appreciate your help. Please hang up.", True),
        ("Asi es, gracias. Cuelgue, por favor.", False),
    ],
)
async def test_model_explicit_flag_cannot_replace_held_citizenship(
    reply, propose_candidate
):
    candidate = ScriptedLLMResponse(
        function_call=ScriptedFunctionCall(
            "record_citizenship",
            {"is_a_us_citizen": True, "answer_was_explicit": True},
        )
    )
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="Are you a United States citizen?"),
            *([candidate] if propose_candidate else []),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_citizenship",
                    {"is_a_us_citizen": False, "answer_was_explicit": True},
                )
            ),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_citizenship()) as session:
        await session.start()
        await session.send_user_turn(
            "No, I am not a US citizen. Maybe I should hang up."
        )
        turn = await session.send_user_turn(reply)
        assert session.finished
        assert turn.state["citizenship"]["is_citizen"] is False
        assert "caller_unconfirmed_answer" not in turn.state
        assert len(llm.calls) == (3 if propose_candidate else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "held_answer", "prefix", "expected"),
    [
        ("Do you receive Medicaid?", "I receive Medicaid.", "No, I don't.", True),
        (
            "Are you currently receiving Medicaid, SSI, or TANF?",
            "I receive SSI.",
            "No, I don't receive Medicaid, SSI, or TANF.",
            False,
        ),
        (
            "¿Recibe usted personalmente Medicaid, SSI o TANF?",
            "Recibo SSI.",
            "No, no recibo Medicaid, SSI ni TANF.",
            False,
        ),
        (
            "Do you personally receive any of these benefits: Medicaid, SSI, or TANF?",
            "I receive SSI.",
            "No, I do not receive Medicaid, SSI, or TANF.",
            False,
        ),
        (
            "You already mentioned SSI. Do you receive Medicaid?",
            "I receive Medicaid.",
            "No, I don't receive Medicaid.",
            False,
        ),
        (
            "Do you receive Medicaid, SSI, or TANF?",
            "I receive SSI.",
            "No, I don't receive Medicaid.",
            True,
        ),
        (
            "Do you receive any of these: Medicaid, SSI, or TANF?",
            "I receive SSI.",
            "No, I don't receive Medicaid, SSI, or TANF.",
            False,
        ),
        (
            "Do you receive any of these: Medicaid, SSI, or TANF?",
            "I receive SSI.",
            "No, I don't receive Medicaid.",
            True,
        ),
        (
            "SSI and TANF are benefits we screen for. Do you receive Medicaid or either of those?",
            "I receive SSI.",
            "No, I don't receive Medicaid.",
            True,
        ),
        (
            "¿Recibe alguno de estos beneficios: Medicaid, SSI o TANF?",
            "Recibo SSI.",
            "No, no recibo Medicaid, SSI ni TANF.",
            False,
        ),
        (
            "¿Recibe alguno de estos beneficios: Medicaid, SSI o TANF?",
            "Recibo SSI.",
            "No, no recibo Medicaid ni TANF.",
            True,
        ),
        (
            "Evaluamos SSI y TANF. ¿Recibe Medicaid o alguno de esos?",
            "Recibo SSI.",
            "No, no recibo Medicaid.",
            True,
        ),
    ],
)
async def test_only_subject_specific_benefits_correction_can_replace_held_answer(
    question, held_answer, prefix, expected
):
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text=question),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_assets_receives_benefits", {"receives_benefits": False}
                )
            ),
            *(
                [
                    ScriptedLLMResponse(
                        function_call=ScriptedFunctionCall(
                            "record_assets_receives_benefits",
                            {"receives_benefits": True},
                        )
                    )
                ]
                if expected
                else []
            ),
        ]
    )
    async with TextSession(
        llm=llm, initial_node=node_record_assets_receives_benefits()
    ) as session:
        await session.start()
        await session.send_user_turn(f"{held_answer} Maybe I should hang up.")
        turn = await session.send_user_turn(f"{prefix} Please hang up.")
        assert turn.assistant_text == ("Goodbye.",)
        assert turn.state["assets_benefits_answer"] is expected


@pytest.mark.asyncio
async def test_draft_only_household_proposal_cannot_save_a_stop_reply():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="What income do you receive?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "review_household",
                    {"correction": "Appreciate your help."},
                )
            ),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_income()) as session:
        await session.start()
        await session.send_user_turn("Maybe I should hang up.")
        turn = await session.send_user_turn("Appreciate your help. Please hang up.")
        assert session.finished
        assert "caller_unconfirmed_answer" not in turn.state
        assert "Appreciate" not in _intake_review_text(turn.state)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "answer", "stop", "goodbye"),
    [
        (
            "English",
            "As soon as I moved in, my landlord changed the locks.",
            "Please hang up.",
            "Goodbye.",
        ),
        (
            "English",
            "When my lease ended my landlord kept my deposit.",
            "Please hang up.",
            "Goodbye.",
        ),
        (
            "Spanish",
            "En cuanto me mudé, el dueño cambió las cerraduras.",
            "Cuelgue, por favor.",
            "Adios.",
        ),
    ],
)
async def test_temporal_clause_in_final_legal_issue_does_not_condition_stop(
    monkeypatch, language, answer, stop, goodbye
):
    async def classify(self, issue, language, *, exchange):
        assert issue == answer
        assert exchange is None
        return Matched(legal_problem_code="63 Private Landlord/Tenant")

    monkeypatch.setattr(IntakeValidator, "check_case_type", classify)
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall("record_case_type", {})
            )
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_case_type()) as session:
        session.flow_manager.state["language"] = {"language": language}
        await session.start()
        turn = await session.send_user_turn(f"{answer} {stop}")
        assert session.finished
        assert turn.assistant_text == (goodbye,)
        assert turn.state["case_type"]["case_description"] == answer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "condition", ["If my ride arrives,", "When you finish, or if you can't help."]
)
@pytest.mark.parametrize("quote", ["That's correct.", "Yes."])
async def test_conditional_stop_preserves_only_the_held_dob_confirmation(
    condition, quote
):
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="What is your date of birth?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "propose_date_of_birth", {"date_of_birth": "1986-04-09"}
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_date_of_birth",
                    {"date_of_birth": "1986-04-09", "caller_quote": quote},
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm, initial_node=node_record_date_of_birth()
    ) as session:
        await session.start()
        initial = await session.send_user_turn("April ninth, nineteen eighty-six.")
        clarification = await session.send_user_turn(
            f"That's correct. {condition} please hang up."
        )
        assert clarification.assistant_text == ("Do you want me to end the call?",)
        assert clarification.state == initial.state
        stopped = await session.send_user_turn("Yes.")
        assert stopped.assistant_text == ("Goodbye.",)
        if quote == "That's correct.":
            assert stopped.state["date_of_birth"]["date_of_birth"] == "1986-04-09"
        else:
            assert "date_of_birth" not in stopped.state


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [True, False])
async def test_caller_stop_ssn_skip_uses_only_the_held_final_answer(refused):
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                text="What are the last four digits of your Social Security number?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_ssn_last_4", {"ssn_unavailable_reason": "refused"}
                )
            ),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_ssn_last_4()) as session:
        await session.start()
        answer = "I prefer not to answer." if refused else "I'm not sure."
        held = await session.send_user_turn(f"{answer} Maybe I should hang up.")
        assert held.assistant_text == ("Do you want me to end the call?",)
        assert "ssn_last_4" not in held.state
        stopped = await session.send_user_turn("Yes.")
        assert stopped.assistant_text == ("Goodbye.",)
        if refused:
            assert stopped.state["ssn_last_4"]["ssn_last_4"] == ""
        else:
            assert "ssn_last_4" not in stopped.state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "candidate",
    ["I do not know.", "Thank you for your help.", "There is a hearing Wednesday."],
)
async def test_coded_case_alone_cannot_replace_a_held_case_clarification(
    monkeypatch, candidate
):
    answers = []

    async def classify(*args, exchange, **kwargs):
        answers.append(exchange.answer)
        return Matched(legal_problem_code="63 Private Landlord/Tenant")

    monkeypatch.setattr(IntakeValidator, "check_case_type", classify)
    draft = {
        "issue": "My landlord gave me a notice.",
        "question": "Is there an eviction hearing?",
        "phase": "question_ready",
        "version": 1,
    }
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall("record_case_type_clarification", {})
            )
            for _ in range(2)
        ]
    )
    async with TextSession(llm=llm, initial_node=_clarification_node(draft)) as session:
        session.flow_manager.state["_case_type_draft"] = draft
        await session.start()
        await session.send_user_turn("The hearing is Tuesday. Maybe I should hang up.")
        turn = await session.send_user_turn(f"{candidate} Please hang up.")
        assert session.finished
        assert answers == ["The hearing is Tuesday."]
        assert (
            turn.state["case_type"]["legal_problem_code"]
            == "63 Private Landlord/Tenant"
        )
        assert "caller_unclassified_issue" not in turn.state
        assert "caller_unconfirmed_answer" not in turn.state
        assert "I do not know." not in _intake_review_text(turn.state)


@pytest.mark.asyncio
async def test_fast_conversational_auth_failure_retains_genuine_final_reply():
    calls = []

    async def replay(request):
        calls.append(request.url.path)
        if len(calls) == 1:
            chunks = spoken("Do you receive Medicaid, SSI, or TANF?")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
                + "data: [DONE]\n\n",
            )
        return httpx.Response(
            401, json={"error": {"message": "Synthetic authentication failure."}}
        )

    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(replay)) as http,
        AsyncOpenAI(
            api_key="test-key", base_url="http://127.0.0.1:9/v1", http_client=http
        ) as api,
    ):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_assets_receives_benefits()
        ) as session:
            await session.start()
            turn = await session.send_user_turn(
                "Yes, I receive Medicaid. Please hang up."
            )
            assert turn.error is None
            assert turn.assistant_text == ("Goodbye.",)
            assert len(calls) == 2
            assert "assets_benefits_answer" not in turn.state
            assert (
                "Unverified caller reply (record_assets_receives_benefits): Yes, I receive Medicaid."
                in _intake_review_text(turn.state)
            )


@pytest.mark.asyncio
async def test_fast_classifier_outage_retains_the_correction_without_erasing_the_existing_case(
    monkeypatch,
):
    async def unavailable(*args, **kwargs):
        return Unavailable("provider_error")

    monkeypatch.setattr(IntakeValidator, "check_case_type", unavailable)
    correction = "My issue is actually an eviction."
    old_case = {
        "case_description": "A custody dispute.",
        "legal_problem_code": "31 Custody/Visitation",
        "is_eligible": True,
    }
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="Who is the other party involved?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "correct_case_type", {"case_description": correction}
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm, initial_node=node_record_adverse_parties()
    ) as session:
        session.flow_manager.state["case_type"] = old_case
        await session.start()
        turn = await session.send_user_turn(f"{correction} Please hang up.")
        assert turn.assistant_text == ("Goodbye.",)
        assert turn.state["case_type"] == old_case
        assert "caller_unclassified_issue" not in turn.state
        assert (
            f"Unverified caller reply (record_adverse_parties): {correction}"
            in _intake_review_text(turn.state)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("clarification_prefix", [False, True])
async def test_noncoded_or_unproven_replacement_keeps_case_and_parties(
    monkeypatch, clarification_prefix
):
    classified = []

    async def classify(*args, **kwargs):
        classified.append(True)
        return (
            Matched(legal_problem_code="63 Private Landlord/Tenant")
            if clarification_prefix
            else NoLegalIssue()
        )

    monkeypatch.setattr(IntakeValidator, "check_case_type", classify)
    original_case = {
        "case_description": "My landlord is evicting me.",
        "legal_problem_code": "63 Private Landlord/Tenant",
        "is_eligible": True,
    }
    parties = {"adverse_parties": [{"organization_name": "Example Rentals"}]}
    proposed = "The eviction hearing is Tuesday."
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="Who is the other party involved?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall("correct_case_type", {})
            ),
        ]
    )
    async with TextSession(
        llm=llm, initial_node=node_record_adverse_parties()
    ) as session:
        session.flow_manager.state.update(
            case_type=original_case, adverse_parties=parties
        )
        await session.start()
        if clarification_prefix:
            await session.send_user_turn("Maybe I should hang up.")
            stopped = await session.send_user_turn(f"{proposed} Please hang up.")
        else:
            await session.send_user_turn(f"{proposed} Maybe I should hang up.")
            stopped = await session.send_user_turn("Please hang up.")
        assert stopped.assistant_text == ("Goodbye.",)
        assert stopped.state["case_type"] == original_case
        assert stopped.state["adverse_parties"] == parties
        assert classified == ([] if clarification_prefix else [True])
        assert proposed not in _intake_review_text(stopped.state)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_followup", [False, True])
async def test_case_classification_timeout_keeps_reply_once_in_unverified_field(
    monkeypatch, is_followup
):
    async def slow(*args, **kwargs):
        await asyncio.Future()

    monkeypatch.setattr(IntakeValidator, "check_case_type", slow)
    monkeypatch.setattr("intake_bot.caller_stop.FINAL_ANSWER_HANDLER_SECONDS", 0.05)
    draft = {
        "issue": "My landlord gave me a notice.",
        "question": "Is there an eviction hearing?",
        "phase": "question_ready",
        "version": 1,
    }
    tool = "record_case_type_clarification" if is_followup else "record_case_type"
    node = _clarification_node(draft) if is_followup else node_record_case_type()
    llm = ScriptedLLMService(
        [ScriptedLLMResponse(function_call=ScriptedFunctionCall(tool, {}))]
    )
    async with TextSession(llm=llm, initial_node=node) as session:
        if is_followup:
            session.flow_manager.state["_case_type_draft"] = draft
        await session.start()
        reply = "There is an eviction hearing Tuesday."
        turn = await session.send_user_turn(f"{reply} Please hang up.")
        assert turn.assistant_text == ("Goodbye.",)
        note = _intake_review_text(turn.state)
        assert f"Unverified caller reply ({node['name']}): {reply}" in note
        assert note.count(reply) == 1
        assert "case_type" not in turn.state
        assert (draft["issue"] in note) == is_followup
