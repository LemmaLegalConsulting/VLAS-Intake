"""Tests for app-owned readback prompts, structural confirmation, and non-readback guards."""

from __future__ import annotations

import json

import pytest

from intake_bot.bot import AllLLMService
from intake_bot.nodes.nodes import (
    node_record_date_of_birth,
    node_record_service_area,
    node_record_ssn_last_4,
)
from intake_bot.nodes.readback import (
    _benefits_answer,
    additional_names_prompt,
    address_prompt,
    adverse_parties_prompt,
    callback_prompt,
    dob_prompt,
    final_answer_error,
    final_service_area_location,
    is_natural_readback_confirmation,
    language_choice_error,
    legal_name_prompt,
    pending_callback_confirmed,
    ssn_prompt,
    transition_readback_error,
)
from intake_bot.nodes.utils import save_state_to_json
from intake_bot.testing.text_pipeline import TextSession
from tests.fixtures.tool_stream import replay_client
from tests.test_all_llm_income_transitions import model_call, spoken

# ---------------------------------------------------------------------------
# App-owned readback prompt formatting (EN and ES)
# ---------------------------------------------------------------------------


def test_app_owned_prompt_builders_english_and_spanish():
    assert (
        callback_prompt("+14345550148", "English")
        == "Your callback number is 4 3 4 5 5 5 0 1 4 8. Is that correct?"
    )
    assert (
        callback_prompt("+14345550148", "Spanish")
        == "Su número de teléfono es 4 3 4 5 5 5 0 1 4 8. ¿Es correcto?"
    )
    assert (
        legal_name_prompt(first="Rosa", last="Peña", language="Spanish")
        == "Su nombre legal es Rosa, R O S A. Peña, P E Ñ A. ¿Es correcto?"
    )
    assert (
        ssn_prompt("0409", "English")
        == "The last four digits of your Social Security number are 0 4 0 9. Is that correct?"
    )
    assert (
        ssn_prompt("0409", "Spanish")
        == "Los últimos cuatro dígitos de su número de Seguro Social son 0 4 0 9. ¿Es correcto?"
    )
    assert dob_prompt("1986-04-09", "English") == "April 9, 1986. Is that correct?"
    assert dob_prompt("1986-04-09", "Spanish") == "9 de abril de 1986. ¿Es correcto?"
    assert (
        additional_names_prompt(
            [
                {
                    "first": "Jack",
                    "middle": "",
                    "last": "Example",
                    "suffix": "",
                    "type": "Nickname",
                },
                {
                    "first": "Avery",
                    "middle": "Rae",
                    "last": "Quinn",
                    "suffix": "",
                    "type": "Maiden Name",
                },
            ],
            "English",
        )
        == "Your nickname is Jack Example; your maiden name is Avery Rae Quinn. Is that correct?"
    )
    assert (
        additional_names_prompt(
            [
                {
                    "first": "Avery",
                    "middle": "",
                    "last": "Quinn",
                    "suffix": "",
                    "type": "Maiden Name",
                }
            ],
            "Spanish",
        )
        == "Su nombre de soltera es Avery Quinn. ¿Es correcto?"
    )
    assert (
        address_prompt(
            {
                "street": "125 Oak Street",
                "street_2": "Apt 4B",
                "city": "Farmville",
                "state": "VA",
                "zip": "23901",
                "county": "Prince Edward",
            },
            "English",
        )
        == "Just to confirm, your mailing address is 125 Oak Street, Apt 4B, Farmville, Virginia 23901, in Prince Edward County. Is that correct?"
    )
    assert (
        address_prompt(
            {
                "street": "1035 Holland Road",
                "street_2": "",
                "city": "Suffolk",
                "state": "VA",
                "zip": "23434",
                "county": "Suffolk City",
            },
            "English",
        )
        == "Just to confirm, your mailing address is 1035 Holland Road, Suffolk, Virginia 23434, in Suffolk City. Is that correct?"
    )
    assert (
        adverse_parties_prompt(
            [
                {
                    "first": "Sarah",
                    "last": "Marshall",
                    "phones": [{"number": "+15096305855", "type": "mobile"}],
                    "dob": "1989-09-21",
                },
                {"organization_name": "Franklin Properties LLC"},
            ],
            "English",
        )
        == "Sarah Marshall, mobile 5 0 9 6 3 0 5 8 5 5, born September 21, 1989; Franklin Properties LLC. Is the list complete and correct?"
    )
    assert (
        adverse_parties_prompt(
            [{"organization_name": "Franklin Properties LLC"}], "Spanish"
        )
        == "Franklin Properties LLC. ¿Es completa y correcta la lista?"
    )


# ---------------------------------------------------------------------------
# Natural real-world confirmation vs. blockers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        "Yes.",
        "Yeah, that's right.",
        "Yep.",
        "Okay.",
        "OK, thank you.",
        "Uh-huh.",
        "Mm-hmm.",
        "Sounds good.",
        "You got it.",
        "Yes ma'am, thank you.",
        "Yes, that spelling is correct.",
        "Yes, that's my nickname.",
        "Yes, there are no other parties.",
        "Yes, and nobody else.",
        "Yes, that's right, no middle name.",
        "Sí.",
        "Sí, es correcto.",
        "Está bien.",
        "Claro que sí.",
        "De acuerdo.",
        "Dale.",
        "Sí, señora, gracias.",
        "Sí, eso es correcto, no hay otras partes.",
        "Yes. Please hang up.",
        "Sí. Cuelgue, por favor.",
    ],
)
def test_natural_readback_confirmation_accepts_real_world_en_and_es_assent(reply):
    assert is_natural_readback_confirmation(reply) is True


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "No.",
        "No, that's wrong.",
        "Yes, except the last digit is 8.",
        "Yes, but my middle name is Marie.",
        "Sí, pero es el ocho de abril.",
        "Actually, change it to 1987.",
        "Wait, give me a second.",
        "Okay, hold on a moment.",
        "Espere un momento.",
        "Maybe, I am not sure yet.",
        "Tal vez.",
        "I don't know.",
        "I decline to confirm.",
        "Prefiero no decirlo.",
        "Is that right?",
        "¿Es correcto?",
        "I live in Richmond.",
        "My court hearing is June 12.",
        "Please hang up.",
    ],
)
def test_natural_readback_confirmation_blocks_negations_corrections_pauses_uncertainty_and_off_topic(
    reply,
):
    assert is_natural_readback_confirmation(reply) is False


def test_natural_readback_confirmation_blocks_conflicting_digits_but_allows_matching_echo():
    assert is_natural_readback_confirmation("Yes, 0409.", pending_digits="0409") is True
    assert (
        is_natural_readback_confirmation("Yes, 0408.", pending_digits="0409") is False
    )
    assert (
        is_natural_readback_confirmation(
            "Yes, April 9, 1986.", allowed_digit_tokens=("1986", "4", "04", "9", "09")
        )
        is True
    )
    assert (
        is_natural_readback_confirmation(
            "Yes, April 10, 1986.", allowed_digit_tokens=("1986", "4", "04", "9", "09")
        )
        is False
    )


# ---------------------------------------------------------------------------
# Unified pending-proposal structural gates across all 7 readback fields
# ---------------------------------------------------------------------------


def test_rejected_callback_cannot_be_confirmed_by_an_unrelated_yes():
    number = "+14345550148"
    state = {"_pending_callback": number}
    messages = [
        {"role": "assistant", "content": callback_prompt(number, "English")},
        {"role": "user", "content": "No, it starts with 804."},
        {"role": "assistant", "content": "Can you repeat the full callback number?"},
        {"role": "user", "content": "Yes."},
    ]
    assert transition_readback_error(
        "record_phone_number", {"phone_number": number}, messages, state
    )


def test_pending_callback_confirmed_checks_prompt_and_digits():
    prompt = callback_prompt("+14345550148", "English")
    state = {"_pending_callback": "+14345550148", "_pending_callback_prompt": prompt}
    ok_messages = [
        {"role": "assistant", "content": prompt},
        {"role": "user", "content": "Uh-huh, sounds right."},
    ]
    assert pending_callback_confirmed(ok_messages, state) is True
    assert (
        transition_readback_error(
            "record_phone_number", {"phone_number": "4345550148"}, ok_messages, state
        )
        is None
    )
    # Mismatched number is blocked even with assent.
    assert (
        transition_readback_error(
            "record_phone_number", {"phone_number": "4345550199"}, ok_messages, state
        )
        is not None
    )
    # Missing pending proposal is blocked.
    assert (
        transition_readback_error(
            "record_phone_number", {"phone_number": "4345550148"}, ok_messages, {}
        )
        is not None
    )


def test_transition_readback_error_requires_matching_pending_proposal_for_all_fields():
    # Legal name
    name_prompt = legal_name_prompt(first="Avery", last="Example", language="English")
    name_state = {
        "_pending_legal_name": {
            "first": "Avery",
            "middle": "",
            "last": "Example",
            "suffix": "",
            "prompt": name_prompt,
        }
    }
    name_msgs = [
        {"role": "assistant", "content": name_prompt},
        {"role": "user", "content": "Okay, yes."},
    ]
    assert (
        transition_readback_error(
            "record_name",
            {"first": "Avery", "middle": "", "last": "Example"},
            name_msgs,
            name_state,
        )
        is None
    )
    assert (
        transition_readback_error(
            "record_name",
            {"first": "Avery", "middle": "", "last": "Different"},
            name_msgs,
            name_state,
        )
        is not None
    )
    assert (
        transition_readback_error(
            "record_name",
            {"first": "Avery", "middle": "", "last": "Example"},
            name_msgs,
            {},
        )
        is not None
    )

    # SSN
    s_prompt = ssn_prompt("0409", "English")
    ssn_state = {"_pending_ssn_last_4": {"digits": "0409", "prompt": s_prompt}}
    ssn_msgs = [
        {"role": "assistant", "content": s_prompt},
        {"role": "user", "content": "Yep."},
    ]
    assert (
        transition_readback_error(
            "record_ssn_last_4", {"ssn_last_4": "0409"}, ssn_msgs, ssn_state
        )
        is None
    )
    assert (
        transition_readback_error(
            "record_ssn_last_4", {"ssn_last_4": "0408"}, ssn_msgs, ssn_state
        )
        is not None
    )

    # DOB (including pause then re-ask)
    d_prompt = dob_prompt("1986-04-09", "English")
    dob_state = {"_pending_dob": {"date_of_birth": "1986-04-09", "prompt": d_prompt}}
    pause_msgs = [
        {"role": "assistant", "content": d_prompt},
        {"role": "user", "content": "Wait a second."},
        {"role": "assistant", "content": "Take your time."},
        {"role": "user", "content": "Okay, I'm ready."},
    ]
    # "Take your time." has no '?', so "Okay, I'm ready." cannot commit DOB.
    assert (
        transition_readback_error(
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09"},
            pause_msgs,
            dob_state,
        )
        is not None
    )
    resumed_msgs = [
        *pause_msgs,
        {"role": "assistant", "content": d_prompt},
        {"role": "user", "content": "Okay."},
    ]
    assert (
        transition_readback_error(
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09"},
            resumed_msgs,
            dob_state,
        )
        is None
    )

    # Adverse parties (empty list allowed directly; non-empty requires pending_summary)
    assert (
        transition_readback_error(
            "finish_adverse_parties",
            {"confirmed": True},
            [],
            {"_llm_parties": {"parties": []}},
        )
        is None
    )
    parties = [{"organization_name": "Franklin Properties LLC"}]
    p_prompt = adverse_parties_prompt(parties, "English")
    party_state = {
        "_llm_parties": {
            "parties": parties,
            "pending_summary": {"parties": parties, "prompt": p_prompt},
        }
    }
    party_msgs = [
        {"role": "assistant", "content": p_prompt},
        {"role": "user", "content": "Yes, that's correct."},
    ]
    assert (
        transition_readback_error(
            "finish_adverse_parties", {"confirmed": True}, party_msgs, party_state
        )
        is None
    )
    # Adding a new party invalidates pending_summary match.
    mutated_state = {
        "_llm_parties": {
            "parties": [*parties, {"first": "Gerald", "last": "Franklin"}],
            "pending_summary": {"parties": parties, "prompt": p_prompt},
        }
    }
    assert (
        transition_readback_error(
            "finish_adverse_parties", {"confirmed": True}, party_msgs, mutated_state
        )
        is not None
    )


@pytest.mark.asyncio
async def test_save_state_to_json_strips_pending_proposal_keys(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ENABLE_DEV_STATE_PERSISTENCE", "true")
    await save_state_to_json(
        {
            "call_id": "strip-pending-test",
            "language": {"language": "English"},
            "_pending_ssn_last_4": {"digits": "0409", "prompt": "..."},
            "_pending_dob": {"date_of_birth": "1986-04-09", "prompt": "..."},
        }
    )
    saved = json.loads((tmp_path / "logs/flow_manager_state.json").read_text())[
        "strip-pending-test"
    ]
    assert saved == {
        "call_id": "strip-pending-test",
        "language": {"language": "English"},
    }
    assert "_pending_ssn_last_4" not in saved
    assert "_pending_dob" not in saved


@pytest.mark.asyncio
async def test_premature_and_mismatched_writes_require_proposal_first():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What is your date of birth?"),
        model_call(
            "record_date_of_birth", {"date_of_birth": "1986-04-09"}, "premature"
        ),
        model_call("propose_date_of_birth", {"date_of_birth": "1986-04-09"}, "propose"),
        model_call("record_date_of_birth", {"date_of_birth": "1980-04-09"}, "mismatch"),
        model_call(
            "record_date_of_birth", {"date_of_birth": "1986-04-09"}, "confirmed"
        ),
        spoken("Have you used any other names?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_date_of_birth()
        ) as session:
            await session.start()
            proposed = await session.send_user_turn("April ninth, nineteen eighty-six.")
            assert proposed.current_node == "record_date_of_birth"
            assert "date_of_birth" not in proposed.state
            assert proposed.assistant_text == ("April 9, 1986. Is that correct?",)
            saved = await session.send_user_turn("Okay, sounds right.")
            assert saved.current_node == "record_names"
            assert saved.state["date_of_birth"]["date_of_birth"] == "1986-04-09"


@pytest.mark.asyncio
async def test_ssn_skip_requires_an_explicit_refusal_even_after_digits():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    question = "What are the last four digits of your Social Security number?"
    refusal = {"ssn_unavailable_reason": "refused"}
    async with replay_client(
        spoken(question),
        model_call("record_ssn_last_4", refusal, "premature"),
        model_call("propose_ssn_last_4", {"ssn_last_4": "0409"}, "propose"),
        model_call("record_ssn_last_4", refusal, "explicit"),
        spoken("What is your date of birth?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_ssn_last_4()
        ) as session:
            await session.start()
            stopped = await session.send_user_turn("Zero four zero nine.")
            assert stopped.current_node == "record_ssn_last_4"
            assert "ssn_last_4" not in stopped.state
            skipped = await session.send_user_turn(
                "I'd rather not confirm my last four digits."
            )
            assert skipped.current_node == "record_date_of_birth"
            assert skipped.state["ssn_last_4"]["ssn_last_4"] == ""


# ---------------------------------------------------------------------------
# Non-readback step guards (service area, benefits, language)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "candidates", "location", "reply", "expected"),
    [
        (
            "Where did the legal issue happen?",
            (),
            "Prince Edward County",
            "Prince Edward County.",
            "Prince Edward County",
        ),
        (
            "Where do you live?",
            (),
            "Prince Edward County",
            "Prince Edward County.",
            None,
        ),
        (
            "Did the incident happen in North Carolina?",
            ("North Carolina",),
            "yes",
            "Yes, it happened there.",
            "yes",
        ),
        (
            "Did the incident happen in North Carolina?",
            ("North Carolina",),
            "yes",
            "Okay.",
            "yes",
        ),
        (
            "Did the incident happen in North Carolina?",
            ("North Carolina",),
            "yes",
            "No, it happened in Virginia.",
            None,
        ),
        (
            "Where did the incident happen?",
            (),
            "Prince Edward County",
            "Prince Edward County?",
            None,
        ),
    ],
)
def test_final_incident_location_requires_evidence(
    question, candidates, location, reply, expected
):
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    assert (
        final_service_area_location(location, reply, messages, candidates) == expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "proposed", "saved"),
    [
        (
            "I found multiple matching locations: Franklin City, Franklin County. Which one is correct?",
            "Franklin City",
            True,
        ),
        (
            "I found multiple matching locations: Franklin City, Franklin County. Which one is correct?",
            "Franklin County",
            False,
        ),
        ("Was it Franklin City or Franklin County?", "Franklin City", True),
        (
            "¿Ocurrió el incidente en Franklin City o en Franklin County?",
            "Franklin City",
            True,
        ),
        ("¿Vivió en Franklin City o en Franklin County?", "Franklin City", False),
        (
            "I am asking for your home address. Was it Franklin City or Franklin County?",
            "Franklin City",
            False,
        ),
    ],
)
async def test_final_locality_selection_uses_the_pending_choices(
    question, proposed, saved
):
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What city or county did the incident happen in?"),
        model_call(
            "record_service_area", {"location": "Franklin, Virginia"}, "initial"
        ),
        spoken(question),
        model_call("record_service_area", {"location": proposed}, "final"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_service_area()
        ) as session:
            await session.start()
            ambiguous = await session.send_user_turn(
                "It happened in Franklin, Virginia."
            )
            assert ambiguous.current_node == "record_service_area"
            turn = await session.send_user_turn("Franklin City. Please hang up.")
            assert session.finished
            if saved:
                assert turn.state["service_area"]["fips_code"] == 51630
            else:
                assert "service_area" not in turn.state
                assert (
                    turn.state["caller_unconfirmed_answer"]["reply"] == "Franklin City."
                )


@pytest.mark.parametrize(
    ("question", "answer", "proposed", "expected"),
    [
        (
            "Where did the incident happen?",
            "Raleigh, North Carolina.",
            "North Carolina",
            "North Carolina",
        ),
        (
            "Where did the incident happen?",
            "It didn't happen in Raleigh, North Carolina.",
            "North Carolina",
            None,
        ),
        (
            "Where did the incident happen?",
            "She lives in Raleigh, North Carolina.",
            "North Carolina",
            None,
        ),
        (
            "¿Dónde ocurrió el incidente?",
            "Ella vive en Raleigh, Carolina del Norte.",
            "North Carolina",
            None,
        ),
    ],
)
def test_final_service_area_rejects_negated_and_non_incident_city_state_sentences(
    question, answer, proposed, expected
):
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": answer},
    ]
    assert final_service_area_location(proposed, answer, messages, ()) == expected


@pytest.mark.parametrize(
    ("question", "answer", "value", "require_subject", "expected"),
    [
        (
            "¿Usted recibe beneficios de Medicaid, SSI o TANF?",
            "No, no recibo Medicaid, SSI ni TANF.",
            False,
            True,
            True,
        ),
        (
            "Do you receive benefits from Medicaid, SSI, or TANF?",
            "No, I do not receive Medicaid, SSI, or TANF.",
            False,
            True,
            True,
        ),
        (
            "¿Usted recibe beneficios de Medicaid, SSI o TANF?",
            "No, no recibo Medicaid.",
            False,
            True,
            False,
        ),
        (
            "¿Usted recibe beneficios de Medicaid, SSI o TANF?",
            "No, no recibo ningún beneficio.",
            False,
            True,
            True,
        ),
    ],
)
def test_benefits_answer_handles_benefits_from_intro_and_spanish_denials(
    question, answer, value, require_subject, expected
):
    assert (
        _benefits_answer(value, answer, question, require_subject=require_subject)
        is expected
    )


@pytest.mark.parametrize(
    ("language", "reply", "expected_accepted"),
    [
        ("English", "English.", True),
        ("Spanish", "Español, por favor.", True),
        ("English", "Yes.", False),
        ("English", "Hello.", False),
        ("English", "I don't speak Spanish. English please.", True),
        ("Spanish", "I don't speak English. Spanish please.", True),
        ("English", "Okay, English please.", True),
        ("Spanish", "Bueno, español.", True),
        ("English", "English, actually I do not want Spanish, English", False),
    ],
)
def test_language_choice_error_requires_explicit_language_name(
    language, reply, expected_accepted
):
    messages = [
        {
            "role": "user",
            "content": "Active intake step: record_language. English or Spanish",
        },
        {
            "role": "assistant",
            "content": "Welcome to Virginia Legal Aid Society's LawLine.",
        },
        {"role": "user", "content": reply},
    ]
    error = language_choice_error(language, messages)
    assert (error is None) is expected_accepted


def test_language_choice_error_ignores_tool_call_only_assistant_messages():
    messages = [
        {
            "role": "assistant",
            "content": "Would you like to continue in English or Spanish?",
        },
        {"role": "user", "content": "English, please."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call-1", "function": {"name": "record_language"}}],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": '{"status":"error"}'},
    ]
    assert language_choice_error("English", messages) is None


def test_final_answer_error_blocks_unconfirmed_nickname_and_requires_refusal_for_skip():
    prompt = legal_name_prompt(first="Avery", last="Example", language="English")
    state = {
        "_pending_legal_name": {
            "first": "Avery",
            "middle": "",
            "last": "Example",
            "suffix": "",
            "prompt": prompt,
        }
    }
    msgs = [
        {"role": "assistant", "content": prompt},
        {"role": "user", "content": "Yes. Please hang up."},
    ]
    assert (
        final_answer_error(
            "record_name",
            {"first": "Avery", "middle": "", "last": "Example", "nickname": "Ave"},
            msgs,
            "Yes.",
            state,
        )
        is not None
    )
    assert (
        final_answer_error(
            "record_date_of_birth",
            {"date_of_birth": ""},
            [
                {"role": "assistant", "content": "What is your date of birth?"},
                {"role": "user", "content": "Maybe."},
            ],
            "Maybe.",
            {},
        )
        is not None
    )
