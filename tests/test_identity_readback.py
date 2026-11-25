"""Offline replay: the actual tool dispatcher must not persist a stale identity value."""

import pytest

from intake_bot.bot import AllLLMService
from intake_bot.nodes.nodes import node_record_date_of_birth, node_record_ssn_last_4
from intake_bot.nodes.readback import readback_error
from intake_bot.testing.text_pipeline import TextSession
from tests.fixtures.tool_stream import replay_client
from tests.test_all_llm_income_transitions import model_call, spoken


@pytest.mark.parametrize(
    ("field", "spoken_value", "value", "answer", "can_save"),
    [
        (
            "date_of_birth",
            "April ninth, nineteen eighty-six",
            "1986-04-09",
            "Yes, that's right.",
            True,
        ),
        (
            "date_of_birth",
            "April ninth, nineteen eighty-six",
            "1980-04-09",
            "Yes.",
            False,
        ),
        ("ssn_last_4", "0409", "0409", "Yes.", False),
        (
            "ssn_last_4",
            "Zero four zero nine",
            "0409",
            "Yes, except the last digit is eight.",
            False,
        ),
        ("phone_number", "434-555-0148", "+14345550148", "Yes.", True),
        ("phone_number", "555-0148", "+14345550148", "Yes.", False),
    ],
)
def test_readback_must_match_entire_value(field, spoken_value, value, answer, can_save):
    messages = [
        {"role": "assistant", "content": f"{spoken_value}. Is that correct?"},
        {"role": "user", "content": answer},
    ]
    error = readback_error(f"record_{field}", {field: value}, messages)
    assert (error is None) == can_save


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "node",
        "field",
        "question",
        "answer",
        "readback",
        "yes",
        "stale",
        "correct",
        "next_node",
    ),
    [
        (
            node_record_ssn_last_4,
            "ssn_last_4",
            "What are the last four digits of your Social Security number?",
            "Zero four zero nine.",
            "Zero, four, zero, nine. Is that right?",
            "Yes, it is.",
            "0490",
            "0409",
            "record_date_of_birth",
        ),
        (
            node_record_date_of_birth,
            "date_of_birth",
            "¿Cuál es su fecha de nacimiento?",
            "El nueve de abril de mil novecientos ochenta y seis.",
            "Nueve de abril de mil novecientos ochenta y seis. ¿Es correcto?",
            "Sí, es correcto.",
            "1985-04-09",
            "1986-04-09",
            "record_names",
        ),
    ],
)
async def test_premature_and_mismatched_writes_require_another_readback(
    node, field, question, answer, readback, yes, stale, correct, next_node
):
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    tool = f"record_{field}"
    async with replay_client(
        spoken(question),
        model_call(tool, {field: correct}, "premature"),
        spoken(readback),
        model_call(tool, {field: stale}, "stale"),
        spoken(readback),
        model_call(tool, {field: correct}, "confirmed"),
        spoken("Next question?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node()) as session:
            assert (await session.start()).assistant_text == (question,)
            for reply in (answer, yes):
                turn = await session.send_user_turn(reply)
                assert turn.current_node == tool
                assert turn.assistant_text == (readback,)
                assert field not in turn.state
            turn = await session.send_user_turn(yes)
            assert turn.current_node == next_node
            assert turn.state[field][field] == correct


def test_spanish_dob_confirmation_question_can_use_confirmarme():
    messages = [
        {
            "role": "assistant",
            "content": "Disculpe, ¿podría confirmarme si su fecha de nacimiento es el 9 de abril de 1986?",
        },
        {"role": "user", "content": "Sí, es correcto."},
    ]
    assert (
        readback_error(
            "record_date_of_birth", {"date_of_birth": "1986-04-09"}, messages
        )
        is None
    )
    assert (
        readback_error(
            "record_date_of_birth", {"date_of_birth": "1985-04-09"}, messages
        )
        is not None
    )
