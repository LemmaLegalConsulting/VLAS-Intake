"""Offline replay: the actual tool dispatcher must not persist a stale identity value."""

import pytest

from intake_bot.bot import AllLLMService
from intake_bot.nodes.nodes import (
    node_record_date_of_birth,
    node_record_service_area,
    node_record_ssn_last_4,
)
from intake_bot.nodes.readback import (
    final_answer_error,
    final_service_area_location,
    readback_error,
)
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


@pytest.mark.parametrize(
    ("tool", "arguments", "question"),
    [
        (
            "record_phone_number",
            {"phone_number": "4345550148"},
            "434-555-0148. Would you like to correct that number?",
        ),
        *[
            (
                "record_phone_number",
                {"phone_number": "4345550148"},
                f"434-555-0148. {tag}",
            )
            for tag in ("Is that date correct?", "Is that spelling correct?")
        ],
        *[
            (
                "record_date_of_birth",
                {"date_of_birth": "1986-04-09"},
                f"April 9, 1986. {tag}",
            )
            for tag in (
                "Is that spelling correct?",
                "Is that the correct phone number?",
            )
        ],
        (
            "record_date_of_birth",
            {"date_of_birth": "1986-04-08"},
            "April 9, 1986, not April 8, 1986. Is that correct?",
        ),
        (
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09"},
            "Was it April 8, 1986, or April 9, 1986?",
        ),
    ],
)
@pytest.mark.parametrize("answer", ["Yes.", "Yes. Please hang up."])
def test_readback_does_not_confuse_ambiguous_question_with_confirmation(
    tool, arguments, question, answer
):
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": answer},
    ]
    assert readback_error(tool, arguments, messages)


@pytest.mark.parametrize(
    ("tool", "args", "question", "assent"),
    [
        (
            "record_name",
            {"first": "Avery", "last": "Example"},
            "Your legal name is Avery, A V E R Y, and Example, E X A M P L E. Is that spelling correct?",
            "Yes.",
        ),
        (
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09"},
            "April 9, 1986. Is that date correct?",
            "Yes.",
        ),
        (
            "record_ssn_last_4",
            {"ssn_last_4": "0042"},
            "Your SSN ends in zero zero four two. Are those digits correct?",
            "Yes.",
        ),
        (
            "record_address",
            {
                "street": "123 Test Lane",
                "city": "Farmville",
                "state": "VA",
                "zip": "23901",
                "county": "Prince Edward",
            },
            "Your mailing address is 123 Test Lane, Farmville, VA 23901, Prince Edward County. Is that right?",
            "Yes, that's my mailing address.",
        ),
    ],
)
def test_phone_number_assent_cannot_verify_another_identity_field(
    tool, args, question, assent
):
    for reply, can_save in [(assent, True), ("Yes, that's my number.", False)]:
        messages = [
            {"role": "assistant", "content": question},
            {"role": "user", "content": reply},
        ]
        assert (final_answer_error(tool, args, messages, reply, {}) is None) == can_save


@pytest.mark.parametrize(
    ("question", "reply", "can_save"),
    [
        (
            "I have corrected that. Is 4 3 4 5 5 5 0 1 4 7 the correct number?",
            "Yes, that is correct.",
            True,
        ),
        (
            "Is four three four, five five five, zero one four seven the correct callback number?",
            "Yes.",
            True,
        ),
        ("Is (434) 555-0147 the correct phone number?", "Yes. Please hang up.", True),
        ("Is 434.555.0147 the correct number?", "Yes.", True),
        (
            "This is attempt four. Is 34.555.0147 the correct phone number?",
            "Yes.",
            False,
        ),
        (
            "This is attempt four. Is 434.555.0147 the correct phone number?",
            "Yes.",
            True,
        ),
        ("Could you confirm that your phone number is 434.555.0147?", "Yes.", True),
        ("Is your callback number 434-555-0147 correct?", "Yes.", True),
        (
            "This is your old number, not your new one. Is 434-555-0147 the correct number?",
            "Yes.",
            False,
        ),
        (
            "We're changing from this number:\nYour callback number was 434-555-0147. Is that correct?",
            "Yes.",
            False,
        ),
        ("Your callback number was 434-555-0147. Is that correct?", "Yes.", True),
        (
            "Do not use 434-555-0147. Is 1-434-555-0147 the correct number?",
            "Yes.",
            False,
        ),
        (
            "No use 1-434-555-0147. ¿Es 434-555-0147 el número correcto?",
            "Sí.",
            False,
        ),
        (
            "Do not use 434-555-0148. Is 434-555-0147 the correct number?",
            "Yes.",
            True,
        ),
        (
            "Your old number ended in eight. Is 434-555-0147 the correct callback number?",
            "Yes.",
            True,
        ),
        (
            "Your old number ended in seven. Is 434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "Your old number ended in 1-434-555-0147. Is 434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "Your old number ended in 434-555-0147. Is 1-434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "Your previous callback number was 1-434-555-0147. Is 434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "Your previous callback number was 434-555-0147. Is 1-434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "Your previous callback number was 434-555-0148. Is 434-555-0147 the correct callback number?",
            "Yes.",
            True,
        ),
        (
            "Your previous number is disconnected. Is 434-555-0147 the correct callback number?",
            "Yes.",
            True,
        ),
        (
            "Su número anterior era 434-555-0148. ¿Es 434-555-0147 el número correcto?",
            "Sí.",
            True,
        ),
        (
            "Su número anterior era 1-434-555-0147. ¿Es 434-555-0147 el número correcto?",
            "Sí.",
            False,
        ),
        (
            "Su número de teléfono anterior era 1-434-555-0147. ¿Es 434-555-0147 el número correcto?",
            "Sí.",
            False,
        ),
        (
            "Su número de teléfono anterior era 1-434-555-0148. ¿Es 434-555-0147 el número correcto?",
            "Sí.",
            True,
        ),
        (
            "Su número anterior está desconectado. ¿Es 434-555-0147 el número correcto?",
            "Sí.",
            True,
        ),
        (
            "That is your previous callback number. Is 434-555-0147 the correct number?",
            "Yes.",
            False,
        ),
        (
            "Este es el número anterior. ¿Es 434-555-0147 el número correcto?",
            "Sí.",
            False,
        ),
        (
            "Ese era su número de teléfono anterior. ¿Es 434-555-0147 el número correcto?",
            "Sí.",
            False,
        ),
        ("Your callback number is\n434-555-0147. Is that correct?", "Yes.", True),
        (
            "Do not use 434-555-0148 for callbacks or 434-555-0147. Is 434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "Do not use 434-555-0148 for callbacks — do not use 434-555-0147. Is 434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "Do not use 434-555-0148, and use 434-555-0147 instead. Is 434-555-0147 the correct callback number?",
            "Yes.",
            True,
        ),
        (
            "Do not use 434-555-0148 for callbacks, and do not use 434-555-0147. Is 434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "Do not use 434-555-0148 for callbacks, and do not use 434-555-0146. Is 434-555-0147 the correct callback number?",
            "Yes.",
            True,
        ),
        ("Su número de teléfono es:\n434-555-0147. ¿Es correcto?", "Sí.", True),
        ("Your callback number is\n34-555-0147. Is that correct?", "Yes.", False),
        ("I have recorded: 4-3-4, 5-5-5, 0-1-4-7. Is that correct?", "Yes.", True),
        (
            "I have recorded 4 3 4 5 5 5 0 1 4 7. Is that the correct number?",
            "Yes.",
            True,
        ),
        (
            "I have corrected that. 4 3 4 5 5 5 0 1 4 7. Is that the correct number?",
            "Yes.",
            True,
        ),
        (
            "Do not use this number. I have corrected that. 4 3 4 5 5 5 0 1 4 7. Is that the correct number?",
            "Yes.",
            False,
        ),
        ("I have recorded: 4-3-4, 5-5-5, 0-1-4-7. Is that correct?", "No.", False),
        (
            "Do not use this number. I have recorded: 4-3-4, 5-5-5, 0-1-4-7. Is that correct?",
            "Yes.",
            False,
        ),
        (
            "You’re changing from this number:\nI have recorded: 434-555-0147. Is that correct?",
            "Yes.",
            False,
        ),
        (
            "This is attempt four. I have recorded: 34-555-0147. Is that correct?",
            "Yes.",
            False,
        ),
        (
            "Do not use this number. Your callback number is\n434-555-0147. Is that correct?",
            "Yes.",
            False,
        ),
        ("Thank you. 434.555.0147. Is that correct?", "Yes.", True),
        ("Gracias. 434.555.0147. ¿Es correcto?", "Sí.", True),
        ("Do not use this number. 434-555-0147. Is that correct?", "Yes.", False),
        (
            "You're changing from this number:\n434-555-0147. Is that correct?",
            "Yes.",
            False,
        ),
        ("No use este número. 434-555-0147. ¿Es correcto?", "Sí.", False),
        ("Is your callback number going to change from 434-555-0147?", "Yes.", False),
        (
            "Is your callback number changing from 434-555-0147? Is that correct?",
            "Yes.",
            False,
        ),
        (
            "Your previous number ended in four. 34.555.0147. Is that correct?",
            "Yes.",
            False,
        ),
        (
            "Tengo cuatro tres cuatro, cinco cinco cinco, cero uno cuatro siete. ¿Es correcto?",
            "Sí, es correcto.",
            True,
        ),
        ("¿Podría confirmarme si su número de teléfono es 434.555.0147?", "Sí.", True),
        ("¿Es 434.555.0147 el número correcto?", "Sí.", True),
        ("Is 434-555-0147 the correct number?", "No.", False),
        (
            "434-555-0147. Is that the correct callback number?",
            "Yes, that's my number.",
            True,
        ),
        (
            "434-555-0147. Is that correct?",
            "Yes, that's the correct phone number.",
            True,
        ),
        ("434-555-0147. ¿Es correcto?", "Sí, ese es mi número de teléfono.", True),
        ("Is 434-555-0148 the correct number?", "Yes.", False),
        ("Would you like to correct 434-555-0147?", "Yes.", False),
        ("Is 434-555-0147 or 434-555-0148 the correct number?", "Yes.", False),
        (
            "Do not use 434-555-0147 for callbacks. Is 434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "Do not use 1-434-555-0148 for callbacks. Is 434-555-0147 the correct callback number?",
            "Yes.",
            True,
        ),
        (
            "No use 434-555-0147 para devolver la llamada. ¿Es 434-555-0147 el número correcto?",
            "Sí.",
            False,
        ),
        (
            "Do not use 1-434-555-0147 for future callbacks. Is 434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "No use 434-555-0148 para futuras llamadas. ¿Es 434-555-0147 el número correcto?",
            "Sí.",
            True,
        ),
        (
            "Do not use 434-555-0148 or your old number, 434-555-0147. Is 434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "Do not use 434-555-0148 or your old number, 1-434-555-0147. Is 434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "Do not use 434-555-0148 or 434-555-0147. Is 434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "Do not use 434-555-0148, 434-555-0147. Is 434-555-0147 the correct callback number?",
            "Yes.",
            False,
        ),
        (
            "No use 434-555-0148 ni su número anterior, 434-555-0147. ¿Es 434-555-0147 el número correcto?",
            "Sí.",
            False,
        ),
        (
            "Do not use 434-555-0148 or 434-555-0149. Is 434-555-0147 the correct callback number?",
            "Yes.",
            True,
        ),
        ("Is not 434-555-0147 the correct number?", "Yes.", False),
        ("Not 434-555-0147. Is that the correct number?", "Yes.", False),
    ],
)
def test_callback_confirmation_question_presents_one_complete_number(
    question, reply, can_save
):
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    error = readback_error(
        "record_phone_number", {"phone_number": "+14345550147"}, messages
    )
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
            "The last four digits of your Social Security number are zero, four, zero, nine. Is that right?",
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


@pytest.mark.parametrize(
    ("question", "reply", "accepted"),
    [
        (
            "Your case number ends in zero zero four two. Is that correct?",
            "Yes.",
            False,
        ),
        ("Is zero zero four two your case number?", "Yes.", False),
        (
            "Your SSN ends in zero zero four two. Is that the correct phone number?",
            "Yes.",
            False,
        ),
        (
            "Your landlord's SSN ends in zero zero four two. Did I get it?",
            "Yes.",
            False,
        ),
        ("Zero zero four two. Is that correct?", "Yes.", False),
        (
            "Your SSN ends in zero zero four two or zero zero four three. Is that correct?",
            "Yes.",
            False,
        ),
        (
            "Your SSN ends in zero zero four two. Is that correct?",
            "Yes. Please hang up.",
            True,
        ),
        (
            "Are the last four digits of your Social Security number zero zero four two?",
            "Yes.",
            True,
        ),
        (
            "Los últimos cuatro dígitos de su número de Seguro Social son cero cero cuatro dos. ¿Es correcto?",
            "Sí.",
            True,
        ),
    ],
)
def test_ssn_write_requires_assent_to_caller_owned_ssn_readback(
    question, reply, accepted
):
    error = readback_error(
        "record_ssn_last_4",
        {"ssn_last_4": "0042"},
        [
            {
                "role": "assistant",
                "content": "What are the last four digits of your Social Security number?",
            },
            {"role": "user", "content": "Zero zero four two."},
            {"role": "assistant", "content": question},
            {"role": "user", "content": reply},
        ],
    )
    assert (error is None) == accepted


@pytest.mark.parametrize(
    ("history", "readback_digits_value", "proposed_digits", "reply", "accepted"),
    [
        (
            [
                "Got it. Next, could you share the final four of your Social?",
                "Sure, yeah, my last four are 0042, thanks.",
            ],
            "0042",
            "0042",
            "Yes.",
            True,
        ),
        (
            ["What are the last four digits of your SSN?", "001-00-0042."],
            "0042",
            "0042",
            "Yes.",
            True,
        ),
        (
            [
                "What are the last four digits of your SSN?",
                "Zero zero four two.",
                "Your SSN ends in zero zero four three. Is that correct?",
                "No, it's zero zero four eight.",
            ],
            "0048",
            "0048",
            "Yes.",
            True,
        ),
        (
            [
                "¿Cuáles son los últimos cuatro dígitos de su número de Seguro Social?",
                "Cero cero cuatro dos.",
                "Su número de Seguro Social termina en cero cero cuatro dos. ¿Es correcto?",
                "No, son cero cero cuatro ocho.",
            ],
            "0048",
            "0048",
            "Sí.",
            True,
        ),
        (
            [
                "What are the last four digits of your SSN?",
                "Zero zero four two.",
                "Your SSN ends in zero zero four three. Is that correct?",
                "No, it's zero zero four eight.",
            ],
            "0048",
            "0042",
            "Yes.",
            False,
        ),
        (
            [
                "What are the last four digits of your SSN?",
                "Zero zero four two.",
            ],
            "0042",
            "0048",
            "No, the last digit is eight, not two.",
            False,
        ),
    ],
)
def test_ssn_readback_accepts_confirmed_natural_and_corrected_digits(
    history, readback_digits_value, proposed_digits, reply, accepted
):
    spoken_digits = " ".join(
        {"0": "zero", "2": "two", "4": "four", "8": "eight"}[d]
        for d in readback_digits_value
    )
    readback = f"Your SSN ends in {spoken_digits}. Is that correct?"
    messages = [
        {"role": "assistant" if i % 2 == 0 else "user", "content": content}
        for i, content in enumerate([*history, readback, reply])
    ]
    assert (
        readback_error("record_ssn_last_4", {"ssn_last_4": proposed_digits}, messages)
        is None
    ) == accepted


@pytest.mark.parametrize("reply", ["Sí.", "Sí. Cuelgue, por favor."])
def test_name_readback_preserves_the_distinction_between_enye_and_n(reply):
    messages = [
        {
            "role": "assistant",
            "content": "Su nombre legal es Ana, A N A, y Peña, P E Ñ A. ¿Es correcto?",
        },
        {"role": "user", "content": reply},
    ]
    assert readback_error("record_name", {"first": "Ana", "last": "Pena"}, messages)
    assert (
        readback_error("record_name", {"first": "Ana", "last": "Pen\u0303a"}, messages)
        is None
    )


@pytest.mark.parametrize(
    ("question", "reply", "accepted"),
    [
        (
            "The landlord’s name was Avery, A V E R Y. Example, E X A M P L E. Did I get it?",
            "Yes. Please hang up.",
            False,
        ),
        (
            "Your legal name is Avery, A V E R Y. Example, E X A M P L E. Is that the landlord's name?",
            "Yes.",
            False,
        ),
        (
            "Your legal name is Avery, A V E R Y. Example, E X A M P L E. Is that the correct phone number?",
            "Yes.",
            False,
        ),
        (
            "Your legal name is Avery, Avery. Example, Example. Is that spelling correct?",
            "Yes.",
            False,
        ),
        (
            "Your legal name is Avery, A V R Y. Example, E X A M P L E. Is that spelling correct?",
            "Yes.",
            False,
        ),
        (
            "Your legal name is Avery, A V E R Y, and Example, E X A M P L E. Is that spelling correct?",
            "Yes.",
            True,
        ),
        (
            "Your legal name is Avery, A, V, E, R, Y. Example, E, X, A, M, P, L, E. Is that spelling correct?",
            "Yes.",
            True,
        ),
        (
            "Your legal name is Avery, A-V-E-R-Y. Example, E-X-A-M-P-L-E. Is that spelling correct?",
            "Yes.",
            True,
        ),
        (
            "Su nombre legal es Ávery, A V E R Y, y Example, E X A M P L E. ¿Está bien escrito?",
            "Sí.",
            True,
        ),
    ],
)
def test_name_write_requires_assent_to_caller_owned_name_readback(
    question, reply, accepted
):
    error = readback_error(
        "record_name",
        {"first": "Avery", "last": "Example"},
        [
            {"role": "assistant", "content": question},
            {"role": "user", "content": reply},
        ],
    )
    assert (error is None) == accepted


@pytest.mark.asyncio
async def test_ssn_skip_requires_an_explicit_refusal_even_after_digits():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    question = "What are the last four digits of your Social Security number?"
    readback = "The last four digits of your Social Security number are zero, four, zero, nine. Is that right?"
    refusal = {"ssn_unavailable_reason": "refused"}
    async with replay_client(
        spoken(question),
        model_call("record_ssn_last_4", refusal, "premature"),
        spoken(readback),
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


@pytest.mark.parametrize(
    ("tool", "arguments", "question", "reply"),
    [
        (
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09"},
            "You said April 9, 1986. Is that correct?",
            "Yes.",
        ),
        (
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09"},
            "You said your date of birth was April 9, 1986. Is that correct?",
            "Yes.",
        ),
        (
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09"},
            "Just to confirm, is your date of birth April 9, 1986?",
            "Yes.",
        ),
        (
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09"},
            "Just to confirm, was your date of birth April 9, 1986?",
            "Yes. Please hang up.",
        ),
        (
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09"},
            "¿Es correcto el nueve de abril de mil novecientos ochenta y seis?",
            "Sí.",
        ),
        (
            "record_phone_number",
            {"phone_number": "+14345550148"},
            "I have 4 3 4 5 5 5 0 1 4 8. Is that the correct number?",
            "Yes, that is the correct number.",
        ),
    ],
)
def test_readback_accepts_live_affirmation_formats(tool, arguments, question, reply):
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    assert readback_error(tool, arguments, messages) is None


@pytest.mark.parametrize("reply", ["Sí.", "Sí. Cuelgue, por favor."])
@pytest.mark.parametrize(
    ("question", "accepted"),
    [
        (
            "¿Es el nueve de abril de mil novecientos ochenta y seis su fecha de nacimiento?",
            True,
        ),
        ("¿Es el 8 de abril de 1986 su fecha de nacimiento?", False),
        ("¿No es el 9 de abril de 1986 su fecha de nacimiento?", False),
        ("¿Es el 9 o el 8 de abril de 1986 su fecha de nacimiento?", False),
    ],
)
def test_dob_readback_accepts_one_spanish_date_before_the_subject(
    question, accepted, reply
):
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    assert (
        readback_error(
            "record_date_of_birth", {"date_of_birth": "1986-04-09"}, messages
        )
        is None
    ) == accepted


@pytest.mark.parametrize(
    ("question", "candidates", "location", "reply", "expected"),
    [
        (
            "¿Dónde ocurrió el incidente?",
            (),
            "condado de Prince Edward, Virginia",
            "Ocurrió en el condado de Prince Edward, Virginia.",
            "condado de Prince Edward, Virginia",
        ),
        (
            "Did the incident happen in North Carolina?",
            ("North Carolina",),
            "North Carolina",
            "Yes.",
            "yes",
        ),
        (
            "¿Dónde ocurrió el incidente?",
            (),
            "North Carolina",
            "Ocurrió en Raleigh, Carolina del Norte.",
            "North Carolina",
        ),
        (
            "¿Dónde ocurrió el incidente?",
            (),
            "North Carolina",
            "Vivo en Raleigh, Carolina del Norte.",
            None,
        ),
        ("Where did the incident happen?", (), "NC", "Raleigh, North Carolina.", "NC"),
        ("Where do you live?", (), "NC", "Raleigh, North Carolina.", None),
        (
            "Please confirm: did the incident itself happen in North Carolina?",
            ("North Carolina",),
            "yes",
            "Yes.",
            "yes",
        ),
        (
            "Where do you live?",
            (),
            "Prince Edward County",
            "Prince Edward County.",
            None,
        ),
        (
            "What county was your home in when the incident happened?",
            (),
            "Prince Edward County",
            "Prince Edward County.",
            None,
        ),
        (
            "¿En qué condado estaba su vivienda cuando ocurrió el incidente?",
            (),
            "Prince Edward County",
            "Prince Edward County.",
            None,
        ),
        (
            "I found multiple matching locations: Prince Edward County, Richmond City. Which one is correct?",
            ("Prince Edward County", "Richmond City"),
            "Prince Edward County",
            "Prince Edward County.",
            "Prince Edward County",
        ),
        (
            "I found multiple matching locations: Prince Edward County, Richmond City. Which one is correct?",
            ("Prince Edward County", "Richmond City"),
            "Richmond City",
            "Prince Edward County.",
            None,
        ),
        (
            "Where did it happen?",
            (),
            "Prince Edward County",
            "Prince Edward County.",
            "Prince Edward County",
        ),
        (
            "Could you please tell me where the incident occurred?",
            (),
            "Prince Edward County",
            "Prince Edward County.",
            "Prince Edward County",
        ),
        (
            "What is the city or county where the incident happened?",
            (),
            "Prince Edward County",
            "Prince Edward County.",
            "Prince Edward County",
        ),
        (
            "I'm sorry, I can only ask about the location of the legal issue. Where did it happen?",
            (),
            "Prince Edward County",
            "Prince Edward County.",
            "Prince Edward County",
        ),
        (
            "What's the city or county where you lived when the incident happened?",
            (),
            "Prince Edward County",
            "Prince Edward County.",
            None,
        ),
        (
            "¿Podría decirme, por favor, dónde ocurrió el incidente?",
            (),
            "Prince Edward County",
            "Prince Edward County.",
            "Prince Edward County",
        ),
        (
            "I'm asking where your move took place, not where the legal incident occurred. Where did it happen?",
            ("Franklin City", "Franklin County"),
            "Franklin City",
            "Franklin City.",
            None,
        ),
        (
            "I need to know the city or county where the legal issue happened to see if we can help. Where did it happen?",
            (),
            "Prince Edward County",
            "Prince Edward County.",
            "Prince Edward County",
        ),
        (
            "Do you live in North Carolina?",
            ("North Carolina",),
            "North Carolina",
            "Yes.",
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
        ("¿Ocurrió en Franklin City o en Franklin County?", "Franklin City", True),
        ("¿Vivió en Franklin City o en Franklin County?", "Franklin City", False),
        (
            "Did the incident happen in Franklin City or Franklin County?",
            "Franklin City",
            True,
        ),
        (
            "I found multiple matching locations: Franklin City and Franklin County. Which one is correct?",
            "Franklin City",
            True,
        ),
        (
            "Was the incident in Franklin County or Franklin City?",
            "Franklin City",
            True,
        ),
        (
            "For your home address, I found Franklin City and Franklin County. Which one is correct?",
            "Franklin City",
            False,
        ),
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
            "El Paso, Texas.",
            "Texas",
            "Texas",
        ),
        (
            "Where did the incident happen?",
            "It didn't happen in Raleigh, North Carolina.",
            "North Carolina",
            None,
        ),
        (
            "Where did the incident happen?",
            "It never happened in Raleigh, North Carolina.",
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
            "Where did the incident happen?",
            "The landlord lives in Raleigh, North Carolina.",
            "North Carolina",
            None,
        ),
        (
            "¿Dónde ocurrió el incidente?",
            "Ella vive en Raleigh, Carolina del Norte.",
            "North Carolina",
            None,
        ),
        (
            "Where did the incident happen?",
            "The court is in Raleigh, North Carolina.",
            "North Carolina",
            None,
        ),
    ],
)
def test_final_service_area_rejects_negated_and_non_incident_city_state_sentences(
    question, answer, proposed, expected
):
    from intake_bot.nodes.readback import final_service_area_location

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
    from intake_bot.nodes.readback import _benefits_answer

    assert (
        _benefits_answer(value, answer, question, require_subject=require_subject)
        is expected
    )


@pytest.mark.parametrize(
    "question",
    [
        "De acuerdo. Su fecha de nacimiento es el 9 de abril de 1986. ¿Es correcto?",
        "Solo para confirmar, su fecha de nacimiento es el 9 de abril de 1986. ¿Es correcto?",
        "Gracias, ¿podria confirmar si su fecha de nacimiento es el 9 de abril de 1986?",
    ],
)
def test_spanish_dob_readback_accepts_de_acuerdo_solo_and_unaccented_forms(question):
    messages = [
        {"role": "assistant", "content": question},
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


@pytest.mark.parametrize(
    ("question", "expected_accepted"),
    [
        (
            "Do not use 434-555-0148 for callbacks - do not use 434-555-0147. Is 434-555-0147 the correct callback number?",
            False,
        ),
        (
            "No use 434-555-0148 para llamadas - no use 434-555-0147. ¿Es 434-555-0147 el número correcto?",
            False,
        ),
        (
            "Do not use 434-555-0148, and use 434-555-0147 instead. Is 434-555-0147 the correct callback number?",
            True,
        ),
    ],
)
def test_callback_readback_rejects_ascii_dash_second_negation(
    question, expected_accepted
):
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": "Yes, that is correct."},
    ]
    error = readback_error(
        "record_phone_number", {"phone_number": "4345550147"}, messages
    )
    assert (error is None) is expected_accepted


@pytest.mark.parametrize(
    ("language", "pending", "question", "reply", "expected"),
    [
        (
            "English",
            "+14345550147",
            "Your callback number is 4 3 4 5 5 5 0 1 4 7. Is that correct?",
            "Yes, that is correct.",
            True,
        ),
        (
            "English",
            "+14345550147",
            "Your callback number is 4 3 4 5 5 5 0 1 4 7. Is that correct?",
            "Yes. Please hang up.",
            True,
        ),
        (
            "Spanish",
            "+14345550147",
            "Su número de teléfono es 4 3 4 5 5 5 0 1 4 7. ¿Es correcto?",
            "Sí, es mi número de teléfono.",
            True,
        ),
        (
            "English",
            "+14345550147",
            "Your callback number is 4 3 4 5 5 5 0 1 4 8. Is that correct?",
            "Yes, that is correct.",
            False,
        ),
        (
            "English",
            "+14345550147",
            "Your callback number is 4 3 4 5 5 5 0 1 4 7. Is that correct?",
            "Yes, that's my mailing address.",
            False,
        ),
    ],
)
def test_pending_callback_confirmed_checks_exact_prompt_and_assent(
    language, pending, question, reply, expected
):
    from intake_bot.nodes.readback import pending_callback_confirmed

    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    state = {"_pending_callback": pending, "language": {"language": language}}
    assert pending_callback_confirmed(messages, state) is expected


@pytest.mark.parametrize(
    ("parties", "question", "reply", "expected_accepted"),
    [
        (
            [
                {
                    "first": "Sarah",
                    "middle": "Ann",
                    "last": "Marshall",
                    "suffix": "Jr.",
                    "dob": "1989-09-21",
                    "phones": [{"number": "+15096305855", "type": "mobile"}],
                }
            ],
            "I have Sarah Ann Marshall Jr., mobile 5 0 9 6 3 0 5 8 5 5, born September 21, 1989. Is this list complete and correct?",
            "Yes, that's correct.",
            True,
        ),
        (
            [
                {
                    "first": "Sarah",
                    "last": "Marshall",
                    "dob": "1989-09-21",
                    "phones": [{"number": "+15096305855", "type": "home"}],
                }
            ],
            "Tengo a Sarah Marshall, teléfono fijo 5 0 9 6 3 0 5 8 5 5, fecha de nacimiento 21 de septiembre de 1989. ¿Es correcta y completa esta lista?",
            "Sí, es correcto.",
            True,
        ),
        (
            [
                {
                    "first": "Sarah",
                    "last": "Marshall",
                    "dob": "1989-09-22",
                }
            ],
            "Tengo a Sarah Marshall, fecha de nacimiento veintidós de septiembre de 1989. ¿Es completa y correcta la lista?",
            "Sí, es correcto.",
            True,
        ),
        (
            [
                {
                    "first": "Sarah",
                    "last": "Marshall",
                    "dob": "1989-09-21",
                    "phones": [{"number": "+15096305855", "type": "mobile"}],
                }
            ],
            "I have Sarah Marshall recorded. Is this list complete and correct?",
            "Yes.",
            False,
        ),
        (
            [
                {
                    "first": "Sarah",
                    "last": "Marshall",
                    "phones": [{"number": "+15096305855", "type": "mobile"}],
                }
            ],
            "I have Sarah Marshall at 5 0 9 6 3 0 5 8 5 5. Is that complete and correct?",
            "Yes.",
            False,
        ),
        (
            [
                {
                    "first": "Sarah",
                    "last": "Marshall",
                    "dob": "1989-09-21",
                }
            ],
            "I have Sarah Marshall. Is that complete and correct?",
            "Yes.",
            False,
        ),
        (
            [
                {
                    "organization_name": "Franklin Properties LLC",
                    "phones": [{"number": "+14345550100", "type": "business"}],
                }
            ],
            "I have Franklin Properties LLC, business phone 4 3 4 5 5 5 0 1 0 0. Is that complete and correct?",
            "Yes, that is correct. There are no other parties.",
            True,
        ),
        (
            [
                {
                    "organization_name": "Franklin Properties LLC",
                    "phones": [{"number": "+14345550100", "type": "business"}],
                }
            ],
            "I have Franklin Properties LLC. Is that complete and correct?",
            "Yes.",
            False,
        ),
        (
            [{"first": "Sarah", "last": "Marshall"}],
            "The other party is Sarah Marshall. Is that correct, and is there anyone else?",
            "Yes.",
            False,
        ),
    ],
)
def test_adverse_parties_readback_error_checks_all_recorded_details(
    parties, question, reply, expected_accepted
):
    from intake_bot.nodes.readback import adverse_parties_readback_error

    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    error = adverse_parties_readback_error(parties, messages)
    assert (error is None) is expected_accepted


@pytest.mark.parametrize("swapped", [False, True])
def test_adverse_party_readback_keeps_each_phone_with_its_owner(swapped):
    from intake_bot.nodes.readback import adverse_parties_readback_error

    first_number = "5 0 9 6 3 0 5 8 5 5"
    second_number = "4 3 4 5 5 5 0 1 0 0"
    parties = [
        {
            "first": "Sarah",
            "last": "Marshall",
            "phones": [{"number": first_number, "type": "mobile"}],
        },
        {
            "first": "Sam",
            "last": "Wilson",
            "phones": [{"number": second_number, "type": "home"}],
        },
    ]
    if swapped:
        first_number, second_number = second_number, first_number
    messages = [
        {
            "role": "assistant",
            "content": f"I have Sarah Marshall, mobile {first_number}; Sam Wilson, home {second_number}. Is the list complete and correct?",
        },
        {"role": "user", "content": "Yes, that is the complete and correct list."},
    ]
    assert (adverse_parties_readback_error(parties, messages) is not None) == swapped


def test_adverse_parties_readback_error_skips_empty_list():
    from intake_bot.nodes.readback import adverse_parties_readback_error

    assert adverse_parties_readback_error([], []) is None


@pytest.mark.parametrize(
    ("names", "question", "reply", "expected_accepted"),
    [
        ([], "Have you used any other names?", "No.", True),
        (
            [
                {"first": "Jack", "last": "Adamson", "type": "Nickname"},
                {"first": "Morgan", "last": "Reed", "type": "Maiden Name"},
            ],
            "Your nickname is Jack Adamson; your maiden name is Morgan Reed. Is that correct?",
            "Yes.",
            True,
        ),
        (
            [
                {"first": "Jack", "last": "Adamson", "type": "Nickname"},
                {"first": "Morgan", "last": "Reed", "type": "Maiden Name"},
            ],
            "Your maiden name is Jack Adamson; your nickname is Morgan Reed. Is that correct?",
            "Yes.",
            False,
        ),
        (
            [{"first": "Jack", "last": "Adamson", "type": "Nickname"}],
            "Your nickname is Jack Adamson, correct?",
            "Yes, Jack Adams.",
            False,
        ),
        (
            [{"first": "Jack", "last": "", "type": "Nickname"}],
            "Your nickname is Jack Adamson, correct?",
            "Yes, that is right.",
            True,
        ),
        (
            [{"first": "Jack", "last": "", "type": "Nickname"}],
            "Su apodo es Jack Adamson, ¿correcto?",
            "Sí, es correcto.",
            True,
        ),
        (
            [{"first": "Jack", "last": "", "type": "Nickname"}],
            "Your nickname is Jack, correct?",
            "Yes.",
            False,
        ),
        (
            [{"first": "Jack", "last": "Adamson", "type": "Nickname"}],
            "Your other name is Jack Adamson, correct?",
            "Yes.",
            False,
        ),
        (
            [{"first": "Morgan", "last": "Reed", "type": "Maiden Name"}],
            "Your maiden name is Morgan Reed, correct?",
            "Yes.",
            True,
        ),
        (
            [{"first": "Morgan", "last": "", "type": "Maiden Name"}],
            "Your maiden name is Morgan Adamson, correct?",
            "Yes.",
            False,
        ),
        (
            [{"first": "Jack", "last": "", "type": "Nickname"}],
            "Just to confirm, is your nickname Jack Adamson?",
            "Yes, that is correct.",
            True,
        ),
        (
            [{"first": "Jack", "last": "", "type": "Nickname"}],
            "Solo para confirmar, ¿es su apodo Jack Adamson?",
            "Sí, es correcto.",
            True,
        ),
        (
            [{"first": "Jack", "last": "", "type": "Nickname"}],
            "Just to confirm, is your nickname Jack?",
            "Yes.",
            False,
        ),
        (
            [{"first": "Jack", "last": "Adamson", "type": "Nickname"}],
            "Just to confirm, is your maiden name Jack Adamson?",
            "Yes.",
            False,
        ),
    ],
)
def test_additional_names_readback_error_checks_name_and_type(
    names, question, reply, expected_accepted
):
    from intake_bot.nodes.readback import additional_names_readback_error

    existing = [
        {"first": "Jon", "middle": "Patrick", "last": "Adamson", "type": "Legal Name"}
    ]
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    error = additional_names_readback_error(names, existing, messages)
    assert (error is None) is expected_accepted


@pytest.mark.parametrize(
    ("language", "reply", "expected_accepted"),
    [
        ("English", "One.", False),
        ("English", "Yes.", False),
        ("Spanish", "Sí.", False),
        ("English", "Would you like English or Spanish?", False),
        ("English", "English, please.", True),
        ("English", "En inglés.", True),
        ("Spanish", "Español por favor.", True),
        ("Spanish", "I don't speak English, Spanish please.", True),
        ("Spanish", "English, please.", False),
        ("English", "Is English available?", False),
        ("English", "Do you speak English?", False),
        ("English", "I studied English.", False),
        ("Spanish", "I speak English but prefer Spanish.", True),
        ("Spanish", "English, actually Spanish please.", True),
        ("Spanish", "Hablo inglés, pero prefiero español.", True),
        ("Spanish", "Inglés perdón español", True),
        ("Spanish", "Inglés, perdón, español", True),
        ("English", "English, actually I do not want Spanish, English", False),
        ("Spanish", "I don't speak English. Spanish please.", True),
        ("English", "Yeah, English.", True),
        ("English", "Okay, English please.", True),
        ("Spanish", "Bueno, español.", True),
    ],
)
def test_language_choice_error_requires_explicit_language_name(
    language, reply, expected_accepted
):
    from intake_bot.nodes.readback import language_choice_error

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
    from intake_bot.nodes.readback import language_choice_error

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


def test_record_name_readback_error_directs_to_propose_legal_name():
    error = readback_error(
        "record_name",
        {"first": "Jon", "middle": "", "last": "Adamson"},
        [{"role": "user", "content": "Jon Adamson."}],
    )
    assert error is not None
    assert "propose_legal_name" in error


@pytest.mark.parametrize(
    ("question", "reply", "accepted"),
    [
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Yes, that spelling is correct.",
            True,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "That spelling is correct.",
            True,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Yeah, the spelling is right.",
            True,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Yes, that's spelled correctly.",
            True,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Yes, that's how you spell my name.",
            True,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Yes, that's my legal name.",
            True,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Yes, that name is correct.",
            True,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Yes, that spelling is correct, thank you.",
            True,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Yes, ma'am.",
            True,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Yes, that spelling is correct. Please hang up.",
            True,
        ),
        (
            "Su nombre legal es Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. ¿Es correcto?",
            "Sí, la ortografía es correcta.",
            True,
        ),
        (
            "Su nombre legal es Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. ¿Es correcto?",
            "Sí, está bien escrito.",
            True,
        ),
        (
            "Su nombre legal es Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. ¿Es correcto?",
            "Sí, ese es mi nombre legal.",
            True,
        ),
        (
            "Su nombre legal es Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. ¿Es correcto?",
            "Sí, así se escribe mi nombre.",
            True,
        ),
        (
            "Su nombre legal es Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. ¿Es correcto?",
            "Sí, gracias.",
            True,
        ),
        (
            "Su nombre legal es Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. ¿Es correcto?",
            "Sí, la ortografía es correcta. Cuelgue, por favor.",
            True,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Okay.",
            False,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Okay, thank you.",
            False,
        ),
        (
            "Su nombre legal es Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. ¿Es correcto?",
            "Bien, gracias.",
            False,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Celeste Caroline Campbell.",
            False,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Yes, that's my nickname.",
            False,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "Yes, that spelling is correct, except Campbell has one L.",
            False,
        ),
        (
            "Your legal name is Celeste, C E L E S T E. Caroline, C A R O L I N E. Campbell, C A M P B E L L. Is that spelling correct?",
            "No, that spelling is not correct.",
            False,
        ),
        (
            "I'm sorry, I need to confirm the spelling one more time. Is the spelling Celeste, Caroline, Campbell correct?",
            "Yes, that spelling is correct.",
            False,
        ),
    ],
)
def test_legal_name_readback_accepts_natural_spelling_and_name_assent(
    question, reply, accepted
):
    error = readback_error(
        "record_name",
        {"first": "Celeste", "middle": "Caroline", "last": "Campbell", "suffix": ""},
        [
            {"role": "assistant", "content": question},
            {"role": "user", "content": reply},
        ],
    )
    assert (error is None) is accepted


@pytest.mark.parametrize(
    ("tool", "args", "question"),
    [
        (
            "record_phone_number",
            {"phone_number": "+14345550148"},
            "Your callback number is 4 3 4 5 5 5 0 1 4 8. Is that correct?",
        ),
        (
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09"},
            "April 9, 1986. Is that date correct?",
        ),
        (
            "record_ssn_last_4",
            {"ssn_last_4": "0042"},
            "Your SSN ends in zero zero four two. Are those digits correct?",
        ),
        (
            "record_address",
            {
                "street": "123 Test Lane",
                "city": "Farmville",
                "state": "VA",
                "zip": "23901",
                "county": "Prince Edward",
            },
            "Your mailing address is 123 Test Lane, Farmville, VA 23901, Prince Edward County. Is that right?",
        ),
    ],
)
def test_spelling_assent_cannot_verify_non_name_identity_fields(tool, args, question):
    reply = "Yes, that spelling is correct."
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    state = (
        {"_pending_callback": "+14345550148"} if tool == "record_phone_number" else {}
    )
    assert final_answer_error(tool, args, messages, reply, state) is not None


@pytest.mark.parametrize(
    ("names", "question", "reply", "expected_accepted"),
    [
        (
            [{"first": "Jack", "last": "", "type": "Nickname"}],
            "Your nickname is Jack Adamson. Is that spelling correct?",
            "Yes, that spelling is correct.",
            True,
        ),
        (
            [{"first": "Jack", "last": "", "type": "Nickname"}],
            "Your nickname is Jack Adamson. Is that correct?",
            "Yes, that's my nickname.",
            True,
        ),
        (
            [{"first": "Jack", "last": "", "type": "Nickname"}],
            "Just to confirm, is your nickname Jack Adamson?",
            "Yes, that's my nickname.",
            True,
        ),
        (
            [{"first": "Jack", "last": "", "type": "Nickname"}],
            "Just to confirm, is your nickname Jack Adamson?",
            "Yes, that spelling is correct.",
            True,
        ),
        (
            [{"first": "Jack", "last": "", "type": "Nickname"}],
            "Your nickname is Jack Adamson. Is that correct?",
            "Yes, that's my maiden name.",
            False,
        ),
        (
            [{"first": "Jack", "last": "", "type": "Nickname"}],
            "Su apodo es Jack Adamson. ¿Está bien escrito?",
            "Sí, ese es mi apodo.",
            True,
        ),
        (
            [{"first": "Morgan", "last": "Reed", "type": "Maiden Name"}],
            "Su apellido de soltera es Morgan Reed. ¿Es correcto?",
            "Sí, la ortografía es correcta.",
            True,
        ),
        (
            [
                {"first": "Jack", "last": "Adamson", "type": "Nickname"},
                {"first": "Morgan", "last": "Reed", "type": "Maiden Name"},
            ],
            "Your nickname is Jack Adamson; your maiden name is Morgan Reed. Are those names correct?",
            "Yes, those names are correct.",
            True,
        ),
        (
            [
                {"first": "Jack", "last": "Adamson", "type": "Nickname"},
                {"first": "Morgan", "last": "Reed", "type": "Maiden Name"},
            ],
            "Your nickname is Jack Adamson; your maiden name is Morgan Reed. Is that correct?",
            "Yes, those spellings are correct.",
            True,
        ),
        (
            [
                {"first": "Jack", "last": "Adamson", "type": "Nickname"},
                {"first": "Morgan", "last": "Reed", "type": "Maiden Name"},
            ],
            "Su apodo es Jack Adamson; su apellido de soltera es Morgan Reed. ¿Son correctos esos nombres?",
            "Sí, esos nombres son correctos.",
            True,
        ),
        (
            [
                {"first": "Jack", "last": "Adamson", "type": "Nickname"},
                {"first": "Morgan", "last": "Reed", "type": "Maiden Name"},
            ],
            "Your nickname is Jack Adamson; your maiden name is Morgan Reed. Is that correct?",
            "Yes, that's my nickname.",
            False,
        ),
        (
            [
                {"first": "Jack", "last": "Adamson", "type": "Nickname"},
                {"first": "Morgan", "last": "Reed", "type": "Maiden Name"},
            ],
            "Your nickname is Jack Adamson; your maiden name is Morgan Reed. Is that correct?",
            "Yes, that name is correct.",
            False,
        ),
    ],
)
def test_additional_names_readback_accepts_scoped_name_and_spelling_assent(
    names, question, reply, expected_accepted
):
    from intake_bot.nodes.readback import additional_names_readback_error

    existing = [
        {"first": "Jon", "middle": "Patrick", "last": "Adamson", "type": "Legal Name"}
    ]
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    error = additional_names_readback_error(names, existing, messages)
    assert (error is None) is expected_accepted


@pytest.mark.parametrize(
    ("parties", "question", "reply", "expected_accepted"),
    [
        (
            [{"first": "Sarah", "last": "Marshall"}],
            "I have Sarah Marshall. Is the list complete and correct?",
            "Yes, that spelling is correct.",
            True,
        ),
        (
            [{"first": "Sarah", "last": "Marshall"}],
            "I have Sarah Marshall. Is the list complete and correct?",
            "Yes, that name is correct.",
            True,
        ),
        (
            [{"first": "Sarah", "last": "Marshall"}],
            "I have Sarah Marshall. Is the list complete and correct?",
            "Yes, that's my legal name.",
            False,
        ),
        (
            [{"first": "Sarah", "last": "Marshall"}],
            "I have Sarah Marshall. Is the list complete and correct?",
            "Yes, that's how you spell my name.",
            False,
        ),
        (
            [
                {"first": "Sarah", "last": "Marshall"},
                {"first": "Sam", "last": "Wilson"},
            ],
            "I have Sarah Marshall; Sam Wilson. Is the list complete and correct?",
            "Yes, those names are correct.",
            True,
        ),
        (
            [
                {"first": "Sarah", "last": "Marshall"},
                {"first": "Sam", "last": "Wilson"},
            ],
            "I have Sarah Marshall; Sam Wilson. Is the list complete and correct?",
            "Yes, that name is correct.",
            False,
        ),
        (
            [
                {
                    "first": "Sarah",
                    "last": "Marshall",
                    "phones": [{"number": "+15096305855", "type": "mobile"}],
                }
            ],
            "I have Sarah Marshall, mobile 5 0 9 6 3 0 5 8 5 5. Is the list complete and correct?",
            "Yes, that spelling is correct.",
            False,
        ),
        (
            [
                {
                    "first": "Sarah",
                    "last": "Marshall",
                    "phones": [{"number": "+15096305855", "type": "mobile"}],
                }
            ],
            "I have Sarah Marshall, mobile 5 0 9 6 3 0 5 8 5 5. Is the list complete and correct?",
            "Yes, that's correct, thank you.",
            True,
        ),
        (
            [{"first": "Sarah", "last": "Marshall"}],
            "The other party is Sarah Marshall. Is that correct, and is there anyone else?",
            "Yes, that spelling is correct.",
            False,
        ),
    ],
)
def test_adverse_parties_readback_scopes_name_assent_to_names_only(
    parties, question, reply, expected_accepted
):
    from intake_bot.nodes.readback import adverse_parties_readback_error

    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    error = adverse_parties_readback_error(parties, messages)
    assert (error is None) is expected_accepted


@pytest.mark.parametrize(
    ("question", "reply", "accepted"),
    [
        ("April 9, 1986. Is that date correct?", "Yes, that date is correct.", True),
        ("April 9, 1986. Is that correct?", "Yes, that's my date of birth.", True),
        ("April 9, 1986. Is that correct?", "Yes, my birthday is right.", True),
        (
            "April 9, 1986. Is that correct?",
            "Yes, that date is correct, thank you.",
            True,
        ),
        ("April 9, 1986. Is that correct?", "Yes, ma'am.", True),
        (
            "April 9, 1986. Is that date correct?",
            "Yes, that date is correct. Please hang up.",
            True,
        ),
        (
            "El nueve de abril de mil novecientos ochenta y seis. ¿Es correcto?",
            "Sí, esa fecha es correcta.",
            True,
        ),
        (
            "El nueve de abril de mil novecientos ochenta y seis. ¿Es correcto?",
            "Sí, esa es mi fecha de nacimiento.",
            True,
        ),
        (
            "El nueve de abril de mil novecientos ochenta y seis. ¿Es correcto?",
            "Sí, ese es mi cumpleaños.",
            True,
        ),
        (
            "April 9, 1986. Is that date correct?",
            "Yes, those digits are correct.",
            False,
        ),
        (
            "April 9, 1986. Is that date correct?",
            "Yes, that address is correct.",
            False,
        ),
        ("April 9, 1986. Is that date correct?", "Okay.", False),
    ],
)
def test_dob_readback_accepts_scoped_date_assent(question, reply, accepted):
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    assert (
        readback_error(
            "record_date_of_birth", {"date_of_birth": "1986-04-09"}, messages
        )
        is None
    ) is accepted


@pytest.mark.parametrize(
    ("question", "reply", "accepted"),
    [
        (
            "The last four digits of your Social Security number are zero four zero nine. Are those digits correct?",
            "Yes, those digits are correct.",
            True,
        ),
        (
            "Your SSN ends in zero four zero nine. Are those digits correct?",
            "Yes, those are right.",
            True,
        ),
        (
            "Your SSN ends in zero four zero nine. Is that correct?",
            "Yes, those are my last four digits.",
            True,
        ),
        (
            "Your SSN ends in zero four zero nine. Is that correct?",
            "Yes, that's my SSN.",
            True,
        ),
        (
            "Your SSN ends in zero four zero nine. Are those digits correct?",
            "Yes, those digits are correct, thank you.",
            True,
        ),
        (
            "Your SSN ends in zero four zero nine. Are those digits correct?",
            "Yes, those digits are correct. Please hang up.",
            True,
        ),
        (
            "Los últimos cuatro dígitos de su número de Seguro Social son cero cuatro cero nueve. ¿Son correctos?",
            "Sí, esos dígitos son correctos.",
            True,
        ),
        (
            "Los últimos cuatro dígitos de su número de Seguro Social son cero cuatro cero nueve. ¿Son correctos?",
            "Sí, esos son mis últimos cuatro dígitos.",
            True,
        ),
        (
            "Your SSN ends in zero four zero nine. Are those digits correct?",
            "Yes, that date is correct.",
            False,
        ),
        (
            "Your SSN ends in zero four zero nine. Are those digits correct?",
            "Yes, that's my number.",
            False,
        ),
        (
            "Your SSN ends in zero four zero nine. Are those digits correct?",
            "Okay.",
            False,
        ),
    ],
)
def test_ssn_readback_accepts_scoped_digits_assent(question, reply, accepted):
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    assert (
        readback_error("record_ssn_last_4", {"ssn_last_4": "0409"}, messages) is None
    ) is accepted


@pytest.mark.parametrize(
    ("question", "reply", "language", "accepted"),
    [
        (
            "Your callback number is 4 3 4 5 5 5 0 1 4 8. Is that correct?",
            "Yes, that number is correct.",
            "English",
            True,
        ),
        (
            "Your callback number is 4 3 4 5 5 5 0 1 4 8. Is that correct?",
            "Yeah, that callback number is right.",
            "English",
            True,
        ),
        (
            "Your callback number is 4 3 4 5 5 5 0 1 4 8. Is that correct?",
            "Yes, that's my phone number, thank you.",
            "English",
            True,
        ),
        (
            "Your callback number is 4 3 4 5 5 5 0 1 4 8. Is that correct?",
            "Yes, that number is correct. Please hang up.",
            "English",
            True,
        ),
        (
            "Su número de teléfono es 4 3 4 5 5 5 0 1 4 8. ¿Es correcto?",
            "Sí, ese número es correcto.",
            "Spanish",
            True,
        ),
        (
            "Su número de teléfono es 4 3 4 5 5 5 0 1 4 8. ¿Es correcto?",
            "Sí, mi número de teléfono está bien.",
            "Spanish",
            True,
        ),
        (
            "Your callback number is 4 3 4 5 5 5 0 1 4 8. Is that correct?",
            "Yes, that date is correct.",
            "English",
            False,
        ),
        (
            "Your callback number is 4 3 4 5 5 5 0 1 4 8. Is that correct?",
            "Yes, those digits are correct.",
            "English",
            False,
        ),
        (
            "Your callback number is 4 3 4 5 5 5 0 1 4 8. Is that correct?",
            "Okay.",
            "English",
            False,
        ),
    ],
)
def test_callback_readback_accepts_scoped_phone_assent(
    question, reply, language, accepted
):
    from intake_bot.nodes.readback import pending_callback_confirmed

    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    state = {
        "_pending_callback": "+14345550148",
        "language": {"language": language},
    }
    assert pending_callback_confirmed(messages, state) is accepted
    assert (
        readback_error(
            "record_phone_number", {"phone_number": "+14345550148"}, messages
        )
        is None
    ) is accepted


@pytest.mark.parametrize(
    ("question", "reply", "accepted"),
    [
        (
            "Your mailing address is 123 Test Lane, Farmville, VA 23901, Prince Edward County. Is that mailing address correct?",
            "Yes, that address is correct.",
            True,
        ),
        (
            "Your mailing address is 123 Test Lane, Farmville, VA 23901, Prince Edward County. Is that right?",
            "Yes, that mailing address is right.",
            True,
        ),
        (
            "Your mailing address is 123 Test Lane, Farmville, VA 23901, Prince Edward County. Is that right?",
            "Yes, that's the correct address, thank you.",
            True,
        ),
        (
            "Your mailing address is 123 Test Lane, Farmville, VA 23901, Prince Edward County. Is that right?",
            "Yes, that address is correct. Please hang up.",
            True,
        ),
        (
            "Su dirección postal es 123 Test Lane, Farmville, VA 23901, condado de Prince Edward. ¿Es correcta esa dirección postal?",
            "Sí, esa dirección es correcta.",
            True,
        ),
        (
            "Su dirección postal es 123 Test Lane, Farmville, VA 23901, condado de Prince Edward. ¿Es correcto?",
            "Sí, esa dirección postal está bien.",
            True,
        ),
        (
            "Your mailing address is 123 Test Lane, Farmville, VA 23901, Prince Edward County. Is that right?",
            "Yes, that date is correct.",
            False,
        ),
        (
            "Your mailing address is 123 Test Lane, Farmville, VA 23901, Prince Edward County. Is that right?",
            "Yes, those digits are correct.",
            False,
        ),
        (
            "Your mailing address is 123 Test Lane, Farmville, VA 23901, Prince Edward County. Is that right?",
            "Okay.",
            False,
        ),
    ],
)
def test_address_readback_accepts_scoped_address_assent(question, reply, accepted):
    args = {
        "street": "123 Test Lane",
        "city": "Farmville",
        "state": "VA",
        "zip": "23901",
        "county": "Prince Edward",
    }
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    assert (
        final_answer_error("record_address", args, messages, reply, {}) is None
    ) is accepted


@pytest.mark.parametrize(
    ("question", "reply", "expected"),
    [
        ("Did the incident happen in North Carolina?", "Yes, it did.", "yes"),
        (
            "Did the incident happen in North Carolina?",
            "Yes, that's where it happened.",
            "yes",
        ),
        (
            "Did the incident happen in North Carolina?",
            "Yes, that location is correct.",
            "yes",
        ),
        ("¿Ocurrió el incidente en Carolina del Norte?", "Sí, ahí ocurrió.", "yes"),
        (
            "¿Ocurrió el incidente en Carolina del Norte?",
            "Sí, ese lugar es correcto.",
            "yes",
        ),
        (
            "Did the incident happen in North Carolina?",
            "Yes, that spelling is correct.",
            None,
        ),
        ("Did the incident happen in North Carolina?", "Okay.", None),
    ],
)
def test_final_service_area_accepts_scoped_location_assent(question, reply, expected):
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    ]
    assert (
        final_service_area_location(
            "North Carolina", reply, messages, ("North Carolina",)
        )
        == expected
    )
