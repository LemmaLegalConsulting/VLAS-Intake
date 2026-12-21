"""Tests for app-owned readback prompts, structural confirmation, and non-readback guards."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import LLMTextFrame
from pipecat.services.llm_service import FunctionCallParams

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
    final_service_area_is_grounded,
    language_choice_error,
    legal_name_prompt,
    service_area_decision_is_grounded,
    ssn_prompt,
    transition_readback_error,
)
from intake_bot.nodes.utils import save_state_to_json
from intake_bot.readback_turn import CallerReply, ReadbackSpeakFrame, _Readback
from intake_bot.testing.text_pipeline import (
    ScriptedFunctionCall,
    ScriptedLLMResponse,
    ScriptedLLMService,
    TextSession,
)
from tests.fixtures.tool_stream import chunk, replay_client, tool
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
# Structural guard checks: meaning belongs to the model, not a cue list.
# ---------------------------------------------------------------------------


def test_rejected_callback_cannot_be_confirmed_by_an_unrelated_yes():
    number = "+14345550148"
    prompt = callback_prompt(number)
    state = {"_pending_callback": number, "_pending_callback_prompt": prompt}
    messages = [
        {"role": "assistant", "content": prompt},
        {"role": "user", "content": "No, it starts with 804."},
        {"role": "assistant", "content": "Can you repeat the full callback number?"},
        {"role": "user", "content": "Yes."},
    ]
    assert transition_readback_error(
        "record_phone_number",
        {"phone_number": number, "caller_quote": "Yes."},
        messages,
        state,
    )


_name = {"first": "Avery", "middle": "", "last": "Example", "suffix": ""}
_names = [{**_name, "type": "Maiden Name"}]
_address = {
    "street": "125 Oak Street",
    "street_2": "Apt 4B",
    "city": "Farmville",
    "state": "VA",
    "zip": "23901",
    "county": "Prince Edward",
}
_parties = [{"organization_name": "Franklin Properties LLC"}]


@pytest.mark.parametrize(
    ("tool", "prompt", "state", "matching", "mismatch"),
    [
        (
            "record_phone_number",
            callback_prompt("+14345550148"),
            {
                "_pending_callback": "+14345550148",
                "_pending_callback_prompt": callback_prompt("+14345550148"),
            },
            {"phone_number": "4345550148"},
            {"phone_number": "4345550147"},
        ),
        (
            "record_name",
            legal_name_prompt(**_name),
            {"_pending_legal_name": {**_name, "prompt": legal_name_prompt(**_name)}},
            _name,
            {**_name, "nickname": "Not read back"},
        ),
        (
            "record_names",
            additional_names_prompt(_names),
            {
                "_pending_additional_names": {
                    "names": _names,
                    "prompt": additional_names_prompt(_names),
                }
            },
            {"names": _names},
            {"names": [{**_names[0], "first": "Different"}]},
        ),
        (
            "record_ssn_last_4",
            ssn_prompt("0409"),
            {"_pending_ssn_last_4": {"digits": "0409", "prompt": ssn_prompt("0409")}},
            {"ssn_last_4": "04-09"},
            {"ssn_last_4": "0408"},
        ),
        (
            "record_date_of_birth",
            dob_prompt("1986-04-09"),
            {
                "_pending_dob": {
                    "date_of_birth": "1986-04-09",
                    "prompt": dob_prompt("1986-04-09"),
                }
            },
            {"date_of_birth": "1986-04-09"},
            {"date_of_birth": "1986-04-10"},
        ),
        (
            "record_address",
            address_prompt(_address),
            {
                "_pending_address": {
                    "address": _address,
                    "prompt": address_prompt(_address),
                }
            },
            _address,
            {**_address, "street_2": "Apt 4C"},
        ),
        (
            "finish_adverse_parties",
            adverse_parties_prompt(_parties),
            {
                "_llm_parties": {
                    "parties": _parties,
                    "pending_summary": {
                        "parties": _parties,
                        "prompt": adverse_parties_prompt(_parties),
                    },
                }
            },
            {"confirmed": True},
            None,
        ),
    ],
)
def test_transition_readback_error_checks_each_value_and_quote(
    tool, prompt, state, matching, mismatch
):
    # No traditional assent word is necessary, even in Spanish.
    text = "Le atinó a todo lo que dije."
    readback = CallerReply(_Readback(ReadbackSpeakFrame(prompt), tool), object(), text)
    arguments = {**matching, "caller_quote": text}
    assert transition_readback_error(tool, arguments, [], state, readback) is None
    assert transition_readback_error(tool, arguments, [], state) is not None
    assert transition_readback_error(tool, matching, [], state, readback) is not None
    assert (
        transition_readback_error(
            tool, {**arguments, "caller_quote": prompt}, [], state, readback
        )
        is not None
    )
    if mismatch is None:
        draft = state["_llm_parties"]
        changed = {
            "_llm_parties": {
                **draft,
                "parties": [*_parties, {"first": "Gerald", "last": "Franklin"}],
            }
        }
        assert (
            transition_readback_error(tool, arguments, [], changed, readback)
            is not None
        )
    else:
        assert (
            transition_readback_error(
                tool, {**mismatch, "caller_quote": text}, [], state, readback
            )
            is not None
        )


@pytest.mark.parametrize(
    ("quote", "expected_error"),
    [
        ("nobody else", None),
        ("That is everyone.", "Nothing saved."),
    ],
)
def test_empty_adverse_parties_confirmation_requires_a_quoted_caller_reply(
    quote, expected_error
):
    # An empty list has no app readback, so the caller quote is the only evidence.
    state = {"_llm_parties": {"parties": [], "phase": "more"}}
    reply = CallerReply(None, object(), "No, nobody else, just me.")
    error = transition_readback_error(
        "finish_adverse_parties",
        {"confirmed": True, "caller_quote": quote},
        [],
        state,
        reply,
    )
    if expected_error is None:
        assert error is None
    else:
        assert error is not None and error.startswith(expected_error)


def test_empty_adverse_parties_confirmation_rejects_a_missing_caller_reply():
    state = {"_llm_parties": {"parties": [], "phase": "more"}}
    assert (
        transition_readback_error(
            "finish_adverse_parties",
            {"confirmed": True, "caller_quote": "nobody else"},
            [],
            state,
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
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09", "caller_quote": "Okay, sounds right."},
            "confirmed",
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
async def test_identical_model_readback_does_not_reopen_a_spent_proposal():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    pending = {"date_of_birth": "1986-04-09"}
    text = "Exactly the date I gave you."
    async with replay_client(
        spoken("What is your date of birth?"),
        model_call("propose_date_of_birth", pending, "propose"),
        spoken(dob_prompt(pending["date_of_birth"])),
        model_call("record_date_of_birth", {**pending, "caller_quote": text}, "fake"),
        model_call("record_date_of_birth", {**pending, "caller_quote": text}, "real"),
        spoken("Have you used any other names?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_date_of_birth()
        ) as session:
            await session.start()
            await session.send_user_turn("April ninth, nineteen eighty-six.")
            await session.send_user_turn("Could you repeat that?")
            repeated = await session.send_user_turn(text)
            assert "date_of_birth" not in repeated.state
            assert repeated.assistant_text == (dob_prompt(pending["date_of_birth"]),)
            saved = await session.send_user_turn(text)
            assert saved.state["date_of_birth"] == pending


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "step_name",
        "propose_tool",
        "propose_args",
        "record_tool",
        "record_args",
        "expected_prompt",
        "state_key",
        "seed_state",
    ),
    [
        (
            "record_phone_number",
            "propose_callback_number",
            {"phone_number": "4345550148"},
            "record_phone_number",
            {"phone_number": "4345550148"},
            callback_prompt("+14345550148"),
            "phone",
            {},
        ),
        (
            "record_name",
            "propose_legal_name",
            {"first": "Avery", "middle": "", "last": "Example", "caller_spellings": []},
            "record_name",
            {"first": "Avery", "middle": "", "last": "Example"},
            legal_name_prompt(first="Avery", last="Example"),
            "names",
            {},
        ),
        (
            "record_names",
            "propose_additional_names",
            {"names": _names, "caller_spellings": []},
            "record_names",
            {"names": _names},
            additional_names_prompt(_names),
            "names",
            {
                "names": {
                    "names": [
                        {
                            "first": "Jordan",
                            "middle": "",
                            "last": "Example",
                            "suffix": "",
                            "type": "Legal Name",
                        }
                    ]
                }
            },
        ),
        (
            "record_ssn_last_4",
            "propose_ssn_last_4",
            {"ssn_last_4": "0409"},
            "record_ssn_last_4",
            {"ssn_last_4": "0409"},
            ssn_prompt("0409"),
            "ssn_last_4",
            {},
        ),
        (
            "record_date_of_birth",
            "propose_date_of_birth",
            {"date_of_birth": "1986-04-09"},
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09"},
            dob_prompt("1986-04-09"),
            "date_of_birth",
            {},
        ),
        (
            "record_address",
            "propose_address",
            {**_address, "caller_spellings": []},
            "record_address",
            _address,
            address_prompt(_address),
            "address",
            {},
        ),
        (
            "record_adverse_parties",
            "propose_adverse_parties",
            {},
            "finish_adverse_parties",
            {"confirmed": True},
            adverse_parties_prompt(_parties),
            "adverse_parties",
            {
                "_llm_parties": {
                    "parties": _parties,
                    "phase": "more",
                    "details_pending": [],
                }
            },
        ),
    ],
)
async def test_rejected_matching_readback_reissues_app_readback_without_deadlock(
    step_name,
    propose_tool,
    propose_args,
    record_tool,
    record_args,
    expected_prompt,
    state_key,
    seed_state,
):
    """After a spent/model-spoken readback, the app re-issues the readback on all 7 steps."""
    from intake_bot.nodes.nodes import (
        _intake_node_builders,
        node_record_phone_number,
    )

    builder = (
        node_record_phone_number
        if step_name == "record_phone_number"
        else _intake_node_builders()[step_name]
    )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    confirm = "Yes, that is correct."
    async with replay_client(
        spoken("Opening question?"),
        model_call(propose_tool, propose_args, "propose"),
        spoken(expected_prompt),
        model_call(record_tool, {**record_args, "caller_quote": confirm}, "rejected"),
        model_call(record_tool, {**record_args, "caller_quote": confirm}, "confirmed"),
        spoken("Next step question?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(llm=llm, initial_node=builder()) as session:
            session.flow_manager.state.update(seed_state)
            await session.start()
            proposed = await session.send_user_turn("Here is my answer.")
            assert proposed.assistant_text == (expected_prompt,)
            # Caller asks to repeat; model wrongly speaks the readback in plain text.
            await session.send_user_turn("Could you repeat that?")
            # Caller confirms the model-spoken readback -> rejected, app re-issues real readback.
            reissued = await session.send_user_turn(confirm)
            assert reissued.current_node == step_name
            assert reissued.assistant_text == (expected_prompt,)
            # Caller confirms the app-issued readback -> commits immediately (no loop).
            saved = await session.send_user_turn(confirm)
            assert saved.current_node != step_name
            assert state_key in saved.state


@pytest.mark.asyncio
async def test_correction_and_commit_in_same_model_batch_require_a_new_reply():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    corrected = {"date_of_birth": "1986-04-10"}
    correction = "Yes, except it was the tenth."
    confirmation = "You have it now."
    async with replay_client(
        spoken("What is your date of birth?"),
        model_call("propose_date_of_birth", {"date_of_birth": "1986-04-09"}, "propose"),
        [
            chunk(
                {
                    "tool_calls": [
                        tool(
                            0,
                            id="correction",
                            name="propose_date_of_birth",
                            arguments=json.dumps(corrected),
                        )
                    ]
                }
            ),
            chunk(
                {
                    "tool_calls": [
                        tool(
                            1,
                            id="premature",
                            name="record_date_of_birth",
                            arguments=json.dumps(
                                {**corrected, "caller_quote": correction}
                            ),
                        )
                    ]
                }
            ),
            chunk(finish_reason="tool_calls"),
        ],
        model_call(
            "record_date_of_birth", {**corrected, "caller_quote": confirmation}, "save"
        ),
        spoken("Have you used any other names?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_date_of_birth()
        ) as session:
            await session.start()
            await session.send_user_turn("April ninth, nineteen eighty-six.")
            repeated = await session.send_user_turn(correction)
            assert "date_of_birth" not in repeated.state
            assert repeated.assistant_text == (dob_prompt(corrected["date_of_birth"]),)
            saved = await session.send_user_turn(confirmation)
            assert saved.state["date_of_birth"] == corrected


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stale_reply", ["Can you repeat that?", "I prefer not to answer."]
)
@pytest.mark.parametrize(
    ("field", "node", "arguments", "question", "next_question"),
    [
        (
            "date_of_birth",
            node_record_date_of_birth,
            {"date_of_birth": ""},
            "What is your date of birth?",
            "Have you used any other names?",
        ),
        (
            "ssn_last_4",
            node_record_ssn_last_4,
            {"ssn_unavailable_reason": "refused"},
            "What are the last four digits of your Social Security number?",
            "What is your date of birth?",
        ),
    ],
)
async def test_late_skip_cannot_use_a_new_turns_refusal(
    monkeypatch, stale_reply, field, node, arguments, question, next_question
):
    refusal = "I prefer not to answer."
    tool_name = f"record_{field}"
    skip = ScriptedLLMResponse(
        function_call=ScriptedFunctionCall(
            tool_name, {**arguments, "caller_quote": refusal}
        )
    )
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text=question),
            skip,
            ScriptedLLMResponse(text=question),
            skip,
            ScriptedLLMResponse(text=next_question),
        ]
    )
    delayed = []
    dispatch = llm.run_function_calls

    async def delay_first_dispatch(calls):
        if not delayed:
            # Capture attribution in the originating inference, but wait for
            # the later caller turn to finalize before invoking its handler.
            session.flow_manager.readback_turns.remember_calls(calls, {tool_name})
            delayed.extend(calls)
            await llm.push_frame(LLMTextFrame(question))
        else:
            await dispatch(calls)

    monkeypatch.setattr(llm, "run_function_calls", delay_first_dispatch)
    async with TextSession(llm=llm, initial_node=node()) as session:
        await session.start()
        assert field not in (await session.send_user_turn(stale_reply)).state
        assert field not in (await session.send_user_turn(refusal)).state
        (call,) = delayed
        result = AsyncMock()
        handler = llm._functions[tool_name].handler
        await handler(
            FunctionCallParams(
                function_name=tool_name,
                tool_call_id=call.tool_call_id,
                arguments=call.arguments,
                context=call.context,
                llm=llm,
                pipeline_worker=session.worker,
                result_callback=result,
            )
        )
        assert result.await_args.args[0]["status"] == "error"
        assert field not in session.flow_manager.state
        assert session.flow_manager.current_node == tool_name

        skipped = await session.send_user_turn(refusal)
        assert skipped.current_node != tool_name
        assert skipped.state[field][field] == ""


# ---------------------------------------------------------------------------
# Non-readback step guards (service area, benefits, language)
# ---------------------------------------------------------------------------


def locality_arguments(decision, location, caller_quote):
    return {"decision": decision, "location": location, "caller_quote": caller_quote}


def test_verbatim_answer_does_not_ground_a_different_incident_location():
    answer = "It happened in Danville City."
    assert not service_area_decision_is_grounded(
        locality_arguments("location", "Amelia County", answer),
        {},
        CallerReply(None, object(), answer),
    )


@pytest.mark.parametrize(
    ("location", "answer", "expected"),
    [
        ("Nottoway", "N O T T O W A Y.", True),
        ("Nottoway County", "Not away, spelled N O T T O W A Y County.", True),
        ("Prince Edward", "P R I N C E E D W A R D.", True),
        ("Amelia", "N O T T O W A Y.", False),
    ],
)
def test_spelled_incident_location_is_grounded_without_allowing_inventions(
    location, answer, expected
):
    assert (
        service_area_decision_is_grounded(
            locality_arguments("location", location, answer),
            {},
            CallerReply(None, object(), answer),
        )
        is expected
    )


def test_final_incident_location_accepts_standalone_spelled_locality():
    answer = "N O T T O W A Y County."
    messages = [
        {"role": "assistant", "content": "Where did the legal issue happen?"},
        {"role": "user", "content": answer},
    ]
    assert final_service_area_is_grounded(
        locality_arguments("location", "Nottoway County", answer),
        answer,
        messages,
        {},
        None,
    )
    assert final_service_area_is_grounded(
        locality_arguments("location", "N O T T O W A Y County", answer),
        answer,
        messages,
        {},
        None,
    )


@pytest.mark.parametrize(
    ("question", "answer", "expected"),
    [
        ("Where did the legal issue happen?", "Prince Edward County.", True),
        ("Where do you live?", "Prince Edward County.", False),
        (
            "Where did the legal issue happen?",
            "I live in Prince Edward County, but it did not happen there.",
            False,
        ),
    ],
)
def test_final_incident_location_requires_standalone_evidence(
    question, answer, expected
):
    messages = [
        {"role": "assistant", "content": question},
        {"role": "user", "content": answer},
    ]
    assert (
        final_service_area_is_grounded(
            locality_arguments("location", "Prince Edward County", answer),
            answer,
            messages,
            {},
            None,
        )
        is expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decision", "proposed", "answer", "span", "saved"),
    [
        ("select", "Franklin City", "Franklin City.", None, True),
        ("select", "Franklin County", "Franklin City.", None, False),
        ("confirm", "Franklin City", "That's right.", None, False),
        (
            "select",
            "Franklin City",
            "The City of Franklin, Virginia, not Franklin County.",
            "City of Franklin",
            True,
        ),
        (
            "select",
            "Franklin County",
            "The City of Franklin, Virginia, not Franklin County.",
            "City of Franklin",
            False,
        ),
        (
            "select",
            "Franklin County",
            "The City of Franklin, Virginia, not Franklin County.",
            None,
            False,
        ),
    ],
)
async def test_final_locality_selection_uses_the_pending_choices(
    decision, proposed, answer, span, saved
):
    initial_answer = "It happened in Franklin, Virginia."
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What city or county did the incident happen in?"),
        model_call(
            "record_service_area",
            locality_arguments("location", "Franklin, Virginia", initial_answer),
            "initial",
        ),
        model_call(
            "record_service_area",
            {
                **locality_arguments(decision, proposed, answer),
                **({"selected_place_quote": span} if span else {}),
            },
            "final",
        ),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_service_area()
        ) as session:
            await session.start()
            ambiguous = await session.send_user_turn(initial_answer)
            assert ambiguous.assistant_text == (
                "Did the incident happen in Franklin City or Franklin County?",
            )
            turn = await session.send_user_turn(f"{answer} Please hang up.")
            assert session.finished
            if saved:
                assert turn.state["service_area"]["fips_code"] == 51630
            else:
                assert "service_area" not in turn.state
                assert turn.state["caller_unconfirmed_answer"]["reply"] == answer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question,answer,place,stop,statement,saved",
    [
        (
            "Where did the legal issue happen?",
            "It happened in Prince Edward County, Virginia.",
            "Prince Edward County, Virginia",
            "I need to get off the phone now.",
            True,
            True,
        ),
        (
            "¿En qué ciudad o condado ocurrió el problema legal?",
            "Ocurrió en el condado de Prince Edward, Virginia.",
            "condado de Prince Edward, Virginia",
            "¿Puede colgar ahora, por favor?",
            True,
            True,
        ),
        (
            "Where did the legal issue happen?",
            "I live in Richmond, but that is not where it happened.",
            "Richmond",
            "Please hang up.",
            False,
            False,
        ),
    ],
)
async def test_incident_statement_at_hangup(
    question, answer, place, stop, statement, saved
):
    args = locality_arguments("location", place, answer)
    if statement:
        args["explicit_incident_quote"] = answer
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken(question), model_call("record_service_area", args, "final")
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_service_area()
        ) as session:
            await session.start()
            turn = await session.send_user_turn(f"{answer} {stop}")
            assert session.finished
            if saved:
                assert turn.state["service_area"]["fips_code"] == 51147
            else:
                assert "service_area" not in turn.state
                assert turn.state["caller_unconfirmed_answer"]["reply"] == answer


@pytest.mark.asyncio
async def test_locality_recovery_does_not_replay_rejected_candidate():
    first = "North Carolina."
    question = "What city or county did the legal issue happen in?"
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken(question),
        model_call(
            "record_service_area",
            locality_arguments("location", "North Carolina", first),
            "location",
        ),
        model_call(
            "record_service_area", locality_arguments("reject", "", "No."), "reject"
        ),
        spoken(question),
        model_call(
            "record_service_area",
            locality_arguments("confirm", "North Carolina", "Yes."),
            "late",
        ),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_service_area()
        ) as session:
            await session.start()
            offered = await session.send_user_turn(first)
            assert "North Carolina" in offered.assistant_text[0]
            await session.send_user_turn("No.")
            recovery = await session.send_user_turn("Yes.")
            assert recovery.assistant_text == (question,)
            assert "service_area" not in recovery.state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rejected_call", "rejected_answer", "wait_first"),
    [
        (
            locality_arguments("confirm", "North Carolina", "Sí."),
            "Sí, pero allí vivo.",
            False,
        ),
        (locality_arguments("confirm", "South Carolina", "Sí."), "Sí.", False),
        (locality_arguments("confirm", "North Carolina", "Sí."), "Sí.", True),
    ],
    ids=["partial-quote", "wrong-candidate", "consumed-caller-turn"],
)
async def test_locality_reasks_then_saves_only_a_fresh_grounded_confirmation(
    rejected_call,
    rejected_answer,
    wait_first,
):
    first = "Ocurrió en Raleigh, Carolina del Norte."
    accepted = "Ese fue el lugar del incidente."
    question = "¿Ocurrió el incidente en North Carolina?"
    responses = [
        spoken("¿En qué ciudad o condado ocurrió el problema?"),
        model_call(
            "record_service_area",
            locality_arguments("location", "Carolina del Norte", first),
            "location",
        ),
    ]
    if wait_first:
        responses.append(spoken("Tómese su tiempo."))
    responses.extend(
        [
            model_call("record_service_area", rejected_call, "rejected"),
            model_call(
                "record_service_area",
                locality_arguments("confirm", "North Carolina", accepted),
                "accepted",
            ),
            spoken("¿Prefiere recursos por teléfono o por texto?"),
        ]
    )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(*responses) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_service_area()
        ) as session:
            session.flow_manager.state["language"] = {"language": "Spanish"}
            await session.start()
            proposed = await session.send_user_turn(first)
            assert proposed.assistant_text == (question,)
            if wait_first:
                await session.send_user_turn("Un momento.")
            reasked = await session.send_user_turn(rejected_answer)
            assert reasked.assistant_text == (question,)
            assert "service_area" not in reasked.state
            assert "_service_area_unresolved_count" not in reasked.state
            confirmed = await session.send_user_turn(accepted)
            assert confirmed.state["service_area"]["location"] == "North Carolina"
            assert confirmed.current_node == "service_area_unserved"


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
