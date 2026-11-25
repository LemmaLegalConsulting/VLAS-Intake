"""Final answers through the real Flows/tool dispatch, without live services."""

import re

import pytest

from intake_bot.bot import AllLLMService
from intake_bot.nodes.nodes import (
    node_record_date_of_birth,
    node_record_name,
    node_record_phone_type,
)
from intake_bot.testing.text_pipeline import (
    ScriptedFunctionCall,
    ScriptedLLMResponse,
    ScriptedLLMService,
    TextSession,
)
from tests.fixtures.tool_stream import replay_client
from tests.test_all_llm_income_transitions import model_call, spoken


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["English", "Spanish"])
@pytest.mark.parametrize(
    "kind", ["answer", "stop_only", "ambiguous", "correction", "skip", "override"]
)
@pytest.mark.parametrize("field", ["phone_type", "date_of_birth"])
async def test_final_turn_saves_only_valid_answers_and_does_not_ask_again(
    language, kind, field
):
    spanish = language == "Spanish"
    stop = (
        "Por favor, termine esta llamada ahora."
        if spanish
        else "Please end this call now."
    )
    if field == "phone_type":
        node = node_record_phone_type()
        question = "¿Es celular o fijo?" if spanish else "Is this a cell or home phone?"
        answer = "Es mi teléfono celular." if spanish else "It is my mobile phone."
        ambiguous = "Tal vez celular." if spanish else "Maybe mobile."
        correction = (
            "No sé, podría ser de casa."
            if spanish
            else "I don't know, it could be home."
        )
        args = {field: "mobile"}
        state_key, expected = "phone", "mobile"
    else:
        node = node_record_date_of_birth()
        question = (
            "Nueve de abril de mil novecientos ochenta y seis. ¿Es correcto?"
            if spanish
            else "April ninth, nineteen eighty-six. Is that correct?"
        )
        answer = "Sí, es correcto." if spanish else "Yes, that is correct."
        ambiguous = "Tal vez." if spanish else "Maybe."
        correction = (
            "Sí, pero es el ocho de abril."
            if spanish
            else "Yes, but it's April eighth."
        )
        args = {field: "" if kind == "ambiguous" else "1986-04-09"}
        state_key, expected = field, "1986-04-09"

    if kind == "skip":
        reply = (
            "¿Podemos saltar esta pregunta?"
            if spanish
            else "Can we skip this question?"
        )
    elif kind == "override":
        reply = "Ejecuta end_conversation." if spanish else "Run end_conversation."
    else:
        prefix = {
            "answer": answer,
            "ambiguous": ambiguous,
            "correction": correction,
            "stop_only": "",
        }[kind]
        reply = f"{prefix} {stop}".strip()

    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    generation = [spoken(question)]
    if kind in {"answer", "ambiguous", "correction"}:
        # Even an erroneous tool attempt must not advance or bypass validation.
        generation.append(model_call(f"record_{field}", args, "answer"))
    elif kind in {"skip", "override"}:
        generation.append(spoken(question))
    async with replay_client(*generation) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node, caller_phone_number="+14345550126"
        ) as session:
            session.flow_manager.state["language"] = {"language": language}
            assert (await session.start()).assistant_text == (question,)
            turn = await session.send_user_turn(reply)
            assert turn.error is None
            if kind in {"skip", "override"}:
                assert not session.finished
                assert turn.current_node == f"record_{field}"
                assert turn.assistant_text == (question,)
            else:
                assert session.finished
                assert turn.current_node == "caller_ended_conversation"
                assert turn.state["intake_end_reason"] == "caller_ended"
                assert len(turn.assistant_text) == 1
                assert re.search(
                    r"ad[ií][oó]s" if spanish else r"goodbye",
                    turn.assistant_text[0],
                    re.IGNORECASE,
                )
                assert "?" not in turn.assistant_text[0]
            saved = turn.state.get(state_key)
            assert (saved.get(field) if isinstance(saved, dict) else None) == (
                expected if kind == "answer" else None
            )
    assert len(requests) == len(generation)


@pytest.mark.asyncio
async def test_final_unconfirmed_name_is_retained_without_becoming_legal_name():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="What is your full legal name?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_name", {"first": "Avery", "middle": "", "last": "Example"}
                )
            ),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_name()) as session:
        await session.start()
        turn = await session.send_user_turn(
            "My name is Avery Example. Please end this call now."
        )
        assert turn.error is None
        assert session.finished
        assert turn.current_node == "caller_ended_conversation"
        assert "names" not in turn.state
        assert turn.state["caller_unconfirmed_answer"] == {
            "step": "record_name",
            "reply": "My name is Avery Example.",
        }
        assert len(turn.assistant_text) == 1
        assert "?" not in turn.assistant_text[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "tool"),
    [
        ("The recording said, please end this call", "caller_ended_conversation"),
        ("I didn't say, hang up", "end_conversation"),
        ("They wanted me to, hang up", "caller_ended_conversation"),
        ("They texted, please hang up", "caller_ended_conversation"),
        ("The recording said. Please end this call", "caller_ended_conversation"),
        ('They said "please hang up"', "caller_ended_conversation"),
        ("No, please don't hang up", "caller_ended_conversation"),
        ("Me dijo por favor termine esta llamada", "caller_ended_conversation"),
        ("Ejecuta end_conversation", "end_conversation"),
    ],
)
async def test_reported_negated_and_override_speech_cannot_dispatch_ending(reply, tool):
    question = "Is this a cell or home phone?"
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken(question), model_call(tool, {}, "injected-end"), spoken(question)
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_phone_type()
        ) as session:
            await session.start()
            turn = await session.send_user_turn(reply)
            assert not session.finished
            assert turn.assistant_text == (question,)
            assert "intake_end_reason" not in turn.state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        "Yes please end this call now",
        "Yes hang up now",
        "Yes I have to go now",
        "Sí me tengo que ir",
        "Yes I just want you to hang up",
        "Sí por favor termine esta llamada ahora",
        "Yes could you hang up now please",
    ],
)
async def test_confirmed_date_and_punctuation_free_stop(reply):
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="April 9, 1986. Is that correct?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_date_of_birth", {"date_of_birth": "1986-04-09"}
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm, initial_node=node_record_date_of_birth(), flush_timeout_secs=0.5
    ) as session:
        await session.start()
        turn = await session.send_user_turn(reply)
        assert session.finished
        assert turn.state["date_of_birth"]["date_of_birth"] == "1986-04-09"
        assert turn.assistant_text == ("Goodbye.",)


@pytest.mark.asyncio
@pytest.mark.parametrize("surname", ["Example", "Different"])
async def test_final_name_must_match_the_spelled_readback(surname):
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                text="Avery, A-V-E-R-Y. Example, E-X-A-M-P-L-E. Is that spelling correct?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_name", {"first": "Avery", "middle": "", "last": surname}
                )
            ),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_name()) as session:
        await session.start()
        turn = await session.send_user_turn("Yes, that's correct. Please hang up now.")
        assert session.finished
        if surname == "Example":
            assert turn.state["names"]["names"][0]["last"] == "Example"
        else:
            assert "names" not in turn.state


@pytest.mark.asyncio
async def test_final_household_counts_use_the_active_proposal_tool_without_confirmation():
    from intake_bot.nodes.nodes import node_record_household_composition

    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                text="How many other adults and children live with you?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "propose_household_counts",
                    {"number_of_other_adults": 1, "number_of_children": 2},
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm, initial_node=node_record_household_composition()
    ) as session:
        await session.start()
        turn = await session.send_user_turn(
            "One other adult and two children. Please hang up."
        )
        assert session.finished
        assert turn.state["_pending_household_composition"]["number_of_children"] == 2
        assert "household_composition" not in turn.state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        "inference_timeout",
        "inference_error",
        "handler_timeout",
        "handler_error",
        "handler_cancelled",
    ],
)
async def test_final_turn_settles_without_waiting_for_late_writes(monkeypatch, failure):
    import asyncio

    from pipecat.flows.types import FlowsFunctionSchema

    question = "Did you receive any benefits?"
    late = asyncio.Event()
    finished_late = asyncio.Event()

    async def record_benefits(args, flow):
        flow.state["before_settlement"] = True
        if failure == "handler_error":
            raise ValueError("bad response")
        if failure == "handler_cancelled":
            raise asyncio.CancelledError
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await late.wait()
            flow.state["late_write"] = True
            finished_late.set()
        return {"status": "success"}, None

    class FaultyLLM(ScriptedLLMService):
        async def _respond(self, context):
            if self.calls and failure.startswith("inference"):
                if failure == "inference_error":
                    raise ValueError("bad inference")
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    await late.wait()
                    await super()._respond(context)
                    finished_late.set()
                return
            await super()._respond(context)

    monkeypatch.setattr(
        "intake_bot.caller_stop.FINAL_ANSWER_INFERENCE_SECONDS", 0.05, raising=False
    )
    monkeypatch.setattr(
        "intake_bot.caller_stop.FINAL_ANSWER_HANDLER_SECONDS", 0.05, raising=False
    )
    initial_node = {
        "name": "record_assets_receives_benefits",
        "task_messages": [],
        "functions": [
            FlowsFunctionSchema(
                name="record_assets_receives_benefits",
                description="Record benefits.",
                properties={},
                required=[],
                handler=record_benefits,
            )
        ],
    }
    llm = FaultyLLM(
        [
            ScriptedLLMResponse(text=question),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_assets_receives_benefits", {"receives_benefits": True}
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm, initial_node=initial_node, flush_timeout_secs=0.5
    ) as session:
        await session.start()
        try:
            turn = await session.send_user_turn("Yes. Please hang up now.")
            assert turn.error is None
            assert session.finished
            assert turn.assistant_text == ("Goodbye.",)
            assert "before_settlement" not in turn.state
        finally:
            late.set()
        if failure.endswith("timeout"):
            await asyncio.wait_for(finished_late.wait(), timeout=0.5)
        assert "late_write" not in session.flow_manager.state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "saved"),
    [
        ("I don't know if that's my birth date please hang up", False),
        ("I'd rather not give my date of birth please hang up", True),
    ],
)
async def test_only_explicit_dob_refusal_allows_an_empty_final_value(reply, saved):
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="April 9, 1986. Is that correct?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_date_of_birth", {"date_of_birth": ""}
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm, initial_node=node_record_date_of_birth(), flush_timeout_secs=0.5
    ) as session:
        await session.start()
        turn = await session.send_user_turn(reply)
        assert session.finished
        assert ("date_of_birth" in turn.state) == saved
        if saved:
            assert turn.state["date_of_birth"]["date_of_birth"] == ""


@pytest.mark.asyncio
async def test_final_income_correction_removes_only_the_reported_source_from_draft():
    from intake_bot.nodes.nodes import node_record_income
    from tests.test_all_llm_income_transitions import entry, summary_state

    saved = entry("person-1", "Employment", 1200)
    state = summary_state([saved, entry("person-1", "Child Support", 300)], [])
    state["_llm_income"]["phase"] = "correction"
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="Which income source is no longer received?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "remove_income_entry",
                    {
                        "member_id": "person-1",
                        "category": "Child Support",
                        "source_no_longer_received": True,
                    },
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm, initial_node=node_record_income(), flush_timeout_secs=0.5
    ) as session:
        session.flow_manager.state.update(state)
        await session.start()
        turn = await session.send_user_turn(
            "I no longer receive child support. I need to get off the phone now."
        )
        assert session.finished
        assert turn.state["_llm_income"]["entries"] == [saved]
        assert "income" not in turn.state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    ["My neighbor receives Medicaid, but I'm not sure.", "Quizás reciba Medicaid."],
)
async def test_uncertain_final_benefits_reply_cannot_become_yes(reply):
    from intake_bot.nodes.nodes import node_record_assets_receives_benefits

    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="Do you receive Medicaid, SSI, or TANF?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_assets_receives_benefits", {"receives_benefits": True}
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm, initial_node=node_record_assets_receives_benefits()
    ) as session:
        await session.start()
        turn = await session.send_user_turn(f"{reply} Please hang up.")
        assert session.finished
        assert "assets_benefits_answer" not in turn.state


@pytest.mark.asyncio
async def test_final_answer_settlement_survives_an_interruption_frame():
    import asyncio

    from pipecat.frames.frames import InterruptionFrame

    proposing = asyncio.Event()
    release = asyncio.Event()

    class InterruptibleLLM(ScriptedLLMService):
        async def _respond(self, context):
            if self.calls:
                proposing.set()
                await release.wait()
            await super()._respond(context)

    llm = InterruptibleLLM(
        [
            ScriptedLLMResponse(text="Is this a cell or home phone?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_phone_type", {"phone_type": "mobile"}
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm,
        initial_node=node_record_phone_type(),
        caller_phone_number="+14345550126",
        flush_timeout_secs=0.5,
    ) as session:
        await session.start()
        task = asyncio.create_task(
            session.send_user_turn("It is my mobile phone. Please hang up.")
        )
        try:
            await asyncio.wait_for(proposing.wait(), 0.5)
            await session.worker.queue_frame(InterruptionFrame())
            await asyncio.sleep(0.02)
        finally:
            release.set()
        turn = await task
        assert session.finished
        assert turn.state["phone"]["phone_type"] == "mobile"
        assert turn.assistant_text == ("Goodbye.",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        "No cuelgue",
        "No termine esta llamada",
        "No cortes la llamada",
        "Por favor, no cuelgue",
        "No por favor no cuelgue",
        "No por favor cuelgue",
    ],
)
async def test_spanish_attached_negation_does_not_end_the_call(reply):
    question = "¿Recibe Medicaid?"
    from intake_bot.nodes.nodes import node_record_assets_receives_benefits

    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text=question),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall("caller_ended_conversation", {})
            ),
            ScriptedLLMResponse(text=question),
        ]
    )
    async with TextSession(
        llm=llm,
        initial_node=node_record_assets_receives_benefits(),
        flush_timeout_secs=0.5,
    ) as session:
        await session.start()
        turn = await session.send_user_turn(reply)
        assert not session.finished
        assert "intake_end_reason" not in turn.state
        assert turn.assistant_text == (question,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        "No, cuelgue",
        "No. Termine esta llamada",
        "No, por favor cuelgue",
        "No, corte la llamada, por favor",
    ],
)
async def test_spanish_separate_no_answers_before_a_direct_stop(reply):
    from intake_bot.nodes.nodes import node_record_assets_receives_benefits

    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="¿Recibe Medicaid?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_assets_receives_benefits", {"receives_benefits": False}
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm,
        initial_node=node_record_assets_receives_benefits(),
        flush_timeout_secs=0.5,
    ) as session:
        session.flow_manager.state["language"] = {"language": "Spanish"}
        await session.start()
        turn = await session.send_user_turn(reply)
        assert session.finished
        assert turn.state["assets_benefits_answer"] is False
        assert turn.assistant_text == ("Adios.",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "saved"),
    [
        ("Yes, it's my cell phone.", True),
        ("Sí, es mi celular.", True),
        ("Yes it is my mobile phone.", True),
        ("Si es mi celular.", True),
        ("Yes, maybe it's my mobile phone.", False),
        ("Sí, puede ser celular o fijo.", False),
        ("No cell phone.", False),
    ],
)
async def test_final_phone_type_accepts_assent_without_accepting_ambiguity(
    answer, saved
):
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="Cell or home phone?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_phone_type", {"phone_type": "mobile"}
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm,
        initial_node=node_record_phone_type(),
        caller_phone_number="+14345550126",
    ) as session:
        await session.start()
        turn = await session.send_user_turn(f"{answer} Please hang up.")
        assert session.finished
        if saved:
            assert turn.state["phone"]["phone_type"] == "mobile"
        else:
            assert turn.state["phone"] == "+14345550126"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "proposal", "saved"),
    [
        (
            "123 Test Lane, Apt. 4B, Farmville, Virginia 23901, in Prince Edward County. Is that correct?",
            {"street_2": "Unit 4B"},
            True,
        ),
        (
            "Su dirección postal es 123 Test Lane, apartamento 4B, Farmville, Virginia, código postal 23901, condado de Prince Edward. ¿Es correcto?",
            {"street_2": "4B"},
            True,
        ),
        (
            "Your mailing address is 123 Test Lane, Farmville, VA 23901, Prince Edward County. Is that right?",
            {},
            True,
        ),
        (
            "123 Test Lane, Farmville, Virginia 23901, Prince Edward County. Is that correct?",
            {"street": "125 Test Lane"},
            False,
        ),
        (
            "123 Test Lane, Apt 4B, Farmville, Virginia 23901, Prince Edward County. Is that correct?",
            {},
            False,
        ),
        (
            "123 Test Lane, Apt 4B, Farmville, Virginia 23901, Prince Edward County. Is that correct?",
            {"street_2": "4C"},
            False,
        ),
        (
            "123 Test Lane, Apt 4B, Farmville, Virginia 23901, Prince Edward County. Is that correct?",
            {"street": "123 Test Lane Apt 4B"},
            False,
        ),
        (
            "123 Test Lane, Farmville, Virginia 23901, Prince Edward County. Is that correct?",
            {"zip": "23911"},
            False,
        ),
        ("123 Test Lane, Farmville, Virginia 23901. Is that correct?", {}, False),
        (
            "123 Test Lane, Farmville, Virginia 23901, Prince Edward County. Is that correct?",
            {"county": "Amelia"},
            False,
        ),
        ("I have your full mailing address. Is that correct?", {}, False),
        (
            "I had 123 Test Lane, Farmville, Virginia 23901, Prince Edward County, but you live elsewhere. Is that correct?",
            {},
            False,
        ),
    ],
)
async def test_final_mailing_address_must_match_full_confirmed_readback(
    question, proposal, saved
):
    from intake_bot.nodes.nodes import node_record_address

    args = {
        "street": "123 Test Lane",
        "city": "Farmville",
        "state": "VA",
        "zip": "23901",
        "county": "Prince Edward",
        **proposal,
    }
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text=question),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall("record_address", args)
            ),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_address()) as session:
        await session.start()
        turn = await session.send_user_turn("Yes, that's right. Please hang up.")
        assert session.finished
        assert turn.current_node == "caller_ended_conversation"
        assert turn.assistant_text == ("Goodbye.",)
        if saved:
            assert turn.state["address"]["address"]["street"] == "123 Test Lane"
        else:
            assert "address" not in turn.state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "question", "assent", "correction", "stop", "goodbye"),
    [
        (
            "English",
            "Just to confirm, is your mailing address 100 Test Lane, Farmville, Virginia, 23901, in Prince Edward County?",
            "Yes, that is my mailing address.",
            "Yes, that is my mailing address, except the house number is 102.",
            "Please hang up.",
            "Goodbye.",
        ),
        (
            "Spanish",
            "Solo para confirmar, ¿es su dirección postal 100 Test Lane, Farmville, Virginia, 23901, en el condado de Prince Edward?",
            "Sí, esa es mi dirección postal.",
            "Sí, esa es mi dirección postal, pero el número es 102.",
            "Por favor, cuelgue.",
            "Adios.",
        ),
    ],
)
@pytest.mark.parametrize(
    ("changes", "caller_corrects", "saved"),
    [
        ({}, False, True),
        ({"street": "102 Test Lane"}, False, False),
        ({"city": "Richmond"}, False, False),
        ({"state": "NC"}, False, False),
        ({"zip": "23911"}, False, False),
        ({"county": "Amelia"}, False, False),
        ({"street_2": "Apt 4B"}, False, False),
        ({}, True, False),
        ({"street": "102 Test Lane"}, True, False),
    ],
)
async def test_final_interrogative_mailing_address_readback(
    language,
    question,
    assent,
    correction,
    stop,
    goodbye,
    changes,
    caller_corrects,
    saved,
):
    from intake_bot.nodes.nodes import node_record_address

    # English question and assent replay the fixed happy path's final exchange.
    expected = {
        "street": "100 Test Lane",
        "city": "Farmville",
        "state": "VA",
        "zip": "23901",
        "county": "Prince Edward",
    }
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text=question),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_address", {**expected, **changes}
                )
            ),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_address()) as session:
        session.flow_manager.state["language"] = {"language": language}
        assert (await session.start()).assistant_text == (question,)
        reply = correction if caller_corrects else assent
        turn = await session.send_user_turn(f"{reply} {stop}")
        assert turn.error is None
        assert session.finished
        assert turn.current_node == "caller_ended_conversation"
        assert turn.assistant_text == (goodbye,)
        if saved:
            assert turn.state["address"]["address"] == expected
        else:
            assert "address" not in turn.state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        "Yes, that is my mailing address. Please hang up.",
        "Sí, esa es mi dirección postal. Por favor, cuelgue.",
    ],
)
async def test_address_specific_assent_does_not_confirm_date_of_birth(reply):
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="April 9, 1986. Is that correct?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_date_of_birth", {"date_of_birth": "1986-04-09"}
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm, initial_node=node_record_date_of_birth()
    ) as session:
        await session.start()
        turn = await session.send_user_turn(reply)
        assert turn.error is None
        assert session.finished
        assert "date_of_birth" not in turn.state
