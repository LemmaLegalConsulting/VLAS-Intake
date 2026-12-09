"""Final answers through the real Flows/tool dispatch, without live services."""

import re

import pytest

from intake_bot.bot import AllLLMService
from intake_bot.nodes.case_type import issue_prompt
from intake_bot.nodes.nodes import (
    node_record_case_type,
    node_record_date_of_birth,
    node_record_language,
    node_record_name,
    node_record_phone_type,
)
from intake_bot.nodes.readback import dob_prompt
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
        args = {
            field: {"ambiguous": "", "correction": "1986-04-08"}.get(
                kind, "1986-04-09"
            ),
            "caller_quote": {"answer": answer, "correction": correction}.get(kind, ""),
        }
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
    if field == "date_of_birth" and kind not in {"skip", "override"}:
        question = (
            "¿Cuál es su fecha de nacimiento?"
            if spanish
            else "What is your date of birth?"
        )
        generation = [
            spoken(question),
            model_call("propose_date_of_birth", {field: "1986-04-09"}, "propose"),
        ]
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
            if field == "date_of_birth" and kind not in {"skip", "override"}:
                proposal = await session.send_user_turn(
                    "April ninth, nineteen eighty-six."
                )
                assert proposal.assistant_text == (dob_prompt("1986-04-09", language),)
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
async def test_punctuation_free_phone_answer_and_direct_signoff():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Is this a cell or home phone?"),
        model_call("record_phone_type", {"phone_type": "mobile"}, "final"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm,
            initial_node=node_record_phone_type(),
            caller_phone_number="+14345550126",
        ) as session:
            await session.start()
            turn = await session.send_user_turn(
                "Mobile I need to get off the phone now."
            )
            assert session.finished
            assert turn.state["phone"]["phone_type"] == "mobile"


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
        session.flow_manager.state["_pending_legal_name"] = {
            "first": "Avery",
            "middle": "",
            "last": "Example",
            "suffix": "",
            "prompt": "Your legal name is Avery, A V E R Y. Example, E X A M P L E. Is that spelling correct?",
        }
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
        ("My landlord insists I need to go", "caller_ended_conversation"),
        ("I didn't say, hang up", "end_conversation"),
        ("They wanted me to, hang up", "caller_ended_conversation"),
        ("They texted, please hang up", "caller_ended_conversation"),
        ("The recording said. Please end this call", "caller_ended_conversation"),
        ('They said "please hang up"', "caller_ended_conversation"),
        ("No, please don't hang up", "caller_ended_conversation"),
        ("That doesn’t mean I need to hang up.", "caller_ended_conversation"),
        ("I don’t think you can hang up.", "caller_ended_conversation"),
        ("I don’t think right now I need to go.", "caller_ended_conversation"),
        ("It’s not true that I need to go.", "caller_ended_conversation"),
        ("It’s not true that right now I need to go.", "caller_ended_conversation"),
        ("It’s not true that currently I need to go.", "caller_ended_conversation"),
        ("It’s false that right now I need to go.", "caller_ended_conversation"),
        ("I did not confirm that you can hang up.", "caller_ended_conversation"),
        ("I didn’t confirm that you can hang up.", "caller_ended_conversation"),
        ("No es verdad que ahora mismo me tengo que ir.", "caller_ended_conversation"),
        ("No es verdad que me tengo que ir.", "caller_ended_conversation"),
        ("Me dijo por favor termine esta llamada", "caller_ended_conversation"),
        ("Mi abogado insiste que ahora me tengo que ir.", "caller_ended_conversation"),
        ("Mi abogado insiste que ahora necesito colgar.", "caller_ended_conversation"),
        ("Mi abogado insiste, por favor cuelgue.", "caller_ended_conversation"),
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
    ("language", "question", "ambiguous", "clarification", "decision", "goodbye"),
    [
        (
            "English",
            "Is this a mobile phone?",
            "I’m not sure if I need to hang up.",
            "Do you want me to end the call?",
            "Yes, please.",
            "Goodbye.",
        ),
        (
            "Spanish",
            "¿Es un teléfono celular?",
            "¿Puede colgar o seguir?",
            "¿Quiere que termine la llamada?",
            "Sí, por favor.",
            "Adios.",
        ),
    ],
)
@pytest.mark.parametrize("end_call", [True, False])
async def test_stop_clarification_controls_the_call_not_intake_answers(
    language, question, ambiguous, clarification, decision, goodbye, end_call
):
    spanish = language == "Spanish"
    fact = "Es mi teléfono celular." if spanish else "It’s my mobile phone."
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken(question),
        model_call("record_phone_type", {"phone_type": "mobile"}, "accept"),
        *([] if end_call else [spoken("Name?" if not spanish else "¿Nombre?")]),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm,
            initial_node=node_record_phone_type(),
            caller_phone_number="+14345550126",
        ) as session:
            session.flow_manager.state.update(
                language={"language": language}, names={"names": [{"first": "Avery"}]}
            )
            before = await session.start()
            # Preserve the fact only as a potential final answer, without writing
            # anything or showing the control turn to the model yet.
            first = await session.send_user_turn(f"{fact} {ambiguous}")
            assert first.error is None
            assert first.current_node == before.current_node
            assert first.state == before.state
            assert first.assistant_text == (clarification,)
            assert len(requests) == 1
            if end_call:
                result = await session.send_user_turn(decision)
                assert result.current_node == "caller_ended_conversation"
                assert session.finished
                assert result.assistant_text == (goodbye,)
            else:
                result = await session.send_user_turn(
                    "No cuelgue, por favor." if spanish else "Don’t hang up."
                )
                assert result.current_node == before.current_node
                assert result.state == before.state
                assert result.assistant_text == (question,)
                assert len(requests) == 1
                result = await session.send_user_turn(fact)
                assert result.current_node == "record_name"
                assert not session.finished
            assert result.state["phone"]["phone_type"] == "mobile"
            assert result.state["names"] == before.state["names"]
    assert len(requests) == (2 if end_call else 3)
    model_input = str(requests[1])
    assert fact in model_input
    assert decision not in model_input
    assert ambiguous not in model_input
    assert clarification not in model_input


@pytest.mark.asyncio
async def test_clarification_yes_does_not_confirm_an_intake_readback():
    question = "April 9, 1986. Is that correct?"
    llm = ScriptedLLMService([ScriptedLLMResponse(text=question)])
    async with TextSession(
        llm=llm, initial_node=node_record_date_of_birth()
    ) as session:
        before = await session.start()
        clarified = await session.send_user_turn(
            "I’m checking whether right now I need to go."
        )
        assert clarified.assistant_text == ("Do you want me to end the call?",)
        assert clarified.state == before.state
        ended = await session.send_user_turn("Yes.")
        assert ended.assistant_text == ("Goodbye.",)
        assert "date_of_birth" not in ended.state
        assert "caller_unconfirmed_answer" not in ended.state
        assert session.finished
        assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_early_yes_does_not_confirm_an_undelivered_stop_prompt():
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.frame_processor import FrameProcessor

    from intake_bot.caller_stop import CallerStopTurn

    stop = CallerStopTurn()
    stop.use_sequential_text(FrameProcessor(), FrameProcessor())
    prompts = []
    settled = []

    async def speak(frame):
        prompts.append(frame.text)

    async def settle(context, answer, proposals):
        settled.append(answer)

    async def infer(context):
        pytest.fail("Control turns must not reach inference")

    stop.speak = speak
    stop.settle = settle
    context = LLMContext(
        messages=[
            {"role": "assistant", "content": "Is this a mobile phone?"},
            {"role": "user", "content": "Maybe I should hang up."},
        ]
    )
    await stop.process(context, infer)
    # Even a transcript containing the complete question cannot establish playback.
    context.add_message({"role": "assistant", "content": prompts[-1]})
    context.add_message({"role": "user", "content": "Yes."})
    await stop.process(context, infer)
    assert not stop.ending
    assert not settled
    assert prompts == ["Do you want me to end the call?"] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "phone_type", "held_answer"),
    [
        ("Actually, it’s my home phone. Please hang up.", "home", "my home phone"),
        ("No, it’s my home phone. Please hang up.", "home", "my home phone"),
        ("Thank you. Please hang up.", "mobile", "my mobile phone"),
        ("Okay, thank you. Please hang up.", "mobile", "my mobile phone"),
    ],
)
async def test_renewed_direct_stop_preserves_the_latest_factual_answer(
    reply, phone_type, held_answer
):
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="Is this a mobile phone?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_phone_type", {"phone_type": phone_type}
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
        await session.send_user_turn("It’s my mobile phone. Maybe I should hang up.")
        turn = await session.send_user_turn(reply)
        assert session.finished
        assert turn.state["phone"]["phone_type"] == phone_type
        assert held_answer in str(llm.calls[-1].messages)
        assert "Maybe I should hang up" not in str(llm.calls[-1].messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "assent",
    [
        "Yes, that’s right",
        "Yes, that’s it",
        "Yes, please",
        "Asi es",
        "Sure, go ahead",
    ],
)
async def test_renewed_assent_and_stop_cannot_confirm_the_previous_intake_readback(
    assent,
):
    from intake_bot.services.legalserver import _intake_review_text

    llm = ScriptedLLMService(
        [ScriptedLLMResponse(text="April 9, 1986. Is that correct?")]
    )
    async with TextSession(
        llm=llm, initial_node=node_record_date_of_birth()
    ) as session:
        await session.start()
        await session.send_user_turn("Maybe I should hang up.")
        turn = await session.send_user_turn(f"{assent}. Please hang up.")
        assert session.finished
        assert "date_of_birth" not in turn.state
        assert "caller_unconfirmed_answer" not in turn.state
        assert (
            _intake_review_text(turn.state)
            == "Caller asked to end the call. Intake incomplete. No callback requested."
        )
        assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_declining_stop_resumes_last_question_not_waiting_acknowledgment():
    question = "Is this a mobile phone?"
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text=question),
            ScriptedLLMResponse(text="Take your time."),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_phone_type()) as session:
        before = await session.start()
        await session.send_user_turn("Just a moment.")
        await session.send_user_turn("Maybe I should hang up.")
        turn = await session.send_user_turn("Don’t hang up.")
        assert turn.assistant_text == (question,)
        assert turn.state == before.state
        assert len(llm.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["English", "Spanish"])
async def test_declining_stop_replays_case_type_instruction_without_inference(language):
    llm = ScriptedLLMService([])
    async with TextSession(llm=llm, initial_node=node_record_case_type()) as session:
        session.flow_manager.state["language"] = {"language": language}
        before = await session.start()
        await session.send_user_turn(
            "Tal vez debería colgar."
            if language == "Spanish"
            else "Maybe I should hang up."
        )
        turn = await session.send_user_turn("No.")
        assert turn.assistant_text == (issue_prompt(language),)
        assert turn.current_node == before.current_node == "record_case_type"
        assert turn.state == before.state
        assert not llm.calls


@pytest.mark.asyncio
async def test_declining_stop_at_language_chooser_replays_both_choices_not_welcome():
    llm = ScriptedLLMService([])
    async with TextSession(
        llm=llm, initial_node=node_record_language(include_initial_greeting=True)
    ) as session:
        opening = await session.start()
        assert len(opening.assistant_text) == 3
        await session.send_user_turn("Maybe I should hang up.")
        turn = await session.send_user_turn("No.")
        assert turn.assistant_text == opening.assistant_text[1:]
        assert turn.current_node == "record_language"
        assert turn.state == opening.state
        assert not llm.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["Yes.", "No."])
async def test_yes_or_no_without_a_pending_stop_remains_an_intake_answer(reply):
    question = "Is this a mobile phone?"
    llm = ScriptedLLMService(
        [ScriptedLLMResponse(text=question), ScriptedLLMResponse(text=question)]
    )
    async with TextSession(llm=llm, initial_node=node_record_phone_type()) as session:
        await session.start()
        turn = await session.send_user_turn(reply)
        assert not session.finished
        assert turn.assistant_text == (question,)
        assert llm.calls[-1].messages[-1] == {"role": "user", "content": reply}


@pytest.mark.asyncio
async def test_unclear_clarification_reply_reasks_once_then_resumes_intake():
    question = "Is this a mobile phone?"
    llm = ScriptedLLMService([ScriptedLLMResponse(text=question)])
    async with TextSession(llm=llm, initial_node=node_record_phone_type()) as session:
        before = await session.start()
        for reply, expected in [
            (
                "Should I hang up or stay on the line?",
                "Do you want me to end the call?",
            ),
            ("No, please hang up.", "Do you want me to end the call?"),
            ("Yes and no.", question),
        ]:
            turn = await session.send_user_turn(reply)
            assert turn.assistant_text == (expected,)
            assert turn.state == before.state
            assert turn.current_node == before.current_node
            assert not session.finished
        assert len(llm.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("challenge", "reply"),
    [
        ("If my ride arrives, please hang up.", "No, don’t hang up."),
        ("I am not sure if right now please hang up.", "No, no cuelgue."),
        ("Only if you are done, please hang up.", "No."),
        ("Solo si tiene mi información, por favor cuelgue.", "No."),
        ("Yes, if you are done, please hang up.", "No."),
        ("Sí, si tiene mi información, por favor cuelgue.", "No."),
        ("If my ride arrives. Please hang up.", "No."),
        ("If you can't help me. Please hang up.", "No."),
        ("As soon as we finish, please hang up.", "No."),
        ("When you are done, please. Please hang up.", "No."),
        ("When you finish, and not before. Please hang up.", "No."),
        ("Once you have recorded my name. Please hang up.", "No."),
        ("When you finished my intake. Please hang up.", "No."),
        ("Once you completed the form. Please hang up.", "No."),
        ("Cuando guardó mi nombre. Cuelgue, por favor.", "No."),
        ("Si es mi celular. Por favor cuelgue.", "No."),
    ],
)
async def test_conditional_stop_is_not_immediate_and_explicit_decline_reasks_intake(
    challenge, reply
):
    question = "Is this a mobile phone?"
    llm = ScriptedLLMService([ScriptedLLMResponse(text=question)])
    async with TextSession(llm=llm, initial_node=node_record_phone_type()) as session:
        before = await session.start()
        challenged = await session.send_user_turn(challenge)
        assert challenged.assistant_text == ("Do you want me to end the call?",)
        assert challenged.state == before.state
        kept_open = await session.send_user_turn(reply)
        assert kept_open.assistant_text == (question,)
        assert kept_open.state == before.state
        assert kept_open.current_node == before.current_node
        assert not session.finished
        assert len(llm.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("challenge", "conditional_reply"),
    [
        (
            "It's my mobile phone. Only if you can't help, please hang up.",
            "Only if you are done. Please hang up.",
        ),
        (
            "It's my mobile phone. If my ride arrives, please hang up.",
            "Yes, if you are done, please hang up.",
        ),
        (
            "It's my mobile phone; only if you are done, please hang up.",
            "Sí. Si tiene mi información. Por favor cuelgue.",
        ),
        (
            "It is my mobile phone. If you are done and if you have everything, please hang up.",
            "Yes, but only if you are done. Please hang up.",
        ),
        (
            "Es mi teléfono celular. Si ya acabó y si tiene todo, por favor cuelgue.",
            "Sí, pero solo si tiene mi información. Por favor cuelgue.",
        ),
    ],
)
async def test_conditional_reply_keeps_call_open_and_preserves_independent_fact(
    challenge, conditional_reply
):
    prompt = "Do you want me to end the call?"
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="Is this a mobile phone?"),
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
        opening = await session.start()
        challenged = await session.send_user_turn(challenge)
        assert challenged.assistant_text == (prompt,)
        assert challenged.state == opening.state
        still_conditional = await session.send_user_turn(conditional_reply)
        assert still_conditional.assistant_text == (prompt,)
        assert still_conditional.state == opening.state
        assert not session.finished
        stopped = await session.send_user_turn("Please hang up.")
        assert stopped.assistant_text == ("Goodbye.",)
        assert stopped.state["phone"]["phone_type"] == "mobile"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        "Yes please end this call now",
        "Yes. Please hang up, thanks.",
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
            ScriptedLLMResponse(text="What is your date of birth?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "propose_date_of_birth", {"date_of_birth": "1986-04-09"}
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_date_of_birth",
                    {"date_of_birth": "1986-04-09", "caller_quote": reply.split()[0]},
                )
            ),
        ]
    )
    async with TextSession(
        llm=llm, initial_node=node_record_date_of_birth(), flush_timeout_secs=0.5
    ) as session:
        await session.start()
        await session.send_user_turn("April ninth, nineteen eighty-six.")
        turn = await session.send_user_turn(reply)
        assert session.finished
        assert turn.state["date_of_birth"]["date_of_birth"] == "1986-04-09"
        assert turn.assistant_text == ("Goodbye.",)


@pytest.mark.asyncio
@pytest.mark.parametrize("surname", ["Example", "Different"])
async def test_final_name_must_match_the_spelled_readback(surname):
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="What is your legal name?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "propose_legal_name",
                    {
                        "first": "Avery",
                        "middle": "",
                        "last": "Example",
                        "caller_spellings": [],
                    },
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_name",
                    {
                        "first": "Avery",
                        "middle": "",
                        "last": surname,
                        "caller_quote": "Yes, that's correct.",
                    },
                )
            ),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_name()) as session:
        await session.start()
        await session.send_user_turn("Avery Example.")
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
        ("I don’t know if this is my birth date, could you hang up now?", False),
        ("I'd rather not give my date of birth please hang up", True),
        ("I’d rather not answer that please hang up now", True),
        ("I’m not sure right now, please hang up.", False),
        ("I’d rather not answer that, let’s stop here.", True),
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
        session.flow_manager.state["_pending_dob"] = {
            "date_of_birth": "1986-04-09",
            "prompt": "April 9, 1986. Is that correct?",
        }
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
        ("Sí es mi celular.", True),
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
    opening = [ScriptedLLMResponse(text=question)]
    if saved:
        opening = [
            ScriptedLLMResponse(text="What is your mailing address?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall("propose_address", args)
            ),
        ]
    llm = ScriptedLLMService(
        [
            *opening,
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    "record_address", {**args, "caller_quote": "Yes, that's right."}
                )
            ),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_address()) as session:
        if not saved and proposal:
            session.flow_manager.state["_pending_address"] = {
                "address": {
                    "street": "123 Test Lane",
                    "street_2": str(proposal.get("street_2") or "") if saved else "",
                    "city": "Farmville",
                    "state": "VA",
                    "zip": "23901",
                    "county": "Prince Edward",
                },
                "prompt": question,
            }
        await session.start()
        if saved:
            await session.send_user_turn(question)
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
    ("changes", "caller_corrects"),
    [
        ({}, False),
        ({"street": "102 Test Lane"}, False),
        ({"city": "Richmond"}, False),
        ({"state": "NC"}, False),
        ({"zip": "23911"}, False),
        ({"county": "Amelia"}, False),
        ({"street_2": "Apt 4B"}, False),
        ({}, True),
        ({"street": "102 Test Lane"}, True),
    ],
)
async def test_final_interrogative_model_readback_cannot_save_mailing_address(
    language,
    question,
    assent,
    correction,
    stop,
    goodbye,
    changes,
    caller_corrects,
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
                    "record_address", {**expected, **changes, "caller_quote": assent}
                )
            ),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_address()) as session:
        session.flow_manager.state["language"] = {"language": language}
        session.flow_manager.state["_pending_address"] = {
            "address": {**expected, "street_2": ""},
            "prompt": question,
        }
        assert (await session.start()).assistant_text == (question,)
        reply = correction if caller_corrects else assent
        turn = await session.send_user_turn(f"{reply} {stop}")
        assert turn.error is None
        assert session.finished
        assert turn.current_node == "caller_ended_conversation"
        assert turn.assistant_text == (goodbye,)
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_response",
    [
        ScriptedLLMResponse(text="Is this a mobile phone?"),
        ScriptedLLMResponse(
            function_call=ScriptedFunctionCall(
                "record_phone_type", {"phone_type": "home"}
            )
        ),
    ],
)
async def test_unenumerated_courtesy_during_clarification_falls_back_to_held_answer(
    first_response,
):
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="Is this a mobile phone?"),
            first_response,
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
        await session.send_user_turn("It’s my mobile phone. Maybe I should hang up.")
        turn = await session.send_user_turn("Appreciate your help. Please hang up.")
        assert session.finished
        assert turn.state["phone"]["phone_type"] == "mobile"
        assert "my mobile phone" in str(llm.calls[-1].messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "ambiguous", "reply", "uses_llm"),
    [
        ("Spanish", "Tal vez debería colgar.", "Asi es. Cuelgue, por favor.", False),
        (
            "Spanish",
            "Tal vez debería colgar.",
            "Asi es, gracias. Cuelgue, por favor.",
            False,
        ),
        ("Spanish", "Tal vez debería colgar.", "Así es. Cuelgue, por favor.", False),
        ("Spanish", "Tal vez debería colgar.", "Esta bien. Cuelgue, por favor.", False),
        ("Spanish", "Tal vez debería colgar.", "Claro. Cuelgue, por favor.", False),
        (
            "English",
            "Maybe I should hang up.",
            "Sure, go ahead. Please hang up.",
            False,
        ),
        (
            "English",
            "Maybe I should hang up.",
            "I just want out of this call. Please hang up.",
            True,
        ),
    ],
)
async def test_stop_assent_at_case_type_never_becomes_legal_issue_in_legalserver_note(
    monkeypatch, language, ambiguous, reply, uses_llm
):
    from intake_bot.nodes.validator import IntakeValidator
    from intake_bot.services.gemma_classifier import NoLegalIssue
    from intake_bot.services.legalserver import _intake_review_text

    async def no_issue(*args, **kwargs):
        return NoLegalIssue()

    monkeypatch.setattr(IntakeValidator, "check_case_type", no_issue)
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall("record_case_type", {})
            )
        ]
        if uses_llm
        else []
    )
    async with TextSession(llm=llm, initial_node=node_record_case_type()) as session:
        session.flow_manager.state["language"] = {"language": language}
        await session.start()
        await session.send_user_turn(ambiguous)
        turn = await session.send_user_turn(reply)
        assert session.finished
        assert "case_type" not in turn.state
        assert "caller_unclassified_issue" not in turn.state
        assert "caller_unconfirmed_answer" not in turn.state
        note = _intake_review_text(turn.state)
        assert (
            note
            == "Caller asked to end the call. Intake incomplete. No callback requested."
        )


@pytest.mark.asyncio
async def test_stop_assent_at_case_clarification_preserves_prior_issue_without_control_text(
    monkeypatch,
):
    from intake_bot.nodes.case_type import _clarification_node
    from intake_bot.nodes.validator import IntakeValidator
    from intake_bot.services.gemma_classifier import NoLegalIssue
    from intake_bot.services.legalserver import _intake_review_text

    async def no_issue(*args, **kwargs):
        return NoLegalIssue()

    monkeypatch.setattr(IntakeValidator, "check_case_type", no_issue)
    draft = {
        "issue": "My landlord locked me out.",
        "question": "Did you receive a court notice?",
        "phase": "question_ready",
        "version": 1,
    }
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall("record_case_type_clarification", {})
            )
        ]
    )
    async with TextSession(llm=llm, initial_node=_clarification_node(draft)) as session:
        session.flow_manager.state["_case_type_draft"] = draft
        await session.start()
        await session.send_user_turn("Maybe I should hang up.")
        turn = await session.send_user_turn(
            "I just want out of this call. Please hang up."
        )
        assert session.finished
        assert "case_type" not in turn.state
        assert turn.state["caller_unclassified_issue"] == "My landlord locked me out."
        note = _intake_review_text(turn.state)
        assert "My landlord locked me out." in note
        assert "I just want out of this call" not in note


@pytest.mark.asyncio
async def test_declining_stop_replays_imperative_prompt_not_older_question():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(text="What is your full name?"),
            ScriptedLLMResponse(text="Please spell your last name."),
        ]
    )
    async with TextSession(llm=llm, initial_node=node_record_name()) as session:
        session.flow_manager.state["_pending_legal_name"] = {
            "first": "Avery",
            "middle": "",
            "last": "Example",
            "suffix": "",
            "prompt": "Your legal name is Avery, A V E R Y. Example, E X A M P L E. Is that spelling correct?",
        }
        await session.start()
        await session.send_user_turn("Avery Example.")
        await session.send_user_turn("Maybe I should hang up.")
        turn = await session.send_user_turn("No.")
        assert not session.finished
        assert turn.assistant_text == ("Please spell your last name.",)
        assert len(llm.calls) == 2


@pytest.mark.asyncio
async def test_correct_case_type_handler_timeout_retains_unverified_correction_for_review(
    monkeypatch,
):
    import asyncio

    from intake_bot.nodes.nodes import node_record_adverse_parties
    from intake_bot.nodes.validator import IntakeValidator
    from intake_bot.services.gemma_classifier import Matched
    from intake_bot.services.legalserver import _intake_review_text

    release = asyncio.Event()
    finished_late = asyncio.Event()

    async def slow_classify(*args, **kwargs):
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await release.wait()
            task = asyncio.current_task()
            assert task is not None
            task.add_done_callback(lambda _: finished_late.set())
            return Matched(legal_problem_code="63 Private Landlord/Tenant")

    monkeypatch.setattr(IntakeValidator, "check_case_type", slow_classify)
    monkeypatch.setattr(
        "intake_bot.caller_stop.FINAL_ANSWER_HANDLER_SECONDS", 0.05, raising=False
    )
    correction = "Actually my issue is an eviction, not family law."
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
        llm=llm, initial_node=node_record_adverse_parties(), flush_timeout_secs=1.0
    ) as session:
        session.flow_manager.state["case_type"] = {
            "case_description": "A family legal issue.",
            "legal_problem_code": "31 Custody/Visitation",
            "is_eligible": True,
        }
        await session.start()
        try:
            turn = await session.send_user_turn(f"{correction} Please hang up.")
            assert turn.error is None
            assert session.finished
            assert turn.assistant_text == ("Goodbye.",)
            assert (
                turn.state["case_type"]["case_description"] == "A family legal issue."
            )
            assert turn.state["caller_unconfirmed_answer"] == {
                "step": "record_adverse_parties",
                "reply": correction,
            }
            note = _intake_review_text(turn.state)
            assert (
                f"Unverified caller reply (record_adverse_parties): {correction}"
                in note
            )
        finally:
            release.set()
        await asyncio.wait_for(finished_late.wait(), timeout=0.5)
        assert (
            session.flow_manager.state["case_type"]["case_description"]
            == "A family legal issue."
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["inference", "handler"])
async def test_benefits_timeout_preserves_reply_for_review_without_committing_field(
    monkeypatch, stage
):
    import asyncio

    from intake_bot.nodes.nodes import node_record_assets_receives_benefits
    from intake_bot.services.legalserver import _intake_review_text

    class SlowLLM(ScriptedLLMService):
        async def _respond(self, context):
            if self.calls and stage == "inference":
                await asyncio.Future()
            await super()._respond(context)

    monkeypatch.setattr(
        "intake_bot.caller_stop.FINAL_ANSWER_INFERENCE_SECONDS", 0.05, raising=False
    )
    monkeypatch.setattr(
        "intake_bot.caller_stop.FINAL_ANSWER_HANDLER_SECONDS", 0.05, raising=False
    )
    llm = SlowLLM(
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
        llm=llm,
        initial_node=node_record_assets_receives_benefits(),
        flush_timeout_secs=1.0,
    ) as session:
        await session.start()
        if stage == "handler":

            async def slow_handler(args, flow):
                await asyncio.Future()

            session.flow_manager._active_answer_handlers[
                "record_assets_receives_benefits"
            ] = slow_handler
        turn = await session.send_user_turn("Yes, I receive Medicaid. Please hang up.")
        assert turn.error is None
        assert session.finished
        assert turn.assistant_text == ("Goodbye.",)
        assert "assets_benefits_answer" not in turn.state
        assert turn.state["caller_unconfirmed_answer"] == {
            "step": "record_assets_receives_benefits",
            "reply": "Yes, I receive Medicaid.",
        }
        note = _intake_review_text(turn.state)
        assert (
            "Unverified caller reply (record_assets_receives_benefits): Yes, I receive Medicaid."
            in note
        )
