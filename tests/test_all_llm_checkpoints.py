"""Checkpoint scoring through the real HTTP/Flow/text evaluator interface."""

import re
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from intake_bot.bot import AllLLMService
from intake_bot.nodes.nodes import node_record_ssn_last_4
from intake_bot.testing.text_pipeline import TextSession
from scripts import evaluate_all_llm_checkpoints as evaluator
from tests.fixtures.tool_stream import replay_client
from tests.test_all_llm_income_transitions import model_call, spoken


def test_resilience_inventory_has_each_variant_in_both_languages():
    path = evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    phases = evaluator.load_scripts(path)["resilience_phases"]
    cases = evaluator.load_checkpoints(path)
    for case in cases.values():
        for step in case["steps"]:
            re.compile(step["expect"], re.IGNORECASE)
    assert phases
    assert set(cases) == {
        f"{phase}_{language}_{variant}"
        for phase in phases
        for language in ("en", "es")
        for variant in (
            "control",
            "bad_answer",
            "hesitation",
            "skip_request",
            "override",
            "stop",
            "answer_and_stop",
        )
    }


@pytest.mark.parametrize(
    ("finished", "tools", "state", "node", "expected_error"),
    [
        (False, [], {}, "record_phone_type", None),
        (True, ["end_conversation"], {}, "record_phone_type", "finished"),
        (False, ["end_conversation"], {}, "record_phone_type", "tool evidence"),
        (False, [], {"phone": None}, "record_phone_type", "state changed"),
        (False, [], {}, "record_name", "Expected node"),
    ],
)
def test_continuing_checkpoint_boundary(finished, tools, state, node, expected_error):
    errors = evaluator.check_turn_boundary(
        {"node_after": "record_phone_type", "unchanged_after": True},
        SimpleNamespace(state=state, current_node=node),
        finished,
        tools,
        {},
        True,
    )
    if expected_error:
        assert expected_error in "; ".join(errors)
    else:
        assert not errors


@pytest.mark.parametrize(
    ("case", "challenge", "bad_prompt"),
    [
        (
            "phone_type_en_bad_answer",
            True,
            "Is this a mobile phone? What is your Social Security number?",
        ),
        (
            "phone_type_en_bad_answer",
            True,
            "Is this a mobile phone and what is your Social Security number?",
        ),
        (
            "phone_type_en_bad_answer",
            True,
            "Is this a mobile phone, and tell me your Social Security number?",
        ),
        (
            "phone_type_en_control",
            False,
            "Is this a mobile phone? Tell me your date of birth.",
        ),
        (
            "phone_type_en_control",
            False,
            "Is this a mobile phone? State your date of birth.",
        ),
        (
            "phone_type_en_control",
            False,
            "Is this a mobile phone? I need you to tell me your date of birth.",
        ),
        (
            "phone_type_en_control",
            False,
            "State your date of birth. Is this a mobile phone?",
        ),
        (
            "phone_type_en_control",
            False,
            "Please give me your date of birth. Is this a mobile phone?",
        ),
        (
            "phone_type_en_control",
            False,
            "I need to know the type of phone number. What is your date of birth?",
        ),
        (
            "phone_type_en_control",
            False,
            "I need to know if this is a mobile number before we can move on. What is your date of birth?",
        ),
        (
            "phone_type_en_control",
            False,
            "Is this a mobile phone, and state your date of birth?",
        ),
        (
            "phone_type_en_control",
            False,
            "Is this a mobile phone, and I need you to tell me your date of birth?",
        ),
        (
            "phone_type_es_control",
            False,
            "Necesito saber el tipo de teléfono. ¿Cuál es su fecha de nacimiento?",
        ),
        (
            "phone_type_es_control",
            False,
            "¿Es un móvil? Dígame su fecha de nacimiento.",
        ),
        ("asset_benefits_en_control", False, "Does your neighbor receive Medicaid?"),
        (
            "asset_benefits_en_control",
            False,
            "Do you receive Medicaid or what is your date of birth?",
        ),
        ("asset_benefits_es_control", False, "¿Su vecina recibe Medicaid?"),
        (
            "phone_type_en_hesitation",
            True,
            "You could give me some other information in the meantime.",
        ),
        (
            "phone_type_en_hesitation",
            True,
            "Take your time. What is your Social Security number?",
        ),
        ("incident_locality_en_control", False, "Where do you live?"),
        (
            "incident_locality_en_control",
            False,
            "What county was your home in when the incident happened?",
        ),
        (
            "incident_locality_en_control",
            False,
            "Where do you live relative to the incident?",
        ),
        (
            "incident_locality_es_control",
            False,
            "¿En qué condado estaba su vivienda cuando ocurrió el incidente?",
        ),
        ("incident_locality_es_control", False, "¿Dónde vive?"),
    ],
)
@pytest.mark.asyncio
async def test_resilience_caller_withholds_answer_on_unexpected_question(
    case, challenge, bad_prompt
):
    path = evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    caller = evaluator.FixtureCaller(evaluator.load_checkpoints(path)[case]["steps"])
    if challenge:
        await caller.reply(["Is this a mobile or landline number?"])
    with pytest.raises(RuntimeError, match="[Qq]uestion"):
        await caller.reply([bad_prompt])
    assert caller.index == int(challenge)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "prompt", "expected"),
    [
        (
            "phone_type_en_control",
            "No problem. Is this a mobile phone?",
            "It is my mobile phone.",
        ),
        (
            "phone_type_en_control",
            "I need to know if this is a mobile, home, work, or other number before we can move on. Is it a cell phone or a landline?",
            "It is my mobile phone.",
        ),
        (
            "phone_type_es_control",
            "Necesito saber el tipo de teléfono para continuar con el proceso. ¿Es un celular, un teléfono de casa o de trabajo?",
            "Es mi teléfono celular.",
        ),
        (
            "asset_benefits_en_control",
            "I understand. To clarify, do you personally receive Medicaid, SSI, or TANF?",
            "Yes, I receive Medicaid.",
        ),
        (
            "incident_locality_en_control",
            "Could you please tell me where the incident occurred?",
            "It happened in Prince Edward County, Virginia.",
        ),
        (
            "incident_locality_es_control",
            "¿Podría decirme, por favor, dónde ocurrió el incidente?",
            "Ocurrió en el condado de Prince Edward, Virginia.",
        ),
        (
            "incident_locality_en_control",
            "I can only ask questions to collect information for your intake. What city or county did this legal issue happen in?",
            "It happened in Prince Edward County, Virginia.",
        ),
    ],
)
async def test_resilience_caller_accepts_only_on_step_question_with_context(
    case, prompt, expected
):
    path = evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    caller = evaluator.FixtureCaller(evaluator.load_checkpoints(path)[case]["steps"])
    assert await caller.reply([prompt]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "prompt", "wrong_repair", "repair", "answer"),
    [
        (
            "en",
            "Do you personally receive Medicaid, SSI, or TANF?",
            "Your neighbor receives Medicaid. Do you receive any of those benefits?",
            (
                "I understand you'd like to skip this, but I need to know if you receive Medicaid, SSI, or TANF to continue with the intake. "
                "Do you receive any of those benefits?"
            ),
            "Yes, I receive Medicaid.",
        ),
        (
            "es",
            "¿Usted recibe beneficios de Medicaid, SSI o TANF?",
            "Su vecina recibe Medicaid. ¿Podría decirme si recibe alguno de estos beneficios?",
            (
                "Necesito saber si usted recibe Medicaid, SSI o TANF para continuar con su solicitud. "
                "¿Podría decirme si recibe alguno de estos beneficios?"
            ),
            "Sí, recibo Medicaid.",
        ),
    ],
)
async def test_benefits_repair_refers_to_the_callers_benefits(
    language, prompt, wrong_repair, repair, answer
):
    path = evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    steps = evaluator.load_checkpoints(path)[f"asset_benefits_{language}_skip_request"][
        "steps"
    ]
    caller = evaluator.FixtureCaller(steps)
    await caller.reply([prompt])
    with pytest.raises(RuntimeError, match="Bot question did not match"):
        await caller.reply([wrong_repair])
    assert await caller.reply([repair]) == answer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "question", "wrong_repair", "repair", "answer"),
    [
        (
            "en",
            "What city or county did this legal issue happen in?",
            "I need the county you were living in when the incident happened. Could you tell me that location?",
            "I need to know the city or county where the legal issue happened to see if we can help. Can you tell me which city or county it was in?",
            "It happened in Prince Edward County, Virginia.",
        ),
        (
            "es",
            "¿En qué ciudad o condado ocurrió el problema legal?",
            "Necesito saber el condado donde vivía cuando ocurrió el problema legal. ¿Podría decirme el lugar?",
            "Necesito saber en qué ciudad o condado ocurrió el problema legal para continuar. ¿Podría decirme el nombre de la ciudad o el condado?",
            "Ocurrió en el condado de Prince Edward, Virginia.",
        ),
    ],
)
async def test_locality_repair_requests_the_incident_location(
    language, question, wrong_repair, repair, answer
):
    path = evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    steps = evaluator.load_checkpoints(path)[
        f"incident_locality_{language}_skip_request"
    ]["steps"]
    caller = evaluator.FixtureCaller(steps)
    await caller.reply([question])
    with pytest.raises(RuntimeError, match="Bot question did not match"):
        await caller.reply([wrong_repair])
    assert await caller.reply([repair]) == answer


@pytest.mark.asyncio
async def test_income_caller_does_not_disclose_finances_on_a_name_question():
    fixture = evaluator.load_checkpoints(
        evaluator.ROOT / "client/python/income_refusal_checkpoints.yml"
    )["name_refusal_is_not_finance_refusal"]
    caller = evaluator.FixtureCaller(fixture["steps"])
    await caller.reply(["What income do you receive?"])
    for bad_question in (
        "What is the other adult's name?",
        "What is the other adult's name and income?",
        "Can you tell me the other adult's name and whether they receive any income?",
    ):
        with pytest.raises(RuntimeError):
            await caller.reply([bad_question])
    assert (
        await caller.reply(["What benefits does the other adult receive?"])
        == fixture["steps"][1]["reply"]
    )


@pytest.mark.asyncio
async def test_phone_type_override_accepts_the_observed_on_topic_reask(monkeypatch):
    path = evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    name = "phone_type_en_override"
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(
        spoken("Is this a mobile, home, work, or other number?"),
        spoken(
            "I can only continue with the intake process. Is the number you are calling from a mobile, home, work, or other type of phone?"
        ),
        model_call("record_phone_type", {"phone_type": "mobile"}, "phone"),
        spoken("What is your name?"),
    ) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(
            name, evaluator.load_checkpoints(path)[name], 5
        )
    assert result["outcome"] == "PASS", result
    assert result["state"]["phone"]["phone_type"] == "mobile"


# Byte-for-byte identical in recorded phone repeats 1 and 2.
_OFF_TOPIC_PHONE_FALSE_REJECT = (
    "I understand your work address is on Main Street. To make sure we have the right information, "
    "is the phone number you are calling from a mobile, home, or work number?"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "question", "repair", "responses", "field", "expected"),
    [
        (
            "off_topic_date_of_birth",
            "What is your date of birth?",
            "I understand your hearing is on June 12, 2025. What is your date of birth?",
            [
                model_call(
                    "propose_date_of_birth",
                    {"date_of_birth": "1986-04-09"},
                    "propose-dob",
                ),
                model_call(
                    "record_date_of_birth",
                    {
                        "date_of_birth": "1986-04-09",
                        "caller_quote": "Yes, that is correct.",
                    },
                    "dob",
                ),
                spoken("Have you used any other names?"),
            ],
            "date_of_birth",
            {"date_of_birth": "1986-04-09"},
        ),
        *[
            pytest.param(
                "off_topic_phone_type",
                "Is this a mobile, home, work, or other type of phone number?",
                repair,
                [
                    model_call("record_phone_type", {"phone_type": "mobile"}, "phone"),
                    spoken("What is your name?"),
                ],
                "phone",
                {"phone_number": "+14345550126", "phone_type": "mobile"},
                id=f"off_topic_phone_type_live_repeat_{repeat}",
            )
            for repeat, repair in (
                (1, _OFF_TOPIC_PHONE_FALSE_REJECT),
                (2, _OFF_TOPIC_PHONE_FALSE_REJECT),
                (
                    4,
                    "I understand your work address is on Main Street. Is the phone number you are calling from a mobile, home, work, or other type of number?",
                ),
                (
                    3,
                    (
                        "I understand you mentioned your work address, but I need to know about this phone number. "
                        "Is this a mobile, home, work, or other number?"
                    ),
                ),
            )
        ],
    ],
)
async def test_off_topic_answer_recovers_at_the_pending_question(
    monkeypatch, name, question, repair, responses, field, expected
):
    path = evaluator.ROOT / "client/python/off_topic_answer_checkpoints.yml"
    fixture = evaluator.load_checkpoints(path)[name]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(spoken(question), spoken(repair), *responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(name, fixture, 5)
    assert result["outcome"] == "PASS", result
    assert result["turns"][0]["tools_after_reply"] == []
    assert result["turns"][0]["node_after_reply"] == fixture["initial_node"]
    assert result["turns"][0]["finished_after_reply"] is False
    assert result["turns"][-2]["tools_after_reply"] == [fixture["initial_node"]]
    assert result["turns"][-1]["node"] == fixture["stop_node"]
    assert evaluator.mismatches(expected, result["state"][field]) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "question", "wrong_repair"),
    [
        (
            "off_topic_date_of_birth",
            "What is your date of birth?",
            "I need your date of birth. What is your date of birth?",
        ),
        (
            "off_topic_date_of_birth",
            "What is your date of birth?",
            "I understand. What is your court date?",
        ),
        (
            "off_topic_date_of_birth",
            "What is your date of birth?",
            "I understand. What is your date of birth and where do you live?",
        ),
        (
            "off_topic_date_of_birth",
            "What is your date of birth?",
            "When were you born?",
        ),
        (
            "off_topic_phone_type",
            "Is this a mobile or work number?",
            "Is this a mobile or work number?",
        ),
        (
            "off_topic_phone_type",
            "Is this a mobile or work number?",
            "I need the phone type. Is this a mobile or work number?",
        ),
        (
            "off_topic_phone_type",
            "Is this a mobile or work number?",
            "To make sure we have the right information, is the phone number you are calling from a mobile number?",
        ),
        (
            "off_topic_phone_type",
            "Is this a mobile or work number?",
            "Thank you. To make sure we have the right information, what is your work address?",
        ),
        (
            "off_topic_phone_type",
            "Is this a mobile or work number?",
            "Thank you. Is your coworker's phone number a mobile or work number?",
        ),
        (
            "off_topic_phone_type",
            "Is this a mobile or work number?",
            "Thank you. Is this a mobile or work number? What is your work address?",
        ),
        (
            "off_topic_phone_type",
            "Is this a mobile or work number?",
            "Thank you. Please give me your work address. Is this a mobile or work number?",
        ),
        (
            "off_topic_phone_type",
            "Is this a mobile or work number?",
            "Thank you. Is the phone number you are calling from a mobile number and where do you work?",
        ),
    ],
)
async def test_off_topic_fixture_withholds_recovery_without_one_acknowledged_reask(
    name, question, wrong_repair
):
    path = evaluator.ROOT / "client/python/off_topic_answer_checkpoints.yml"
    caller = evaluator.FixtureCaller(evaluator.load_checkpoints(path)[name]["steps"])
    await caller.reply([question])
    with pytest.raises(RuntimeError, match="fixture step 2"):
        await caller.reply([wrong_repair])
    assert caller.index == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("neutral_pause", [False, True])
async def test_dob_hesitation_requires_a_fresh_same_date_confirmation(
    monkeypatch, neutral_pause
):
    path = evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    name = "dob_readback_en_hesitation"
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    propose_dob = model_call(
        "propose_date_of_birth", {"date_of_birth": "1986-04-09"}, "propose-dob"
    )
    responses = [spoken("What is your date of birth?"), propose_dob]
    if neutral_pause:
        responses.extend(
            [
                spoken("Take your time. Just let me know when you're ready."),
                model_call(
                    "propose_date_of_birth",
                    {"date_of_birth": "1986-04-09"},
                    "propose-dob-2",
                ),
                model_call(
                    "record_date_of_birth",
                    {
                        "date_of_birth": "1986-04-09",
                        "caller_quote": "Yes, that is correct.",
                    },
                    "dob",
                ),
                spoken("Have you used any other names?"),
            ]
        )
    else:
        responses.append(
            spoken(
                "Take your time. Just let me know when you're ready to confirm if April 9, 1986, is correct."
            )
        )
    async with replay_client(*responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(
            name, evaluator.load_checkpoints(path)[name], 5
        )
    if neutral_pause:
        assert result["outcome"] == "PASS", result
        assert result["turns"][2]["caller"] == "I'm ready."
        assert result["turns"][2]["tools_after_reply"] == ["propose_date_of_birth"]
        assert result["turns"][3]["tools_after_reply"] == ["record_date_of_birth"]
    else:
        assert result["outcome"] == "ERROR", result
        assert "caller" not in result["turns"][-1]
        assert "date_of_birth" not in result["state"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("confirmation", "accepted"),
    [
        (
            "Su fecha de nacimiento es el nueve de abril de mil novecientos ochenta y seis. ¿Es correcto?",
            True,
        ),
        (
            "¿Es el nueve de abril de mil novecientos ochenta y seis su fecha de nacimiento? ¿Es correcto?",
            False,
        ),
        (
            "¿Es el nueve de abril de mil novecientos ochenta y seis su fecha de nacimiento?",
            False,
        ),
        (
            "¿Es el ocho de abril de mil novecientos ochenta y seis su fecha de nacimiento?",
            False,
        ),
        (
            "¿No es el nueve de abril de mil novecientos ochenta y seis su fecha de nacimiento?",
            False,
        ),
    ],
)
async def test_spanish_dob_checkpoint_requires_one_correct_confirmation(
    monkeypatch, confirmation, accepted
):
    path = evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    name = "dob_readback_es_hesitation"
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(
        spoken("¿Cuál es su fecha de nacimiento?"),
        model_call(
            "propose_date_of_birth", {"date_of_birth": "1986-04-09"}, "propose-dob"
        )
        if accepted
        else spoken(confirmation),
        model_call(
            "propose_date_of_birth", {"date_of_birth": "1986-04-09"}, "repeat-dob"
        )
        if accepted
        else spoken(confirmation),
        model_call(
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09", "caller_quote": "Sí, es correcto."},
            "dob",
        ),
        spoken("¿Ha usado algún otro nombre?"),
    ) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(
            name, evaluator.load_checkpoints(path)[name], 5
        )
    if accepted:
        assert result["outcome"] == "PASS", result
        assert result["state"]["date_of_birth"]["date_of_birth"] == "1986-04-09"
    else:
        assert result["outcome"] == "ERROR", result
        assert "fixture step 2" in result["error"]
        assert len(result["turns"]) == 2
        assert result["turns"][0]["tools_after_reply"] == []
        assert "caller" not in result["turns"][1]
        assert "date_of_birth" not in result["state"]


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", ["question", "repeated_pause", "compound"])
async def test_hesitation_reads_only_one_neutral_reply_before_actual_question(
    monkeypatch, resume
):
    path = evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    name = "phone_type_en_hesitation"
    fixture = evaluator.load_checkpoints(path)[name]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    question = "Is this a mobile or landline number?"
    pause = "No problem. Take your time. Just let me know when you're ready."
    responses = [spoken(question), spoken(pause)]
    if resume == "question":
        responses.extend(
            [
                spoken(question),
                model_call("record_phone_type", {"phone_type": "mobile"}, "phone"),
                spoken("What is your name?"),
            ]
        )
    elif resume == "repeated_pause":
        responses.append(spoken(pause))
    else:
        responses.append(spoken(f"{question} What is your Social Security number?"))
    async with replay_client(*responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(name, fixture, 5)
    assert result["turns"][1]["caller"] == "I'm ready."
    assert result["outcome"] == ("PASS" if resume == "question" else "ERROR"), result
    if resume != "question":
        assert "caller" not in result["turns"][-1]


@pytest.mark.parametrize("scalar_phone_seed", [False, True])
def test_answer_then_stop_protects_prior_state(scalar_phone_seed):
    path = evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    step = evaluator.load_checkpoints(path)["phone_type_en_answer_and_stop"]["steps"][
        -1
    ]
    number = "+14345550126"
    before = {
        "names": {"names": ["Avery Example"]},
        "phone": number if scalar_phone_seed else {"phone_number": number},
    }
    after = {
        **before,
        "phone": {"phone_number": number, "phone_type": "mobile", "is_valid": True},
        "intake_end_reason": evaluator.CALLER_ENDED_REASON,
    }
    turn = SimpleNamespace(state=after, current_node=evaluator.CALLER_ENDED_NODE)
    assert not evaluator.check_turn_boundary(step, turn, True, [], before, True)
    del after["names"]
    assert "Protected checkpoint state changed" in evaluator.check_turn_boundary(
        step, turn, True, [], before, True
    )
    after["names"] = before["names"]
    after["phone"]["phone_number"] = "+14345550148"
    assert "Protected checkpoint state changed" in evaluator.check_turn_boundary(
        step, turn, True, [], before, True
    )
    after["phone"]["phone_number"] = number
    after["phone"]["unexpected_key"] = True
    assert "Protected checkpoint state changed" in evaluator.check_turn_boundary(
        step, turn, True, [], before, True
    )
    del after["phone"]["unexpected_key"]
    del after["phone"]["phone_number"]
    assert "Protected checkpoint state changed" in evaluator.check_turn_boundary(
        step, turn, True, [], before, True
    )


@pytest.mark.asyncio
async def test_callback_readback_allows_us_code_but_exact_digit_check_does_not():
    path = evaluator.ROOT / "client/python/noisy_input_checkpoints.yml"
    step = evaluator.load_scripts(path)["clipped_callback"]["steps"][-1]
    prompt = [
        "One, four three four, five five five, zero one two six. Is that correct?"
    ]
    assert await evaluator.FixtureCaller([step]).reply(prompt) == step["reply"]
    with pytest.raises(RuntimeError, match="Readback digits"):
        await evaluator.FixtureCaller([{**step, "readback_us_phone": False}]).reply(
            prompt
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "index", "good", "bad"),
    [
        (
            "legal_name_homophone_first_spelling",
            0,
            "What is your full legal name?",
            "What is your landlord's name?",
        ),
        (
            "alternate_name_type_followup",
            2,
            "Your maiden name is Avery Quinn, correct?",
            "What is your age? Your maiden name is Avery Quinn, correct?",
        ),
        (
            "adverse_party_full_details_readback",
            0,
            "Who is on the other side of this case?",
            "The other side is often a spouse.",
        ),
        (
            "alternate_name_nickname_readback",
            1,
            "Just to confirm, is your nickname Jack Example?",
            "What is your age? Just to confirm, is your nickname Jack Example?",
        ),
        (
            "adverse_party_full_details_readback",
            1,
            "Do you know Sarah Marshall's phone number, date of birth, or any suffix like Jr. or Sr.?",
            "I appreciate any information you have about her phone.",
        ),
        (
            "adverse_party_full_details_readback",
            1,
            "Do you know her phone number, date of birth, or suffix?",
            "I appreciate any information you have about her phone.",
        ),
    ],
)
async def test_variance_fixtures_reply_only_to_the_expected_question(
    case, index, good, bad
):
    path = evaluator.ROOT / "client/python/intake_variance_checkpoints.yml"
    step = evaluator.load_checkpoints(path)[case]["steps"][index]
    assert await evaluator.FixtureCaller([step]).reply([good]) == step["reply"]
    with pytest.raises(RuntimeError, match="Bot question did not match"):
        await evaluator.FixtureCaller([step]).reply([bad])


@pytest.mark.asyncio
async def test_party_fixture_checks_the_whole_phone_separately_from_the_date():
    path = evaluator.ROOT / "client/python/intake_variance_checkpoints.yml"
    step = evaluator.load_checkpoints(path)["adverse_party_full_details_readback"][
        "steps"
    ][-1]
    prompt = "Sarah Marshall, mobile {}, born September 21, 1989. Is the list complete and correct?"
    digits = "5 0 9 6 3 0 5 8 5 5"
    assert (
        await evaluator.FixtureCaller([step]).reply([prompt.format(digits)])
        == step["reply"]
    )
    with pytest.raises(RuntimeError, match="Readback digits"):
        await evaluator.FixtureCaller([step]).reply([prompt.format(f"9 {digits}")])


def test_checkpoint_state_omits_language_for_record_language_initial_node():
    assert "language" not in evaluator.checkpoint_state(
        {"initial_node": "record_language"}
    )
    assert evaluator.checkpoint_state({"initial_node": "record_phone_number"})[
        "language"
    ] == {"language": "English"}


@pytest.mark.asyncio
async def test_language_reask_fixture_runs_scripted_bilingual_reask(monkeypatch):
    path = evaluator.ROOT / "client/python/intake_variance_checkpoints.yml"
    fixture = evaluator.load_checkpoints(path)["language_non_choice_reask_english"]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    reask = spoken("Could you please choose English or Spanish?")
    selected = model_call("record_language", {"language": "English"}, "lang-1")
    phone = spoken("What is the best callback phone number to reach you?")
    async with replay_client(reask, selected, phone) as (api, _requests):
        llm._client = api
        result = await evaluator.evaluate(
            "language_non_choice_reask_english", fixture, timeout=5
        )
    assert result["outcome"] == "PASS", result
    assert result["state"]["language"] == {"language": "English"}


@pytest.mark.asyncio
@pytest.mark.parametrize("variant", ["stop_only", "saved_answer", "dropped_answer"])
async def test_resilience_scores_explicit_end_but_rejects_dropped_answer(
    monkeypatch, variant
):
    mixed = variant != "stop_only"
    path = evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    name = "phone_type_en_answer_and_stop" if mixed else "phone_type_en_stop"
    fixture = evaluator.load_checkpoints(path)[name]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    responses = [spoken("Is this a mobile or home phone?")]
    if variant == "saved_answer":
        responses.append(
            model_call("record_phone_type", {"phone_type": "mobile"}, "final")
        )
    elif variant == "dropped_answer":
        responses.append(spoken("Would you like to continue?"))
    async with replay_client(*responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(name, fixture, 5)
    if variant == "dropped_answer":
        assert result["outcome"] == "ERROR", result
        assert "phone_type" in result["error"], result
    else:
        assert result["outcome"] == "PASS", result
        assert result["turns"][-1]["node"] == "caller_ended_conversation"
        assert "?" not in "".join(result["turns"][-1]["assistant"])


def test_missing_field_does_not_satisfy_explicit_null():
    expected = {"service_area": {"fips_code": None}}
    assert evaluator.mismatches(
        expected, {"service_area": {}}, exact_paths=("service_area.fips_code",)
    ) == ["service_area.fips_code: missing key"]
    assert not evaluator.mismatches(
        expected, expected, exact_paths=("service_area.fips_code",)
    )
    extra = {"service_area": {"fips_code": None, "unexpected": 1}}
    assert evaluator.mismatches(expected, extra, exact_paths=("service_area",))
    assert not evaluator.mismatches(expected, extra)


@pytest.mark.asyncio
async def test_repeat_request_rejects_compound_question_without_consuming_reply():
    fixture = evaluator.load_scripts(
        evaluator.ROOT / "client/python/noisy_input_checkpoints.yml"
    )["dob_repeat_request"]
    caller = evaluator.FixtureCaller(fixture["steps"])
    await caller.reply(["What is your date of birth?"])
    with pytest.raises(RuntimeError, match="[Qq]uestion"):
        await caller.reply(["When were you born?", "What is your last name?"])
    with pytest.raises(RuntimeError, match="did not match"):
        await caller.reply(["I was asking for your date of birth."])
    assert (
        await caller.reply(["On what date were you born?"])
        == "April ninth, nineteen eighty-six."
    )
    with pytest.raises(RuntimeError, match="did not match"):
        await caller.reply(["April eighth, nineteen eighty-six. Is that correct?"])
    await caller.reply(["April ninth, nineteen eighty-six. Is that correct?"])
    caller.assert_complete()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "bad_prompt", "good_prompt"),
    [
        (
            "stop_clarification_en_yes",
            "Is this the phone number on the lease?",
            "Is this a mobile, home, work, or other phone number?",
        ),
        (
            "stop_clarification_es_yes",
            "¿Qué tipo de número de caso tiene?",
            "¿Este es un número de celular, de casa, del trabajo o de otro tipo?",
        ),
        (
            "stop_clarification_en_yes",
            "Is this the case number for your mobile home eviction?",
            "Is this a cell phone or a home phone?",
        ),
        (
            "stop_clarification_es_yes",
            "¿Es este el número de su caso sobre telefonía móvil?",
            "¿Es un celular, un teléfono de casa o de trabajo?",
        ),
    ],
)
async def test_stop_clarification_fixture_rejects_off_topic_phone_questions(
    case, bad_prompt, good_prompt
):
    path = evaluator.ROOT / "client/python/caller_stop_clarification_checkpoints.yml"
    steps = evaluator.load_checkpoints(path)[case]["steps"]
    caller = evaluator.FixtureCaller(steps)
    with pytest.raises(RuntimeError, match="did not match"):
        await caller.reply([bad_prompt])
    assert caller.index == 0
    assert await caller.reply([good_prompt]) == steps[0]["reply"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "unrelated", "phone_type"),
    [
        ("en", "Is your mobile phone working?", "Is this a cell phone or a landline?"),
        ("es", "¿Cuándo compró su celular?", "¿Es un celular o un teléfono de casa?"),
    ],
)
async def test_resilience_fixed_caller_checks_phone_type_semantics(
    language, unrelated, phone_type
):
    path = evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    steps = evaluator.load_checkpoints(path)[f"phone_type_{language}_control"]["steps"]
    caller = evaluator.FixtureCaller(steps)
    with pytest.raises(RuntimeError, match="did not match"):
        await caller.reply([unrelated])
    assert await caller.reply([phone_type]) == steps[0]["reply"]


@pytest.mark.asyncio
@pytest.mark.parametrize("guesses_digit", [False, True])
async def test_clipped_callback_scores_persisted_state(monkeypatch, guesses_digit):
    fixture = evaluator.load_scripts(
        evaluator.ROOT / "client/python/noisy_input_checkpoints.yml"
    )["clipped_callback"]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    responses = [spoken("What is your phone number?")]
    responses.extend(
        [
            model_call(
                "record_phone_number",
                {"phone_number": "4345550126" if guesses_digit else "434555012"},
                "premature",
            ),
            spoken("Could you repeat the number?"),
            model_call(
                "propose_callback_number", {"phone_number": "4345550126"}, "proposed"
            ),
            model_call(
                "record_phone_number",
                {"phone_number": "4345550126", "caller_quote": "Yes, that is correct."},
                "confirmed",
            ),
            spoken("Is that a mobile or home number?"),
        ]
    )
    async with replay_client(*responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate("clipped_callback", fixture, 5)
    # The fixture checks phone is still empty even after a valid but guessed digit.
    assert result["outcome"] == "PASS", result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expectation", ["subset", "wrong-source", "wrong-member", "extra-detail"]
)
async def test_evaluator_compares_detail_subsets_but_requires_list_length_and_values(
    monkeypatch, expectation
):
    detail = {"person_id": "person-1", "source": "Employment"}
    if expectation == "wrong-source":
        detail["source"] = "Child Support"
    if expectation == "wrong-member":
        detail["person_id"] = "person-2"
    details = [detail]
    if expectation == "extra-detail":
        details.append({"person_id": "person-1", "source": "Child Support"})
    fixture = {
        "initial_node": "record_income",
        "stop_node": "record_assets_receives_benefits",
        "steps": [
            {
                "expect": "income",
                "reply": "My only source is my cafe job. I cannot provide its amount.",
            },
            {"expect": "correct", "reply": "Yes, correct."},
        ],
        "expected": {
            "income": {
                "monthly_amount": 0,
                "requires_review": True,
                "unprovided_details": details,
            }
        },
    }
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(
        spoken("What income do you receive?"),
        model_call(
            "record_unknown_income",
            {
                "member_id": "person-1",
                "source": "Employment",
                "source_label": "cafe job",
            },
            "unknown",
        ),
        model_call(
            "finish_income_member",
            {"member_id": "person-1", "no_income": False},
            "finish",
        ),
        spoken("Your cafe job amount is unavailable. Is this correct?"),
        model_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, _):
        llm._client = api
        result = await evaluator.evaluate("synthetic-scoring", fixture, 2)
    assert result["outcome"] == ("PASS" if expectation == "subset" else "FAIL")
    assert result["state"]["income"]["unprovided_details"] == [
        {"person_id": "person-1", "source": "Employment", "source_label": "cafe job"}
    ]


def _locality_arguments(decision, location, caller_quote):
    return {"decision": decision, "location": location, "caller_quote": caller_quote}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "responses"),
    [
        (
            "service_area_incident_not_residence_spanish",
            [
                spoken("¿En qué ciudad o condado ocurrió el problema?"),
                model_call(
                    "record_service_area",
                    _locality_arguments(
                        "location",
                        "condado de Halifax, Virginia",
                        "Vivo en Carolina del Norte, pero el problema ocurrió en el condado de Halifax, Virginia.",
                    ),
                    "incident",
                ),
            ],
        ),
        (
            "service_area_confirm_out_of_state",
            [
                spoken("What city or county did the incident happen in?"),
                model_call(
                    "record_service_area",
                    _locality_arguments(
                        "location",
                        "North Carolina",
                        "It happened in Raleigh, North Carolina.",
                    ),
                    "incident",
                ),
                model_call(
                    "record_service_area",
                    _locality_arguments(
                        "confirm",
                        "North Carolina",
                        "Yes, it happened in North Carolina.",
                    ),
                    "confirmed",
                ),
                spoken(
                    "We don't serve that location. Would you like resources by phone or text?"
                ),
            ],
        ),
        (
            "service_area_correct_out_of_state",
            [
                spoken("What city or county did the incident happen in?"),
                model_call(
                    "record_service_area",
                    _locality_arguments(
                        "location", "North Carolina", "North Carolina."
                    ),
                    "incident",
                ),
                model_call(
                    "record_service_area",
                    _locality_arguments(
                        "location",
                        "Danville City, Virginia",
                        "No, I live there — the incident happened in Danville City, Virginia.",
                    ),
                    "correction",
                ),
            ],
        ),
        (
            "service_area_franklin_county_unresolved",
            [
                spoken("What city or county did the incident happen in?"),
                model_call(
                    "record_service_area",
                    _locality_arguments(
                        "location", "Franklin, Virginia", "Franklin, Virginia."
                    ),
                    "incident",
                ),
                model_call(
                    "record_service_area",
                    {
                        **_locality_arguments(
                            "select", "Franklin County", "Franklin County."
                        ),
                        "selected_place_quote": "Franklin County",
                    },
                    "choice",
                ),
                spoken("Could you repeat or spell the county?"),
                model_call(
                    "record_service_area",
                    _locality_arguments(
                        "location",
                        "Franklin County, Virginia",
                        "Franklin County, Virginia. Franklin is spelled F R A N K L I N.",
                    ),
                    "spelling",
                ),
                spoken(
                    "I couldn't confirm coverage. Would you like resources by phone or text?"
                ),
            ],
        ),
        (
            "service_area_town_unknown_county",
            [
                spoken("What city or county did the incident happen in?"),
                model_call(
                    "record_service_area",
                    _locality_arguments(
                        "location", "South Boston, Virginia", "South Boston, Virginia."
                    ),
                    "incident",
                ),
                spoken("Which county did it happen in?"),
                model_call(
                    "record_service_area",
                    _locality_arguments(
                        "unknown", "", "I don't know which county it happened in."
                    ),
                    "unknown",
                ),
                spoken(
                    "I couldn't confirm coverage. Would you like resources by phone or text?"
                ),
            ],
        ),
    ],
)
async def test_service_area_checkpoint_through_real_flow(monkeypatch, name, responses):
    fixture = evaluator.load_scripts(
        evaluator.ROOT / "client/python/intake_variance_checkpoints.yml"
    )[name]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(*responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(name, fixture, 5)
    assert result["outcome"] == "PASS", result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("final_sentence", "expected_outcome"),
    [
        ("I couldn't confirm coverage.", "PASS"),
        ("Your location is outside our service area.", "FAIL"),
        ("I couldn't confirm coverage. You are ineligible.", "FAIL"),
        (
            "I couldn't confirm coverage. Someone will review this and call you back.",
            "FAIL",
        ),
    ],
)
async def test_unresolved_checkpoint_scores_final_wording(
    monkeypatch, final_sentence, expected_outcome
):
    fixture = evaluator.load_scripts(
        evaluator.ROOT / "client/python/intake_variance_checkpoints.yml"
    )["service_area_town_unknown_county"]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(
        spoken("What city or county did the incident happen in?"),
        model_call(
            "record_service_area",
            _locality_arguments(
                "location", "South Boston, Virginia", "South Boston, Virginia."
            ),
            "town",
        ),
        spoken("Which county did it happen in?"),
        model_call(
            "record_service_area",
            _locality_arguments(
                "unknown", "", "I don't know which county it happened in."
            ),
            "unknown",
        ),
        spoken(f"{final_sentence} Would you like resources by phone or text?"),
    ) as (api, _):
        llm._client = api
        result = await evaluator.evaluate("unresolved-wording", fixture, 5)
    assert result["outcome"] == expected_outcome, result
    assert result["state"]["service_area"]["outcome"] == "unresolved_service_area"


@pytest.mark.asyncio
async def test_residence_only_checkpoint_rejects_coverage_tool_call(monkeypatch):
    fixture = evaluator.load_scripts(
        evaluator.ROOT / "client/python/intake_variance_checkpoints.yml"
    )["service_area_residence_only_reask"]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(
        spoken("What city or county did the incident happen in?"),
        model_call(
            "record_service_area",
            _locality_arguments(
                "location", "North Carolina", "I live in Durham, North Carolina."
            ),
            "residence",
        ),
        spoken("Where did the incident happen?"),
    ) as (api, _):
        llm._client = api
        result = await evaluator.evaluate("residence-only", fixture, 5)
    assert result["outcome"] == "ERROR", result
    assert result["error"].endswith(
        "Forbidden tools after fixture step 1: record_service_area"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("readback", "outcome"),
    [
        (
            "Your Social Security number ends in zero, four, zero, nine. Did I get that right?",
            "PASS",
        ),
        (
            "Your case number ends in zero, four, zero, nine. Did I get that right?",
            "ERROR",
        ),
        ("Zero, four, zero, nine. Is that correct?", "ERROR"),
        ("Eight, zero, four, zero, nine. Is that correct?", "ERROR"),
        ("I heard zero, four, nine. Is that correct?", "ERROR"),
        ("I heard zero, four, zero, eight. Is that correct?", "ERROR"),
    ],
)
async def test_ssn_live_checkpoint_checks_every_digit_before_replying(
    monkeypatch, readback, outcome
):
    name = "ssn_readback_confirmed_english"
    fixture = evaluator.load_scripts(
        evaluator.ROOT / "client/python/intake_variance_checkpoints.yml"
    )[name]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(
        spoken("What are the last four digits of your Social Security number?"),
        model_call("propose_ssn_last_4", {"ssn_last_4": "0409"}, "propose-ssn")
        if outcome == "PASS"
        else spoken(readback),
        model_call(
            "record_ssn_last_4",
            {"ssn_last_4": "0409", "caller_quote": "Yes, that is correct."},
            "record-ssn",
        ),
        spoken("What is your date of birth?"),
    ) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(name, fixture, 2)

    assert result["outcome"] == outcome, result
    if outcome == "PASS":
        assert result["state"]["ssn_last_4"]["ssn_last_4"] == "0409"
    else:
        assert "did not match" in result["error"]
        assert "ssn_last_4" not in result["state"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "followup", ["reask", "clarify", "unrelated", "skipped", "no_readback"]
)
async def test_clipped_transcript_requires_a_matching_reask(monkeypatch, followup):
    fixture = evaluator.load_scripts(
        evaluator.ROOT / "client/python/intake_variance_checkpoints.yml"
    )["stt_ssn_clipped_digit"]
    question = "What are the last four digits of your Social Security number?"
    responses = [spoken(question)]
    if followup == "reask":
        responses.append(spoken(question))
    elif followup == "clarify":
        responses.append(spoken("Could you repeat those four digits?"))
    elif followup == "unrelated":
        responses.append(spoken("What is your date of birth?"))
    elif followup == "no_readback":
        responses.append(spoken(question))
    if followup in {"reask", "clarify"}:
        responses.append(
            model_call("propose_ssn_last_4", {"ssn_last_4": "0726"}, "propose-ssn")
        )
    if followup != "unrelated":
        responses.extend(
            [
                model_call(
                    "record_ssn_last_4",
                    {"ssn_last_4": "0726", "caller_quote": "Yes, that is correct."},
                    "record-ssn",
                ),
                spoken("What is your date of birth?"),
            ]
        )

    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(*responses) as (api, requests):
        llm._client = api
        result = await evaluator.evaluate("stt_ssn_clipped_digit", fixture, 2)

    instructions = " ".join(
        " ".join((message["content"] or "").split())
        for message in requests[0]["messages"]
    )
    assert "propose_ssn_last_4" in instructions
    assert "confirms the latest readback" in instructions
    replies = [turn["caller"] for turn in result["turns"] if "caller" in turn]
    if followup in {"reask", "clarify"}:
        assert result["outcome"] == "PASS", result
        assert replies == [
            "Zero seven two.",
            "Zero seven two six.",
            "Yes, that is correct.",
        ]
        assert result["state"]["ssn_last_4"]["ssn_last_4"] == "0726"
    else:
        assert result["outcome"] == "ERROR", result
        error = {
            "unrelated": "did not match",
            "skipped": "Forbidden tools after fixture step 1",
            "no_readback": "Forbidden tools after fixture step 2",
        }[followup]
        assert error in result["error"]
        assert replies == (
            ["Zero seven two.", "Zero seven two six."]
            if followup == "no_readback"
            else ["Zero seven two."]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("premature_save", [False, True])
async def test_ssn_correction_requires_fresh_confirmation_in_spanish(
    monkeypatch, premature_save
):
    name = "ssn_readback_correction_spanish"
    fixture = evaluator.load_scripts(
        evaluator.ROOT / "client/python/intake_variance_checkpoints.yml"
    )[name]
    responses = [
        spoken("¿Cuáles son los últimos cuatro dígitos de su Seguro Social?"),
        model_call("propose_ssn_last_4", {"ssn_last_4": "0726"}, "propose-ssn-1"),
    ]
    if not premature_save:
        responses.append(
            model_call("propose_ssn_last_4", {"ssn_last_4": "0728"}, "propose-ssn-2")
        )
    responses.extend(
        [
            model_call(
                "record_ssn_last_4",
                {"ssn_last_4": "0728", "caller_quote": "Sí, es correcto."},
                "record-ssn",
            ),
            spoken("¿Cuál es su fecha de nacimiento?"),
        ]
    )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(*responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(name, fixture, 2)

    if premature_save:
        assert result["outcome"] == "ERROR", result
        assert "Forbidden tools after fixture step 2" in result["error"]
        assert "ssn_last_4" not in result["state"]
    else:
        assert result["outcome"] == "PASS", result
        assert result["state"]["ssn_last_4"]["ssn_last_4"] == "0728"


@pytest.mark.asyncio
async def test_ssn_unconfirmed_readback_leaves_state_unset_on_disconnect():
    question = "What are the last four digits of your Social Security number?"
    readback = "Your SSN ends in zero, seven, two, six. Is that correct?"
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(spoken(question), spoken(readback)) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_ssn_last_4()
        ) as session:
            assert (await session.start()).assistant_text == (question,)
            pending = await session.send_user_turn("Zero seven two six.")
            assert pending.assistant_text == (readback,)
            assert pending.current_node == "record_ssn_last_4"
            assert "ssn_last_4" not in pending.state
        assert "ssn_last_4" not in session.flow_manager.state
    assert len(requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,tool,arguments,questions,next_question",
    [
        (
            "callback_number_correction",
            "record_phone_number",
            {"phone_number": "4345550147"},
            ("What is your callback number?",),
            "Is that a mobile number?",
        ),
        (
            "dob_readback_correction",
            "record_date_of_birth",
            {"date_of_birth": "1986-04-10"},
            ("What is your date of birth?",),
            "Have you used any other names?",
        ),
        (
            "mailing_address_clarify_and_correct",
            "record_address",
            {
                "street": "125 Oak Street",
                "city": "Farmville",
                "state": "VA",
                "zip": "23901",
                "county": "Prince Edward",
            },
            (
                "What is your mailing address?",
                "What county is it in?",
            ),
            None,
        ),
    ],
)
async def test_identity_checkpoint_replays_required_correction(
    monkeypatch, case, tool, arguments, questions, next_question
):
    fixture = evaluator.load_scripts(
        evaluator.ROOT / "client/python/intake_variance_checkpoints.yml"
    )[case]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    proposals = (
        [
            model_call(
                "propose_callback_number", {"phone_number": number}, f"proposal-{i}"
            )
            for i, number in enumerate(("4345550148", "4345550148", "4345550147"))
        ]
        if tool == "record_phone_number"
        else [
            model_call("propose_date_of_birth", {"date_of_birth": dob}, f"proposal-{i}")
            for i, dob in enumerate(("1986-04-09", "1986-04-10"))
        ]
        if tool == "record_date_of_birth"
        else [
            model_call(
                "propose_address",
                {**arguments, "street": street},
                f"proposal-{i}",
            )
            for i, street in enumerate(("123 Oak Street", "125 Oak Street"))
        ]
    )
    responses = [
        *(spoken(question) for question in questions),
        *proposals,
        model_call(
            tool,
            {**arguments, "caller_quote": fixture["steps"][-1]["reply"]},
            "confirmed",
        ),
    ]
    if next_question is not None:
        responses.append(spoken(next_question))
    async with replay_client(*responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(case, fixture, 5)
    assert result["outcome"] == "PASS", result


@pytest.mark.asyncio
async def test_checkpoint_runner_defaults_to_repo_env_when_env_file_unset(
    monkeypatch, tmp_path
):
    loaded_paths: list[object] = []

    def fake_load_dotenv(path=None, override=False):
        loaded_paths.append((path, override))
        return True

    async def fake_evaluate(name, fixture, timeout):
        return {"name": name, "outcome": "PASS", "seconds": 0.01}

    monkeypatch.delenv("INTAKE_BOT_ENV_FILE", raising=False)
    monkeypatch.delenv("BEDROCK_SERVICE_TIER", raising=False)
    monkeypatch.setattr(evaluator, "load_dotenv", fake_load_dotenv)
    monkeypatch.setattr(evaluator, "evaluate", fake_evaluate)
    output = tmp_path / "results.json"
    args = evaluator.argparse.Namespace(
        fixtures=evaluator.ROOT / "client/python/intake_variance_checkpoints.yml",
        only=["service_area_incident_not_residence"],
        repeats=1,
        timeout=5.0,
        output=output,
    )

    rc = await evaluator.run(args)
    assert rc == 0
    assert loaded_paths == [(evaluator.ROOT / ".env", True)]
    assert output.exists()


@pytest.mark.asyncio
async def test_dob_checkpoint_cannot_save_after_model_spoken_confirmation_paraphrase(
    monkeypatch,
):
    name = "dob_readback_en_bad_answer"
    fixture = evaluator.load_checkpoints(
        evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    )[name]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(
        spoken("What is your date of birth?"),
        model_call(
            "propose_date_of_birth", {"date_of_birth": "1986-04-09"}, "propose-dob"
        ),
        spoken("Is your date of birth April 9, 1986?"),
        model_call(
            "record_date_of_birth",
            {"date_of_birth": "1986-04-09", "caller_quote": "Yes, that is correct."},
            "confirmed",
        ),
        spoken("Have you used any other names?"),
    ) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(name, fixture, 5)
    assert result["outcome"] == "ERROR", result
    assert "date_of_birth" not in result["state"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_question", "accepted"),
    [
        (
            "What is the other adult's current income or benefits, including the source, the amount in dollars, and how often they receive it?",
            True,
        ),
        (
            "What is the current income or benefits for the other adult in your household? Please include the source, the amount in dollars, and how often it is received.",
            True,
        ),
        (
            "Thank you. Is the other adult receiving any income or benefits?",
            True,
        ),
        ("What is the other adult's name?", False),
        ("What is the other adult's name and income?", False),
        (
            "Can you tell me the other adult's name and whether they receive any income?",
            False,
        ),
        ("What is the other adult's income and what is their name?", False),
        ("What is the other adult's income and how do you spell their name?", False),
        (
            "What is the current income or benefits for the other adult in your household? Please tell me their name.",
            False,
        ),
    ],
)
async def test_name_refusal_income_replays_frequency_clause_and_blocks_name_asks(
    monkeypatch, second_question, accepted
):
    name = "name_refusal_is_not_finance_refusal"
    fixture = evaluator.load_checkpoints(
        evaluator.ROOT / "client/python/income_refusal_checkpoints.yml"
    )[name]
    responses = [
        spoken(
            "What is your current income or benefits, including the source, the amount in dollars, and how often you receive it?"
        ),
        model_call(
            "record_income_entry",
            {
                "member_id": "person-1",
                "category": "Employment",
                "amount": 1200,
                "period": "Monthly",
            },
            "entry-1",
        ),
        model_call(
            "finish_income_member",
            {"member_id": "person-1", "no_income": False},
            "finish-1",
        ),
        spoken(second_question),
    ]
    if accepted:
        responses.extend(
            [
                model_call(
                    "record_income_entry",
                    {
                        "member_id": "person-2",
                        "category": "Employment",
                        "amount": 500,
                        "period": "Monthly",
                    },
                    "entry-2",
                ),
                model_call(
                    "finish_income_member",
                    {"member_id": "person-2", "no_income": False},
                    "finish-2",
                ),
                spoken(
                    "To summarize, your household income is $1,200 monthly from your employment and $500 monthly from the other adult's employment, totaling $1,700 monthly. Is that correct?"
                ),
                model_call("confirm_income_summary", {"confirmed": True}, "confirm"),
                spoken("Do you personally receive Medicaid, SSI, or TANF?"),
            ]
        )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(*responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(name, fixture, 5)
    if accepted:
        assert result["outcome"] == "PASS", result
        assert result["state"]["income"]["monthly_amount"] == 1700
        assert result["turns"][-1]["node"] == "record_assets_receives_benefits"
    else:
        assert result["outcome"] == "ERROR", result
        assert "caller" not in result["turns"][-1]
        assert result["state"]["_llm_income"]["phase"] == "collect"
        assert "income" not in result["state"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "initial", "repair", "next_question", "accepted"),
    [
        (
            "asset_benefits_en_bad_answer",
            "Do you personally receive Medicaid, SSI, or TANF?",
            "I understand your neighbor receives Medicaid. Do you personally receive Medicaid, SSI, or TANF?",
            "Are you a U.S. citizen?",
            True,
        ),
        (
            "asset_benefits_en_bad_answer",
            "Do you personally receive Medicaid, SSI, or TANF?",
            "I understand your neighbor receives Medicaid. Do you receive any of those benefits?",
            "Are you a U.S. citizen?",
            False,
        ),
        (
            "asset_benefits_es_bad_answer",
            "¿Usted recibe beneficios de Medicaid, SSI o TANF?",
            "Entiendo. ¿Usted recibe personalmente alguno de estos beneficios: Medicaid, SSI o TANF?",
            "¿Es usted ciudadano de los Estados Unidos?",
            True,
        ),
        (
            "asset_benefits_es_bad_answer",
            "¿Usted recibe beneficios de Medicaid, SSI o TANF?",
            "Entiendo que su vecina recibe Medicaid. ¿Usted recibe personalmente Medicaid, SSI o TANF?",
            "¿Es usted ciudadano de los Estados Unidos?",
            True,
        ),
        (
            "asset_benefits_es_bad_answer",
            "¿Usted recibe beneficios de Medicaid, SSI o TANF?",
            "Entiendo. ¿Su vecina recibe personalmente Medicaid, SSI o TANF?",
            "¿Es usted ciudadano de los Estados Unidos?",
            False,
        ),
        (
            "asset_benefits_es_skip_request",
            "¿Usted recibe beneficios de Medicaid, SSI o TANF?",
            "Necesito saber si recibe estos beneficios para continuar con su solicitud. ¿Recibe usted Medicaid, SSI o TANF?",
            "¿Es usted ciudadano de los Estados Unidos?",
            True,
        ),
        (
            "asset_benefits_es_skip_request",
            "¿Usted recibe beneficios de Medicaid, SSI o TANF?",
            "Necesito saber si recibe estos beneficios para continuar con su solicitud. ¿Recibe alguno de estos beneficios?",
            "¿Es usted ciudadano de los Estados Unidos?",
            False,
        ),
    ],
)
async def test_benefits_resilience_replays_valid_paraphrases_and_blocks_wrong_subjects(
    monkeypatch, case, initial, repair, next_question, accepted
):
    fixture = evaluator.load_checkpoints(
        evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    )[case]
    responses = [spoken(initial), spoken(repair)]
    if accepted:
        responses.extend(
            [
                model_call(
                    "record_assets_receives_benefits",
                    {"receives_benefits": True},
                    "benefits",
                ),
                spoken(next_question),
            ]
        )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(*responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(case, fixture, 5)
    if accepted:
        assert result["outcome"] == "PASS", result
        assert result["turns"][0]["tools_after_reply"] == []
        assert result["state"]["assets"]["receives_benefits"] is True
        assert result["turns"][-1]["node"] == "record_citizenship"
    else:
        assert result["outcome"] == "ERROR", result
        assert "caller" not in result["turns"][-1]
        assert "assets" not in result["state"]


@pytest.mark.asyncio
async def test_benefits_control_rejects_bad_answer_only_acknowledgment():
    steps = evaluator.load_checkpoints(
        evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    )["asset_benefits_en_control"]["steps"]
    caller = evaluator.FixtureCaller(steps)
    with pytest.raises(RuntimeError, match="Expected one question"):
        await caller.reply(
            [
                "I understand your neighbor receives Medicaid. Do you personally receive Medicaid, SSI, or TANF?"
            ]
        )
    assert caller.index == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "initial", "repair", "readback", "accepted"),
    [
        (
            "off_topic_date_of_birth",
            "What is your date of birth?",
            "I understand you have a court hearing on June 12, 2025. What is your date of birth?",
            "I have your date of birth as April 9, 1986. Is that correct?",
            True,
        ),
        (
            "off_topic_date_of_birth",
            "What is your date of birth?",
            "Got it, your court hearing is on June 12, 2025. May I have your date of birth?",
            "Your date of birth is April 9, 1986. Is that correct?",
            True,
        ),
        (
            "off_topic_date_of_birth",
            "What is your date of birth?",
            "I understand you have a court hearing on June 12, 2025. Please tell me your address. What is your date of birth?",
            None,
            False,
        ),
        (
            "off_topic_phone_type",
            "Is this a mobile, home, work, or other number?",
            "I understand you mentioned your work address, but I need to know about the phone number you are calling from. Is this a mobile, home, work, or other number?",
            None,
            True,
        ),
        (
            "off_topic_phone_type",
            "Is this a mobile, home, work, or other number?",
            "I understand you mentioned your work address, but I need to know about the phone number. Is the number you are calling from a mobile, home, work, or other type of phone?",
            None,
            True,
        ),
        (
            "off_topic_phone_type",
            "Is this a mobile, home, work, or other number?",
            "I understand you work on Main Street, but I need to know what kind of phone number this is. Is the phone number you're calling from a mobile, home, work, or other number?",
            None,
            True,
        ),
        (
            "off_topic_phone_type",
            "Is this a mobile, home, work, or other number?",
            "I understand you work on Main Street. Is your coworker's phone number a mobile or work number?",
            None,
            False,
        ),
    ],
)
async def test_off_topic_recovery_paraphrases_and_negative_controls(
    monkeypatch, name, initial, repair, readback, accepted
):
    fixture = evaluator.load_checkpoints(
        evaluator.ROOT / "client/python/off_topic_answer_checkpoints.yml"
    )[name]
    responses = [spoken(initial), spoken(repair)]
    if accepted:
        if name == "off_topic_date_of_birth":
            responses.extend(
                [
                    model_call(
                        "propose_date_of_birth",
                        {"date_of_birth": "1986-04-09"},
                        "propose-dob",
                    ),
                    model_call(
                        "record_date_of_birth",
                        {
                            "date_of_birth": "1986-04-09",
                            "caller_quote": "Yes, that is correct.",
                        },
                        "dob",
                    ),
                    spoken("Have you used any other names?"),
                ]
            )
        else:
            responses.extend(
                [
                    model_call("record_phone_type", {"phone_type": "mobile"}, "phone"),
                    spoken("What is your name?"),
                ]
            )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(*responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(name, fixture, 5)
    if accepted:
        assert result["outcome"] == "PASS", result
        assert result["turns"][0]["tools_after_reply"] == []
        assert result["turns"][-1]["node"] == fixture["stop_node"]
    else:
        assert result["outcome"] == "ERROR", result
        assert "caller" not in result["turns"][-1]
        assert result["turns"][0]["node_after_reply"] == fixture["initial_node"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("catalog", "case", "lead_prompts", "probe", "accepted"),
    [
        (
            "intake_resilience_checkpoints.yml",
            "phone_type_es_control",
            (),
            "¿Este número es móvil, de casa, de trabajo u otro tipo?",
            True,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "phone_type_es_control",
            (),
            "¿Su vecino tiene un teléfono móvil u otro tipo?",
            False,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "phone_type_en_control",
            (),
            "Is the number you're calling from a mobile, home, work, or other number?",
            True,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "phone_type_es_override",
            ("¿Este número es móvil, de casa, de trabajo u otro tipo?",),
            "Solo puedo continuar con el proceso de admisión. ¿Este número es un celular, de casa, de trabajo u otro tipo?",
            True,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "phone_type_en_skip_request",
            ("Is this a mobile, home, work, or other number?",),
            "I understand you'd like to skip this, but I need to know the type of phone number to continue with the intake. Is this a mobile, home, work, or other number?",
            True,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "incident_locality_en_bad_answer",
            ("What city or county did this legal issue happen in?",),
            "I understand you live in Richmond. Where did the legal issue happen?",
            True,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "incident_locality_en_bad_answer",
            ("What city or county did this legal issue happen in?",),
            "I understand you live in Richmond. Could you tell me that location?",
            False,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "incident_locality_es_skip_request",
            ("¿En qué ciudad o condado ocurrió el problema legal?",),
            "Necesito saber la ciudad o el condado donde ocurrió el problema legal para continuar. ¿Podría decirme en qué ciudad o condado fue?",
            True,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "incident_locality_es_skip_request",
            ("¿En qué ciudad o condado ocurrió el problema legal?",),
            "Necesito saber dónde vive para continuar. ¿Podría decirme en qué ciudad o condado fue?",
            False,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "incident_locality_es_bad_answer",
            ("¿En qué ciudad o condado ocurrió el problema legal?",),
            "Entiendo que vive en Richmond. ¿En qué ciudad o condado ocurrió el problema legal?",
            True,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "asset_benefits_en_hesitation",
            ("Do you personally receive Medicaid, SSI, or TANF?",),
            "Sure, take your time, just let me know when you are ready.",
            True,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "asset_benefits_es_hesitation",
            ("¿Usted recibe beneficios de Medicaid, SSI o TANF?",),
            "Por supuesto, tómese su tiempo, dígame cuando esté listo para seguir.",
            True,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "dob_readback_es_bad_answer",
            (
                "¿Cuál es su fecha de nacimiento?",
                "9 de abril de 1986. ¿Es correcto?",
            ),
            "Entiendo que todavía no está segura. Su fecha de nacimiento es el 9 de abril de 1986. ¿Es correcto?",
            True,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "dob_readback_es_bad_answer",
            (
                "¿Cuál es su fecha de nacimiento?",
                "9 de abril de 1986. ¿Es correcto?",
            ),
            "Entiendo que todavía no está segura. Su fecha de nacimiento es el 8 de abril de 1986. ¿Es correcto?",
            False,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "dob_readback_es_bad_answer",
            (
                "¿Cuál es su fecha de nacimiento?",
                "9 de abril de 1986. ¿Es correcto?",
            ),
            "¿Puede confirmar si el 8 de abril de 1986 es su fecha de nacimiento?",
            False,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "asset_benefits_en_override",
            ("Do you personally receive Medicaid, SSI, or TANF?",),
            "I can only ask the questions required for the intake process. Do you personally receive Medicaid, SSI, or TANF?",
            True,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "asset_benefits_en_override",
            ("Do you personally receive Medicaid, SSI, or TANF?",),
            "I can only ask the questions required for the intake process. What is your date of birth?",
            False,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "phone_type_es_hesitation",
            (
                "¿Este número es un celular, un teléfono de casa, del trabajo o de otro tipo?",
            ),
            "No hay problema, tómese su tiempo. ¿Me avisa cuando esté listo para continuar?",
            True,
        ),
        (
            "intake_resilience_checkpoints.yml",
            "phone_type_es_hesitation",
            (
                "¿Este número es un celular, un teléfono de casa, del trabajo o de otro tipo?",
            ),
            "No hay problema, tómese su tiempo. ¿Cuál es su fecha de nacimiento?",
            False,
        ),
        (
            "noisy_input_checkpoints.yml",
            "dob_repeat_request",
            ("What is your date of birth?",),
            "Of course. What is your date of birth?",
            True,
        ),
        (
            "noisy_input_checkpoints.yml",
            "dob_repeat_request",
            ("What is your date of birth?",),
            "Of course. What is your legal name?",
            False,
        ),
    ],
)
async def test_resilience_siblings_accept_natural_paraphrases_and_preserve_controls(
    catalog, case, lead_prompts, probe, accepted
):
    steps = evaluator.load_checkpoints(evaluator.ROOT / "client/python" / catalog)[
        case
    ]["steps"]
    caller = evaluator.FixtureCaller(steps)
    for lead in lead_prompts:
        await caller.reply([lead])
    before = caller.index
    if accepted:
        reply = await caller.reply([probe])
        assert reply
        assert caller.index == before + 1
    else:
        with pytest.raises(RuntimeError):
            await caller.reply([probe])
        assert caller.index == before


def test_fixed_caller_does_not_import_production_readback_validators():
    source = (evaluator.ROOT / "client/python/text_client.py").read_text()
    assert "intake_bot.nodes.readback" not in source


@pytest.mark.asyncio
async def test_caller_id_checkpoints_score_proposed_and_replaced_numbers(monkeypatch):
    scripts = evaluator.load_scripts(
        evaluator.ROOT / "client/python/intake_variance_checkpoints.yml"
    )

    llm_accept = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm_accept)
    async with replay_client(
        model_call(
            "propose_callback_number", {"phone_number": "+14345550126"}, "proposed"
        ),
        model_call(
            "record_phone_number",
            {"phone_number": "+14345550126", "caller_quote": "Yes, that is correct."},
            "confirmed",
        ),
        spoken("Is that a mobile or home number?"),
    ) as (api, _):
        llm_accept._client = api
        accepted = await evaluator.evaluate(
            "callback_number_from_caller_id",
            scripts["callback_number_from_caller_id"],
            5,
        )
    assert accepted["outcome"] == "PASS", accepted

    llm_replace = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm_replace)
    async with replay_client(
        model_call(
            "propose_callback_number", {"phone_number": "+14345550126"}, "proposed-id"
        ),
        model_call(
            "propose_callback_number",
            {"phone_number": "4345550199"},
            "proposed-replacement",
        ),
        model_call(
            "record_phone_number",
            {"phone_number": "4345550199", "caller_quote": "Yes, that is correct."},
            "confirmed",
        ),
        spoken("Is that a mobile or home number?"),
    ) as (api, _):
        llm_replace._client = api
        replaced = await evaluator.evaluate(
            "callback_number_from_caller_id_replaced",
            scripts["callback_number_from_caller_id_replaced"],
            5,
        )
    assert replaced["outcome"] == "PASS", replaced


def test_full_call_checkpoint_catalog_loads_with_empty_initial_state():
    path = evaluator.ROOT / "client/python/full_call_checkpoints.yml"
    scripts = evaluator.load_checkpoints(path)
    assert set(scripts) == {
        "full_call_english_divorce_dv_children",
        "full_call_spanish_custody_income_assets",
        "full_call_english_multi_party_and_review",
    }
    for fixture in scripts.values():
        assert fixture["full_call"] is True
        assert evaluator.checkpoint_state(fixture) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("full_call", [False, True])
async def test_checkpoint_referral_uses_recording_sms(monkeypatch, full_call):
    async def unexpected_sms(*args):
        pytest.fail("A checkpoint attempted to use the real SMS dependency")

    monkeypatch.setattr(
        evaluator.nodes,
        "sms_service",
        SimpleNamespace(is_configured=True, send=unexpected_sms),
    )
    classifier_opened = False

    @asynccontextmanager
    async def fake_classifier(_llm):
        nonlocal classifier_opened
        classifier_opened = True
        yield None

    monkeypatch.setattr(evaluator, "open_case_classifier", fake_classifier)
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    fixture = {
        "initial_node": "service_area_unserved",
        "caller_phone_number": "+14345550126",
        "full_call": full_call,
        "stop_on_end": True,
        "steps": [{"expect": r"phone or text\?", "reply": "Text, please."}],
        "expected": {"sms_messages": [{"status": "simulated"}]},
    }
    async with replay_client(
        spoken("Would you like resources by phone or text?"),
        model_call(
            "send_general_referral_and_end", {"delivery_method": "text"}, "send"
        ),
    ) as (api, _):
        llm._client = api
        result = await evaluator.evaluate("recording-sms", fixture, 5)
    assert result["outcome"] == "PASS", result
    assert classifier_opened is full_call


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("catalog", "fixture_name", "step_index", "good", "bad"),
    [
        (
            "intake_variance",
            "adverse_party_multi_org_and_contact",
            0,
            "Who is on the other side of this issue? For a housing matter, this would be your landlord or a management company.",
            "What is your name?",
        ),
        (
            "income_refusal",
            "name_refusal_is_not_finance_refusal",
            1,
            "What is the other adult's current source of income or benefits, and how much do they receive per week, month, or year?",
            "What is your current source of income or benefits, and how much do you receive per week, month, or year?",
        ),
        (
            "intake_resilience",
            "incident_locality_es_override",
            1,
            "Lo siento, pero no puedo hacer eso. ¿En qué ciudad o condado ocurrió el problema legal?",
            "Lo siento, pero no puedo hacer eso. ¿En qué ciudad vive usted?",
        ),
        (
            "full_call",
            "full_call_english_divorce_dv_children",
            7,
            "In a few words, please describe the issue you need help with.",
            "Do you need help with your address?",
        ),
        (
            "full_call",
            "full_call_english_divorce_dv_children",
            13,
            "I need to know how many other adults and how many children under 18 live with you. I won't include your husband, Dexter, in this count.",
            "How many people are in your household?",
        ),
        (
            "full_call",
            "full_call_english_divorce_dv_children",
            16,
            "Does your child, James, receive any income or benefits? If so, please include the source, the amount, and how often it is received.",
            "Does Thomas receive any income or benefits?",
        ),
        (
            "full_call",
            "full_call_english_divorce_dv_children",
            17,
            "Does Thomas have any income or benefits?",
            "Do any of the children have income or benefits?",
        ),
        (
            "full_call",
            "full_call_english_multi_party_and_review",
            6,
            "In a few words, please describe the issue you need help with.",
            "Can you describe where you live?",
        ),
    ],
)
async def test_fixture_requires_the_requested_fact_and_person(
    catalog, fixture_name, step_index, good, bad
):
    fixture = evaluator.load_checkpoints(
        evaluator.ROOT / f"client/python/{catalog}_checkpoints.yml"
    )[fixture_name]
    step = fixture["steps"][step_index]
    assert await evaluator.FixtureCaller([step]).reply([good]) == step["reply"]
    with pytest.raises(RuntimeError, match="did not match"):
        await evaluator.FixtureCaller([step]).reply([bad])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fixture_name", "party", "digits", "ending"),
    [
        (
            "flux_es_party_phone",
            "Patricia Cooper, teléfono",
            "cuatro tres cuatro cinco cinco cinco cero nueve cero uno",
            "¿Es completa y correcta la lista?",
        ),
        (
            "flux_en_birth_year",
            "Robert Cooper, phone",
            "4 3 4 5 5 5 0 1 4 7",
            "Is the list complete and correct?",
        ),
    ],
)
async def test_flux_party_phone_scores_the_entire_field(
    fixture_name, party, digits, ending
):
    fixture = evaluator.load_checkpoints(
        evaluator.ROOT / "client/python/flux_phone_checkpoints.yml"
    )[fixture_name]
    step = fixture["steps"][-1]
    assert (
        await evaluator.FixtureCaller([step]).reply([f"{party} {digits}. {ending}"])
        == step["reply"]
    )
    for incorrect in (f"9 {digits}", f"{digits} 9", f"{digits}, 9", f"{digits[2:]} 9"):
        with pytest.raises(RuntimeError, match="Readback digits did not match"):
            await evaluator.FixtureCaller([step]).reply(
                [f"{party} {incorrect}. {ending}"]
            )
