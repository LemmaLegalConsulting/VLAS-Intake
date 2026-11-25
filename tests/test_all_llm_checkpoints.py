"""Checkpoint scoring through the real HTTP/Flow/text evaluator interface."""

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
    with pytest.raises(RuntimeError, match="forbidden wording"):
        await caller.reply(["When were you born?", "What is your last name?"])
    assert (
        await caller.reply(["On what date were you born?"])
        == "April ninth, nineteen eighty-six."
    )
    with pytest.raises(RuntimeError, match="did not match"):
        await caller.reply(["April eighth, nineteen eighty-six. Is that correct?"])
    await caller.reply(["April ninth, nineteen eighty-six. Is that correct?"])
    caller.assert_complete()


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
            spoken(
                "Four three four, five five five, zero one two six. Is that correct?"
            ),
            model_call(
                "record_phone_number", {"phone_number": "4345550126"}, "confirmed"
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
                    {"location": "condado de Halifax, Virginia"},
                    "incident",
                ),
            ],
        ),
        (
            "service_area_confirm_out_of_state",
            [
                spoken("What city or county did the incident happen in?"),
                model_call(
                    "record_service_area", {"location": "North Carolina"}, "incident"
                ),
                spoken("Did the incident happen in North Carolina?"),
                model_call("record_service_area", {"location": "yes"}, "confirmed"),
                spoken(
                    "We don't serve that location. Would you like resources by phone or text?"
                ),
            ],
        ),
        (
            "service_area_town_unknown_county",
            [
                spoken("What city or county did the incident happen in?"),
                model_call(
                    "record_service_area",
                    {"location": "South Boston, Virginia"},
                    "incident",
                ),
                spoken("Which county did it happen in?"),
                model_call("record_service_area", {"location": ""}, "unknown"),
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
            "record_service_area", {"location": "South Boston, Virginia"}, "town"
        ),
        spoken("Which county did it happen in?"),
        model_call("record_service_area", {"location": ""}, "unknown"),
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
        model_call("record_service_area", {"location": "North Carolina"}, "residence"),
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
        ("I heard zero, four, zero, nine. Did I get that right?", "PASS"),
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
        spoken(readback),
        model_call("record_ssn_last_4", {"ssn_last_4": "0409"}, "record-ssn"),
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
        responses.append(spoken("Zero, seven, two, six. Is that correct?"))
    if followup != "unrelated":
        responses.extend(
            [
                model_call("record_ssn_last_4", {"ssn_last_4": "0726"}, "record-ssn"),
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
    assert "Read back the four digits" in instructions
    assert "explicitly confirms the latest readback" in instructions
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
        spoken("Cero, siete, dos, seis. ¿Es correcto?"),
    ]
    if not premature_save:
        responses.append(spoken("Cero, siete, dos, ocho. ¿Es correcto?"))
    responses.extend(
        [
            model_call("record_ssn_last_4", {"ssn_last_4": "0728"}, "record-ssn"),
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
    readback = "Zero, seven, two, six. Is that correct?"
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
            (
                "What is your callback number?",
                "Four three four, five five five, zero one four eight. Is that right?",
                "Four three four, five five five, zero one four seven. Is that right?",
            ),
            "Is that a mobile number?",
        ),
        (
            "dob_readback_correction",
            "record_date_of_birth",
            {"date_of_birth": "1986-04-10"},
            (
                "What is your date of birth?",
                "April ninth, nineteen eighty-six. Is that correct?",
                "April tenth, nineteen eighty-six. Is that correct?",
            ),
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
                "123 Oak Street, Farmville, Virginia, 23901, Prince Edward County. Is that correct?",
                "125 Oak Street, Farmville, Virginia, 23901, Prince Edward County. Is that correct?",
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
    responses = [
        *(spoken(question) for question in questions),
        model_call(tool, arguments, "confirmed"),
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
async def test_dob_checkpoint_accepts_spoken_confirmation_paraphrase(monkeypatch):
    name = "dob_readback_en_bad_answer"
    fixture = evaluator.load_checkpoints(
        evaluator.ROOT / "client/python/intake_resilience_checkpoints.yml"
    )[name]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(
        spoken("What is your date of birth?"),
        spoken("April 9, 1986. Is that correct?"),
        spoken("Is your date of birth April 9, 1986?"),
        model_call(
            "record_date_of_birth", {"date_of_birth": "1986-04-09"}, "confirmed"
        ),
        spoken("Have you used any other names?"),
    ) as (api, _):
        llm._client = api
        result = await evaluator.evaluate(name, fixture, 5)
    assert result["outcome"] == "PASS", result
