"""Checkpoint scoring through the real HTTP/Flow/text evaluator interface."""

import pytest

from intake_bot.bot import AllLLMService
from scripts import evaluate_all_llm_checkpoints as evaluator
from tests.fixtures.tool_stream import replay_client
from tests.test_all_llm_income_transitions import model_call, spoken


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
@pytest.mark.parametrize("followup", ["reask", "clarify", "unrelated", "skipped"])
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
    if followup != "unrelated":
        responses.extend(
            [
                model_call("record_ssn_last_4", {"ssn_last_4": "0726"}, "record-ssn"),
                spoken("What is your date of birth?"),
            ]
        )

    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(evaluator, "_build_text_bot_llm", lambda: llm)
    async with replay_client(*responses) as (api, _):
        llm._client = api
        result = await evaluator.evaluate("stt_ssn_clipped_digit", fixture, 2)

    replies = [turn["caller"] for turn in result["turns"] if "caller" in turn]
    if followup in {"reask", "clarify"}:
        assert result["outcome"] == "PASS", result
        assert replies == ["Zero seven two.", "Zero seven two six."]
        assert result["state"]["ssn_last_4"]["ssn_last_4"] == "0726"
    else:
        assert result["outcome"] == "ERROR", result
        error = (
            "did not match" if followup == "unrelated" else "required fixture step 2"
        )
        assert error in result["error"]
        assert replies == ["Zero seven two."]
