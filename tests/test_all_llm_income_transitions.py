"""Financial-information changes through actual HTTP/SSE, Flow and text turns."""

import copy
import json

import pytest

from intake_bot.bot import AllLLMService
from intake_bot.nodes.nodes import node_record_income
from intake_bot.people import PeopleRegistry
from intake_bot.testing.text_pipeline import TextSession
from tests.fixtures.tool_stream import chunk, replay_client, tool


def spoken(text):
    return [chunk({"content": text}), chunk(finish_reason="stop")]


def model_call(name, arguments, identity):
    return [
        chunk(
            {
                "tool_calls": [
                    tool(0, id=identity, name=name, arguments=json.dumps(arguments))
                ]
            }
        ),
        chunk(finish_reason="tool_calls"),
    ]


def summary_state(entries, unavailable):
    registry = PeopleRegistry()
    registry.register_caller(first="Avery", last="Example")
    registry.register_household_member(name="Casey", relationship="adult")
    return {
        "people": registry.to_state(),
        "household_members": {"members": registry.to_household_members()},
        "household_composition": {"number_of_adults": 2, "number_of_children": 0},
        "_llm_income": {
            "recipient_ids": ["person-1", "person-2"],
            "entries": entries,
            "unknown_sources": unavailable,
            "no_income_ids": [],
            "current_recipient_index": 0,
            "essential_expenses": "",
            "completed_ids": ["person-1", "person-2"],
            "phase": "summary",
        },
    }


def entry(member_id, category="Income Not Provided", amount=0):
    return {
        "person_id": member_id,
        "category": category,
        "amount": amount,
        "period": "Monthly",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [None, "Employment"])
@pytest.mark.parametrize("status", ["unknown", "declined"])
async def test_unavailable_status_correction_replaces_only_the_same_member_and_scope(
    source, status
):
    previous = "unknown" if status == "declined" else "declined"
    detail = {"person_id": "person-1", "income_status": previous}
    arguments = {"member_id": "person-1", "income_status": status}
    if source:
        detail["source"] = source
        arguments["source"] = source
    untouched = [
        {"person_id": "person-1", "source": "Child Support"},
        {"person_id": "person-2", "income_status": "unknown"},
    ]
    state = summary_state([entry("person-1"), entry("person-2")], [detail, *untouched])
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("The financial information is unavailable. Is that right?"),
        model_call("record_unknown_income", arguments, "correct-status"),
        model_call("record_unknown_income", arguments, "repeat-status"),
        spoken("The reason for unavailable information is corrected. Is that right?"),
        model_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            corrected = await session.send_user_turn(
                f"Please correct the unavailable-information reason to {status}."
            )
            assert "income" not in corrected.state
            turn = await session.send_user_turn("Yes.")
    expected = {**detail, "income_status": status}
    assert turn.state["income"]["unprovided_details"] == [expected, *untouched]
    assert turn.state["income"]["requires_review"] is True
    assert turn.state["income"].get("is_eligible") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [None, "declined"])
async def test_known_amount_replaced_with_unavailable_amount_drops_only_stale_source(
    status,
):
    state = summary_state(
        [
            entry("person-1", "Employment", 1200),
            entry("person-1", "Child Support", 300),
            entry("person-2"),
        ],
        [{"person_id": "person-2", "income_status": "unknown"}],
    )
    arguments = {"member_id": "person-1", "source": "Employment"}
    detail = {"person_id": "person-1", "source": "Employment"}
    if status:
        arguments["income_status"] = status
        detail["income_status"] = status
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Your employment is $1,200 and child support is $300. Correct?"),
        model_call("record_unknown_income", arguments, "unavailable"),
        spoken(
            "Your employment amount is unavailable; child support is $300. Correct?"
        ),
        model_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            corrected = await session.send_user_turn(
                "The employment amount is not correct. I cannot provide it. Child support remains $300 monthly."
            )
            assert "income" not in corrected.state
            turn = await session.send_user_turn("Yes.")
    income = turn.state["income"]
    assert income["monthly_amount"] == 300
    assert "Employment" not in income["listing"]["Avery Example"]
    assert income["listing"]["Avery Example"]["Child Support"]["amount"] == 300
    assert income["requires_review"] is True
    assert income["unprovided_details"] == [
        {"person_id": "person-2", "income_status": "unknown"},
        detail,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("complete", [None, False, True])
async def test_later_amount_resolves_whole_refusal_only_with_explicit_complete_finances(
    complete,
):
    state = summary_state(
        [entry("person-1"), entry("person-2", "Employment", 500)],
        [{"person_id": "person-1", "income_status": "declined"}],
    )
    arguments = {"member_id": "person-1", "no_income": False}
    if complete is not None:
        arguments["finances_now_complete"] = complete
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Your finances were declined and Casey receives $500 monthly. Correct?"),
        model_call(
            "record_income_entry",
            {
                "member_id": "person-1",
                "category": "Employment",
                "amount": 900,
                "period": "Monthly",
            },
            "known",
        ),
        model_call("finish_income_member", arguments, "complete"),
        spoken("Your employment is $900 and Casey receives $500. Is that correct?"),
        model_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            draft = await session.send_user_turn(
                "I now receive $900 monthly employment."
                + (
                    " That is all my finances; replace my refusal."
                    if complete
                    else " Other details are still private."
                )
            )
            assert "income" not in draft.state
            turn = await session.send_user_turn("Yes.")
    income = turn.state["income"]
    assert income["monthly_amount"] == 1400
    if complete:
        assert income["is_eligible"] is True
        assert not income.get("requires_review")
        assert not income.get("unprovided_details")
        assert "Income Not Provided" not in income["listing"]["Avery Example"]
        schema = next(
            t["function"]
            for t in requests[0]["tools"]
            if t["function"]["name"] == "finish_income_member"
        )
        assert (
            schema["parameters"]["properties"]["finances_now_complete"]["type"]
            == "boolean"
        )
    else:
        assert income["requires_review"] is True
        assert income["unprovided_details"] == [
            {"person_id": "person-1", "income_status": "declined"}
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["unknown-source", "no-known-source", "string-boolean", "null-boolean"]
)
async def test_complete_finances_rejects_unresolved_sources_or_invalid_boolean_without_mutation(
    failure,
):
    unavailable = [{"person_id": "person-1", "income_status": "declined"}]
    entries = [entry("person-1"), entry("person-2", "Employment", 500)]
    if failure != "no-known-source":
        entries.append(entry("person-1", "Employment", 900))
    if failure == "unknown-source":
        unavailable.append({"person_id": "person-1", "source": "Child Support"})
    state = summary_state(entries, unavailable)
    expected_draft = copy.deepcopy(state["_llm_income"])
    arguments = {
        "member_id": "person-1",
        "no_income": False,
        "finances_now_complete": True,
    }
    if failure == "string-boolean":
        arguments["finances_now_complete"] = "true"
    if failure == "null-boolean":
        arguments["finances_now_complete"] = None
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Some financial information is still unavailable. Correct?"),
        model_call("finish_income_member", arguments, "invalid-completion"),
        spoken("The unresolved financial information still requires review."),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            turn = await session.send_user_turn(
                "Other information is still unavailable."
            )
    assert turn.state["_llm_income"] == expected_draft
    assert "income" not in turn.state
    results = [
        json.loads(m["content"])
        for m in requests[-1]["messages"]
        if m["role"] == "tool"
    ]
    assert results[-1]["status"] == "error"
