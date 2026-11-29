"""Unavailable-income coverage at the actual HTTP/tool-dispatch/text seam."""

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


def household_state():
    registry = PeopleRegistry()
    registry.register_caller(first="Avery", last="Example")
    registry.register_household_member(
        name="", relationship="adult", name_status="declined"
    )
    return {
        "people": registry.to_state(),
        "household_members": {"members": registry.to_household_members()},
        "household_composition": {"number_of_adults": 2, "number_of_children": 0},
    }


@pytest.mark.asyncio
async def test_income_asks_about_unnamed_adult_after_caller_finishes():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income or benefits do you receive?"),
        model_call(
            "record_income_entry",
            {
                "member_id": "person-1",
                "category": "Employment",
                "amount": 1200,
                "period": "Monthly",
            },
            "entry",
        ),
        model_call(
            "finish_income_member",
            {"member_id": "person-1", "no_income": False},
            "done",
        ),
        spoken("What income or benefits does the other adult receive?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_income()) as session:
            session.flow_manager.state.update(household_state())
            await session.start()
            turn = await session.send_user_turn(
                "My only income is $1,200 monthly from employment."
            )
    assert turn.state["_llm_income"]["completed_ids"] == ["person-1"]
    assert turn.state["_llm_income"]["phase"] == "collect"
    assert not turn.state["_llm_income"].get("unknown_sources")
    instructions = "\n".join(
        str(message.get("content", "")) for message in requests[-1]["messages"]
    )
    current = instructions.split("Current person: ")[-1].split(". Use 'you'")[0]
    assert json.loads(current)["member_id"] == "person-2"
    assert "name_status" not in json.loads(current)
    assert "have not answered about this person's finances, ask" in instructions


@pytest.mark.asyncio
@pytest.mark.parametrize("income_status", ["unknown", "declined"])
@pytest.mark.parametrize("order", ["known-first", "unavailable-first"])
async def test_whole_member_unavailability_completes_coverage_without_another_finish_call(
    income_status, order
):
    known = [
        model_call(
            "record_income_entry",
            {
                "member_id": "person-1",
                "category": "Employment",
                "amount": 1200,
                "period": "Monthly",
            },
            "known",
        ),
        model_call(
            "finish_income_member",
            {"member_id": "person-1", "no_income": False},
            "known-done",
        ),
    ]
    unavailable = [
        model_call(
            "record_unknown_income",
            {"member_id": "person-2", "income_status": income_status},
            "unavailable",
        )
    ]
    operations = known + unavailable if order == "known-first" else unavailable + known
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income or benefits do you receive?"),
        *operations,
        spoken(
            "You receive $1,200 monthly. The other adult's finances are unavailable and need review. Is that correct?"
        ),
        model_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(household_state())
            await session.start()
            draft = await session.send_user_turn(
                "My only income is $1,200 monthly from employment. The other adult's financial information is unavailable."
            )
            assert set(draft.state["_llm_income"]["completed_ids"]) == {
                "person-1",
                "person-2",
            }
            assert draft.state["_llm_income"]["phase"] == "summary"
            assert "income" not in draft.state
            committed = await session.send_user_turn("Yes.")
    income = committed.state["income"]
    assert income["monthly_amount"] == 1200
    assert income["household_size"] == 2
    assert income["requires_review"] is True
    assert income.get("is_eligible") is None
    assert income["unprovided_details"] == [
        {"person_id": "person-2", "income_status": income_status}
    ]
    assert committed.current_node == "record_assets_receives_benefits"
    recorded_calls = [
        call
        for request in requests
        for message in request["messages"]
        for call in message.get("tool_calls", [])
    ]
    # No synthetic/model-invented finish call was added for the unavailable adult.
    assert not any(
        call["function"]["name"] == "finish_income_member"
        and json.loads(call["function"]["arguments"])["member_id"] == "person-2"
        for call in recorded_calls
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("income_status", [None, "declined"])
async def test_unavailable_amount_for_one_source_does_not_complete_member_coverage(
    income_status,
):
    arguments = {"member_id": "person-2", "source": "Child Support"}
    if income_status is not None:
        arguments["income_status"] = income_status
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income or benefits do you receive?"),
        model_call("record_unknown_income", arguments, "unknown-source"),
        spoken("Is there any other income or benefits to report?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(household_state())
            await session.start()
            turn = await session.send_user_turn(
                "The other adult receives child support but I cannot provide its amount or confirm their other sources."
            )
    assert turn.state["_llm_income"]["completed_ids"] == []
    assert turn.state["_llm_income"]["phase"] == "collect"
    assert "income" not in turn.state
    assert turn.state["_llm_income"]["entries"] == [
        {
            "person_id": "person-2",
            "category": "Income Not Provided",
            "amount": 0,
            "period": "Monthly",
        }
    ]


@pytest.mark.asyncio
async def test_sibling_unavailability_packets_keep_all_results_and_transition_once():
    registry = PeopleRegistry()
    registry.register_caller(first="Avery", last="Example")
    registry.register_household_member(name="Casey", relationship="adult")
    registry.register_household_member(name="Jordan", relationship="adult")
    calls = [
        (
            "record_income_entry",
            {
                "member_id": "person-1",
                "category": "Employment",
                "amount": 1200,
                "period": "Monthly",
            },
            "known",
        ),
        ("finish_income_member", {"member_id": "person-1", "no_income": False}, "done"),
        (
            "record_unknown_income",
            {"member_id": "person-2", "income_status": "declined"},
            "unavailable-2",
        ),
        (
            "record_unknown_income",
            {"member_id": "person-3", "income_status": "unknown"},
            "unavailable-3",
        ),
    ]
    batch = []
    for index, (name, arguments, identity) in enumerate(calls):
        event = model_call(name, arguments, identity)[0]
        event["choices"][0]["delta"]["tool_calls"][0]["index"] = index
        batch.append(event)
    batch.append(chunk(finish_reason="tool_calls"))
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income does your household receive?"),
        batch,
        spoken(
            "Your income is $1,200; Casey declined and Jordan's finances are unknown. Correct?"
        ),
        model_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(
                {
                    "people": registry.to_state(),
                    "household_members": {"members": registry.to_household_members()},
                    "household_composition": {
                        "number_of_adults": 3,
                        "number_of_children": 0,
                    },
                }
            )
            await session.start()
            draft = await session.send_user_turn(
                "My only income is $1,200 employment monthly. Casey declines to disclose finances and Jordan's are unknown."
            )
            assert draft.state["_llm_income"]["phase"] == "summary"
            committed = await session.send_user_turn("Yes.")
    assert committed.error is None
    assert committed.state["income"]["monthly_amount"] == 1200
    assert committed.state["income"]["household_size"] == 3
    assert committed.state["income"]["unprovided_details"] == [
        {"person_id": "person-2", "income_status": "declined"},
        {"person_id": "person-3", "income_status": "unknown"},
    ]
    assert len(requests) == 5
    assert {
        message["tool_call_id"]
        for message in requests[2]["messages"]
        if message["role"] == "tool"
    } == {"known", "done", "unavailable-2", "unavailable-3"}


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["correct_income_entry", "record_income_entry"])
async def test_income_tools_reject_zero_for_unavailable_source_and_recover(tool_name):
    registry = PeopleRegistry()
    caller = registry.register_caller(first="Avery", last="Example")
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("To summarize, your employment amount is unknown. Is that correct?"),
        model_call(
            tool_name,
            {
                "member_id": caller.id,
                "category": "Employment",
                "amount": 0,
                "period": "Monthly",
            },
            "bad-zero",
        ),
        model_call(
            "record_unknown_income",
            {
                "member_id": caller.id,
                "source": "Employment",
                "income_status": "declined",
            },
            "declined",
        ),
        spoken(
            "To summarize, you declined to share your employment amount. Is that correct?"
        ),
        model_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you personally receive Medicaid, SSI, or TANF?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(
                {
                    "people": registry.to_state(),
                    "household_members": {"members": registry.to_household_members()},
                    "household_composition": {
                        "number_of_adults": 1,
                        "number_of_children": 0,
                    },
                    "_llm_income": {
                        "recipient_ids": [caller.id],
                        "entries": [
                            {
                                "person_id": caller.id,
                                "category": "Income Not Provided",
                                "amount": 0,
                                "period": "Monthly",
                            }
                        ],
                        "no_income_ids": [],
                        "current_recipient_index": 0,
                        "essential_expenses": "",
                        "completed_ids": [caller.id],
                        "phase": "summary",
                        "unknown_sources": [
                            {
                                "person_id": caller.id,
                                "source": "Employment",
                                "income_status": "unknown",
                            }
                        ],
                    },
                }
            )
            await session.start()
            updated = await session.send_user_turn(
                "Please correct the reason: I decline to disclose the employment amount."
            )
            assert updated.state["_llm_income"]["phase"] == "summary"
            assert updated.state["_llm_income"]["unknown_sources"] == [
                {
                    "person_id": caller.id,
                    "source": "Employment",
                    "income_status": "declined",
                }
            ]
            committed = await session.send_user_turn("Yes, that is correct.")
    tool_results = [
        json.loads(message["content"])
        for request in requests
        for message in request["messages"]
        if message["role"] == "tool" and message.get("tool_call_id") == "bad-zero"
    ]
    assert tool_results
    assert tool_results[0]["status"] == "error"
    assert tool_results[0]["code"] == "zero_amount_for_unavailable_source"
    assert committed.current_node == "record_assets_receives_benefits"
    assert committed.state["income"]["requires_review"] is True
    assert committed.state["income"]["unprovided_details"] == [
        {
            "person_id": caller.id,
            "source": "Employment",
            "income_status": "declined",
        }
    ]
