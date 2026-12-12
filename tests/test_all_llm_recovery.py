"""Recovery through the real HTTP, tool-dispatch and text-pipeline seams."""

import json

import httpx
import pytest

from intake_bot.bot import AllLLMService
from intake_bot.nodes.nodes import (
    node_record_address,
    node_record_household_members,
    node_record_income,
)
from intake_bot.people import PeopleRegistry
from intake_bot.testing.text_pipeline import TextSession
from tests.fixtures.tool_stream import chunk, replay_client, tool


def spoken(text):
    return [chunk({"content": text}), chunk(finish_reason="stop")]


def native_call(name, arguments, identity):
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


@pytest.mark.asyncio
@pytest.mark.parametrize("name_status", ["unknown", "declined"])
async def test_unnamed_adult_remains_in_confirmed_household_without_a_fabricated_name(
    name_status,
):
    registry = PeopleRegistry()
    registry.register_caller(first="Avery", last="Example")
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What is the other adult's name?"),
        native_call(
            "record_unnamed_household_member",
            {"member_number": 2, "relationship": "adult", "name_status": name_status},
            "unnamed",
        ),
        spoken(
            "Your household has you and one adult whose name is not provided. Is that right?"
        ),
        native_call(
            "propose_household_counts",
            {"number_of_other_adults": 1, "number_of_children": 0},
            "unchanged-counts",
        ),
        native_call("confirm_household_members", {"confirmed": True}, "confirm"),
        spoken("What income do you receive?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_household_members(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(
                {
                    "people": registry.to_state(),
                    "names": {
                        "names": [
                            {"first": "Avery", "last": "Example", "type": "Legal Name"}
                        ]
                    },
                    "household_composition": {
                        "number_of_adults": 2,
                        "number_of_children": 0,
                    },
                }
            )
            await session.start()
            await session.send_user_turn("I cannot provide the other adult's name.")
            turn = await session.send_user_turn("Yes, that is correct.")
    assert turn.current_node == "record_income"
    assert turn.state["household_composition"] == {
        "number_of_adults": 2,
        "number_of_children": 0,
    }
    member = turn.state["household_members"]["members"][1]
    assert member["name"] == ""
    assert member["name_status"] == name_status
    assert member["member_id"] == "person-2"
    person = PeopleRegistry.from_state(turn.state).household_member_records()[1]
    assert person.full_name == ""
    assert person.id == "person-2"
    assert turn.state["household_identity_review"] == [
        {"member_id": "person-2", "name_status": name_status, "relationship": "adult"}
    ]
    assert "record_unnamed_household_member" in {
        t["function"]["name"] for t in requests[0]["tools"]
    }
    assert "Avery Example" in json.dumps(requests[0]["messages"])
    assert "number_of_adults" in json.dumps(requests[0]["messages"])
    assert "The household roster now covers the confirmed counts." in json.dumps(
        requests[2]["messages"]
    )


@pytest.mark.asyncio
async def test_unnamed_member_retry_and_later_name_keep_the_same_identity():
    registry = PeopleRegistry()
    registry.register_caller(first="Avery", last="Example")
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    unnamed = {"member_number": 2, "relationship": "adult", "name_status": "unknown"}
    async with replay_client(
        spoken("Who else lives with you?"),
        native_call("record_unnamed_household_member", unnamed, "first"),
        native_call("record_unnamed_household_member", unnamed, "retry"),
        spoken("You and one unnamed adult. Is that right?"),
        native_call(
            "correct_household_member",
            {"member_number": 2, "name": "Casey Example", "remove": False},
            "identify",
        ),
        spoken("You and Casey Example. Is that correct?"),
        native_call("confirm_household_members", {"confirmed": True}, "confirm"),
        spoken("What income do you receive?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_household_members(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(
                {
                    "people": registry.to_state(),
                    "names": {
                        "names": [
                            {"first": "Avery", "last": "Example", "type": "Legal Name"}
                        ]
                    },
                    "household_composition": {
                        "number_of_adults": 2,
                        "number_of_children": 0,
                    },
                }
            )
            await session.start()
            await session.send_user_turn("I don't know the other adult's name.")
            await session.send_user_turn("Actually their name is Casey Example.")
            turn = await session.send_user_turn("Yes.")
    assert turn.current_node == "record_income"
    people = PeopleRegistry.from_state(turn.state).household_member_records()
    assert [(p.id, p.full_name) for p in people] == [
        ("person-1", "Avery Example"),
        ("person-2", "Casey Example"),
    ]
    assert "household_identity_review" not in turn.state


@pytest.mark.asyncio
async def test_unknown_income_for_unnamed_member_preserves_household_size_and_requires_review():
    registry = PeopleRegistry()
    caller = registry.register_caller(first="Avery", last="Example")
    unnamed = registry.register_household_member(
        name="", relationship="adult", name_status="declined"
    )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income do you and the other adult receive?"),
        native_call(
            "record_income_entry",
            {
                "member_id": caller.id,
                "category": "Employment",
                "amount": 1200,
                "period": "Monthly",
            },
            "caller-income",
        ),
        native_call(
            "finish_income_member",
            {"member_id": caller.id, "no_income": False},
            "caller-done",
        ),
        native_call(
            "record_unknown_income",
            {"member_id": unnamed.id, "income_status": "declined"},
            "unknown-income",
        ),
        native_call(
            "finish_income_member",
            {"member_id": unnamed.id, "no_income": False},
            "unnamed-done",
        ),
        spoken(
            "Your employment is $1,200 monthly. The other adult's income is unknown and needs review. Correct?"
        ),
        native_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(
                {
                    "people": registry.to_state(),
                    "household_members": {"members": registry.to_household_members()},
                    "household_composition": {
                        "number_of_adults": 2,
                        "number_of_children": 0,
                    },
                }
            )
            await session.start()
            await session.send_user_turn(
                "I earn $1,200 monthly. I cannot provide the other adult's income."
            )
            turn = await session.send_user_turn("Yes.")
    assert turn.current_node == "record_assets_receives_benefits"
    assert turn.state["income"]["household_size"] == 2
    assert turn.state["income"]["monthly_amount"] == 1200
    assert turn.state["income"].get("is_eligible") is None
    assert turn.state["income"]["requires_review"] is True
    assert turn.state["income"]["unprovided_details"] == [
        {"person_id": unnamed.id, "income_status": "declined"}
    ]
    assert turn.state["income"]["listing"]["Unnamed household member (person-2)"] == {
        "Income Not Provided": {"amount": 0, "period": "Monthly"}
    }


@pytest.mark.asyncio
async def test_vague_income_correction_cannot_delete_source_and_amount_update_is_atomic():
    registry = PeopleRegistry()
    caller = registry.register_caller(first="Avery", last="Example")
    draft = {
        "recipient_ids": [caller.id],
        "entries": [
            {
                "person_id": caller.id,
                "category": "Employment",
                "amount": 1200,
                "period": "Monthly",
            }
        ],
        "no_income_ids": [],
        "current_recipient_index": 0,
        "essential_expenses": "",
        "completed_ids": [caller.id],
        "phase": "summary",
    }
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("You earn $1,200 monthly. Is that right?"),
        native_call(
            "remove_income_entry",
            {"member_id": caller.id, "category": "Employment"},
            "bad-removal",
        ),
        native_call("confirm_income_summary", {"confirmed": False}, "clarify"),
        spoken("What is the correct amount?"),
        native_call(
            "correct_income_entry",
            {
                "member_id": caller.id,
                "category": "Employment",
                "amount": 950,
                "period": "Monthly",
            },
            "replace",
        ),
        spoken("Your employment income is $950 monthly. Is that correct?"),
        native_call("confirm_income_summary", {"confirmed": True}, "confirm"),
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
                        "number_of_adults": 1,
                        "number_of_children": 0,
                    },
                    "_llm_income": draft,
                }
            )
            await session.start()
            clarification = await session.send_user_turn(
                "No, the amount needs to change."
            )
            assert clarification.state["_llm_income"]["entries"][0]["amount"] == 1200
            corrected = await session.send_user_turn(
                "My employment income is $950 monthly, not $1,200."
            )
            assert "income" not in corrected.state
            turn = await session.send_user_turn("Yes.")
    assert corrected.state["_llm_income"]["completed_ids"] == [caller.id]
    assert corrected.state["_llm_income"]["phase"] == "summary"
    assert turn.state["income"]["monthly_amount"] == 950
    assert turn.current_node == "record_assets_receives_benefits"
    summary_tools = {t["function"]["name"] for t in requests[0]["tools"]}
    assert "correct_income_entry" in summary_tools
    assert "remove_income_entry" not in summary_tools


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["empty", "length", "invalid_json", "read_error", "mixed_markup"]
)
async def test_income_response_failure_retries_original_facts_without_emitting_bad_prose(
    failure,
):
    registry = PeopleRegistry()
    caller = registry.register_caller(first="Avery", last="Example")
    if failure == "empty":
        failed = [chunk(finish_reason="stop")]
    elif failure == "length":
        failed = [
            chunk({"content": "I recorded $9999 and completed your"}),
            chunk(finish_reason="length"),
        ]
    elif failure == "mixed_markup":
        arguments = {
            "member_id": caller.id,
            "category": "Employment",
            "amount": 9999,
            "period": "Monthly",
        }
        markup = (
            "<tool_call>"
            + json.dumps({"name": "record_income_entry", "arguments": arguments})
            + "</tool_call>"
        )
        failed = [chunk({"content": markup})] + native_call(
            "record_income_entry", arguments, "bad-duplicate"
        )
    elif failure == "invalid_json":
        failed = [
            chunk(
                {
                    "tool_calls": [
                        tool(
                            0,
                            id="broken",
                            name="record_income_entry",
                            arguments="{broken",
                        )
                    ]
                }
            ),
            chunk(finish_reason="tool_calls"),
        ]
    else:

        class BrokenStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                raise httpx.ReadError("synthetic connection reset")
                yield b""  # pragma: no cover

        failed = BrokenStream()
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        failed,
        native_call(
            "record_income_entry",
            {
                "member_id": caller.id,
                "category": "Employment",
                "amount": 1200,
                "period": "Monthly",
            },
            "valid",
        ),
        spoken("Do you receive any other income or benefits?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm,
            initial_node={**node_record_income(), "respond_immediately": False},
            flush_timeout_secs=1,
        ) as session:
            session.flow_manager.state.update(
                {
                    "people": registry.to_state(),
                    "household_members": {"members": registry.to_household_members()},
                    "household_composition": {
                        "number_of_adults": 1,
                        "number_of_children": 0,
                    },
                }
            )
            await session.start()
            turn = await session.send_user_turn("My job pays $1,200 monthly.")
    assert turn.assistant_text == ("Do you receive any other income or benefits?",)
    assert turn.error is None
    assert turn.state["_llm_income"]["entries"] == [
        {
            "person_id": caller.id,
            "category": "Employment",
            "amount": 1200,
            "period": "Monthly",
        }
    ]
    assert len(requests) == 3
    assert requests[0]["messages"] == requests[1]["messages"]


@pytest.mark.asyncio
@pytest.mark.parametrize("first_attempt", ["empty", "truncated"])
async def test_income_response_retry_exhaustion_is_an_explicit_spanish_error_not_completion(
    first_attempt,
):
    registry = PeopleRegistry()
    registry.register_caller(first="Avery", last="Example")
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    empty = [chunk(finish_reason="stop")]
    partial = "Esta respuesta no terminó" if first_attempt == "truncated" else ""
    first = (
        [chunk({"content": partial}), chunk(finish_reason="length")]
        if partial
        else empty
    )
    async with replay_client(
        first, empty, spoken("¿Qué ingresos o beneficios recibe?")
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm,
            initial_node={**node_record_income(), "respond_immediately": False},
            flush_timeout_secs=1,
        ) as session:
            session.flow_manager.state.update(
                {
                    "language": {"language": "Spanish"},
                    "people": registry.to_state(),
                    "household_members": {"members": registry.to_household_members()},
                    "household_composition": {
                        "number_of_adults": 1,
                        "number_of_children": 0,
                    },
                }
            )
            await session.start()
            failed = await session.send_user_turn(
                "Recibo 1,200 dólares al mes de mi trabajo."
            )
            assert failed.error is not None
            assert len(requests) == 2
            assert "problema técnico" in "".join(failed.assistant_text)
            assert "Sorry" not in "".join(failed.assistant_text)
            assert "income" not in failed.state
            assert not session.finished
            assert session.uncommitted_assistant_text == partial
            assert not partial or partial not in "".join(failed.assistant_text)
            recovered = await session.send_user_turn("¿Podemos continuar?")
            assert session.uncommitted_assistant_text == ""
    assert recovered.error is None
    assert recovered.assistant_text == ("¿Qué ingresos o beneficios recibe?",)


@pytest.mark.asyncio
async def test_income_cannot_be_committed_with_unfinished_members():
    registry = PeopleRegistry()
    caller = registry.register_caller(first="Avery", last="Example")
    draft = {
        "recipient_ids": [caller.id],
        "entries": [
            {
                "person_id": caller.id,
                "category": "Employment",
                "amount": 1200,
                "period": "Monthly",
            }
        ],
        "no_income_ids": [],
        "current_recipient_index": 0,
        "essential_expenses": "",
        "completed_ids": [],
        "phase": "summary",
    }
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Is this correct?"),
        native_call("confirm_income_summary", {"confirmed": True}, "premature"),
        spoken("I still need to finish the income information."),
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
                    "_llm_income": draft,
                }
            )
            await session.start()
            turn = await session.send_user_turn("Yes.")
    assert "income" not in turn.state
    assert turn.current_node == "record_income"
    results = [
        json.loads(m["content"])
        for m in requests[-1]["messages"]
        if m["role"] == "tool"
    ]
    assert results[-1]["code"] == "incomplete_income"
    assert "recovery" in results[-1]


@pytest.mark.asyncio
async def test_unknown_amount_is_not_collapsed_to_zero_income_when_another_source_is_zero():
    registry = PeopleRegistry()
    caller = registry.register_caller(first="Avery", last="Example")
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income do you receive?"),
        native_call(
            "record_income_entry",
            {
                "member_id": caller.id,
                "category": "Employment",
                "amount": 0,
                "period": "Monthly",
            },
            "zero",
        ),
        native_call(
            "record_unknown_income",
            {"member_id": caller.id, "source": "Child Support"},
            "unknown",
        ),
        native_call(
            "finish_income_member",
            {"member_id": caller.id, "no_income": False},
            "finish",
        ),
        spoken("Your employment is zero and child support amount is unknown. Correct?"),
        native_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, _):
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
                }
            )
            await session.start()
            await session.send_user_turn(
                "My employment income is zero and I cannot provide my child support amount. That is all."
            )
            turn = await session.send_user_turn("Yes.")
    income = turn.state["income"]
    assert income.get("is_eligible") is None
    assert income["requires_review"] is True
    assert "Income Not Provided" in income["listing"]["Avery Example"]
    assert "No Household Income" not in income["listing"]["Avery Example"]


@pytest.mark.asyncio
async def test_unresolved_information_ending_does_not_claim_completed_eligibility():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    address = {
        "street": "123 Example Street",
        "city": "Amelia",
        "state": "VA",
        "zip": "23002",
        "county": "Amelia",
    }
    async with replay_client(
        spoken("What is your mailing address?"),
        native_call("propose_address", address, "propose-address"),
        native_call(
            "record_address",
            {**address, "caller_quote": "Yes, that address is correct."},
            "address",
        ),
        native_call(
            "record_safe_call",
            {"answer": "no_contact", "caller_quote": "No contact at all."},
            "safety",
        ),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_address(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state["income"] = {
                "requires_review": True,
                "monthly_amount": 1200,
            }
            await session.start()
            await session.send_user_turn(
                "123 Example Street, Amelia, VA 23002, Amelia County."
            )
            turn = await session.send_user_turn("Yes, that address is correct.")
            assert turn.current_node == "record_safe_call"
            turn = await session.send_user_turn("No contact at all.")
            assert session.finished
    ending = " ".join(turn.assistant_text).lower()
    assert "needs review" in ending
    assert "not an eligibility decision" in ending
    assert "your intake is complete" not in ending


@pytest.mark.asyncio
async def test_later_known_amount_resolves_only_its_reported_unknown_source():
    registry = PeopleRegistry()
    caller = registry.register_caller(first="Avery", last="Example")
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income do you receive?"),
        native_call(
            "record_unknown_income",
            {"member_id": caller.id, "source": "Child Support"},
            "unknown",
        ),
        native_call(
            "finish_income_member",
            {"member_id": caller.id, "no_income": False},
            "finish",
        ),
        spoken("Your child support amount is unknown. Correct?"),
        native_call(
            "correct_income_entry",
            {
                "member_id": caller.id,
                "category": "Child Support",
                "amount": 950,
                "period": "Monthly",
            },
            "known",
        ),
        spoken("Your child support is $950 monthly. Is that right?"),
        native_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, _):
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
                }
            )
            await session.start()
            await session.send_user_turn(
                "I get child support but cannot provide its amount. That is my only source."
            )
            await session.send_user_turn("Actually, the child support is $950 monthly.")
            turn = await session.send_user_turn("Yes.")
    assert turn.state["income"]["listing"] == {
        "Avery Example": {"Child Support": {"amount": 950, "period": "Monthly"}}
    }
    assert turn.state["income"]["is_eligible"] is True
    assert not turn.state["income"].get("requires_review")
    assert "unprovided_details" not in turn.state["income"]


@pytest.mark.asyncio
async def test_income_correction_to_zero_requires_essential_expenses_before_commit():
    registry = PeopleRegistry()
    caller = registry.register_caller(first="Avery", last="Example")
    draft = {
        "recipient_ids": [caller.id],
        "entries": [
            {
                "person_id": caller.id,
                "category": "Employment",
                "amount": 1200,
                "period": "Monthly",
            }
        ],
        "no_income_ids": [],
        "current_recipient_index": 0,
        "essential_expenses": "",
        "completed_ids": [caller.id],
        "phase": "summary",
    }
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Your employment is $1,200 monthly. Correct?"),
        native_call(
            "correct_income_entry",
            {
                "member_id": caller.id,
                "category": "Employment",
                "amount": 0,
                "period": "Monthly",
            },
            "zero",
        ),
        spoken("How are essential expenses paid?"),
        native_call(
            "record_essential_expenses",
            {"explanation": "My family pays my bills."},
            "expenses",
        ),
        spoken("You have no income and your family pays your bills. Correct?"),
        native_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, _):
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
                    "_llm_income": draft,
                }
            )
            await session.start()
            corrected = await session.send_user_turn(
                "My employment income is actually zero. I have no other income."
            )
            assert "income" not in corrected.state
            await session.send_user_turn("My family pays my bills.")
            turn = await session.send_user_turn("Yes.")
    assert turn.state["income"]["monthly_amount"] == 0
    assert turn.state["income"]["essential_expenses"] == "My family pays my bills."


@pytest.mark.asyncio
@pytest.mark.parametrize("member_ids", [["person-999"], ["person-2", "person-2"]])
async def test_household_rejects_foreign_or_duplicate_unnamed_identities_without_repairing_them(
    member_ids,
):
    registry = PeopleRegistry()
    registry.register_caller(first="Avery", last="Example")
    if "person-2" in member_ids:
        registry.register_household_member(
            name="", relationship="adult", name_status="unknown"
        )
    draft = [{"name": "Avery Example", "relationship": "self", "is_caller": True}] + [
        {
            "name": "",
            "relationship": "adult",
            "is_caller": False,
            "name_status": "unknown",
            "member_id": member_id,
        }
        for member_id in member_ids
    ]
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Is this roster correct?"),
        native_call("confirm_household_members", {"confirmed": True}, "confirm"),
        spoken("I need to clarify the roster."),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_household_members(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(
                {
                    "people": registry.to_state(),
                    "names": {
                        "names": [
                            {"first": "Avery", "last": "Example", "type": "Legal Name"}
                        ]
                    },
                    "_llm_household": draft,
                    "household_composition": {
                        "number_of_adults": len(draft),
                        "number_of_children": 0,
                    },
                }
            )
            await session.start()
            turn = await session.send_user_turn("Yes.")
    assert "household_members" not in turn.state
    assert turn.current_node == "record_household_members"
    assert len(PeopleRegistry.from_state(turn.state).records()) == len(
        registry.records()
    )
    assert any(
        '"status": "error"' in m.get("content", "")
        for m in requests[-1]["messages"]
        if m["role"] == "tool"
    )


@pytest.mark.asyncio
async def test_json_markup_recovery_does_not_coerce_string_income_amounts():
    registry = PeopleRegistry()
    caller = registry.register_caller(first="Avery", last="Example")
    payload = {
        "name": "record_income_entry",
        "arguments": {
            "member_id": caller.id,
            "category": "Employment",
            "amount": "1200",
            "period": "Monthly",
        },
    }
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("<tool_call>" + json.dumps(payload) + "</tool_call>"),
        spoken("I need to correct the argument format."),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm,
            initial_node={**node_record_income(), "respond_immediately": False},
            flush_timeout_secs=1,
        ) as session:
            session.flow_manager.state.update(
                {
                    "people": registry.to_state(),
                    "household_members": {"members": registry.to_household_members()},
                    "household_composition": {
                        "number_of_adults": 1,
                        "number_of_children": 0,
                    },
                }
            )
            await session.start()
            turn = await session.send_user_turn("I earn $1,200 monthly from my job.")
    assert turn.state["_llm_income"]["entries"] == []
    assert any(
        '"status": "error"' in m.get("content", "")
        for m in requests[-1]["messages"]
        if m["role"] == "tool"
    )


def income_correction_state(registry, entries, unavailable, *, adults=1):
    ids = [person.id for person in registry.household_member_records()]
    return {
        "people": registry.to_state(),
        "household_members": {"members": registry.to_household_members()},
        "household_composition": {"number_of_adults": adults, "number_of_children": 0},
        "_llm_income": {
            "recipient_ids": ids,
            "entries": entries,
            "unknown_sources": unavailable,
            "no_income_ids": [],
            "current_recipient_index": 0,
            "essential_expenses": "",
            "completed_ids": ids,
            "phase": "correction",
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("other_unavailable_source", [False, True])
async def test_retracting_exact_unknown_source_preserves_other_unavailable_sources(
    other_unavailable_source,
):
    registry = PeopleRegistry()
    caller = registry.register_caller(first="Avery", last="Example")
    unavailable = [{"person_id": caller.id, "source": "Child Support"}]
    if other_unavailable_source:
        unavailable.append({"person_id": caller.id, "source": "Spousal Support"})
    state = income_correction_state(
        registry,
        [
            {
                "person_id": caller.id,
                "category": "Employment",
                "amount": 1200,
                "period": "Monthly",
            },
            {
                "person_id": caller.id,
                "category": "Income Not Provided",
                "amount": 0,
                "period": "Monthly",
            },
        ],
        unavailable,
    )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What needs to change?"),
        native_call(
            "remove_income_entry",
            {
                "member_id": caller.id,
                "category": "Child Support",
                "source_no_longer_received": True,
            },
            "remove",
        ),
        spoken(
            "Your employment is $1,200 and the remaining information is unchanged. Correct?"
        ),
        native_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            await session.send_user_turn(
                "I do not receive child support. Remove that source, not my employment."
            )
            turn = await session.send_user_turn("Yes.")
    income = turn.state["income"]
    assert income["monthly_amount"] == 1200
    if other_unavailable_source:
        assert income["unprovided_details"] == [
            {"person_id": caller.id, "source": "Spousal Support"}
        ]
        assert income["requires_review"] is True
        assert "Income Not Provided" in income["listing"]["Avery Example"]
    else:
        assert income["listing"] == {
            "Avery Example": {"Employment": {"amount": 1200, "period": "Monthly"}}
        }
        assert not income.get("requires_review")
        assert "unprovided_details" not in income


@pytest.mark.asyncio
async def test_source_removal_leaving_zero_income_enters_expense_followup():
    registry = PeopleRegistry()
    caller = registry.register_caller(first="Avery", last="Example")
    state = income_correction_state(
        registry,
        [
            {
                "person_id": caller.id,
                "category": "Employment",
                "amount": 1200,
                "period": "Monthly",
            },
            {
                "person_id": caller.id,
                "category": "Child Support",
                "amount": 0,
                "period": "Monthly",
            },
        ],
        [],
    )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What needs to change?"),
        native_call(
            "remove_income_entry",
            {
                "member_id": caller.id,
                "category": "Employment",
                "source_no_longer_received": True,
            },
            "remove",
        ),
        spoken("How are essential expenses paid?"),
        native_call(
            "record_essential_expenses", {"explanation": "My family helps."}, "expenses"
        ),
        spoken("No income and your family helps. Correct?"),
        native_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            removed = await session.send_user_turn(
                "I no longer receive employment income. The child support amount remains zero."
            )
            assert removed.state["_llm_income"]["phase"] == "expenses"
            await session.send_user_turn("My family helps.")
            turn = await session.send_user_turn("Yes.")
    assert turn.state["income"]["essential_expenses"] == "My family helps."
    assert turn.state["income"]["monthly_amount"] == 0


@pytest.mark.asyncio
async def test_no_income_correction_clears_only_that_members_unavailable_metadata():
    registry = PeopleRegistry()
    caller = registry.register_caller(first="Avery", last="Example")
    other = registry.register_household_member(
        name="Casey Example", relationship="adult"
    )
    state = income_correction_state(
        registry,
        [
            {
                "person_id": caller.id,
                "category": "Income Not Provided",
                "amount": 0,
                "period": "Monthly",
            },
            {
                "person_id": other.id,
                "category": "Income Not Provided",
                "amount": 0,
                "period": "Monthly",
            },
        ],
        [
            {"person_id": caller.id, "source": "Child Support"},
            {"person_id": other.id, "income_status": "declined"},
        ],
        adults=2,
    )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What needs to change?"),
        native_call(
            "finish_income_member", {"member_id": caller.id, "no_income": True}, "none"
        ),
        spoken("You have no income, and Casey's information is declined. Correct?"),
        native_call("confirm_income_summary", {"confirmed": True}, "confirm"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            await session.send_user_turn(
                "Actually I have no income at all. Casey still declines financial information."
            )
            turn = await session.send_user_turn("Yes.")
    assert turn.state["income"]["unprovided_details"] == [
        {"person_id": other.id, "income_status": "declined"}
    ]
    assert turn.state["income"]["requires_review"] is True
