"""Confirmed household corrections through HTTP/SSE, Pipecat and Flow/text."""

import copy
import json

import pytest

from intake_bot.bot import AllLLMService
from intake_bot.nodes.nodes import node_record_income
from intake_bot.people import PeopleRegistry
from intake_bot.testing.text_pipeline import TextSession
from tests.fixtures.tool_stream import replay_client
from tests.test_all_llm_income_transitions import (
    entry,
    model_call,
    spoken,
    summary_state,
)


@pytest.mark.asyncio
async def test_removing_member_reconfirms_household_then_income_without_early_mutation():
    state = summary_state(
        [entry("person-1", "Employment", 1000), entry("person-2", "Employment", 500)],
        [],
    )
    original = copy.deepcopy(state)
    correction = "Casey moved out and is no longer in my financial household. Only I remain, with $1,000 monthly employment, no other income or benefits, and no children."
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("You receive $1,000 and Casey receives $500 monthly. Correct?"),
        model_call("review_household", {"correction": correction}, "review"),
        model_call(
            "correct_household_member", {"old_name": "Casey", "remove": True}, "remove"
        ),
        model_call(
            "propose_household_counts",
            {"number_of_other_adults": 0, "number_of_children": 0},
            "counts",
        ),
        spoken(
            "Your financial household is only you, one adult and no children. Correct?"
        ),
        model_call(
            "confirm_household_composition", {"confirmed": True}, "confirm-household"
        ),
        spoken("Your only income is $1,000 monthly employment. Correct?"),
        model_call("confirm_income_summary", {"confirmed": True}, "confirm-income"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            assert "review_household" in {
                t["function"]["name"] for t in requests[0]["tools"]
            }
            proposed = await session.send_user_turn(correction)
            assert proposed.current_node == "confirm_household_composition"
            for key in ("people", "household_members", "household_composition"):
                assert proposed.state[key] == original[key]
            assert (
                proposed.state["_llm_income"]["entries"]
                == original["_llm_income"]["entries"]
            )
            assert "income" not in proposed.state
            household = await session.send_user_turn(
                "Yes, that household correction is correct."
            )
            assert household.current_node == "record_income"
            assert "income" not in household.state
            assert household.state["household_composition"] == {
                "number_of_adults": 1,
                "number_of_children": 0,
            }
            assert household.state["_llm_income"]["recipient_ids"] == ["person-1"]
            assert household.state["_llm_income"]["entries"] == [
                entry("person-1", "Employment", 1000)
            ]
            turn = await session.send_user_turn("Yes, that income summary is correct.")
    assert turn.current_node == "record_assets_receives_benefits"
    assert turn.state["income"]["household_size"] == 1
    assert turn.state["income"]["monthly_amount"] == 1000
    assert turn.state["income"]["listing"] == {
        "Avery Example": {"Employment": {"amount": 1000, "period": "Monthly"}}
    }
    registry = PeopleRegistry.from_state(turn.state)
    assert [p.id for p in registry.household_member_records()] == ["person-1"]
    assert registry.record_by_id("person-2") is not None


def caller_only_state():
    state = summary_state([entry("person-1", "Employment", 1000)], [])
    state["people"]["people"] = state["people"]["people"][:1]
    state["household_members"]["members"] = state["household_members"]["members"][:1]
    state["household_composition"]["number_of_adults"] = 1
    state["_llm_income"]["recipient_ids"] = ["person-1"]
    state["_llm_income"]["completed_ids"] = ["person-1"]
    return state


@pytest.mark.asyncio
async def test_household_review_preserves_caller_turn_instead_of_model_excerpt():
    correction = (
        "No, I left my daughter Robin out of the financial household. "
        "Robin is 10 years old and receives no income or benefits."
    )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Here is your income summary. Is this correct?"),
        model_call(
            "review_household", {"correction": correction.split(". ")[1]}, "review"
        ),
        spoken("Let me review your household."),
    ) as (api, requests):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_income()) as session:
            session.flow_manager.state.update(caller_only_state())
            await session.start()
            turn = await session.send_user_turn(correction)
            assert turn.state["_llm_household_review"]["correction"] == correction
        assert correction in json.dumps(requests[-1]["messages"])


@pytest.mark.asyncio
async def test_final_household_correction_reaches_review_without_publishing_roster():
    correction = "My sister moved in. She earns $400 weekly."
    state = caller_only_state()
    state["income"] = {"monthly_amount": 1000}
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Here is your income summary. Is this correct?"),
        model_call("review_household", {}, "review"),
    ) as (api, _):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_income()) as session:
            session.flow_manager.state.update(state)
            await session.start()
            turn = await session.send_user_turn(f"{correction} Please hang up.")
            assert session.finished
            assert turn.current_node == "caller_ended_conversation"
            assert turn.state["_llm_household_review"]["correction"] == correction
            assert turn.state["caller_unconfirmed_answer"]["reply"] == correction
            assert turn.state["household_members"] == state["household_members"]
            assert turn.state["income"] == state["income"]


async def corrected_household(
    state,
    edits,
    resumed,
    *,
    confirm_tool="confirm_household_composition",
    correction="Correct the financial household.",
):
    original = copy.deepcopy(state)
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Here is your income summary. Is this correct?"),
        model_call("review_household", {"correction": correction}, "review"),
        *edits,
        spoken("Here is the corrected financial household roster and counts. Correct?"),
        model_call(confirm_tool, {"confirmed": True}, "confirm-household"),
        *resumed,
        spoken("Here is the updated income summary. Correct?"),
        model_call("confirm_income_summary", {"confirmed": True}, "confirm-income"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            pending = await session.send_user_turn(correction)
            for key in ("people", "household_members", "household_composition"):
                assert pending.state[key] == original[key]
            assert (
                pending.state["_llm_income"]["entries"]
                == original["_llm_income"]["entries"]
            )
            assert "income" not in pending.state
            household = await session.send_user_turn(
                "Yes, that household correction is correct."
            )
            assert household.current_node == "record_income"
            assert "income" not in household.state
            turn = await session.send_user_turn("Yes, that income summary is correct.")
    return household, turn, requests


@pytest.mark.asyncio
async def test_added_member_income_is_recorded_under_new_id_not_the_caller():
    household, turn, _ = await corrected_household(
        caller_only_state(),
        [
            model_call(
                "record_household_member",
                {"name": "Casey", "relationship": "adult"},
                "add",
            ),
            model_call(
                "propose_household_counts",
                {"number_of_other_adults": 1, "number_of_children": 0},
                "counts",
            ),
        ],
        [
            model_call(
                "record_income_entry",
                {
                    "member_id": "person-2",
                    "category": "Employment",
                    "amount": 500,
                    "period": "Monthly",
                },
                "casey-income",
            ),
            model_call(
                "finish_income_member",
                {"member_id": "person-2", "no_income": False},
                "casey-done",
            ),
        ],
        correction="I left Casey out. Casey is another adult, with $500 monthly employment and no other income or benefits. Mine remains $1,000 monthly. Two adults and no children.",
    )
    assert household.state["_llm_income"]["recipient_ids"] == ["person-1", "person-2"]
    assert turn.state["income"]["household_size"] == 2
    assert turn.state["income"]["monthly_amount"] == 1500
    assert turn.state["income"]["listing"] == {
        "Avery Example": {"Employment": {"amount": 1000, "period": "Monthly"}},
        "Casey": {"Employment": {"amount": 500, "period": "Monthly"}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("unnamed", [False, True])
@pytest.mark.parametrize("finances", ["known", "declined", "none"])
async def test_new_member_identity_privacy_and_financial_privacy_remain_separate(
    unnamed, finances
):
    if unnamed:
        record = model_call(
            "record_unnamed_household_member",
            {"member_number": 2, "relationship": "adult", "name_status": "declined"},
            "unnamed",
        )
        retry = model_call(
            "record_unnamed_household_member",
            {"member_number": 2, "relationship": "adult", "name_status": "declined"},
            "unnamed-retry",
        )
        edits = [record, retry]
    else:
        edits = [
            model_call(
                "record_household_member",
                {"name": "Casey", "relationship": "adult"},
                "named",
            )
        ]
    edits.append(
        model_call(
            "propose_household_counts",
            {"number_of_other_adults": 1, "number_of_children": 0},
            "counts",
        )
    )
    if finances == "known":
        resumed = [
            model_call(
                "record_income_entry",
                {
                    "member_id": "person-2",
                    "category": "Employment",
                    "amount": 500,
                    "period": "Monthly",
                },
                "known",
            ),
            model_call(
                "finish_income_member",
                {"member_id": "person-2", "no_income": False},
                "done",
            ),
        ]
    elif finances == "declined":
        resumed = [
            model_call(
                "record_unknown_income",
                {"member_id": "person-2", "income_status": "declined"},
                "private",
            )
        ]
    else:
        resumed = [
            model_call(
                "finish_income_member",
                {"member_id": "person-2", "no_income": True},
                "none",
            )
        ]
    _, turn, _ = await corrected_household(caller_only_state(), edits, resumed)
    registry = PeopleRegistry.from_state(turn.state)
    assert [p.id for p in registry.household_member_records()] == [
        "person-1",
        "person-2",
    ]
    assert turn.state["income"]["household_size"] == 2
    assert turn.state["income"]["monthly_amount"] == (
        1500 if finances == "known" else 1000
    )
    if unnamed:
        assert registry.record_by_id("person-2").full_name == ""
        assert turn.state["household_identity_review"] == [
            {
                "member_id": "person-2",
                "name_status": "declined",
                "relationship": "adult",
            }
        ]
    else:
        assert not turn.state.get("household_identity_review")
    if finances == "declined":
        assert turn.state["income"]["requires_review"] is True
        assert turn.state["income"].get("is_eligible") is None
        assert turn.state["income"]["unprovided_details"] == [
            {"person_id": "person-2", "income_status": "declined"}
        ]
    else:
        assert not turn.state["income"].get("requires_review")
        assert turn.state["income"]["is_eligible"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("unnamed", [False, True])
async def test_later_name_correction_keeps_stable_id_and_income(unnamed):
    state = summary_state(
        [entry("person-1", "Employment", 1000), entry("person-2", "Employment", 500)],
        [],
    )
    arguments = {"old_name": "Casey", "name": "Cora", "remove": False}
    if unnamed:
        registry = PeopleRegistry()
        registry.register_caller(first="Avery", last="Example")
        registry.register_household_member(
            name="", relationship="adult", name_status="declined"
        )
        state["people"] = registry.to_state()
        state["household_members"]["members"] = registry.to_household_members()
        state["household_identity_review"] = [
            {
                "member_id": "person-2",
                "name_status": "declined",
                "relationship": "adult",
            }
        ]
        arguments = {"member_number": 2, "name": "Cora", "remove": False}
    _, turn, _ = await corrected_household(
        state,
        [model_call("correct_household_member", arguments, "rename")],
        [],
        confirm_tool="confirm_household_members",
    )
    assert turn.state["income"]["monthly_amount"] == 1500
    assert "Casey" not in turn.state["income"]["listing"]
    assert turn.state["income"]["listing"]["Cora"] == {
        "Employment": {"amount": 500, "period": "Monthly"}
    }
    assert (
        PeopleRegistry.from_state(turn.state).record_by_id("person-2").full_name
        == "Cora"
    )
    assert not turn.state.get("household_identity_review")


def remove_casey():
    return [
        model_call(
            "correct_household_member", {"old_name": "Casey", "remove": True}, "remove"
        ),
        model_call(
            "propose_household_counts",
            {"number_of_other_adults": 0, "number_of_children": 0},
            "counts",
        ),
    ]


@pytest.mark.asyncio
async def test_removal_drops_only_departed_members_unavailable_details():
    state = summary_state(
        [entry("person-1", "Employment", 1000), entry("person-1"), entry("person-2")],
        [
            {"person_id": "person-1", "income_status": "declined"},
            {"person_id": "person-2", "income_status": "unknown"},
            {"person_id": "person-2", "source": "Employment"},
        ],
    )
    household, turn, _ = await corrected_household(state, remove_casey(), [])
    assert household.state["_llm_income"]["completed_ids"] == ["person-1"]
    assert turn.state["income"]["monthly_amount"] == 1000
    assert turn.state["income"]["household_size"] == 1
    assert turn.state["income"]["requires_review"] is True
    assert turn.state["income"]["unprovided_details"] == [
        {"person_id": "person-1", "income_status": "declined"}
    ]
    assert "Casey" not in turn.state["income"]["listing"]


@pytest.mark.asyncio
async def test_removing_only_earner_requires_expenses_for_corrected_zero_income_household():
    state = summary_state([entry("person-2", "Employment", 500)], [])
    state["_llm_income"]["no_income_ids"] = ["person-1"]
    state["_llm_income"]["essential_expenses"] = "An old household explanation."
    explanation = "My sister pays my rent and buys my food directly."
    _, turn, _ = await corrected_household(
        state,
        remove_casey(),
        [
            model_call(
                "record_essential_expenses", {"explanation": explanation}, "expenses"
            )
        ],
    )
    assert turn.state["income"]["monthly_amount"] == 0
    assert turn.state["income"]["household_size"] == 1
    assert turn.state["income"]["essential_expenses"] == explanation


@pytest.mark.asyncio
async def test_addition_does_not_complete_new_members_income_coverage():
    state = caller_only_state()
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Your only income is $1,000 monthly employment. Correct?"),
        model_call(
            "review_household",
            {"correction": "Casey is another adult in my household. No children."},
            "review",
        ),
        model_call(
            "record_household_member", {"name": "Casey", "relationship": "adult"}, "add"
        ),
        model_call(
            "propose_household_counts",
            {"number_of_other_adults": 1, "number_of_children": 0},
            "counts",
        ),
        spoken("You and Casey, two adults, no children. Correct?"),
        model_call("confirm_household_composition", {"confirmed": True}, "household"),
        spoken("What income or benefits does Casey receive?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            await session.send_user_turn("I left Casey out of the household.")
            turn = await session.send_user_turn(
                "Yes, that household correction is correct."
            )
    assert turn.state["_llm_income"]["phase"] == "collect"
    assert turn.state["_llm_income"]["completed_ids"] == ["person-1"]
    assert turn.state["_llm_income"]["recipient_ids"] == ["person-1", "person-2"]
    assert "income" not in turn.state
    assert "confirm_income_summary" not in {
        t["function"]["name"] for t in requests[-1]["tools"]
    }


@pytest.mark.asyncio
async def test_explicit_reinclusion_of_excluded_person_preserves_id_and_waits_for_confirmation():
    state = caller_only_state()
    registry = PeopleRegistry.from_state(state)
    excluded = registry.register_dv_excluded("Aldous", "spouse")
    state["people"] = registry.to_state()
    _, turn, _ = await corrected_household(
        state,
        [
            model_call(
                "record_household_member",
                {"name": "Aldous", "relationship": "spouse"},
                "spouse",
            ),
            model_call(
                "propose_household_counts",
                {
                    "number_of_other_adults": 1,
                    "number_of_children": 0,
                    "include_dv_excluded": True,
                },
                "reinclusion",
            ),
        ],
        [
            model_call(
                "record_income_entry",
                {
                    "member_id": excluded.id,
                    "category": "Employment",
                    "amount": 500,
                    "period": "Monthly",
                },
                "spouse-income",
            ),
            model_call(
                "finish_income_member",
                {"member_id": excluded.id, "no_income": False},
                "spouse-done",
            ),
        ],
        correction="I explicitly want to include Aldous in my financial household now. His only income is $500 monthly employment. Two adults, no children.",
    )
    registry = PeopleRegistry.from_state(turn.state)
    assert not registry.dv_excluded_records()
    assert [p.id for p in registry.household_member_records()] == [
        "person-1",
        excluded.id,
    ]
    assert turn.state["income"]["household_size"] == 2
    assert turn.state["income"]["monthly_amount"] == 1500


async def rejected_review_operation(state, edits, operation, *, expect_error=True):
    original = copy.deepcopy(state)
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Is your income summary correct?"),
        model_call(
            "review_household",
            {"correction": "Correct my financial household."},
            "review",
        ),
        *edits,
        operation,
        spoken("Please clarify the household correction."),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            turn = await session.send_user_turn("I need to correct the household.")
    for key in ("people", "household_members", "household_composition"):
        assert turn.state[key] == original[key]
    assert turn.state["_llm_income"]["entries"] == original["_llm_income"]["entries"]
    assert (
        turn.state["_llm_income"]["completed_ids"]
        == original["_llm_income"]["completed_ids"]
    )
    assert "income" not in turn.state
    if expect_error:
        results = [
            json.loads(m["content"])
            for m in requests[-1]["messages"]
            if m["role"] == "tool"
        ]
        assert results[-1]["status"] == "error"
    return turn


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed", [False, "true", None, 1])
async def test_rejected_or_invalid_confirmation_cannot_publish_household(confirmed):
    state = summary_state(
        [entry("person-1", "Employment", 1000), entry("person-2", "Employment", 500)],
        [],
    )
    await rejected_review_operation(
        state,
        remove_casey(),
        model_call(
            "confirm_household_composition", {"confirmed": confirmed}, "not-confirmed"
        ),
        expect_error=confirmed is not False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("include", [False, "true"])
async def test_co_residence_or_string_boolean_cannot_undo_exclusion(include):
    state = caller_only_state()
    registry = PeopleRegistry.from_state(state)
    registry.register_dv_excluded("Aldous", "spouse")
    state["people"] = registry.to_state()
    turn = await rejected_review_operation(
        state,
        [
            model_call(
                "record_household_member",
                {"name": "Aldous", "relationship": "spouse"},
                "spouse",
            )
        ],
        model_call(
            "propose_household_counts",
            {
                "number_of_other_adults": 1,
                "number_of_children": 0,
                "include_dv_excluded": include,
            },
            "not-explicit",
        ),
    )
    assert (
        PeopleRegistry.from_state(turn.state).dv_excluded_records()[0].full_name
        == "Aldous"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["confirm_income_summary", "record_income_entry"])
async def test_stale_income_tools_cannot_change_or_commit_suspended_draft(operation):
    state = caller_only_state()
    state["income"] = {"is_eligible": True, "monthly_amount": 1000, "household_size": 1}
    arguments = (
        {"confirmed": True}
        if operation == "confirm_income_summary"
        else {
            "member_id": "person-1",
            "category": "Employment",
            "amount": 999,
            "period": "Monthly",
        }
    )
    await rejected_review_operation(
        state, [], model_call(operation, arguments, "stale-income"), expect_error=False
    )


@pytest.mark.asyncio
async def test_a_genuine_second_household_correction_is_allowed_after_resuming_income():
    state = summary_state(
        [entry("person-1", "Employment", 1000), entry("person-2", "Employment", 500)],
        [],
    )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("You receive $1,000 and Casey $500 monthly. Correct?"),
        model_call(
            "review_household",
            {"correction": "Casey moved out. Only I remain."},
            "first-review",
        ),
        *remove_casey(),
        spoken("Only you, one adult and no children. Correct?"),
        model_call(
            "confirm_household_composition", {"confirmed": True}, "first-household"
        ),
        spoken("Your only income is $1,000 monthly employment. Correct?"),
        model_call(
            "review_household",
            {
                "correction": "Also add my daughter Robin, a child with no income or benefits. One adult and one child."
            },
            "second-review",
        ),
        model_call(
            "record_household_member",
            {"name": "Robin", "relationship": "child"},
            "child",
        ),
        model_call(
            "propose_household_counts",
            {"number_of_other_adults": 0, "number_of_children": 1},
            "second-counts",
        ),
        spoken("You and Robin, one adult and one child. Correct?"),
        model_call(
            "confirm_household_composition", {"confirmed": True}, "second-household"
        ),
        model_call(
            "finish_income_member",
            {"member_id": "person-3", "no_income": True},
            "child-done",
        ),
        spoken(
            "You receive $1,000 monthly employment; Robin receives no income. Correct?"
        ),
        model_call("confirm_income_summary", {"confirmed": True}, "income"),
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            await session.send_user_turn("Casey moved out.")
            await session.send_user_turn("Yes, that household correction is right.")
            pending = await session.send_user_turn(
                "Also add Robin, my daughter, with no income or benefits."
            )
            assert pending.state["household_composition"] == {
                "number_of_adults": 1,
                "number_of_children": 0,
            }
            assert [
                p.id
                for p in PeopleRegistry.from_state(
                    pending.state
                ).household_member_records()
            ] == ["person-1"]
            await session.send_user_turn("Yes, the new household is me and Robin.")
            turn = await session.send_user_turn("Yes, that income summary is correct.")
    assert turn.state["income"]["monthly_amount"] == 1000
    assert turn.state["income"]["household_size"] == 2
    assert [
        p.id for p in PeopleRegistry.from_state(turn.state).household_member_records()
    ] == ["person-1", "person-3"]
    assert "_llm_household_review" not in turn.state
