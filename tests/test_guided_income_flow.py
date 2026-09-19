from typing import Any

import pytest

from intake_bot.bot import PhoneLLMService
from intake_bot.nodes.nodes import (
    node_assets_presence,
    node_income_who_receives,
    node_record_domestic_violence,
)
from intake_bot.people import PeopleRegistry
from intake_bot.testing.text_pipeline import (
    ScriptedFunctionCall,
    ScriptedLLMResponse,
    ScriptedLLMService,
    TextSession,
)


def _guided_state() -> dict[str, Any]:
    registry = PeopleRegistry()
    registry.register_caller(first="Victoria", middle="Lynn", last="Rodriguez")
    registry.register_household_member(name="Michael", relationship="son")
    registry.register_household_member(name="Sophie", relationship="daughter")
    return {
        "_guided_intake": True,
        "language": {"language": "English"},
        "names": {
            "names": [
                {
                    "first": "Victoria",
                    "middle": "Lynn",
                    "last": "Rodriguez",
                    "type": "Legal Name",
                }
            ]
        },
        "household_composition": {"number_of_adults": 2, "number_of_children": 1},
        "household_members": {"members": registry.to_household_members()},
        "people": registry.to_state(),
    }


@pytest.mark.asyncio
async def test_guided_income_interview_collects_packets_and_commits_once():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                text="Which members of your household receive income or benefits?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_who_receives",
                    arguments={
                        "receivers": ["Victoria Lynn Rodriguez", "Michael"],
                    },
                )
            ),
            ScriptedLLMResponse(
                text="What income or benefits do you receive, and how much and how often?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_source",
                    arguments={
                        "category": "Employment",
                        "amount": 1200,
                        "period": "Monthly",
                    },
                )
            ),
            ScriptedLLMResponse(text="Do you receive any other income or benefits?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_more", arguments={"has_more": False}
                )
            ),
            ScriptedLLMResponse(
                text="What income or benefits does Michael receive, and how much and how often?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_source",
                    arguments={
                        "category": "Employment",
                        "amount": 400,
                        "period": "Monthly",
                    },
                )
            ),
            ScriptedLLMResponse(
                text="Does Michael receive any other income or benefits?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_more", arguments={"has_more": False}
                )
            ),
            ScriptedLLMResponse(
                text=(
                    "Just to confirm, none of these household members receive "
                    "income or benefits: Sophie. Is that correct?"
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="confirm_income_no_other", arguments={"confirmed": True}
                )
            ),
            ScriptedLLMResponse(
                text=(
                    "Here is what I have: you receive $1,200 a month from Employment "
                    "and Michael receives $400 a month from Employment. Is that correct?"
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="confirm_income_summary", arguments={"confirmed": True}
                )
            ),
            ScriptedLLMResponse(
                text="Do you have any countable assets, such as money in bank accounts?"
            ),
        ]
    )

    async with TextSession(
        llm=llm,
        initial_node=node_income_who_receives(),
        call_id="guided-income-basic",
    ) as session:
        session.flow_manager.state.update(_guided_state())
        await session.start()

        receivers = await session.send_user_turn("Victoria and Michael receive income")
        source = await session.send_user_turn("I get $1,200 a month from my job")
        more = await session.send_user_turn("No")
        second = await session.send_user_turn("He gets $400 a month from work")
        second_more = await session.send_user_turn("No")
        no_other = await session.send_user_turn("That's correct")
        summary = await session.send_user_turn("Yes, that's right")

    assert receivers.current_node == "record_income_source"
    assert source.current_node == "record_income_more"
    assert more.current_node == "record_income_source"
    assert second.current_node == "record_income_more"
    assert second_more.current_node == "record_income_no_other"
    assert no_other.current_node == "confirm_income_summary"
    assert summary.current_node == "record_assets_presence"
    assert "_income_interview" not in summary.state

    listing = summary.state["income"]["listing"]
    assert listing["Victoria Lynn Rodriguez"] == {
        "Employment": {"amount": 1200, "period": "Monthly"}
    }
    assert listing["Michael"] == {"Employment": {"amount": 400, "period": "Monthly"}}
    assert "Sophie" not in listing
    assert summary.state["income"]["is_eligible"] is True
    assert summary.state["income"]["monthly_amount"] == 1600


@pytest.mark.asyncio
async def test_guided_income_interview_records_zero_income_and_essential_expenses():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                text="Which members of your household receive income or benefits?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_who_receives",
                    arguments={"receivers": [], "no_one_receives": True},
                )
            ),
            ScriptedLLMResponse(
                text="With no income in the household, how are essential expenses paid?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_essential_expenses",
                    arguments={"explanation": "We live with my parents."},
                )
            ),
            ScriptedLLMResponse(
                text=(
                    "Here is what I have: no income for you, Michael and Sophie. "
                    "Is that correct?"
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="confirm_income_summary", arguments={"confirmed": True}
                )
            ),
            ScriptedLLMResponse(
                text="Do you have any countable assets, such as money in bank accounts?"
            ),
        ]
    )

    async with TextSession(
        llm=llm,
        initial_node=node_income_who_receives(),
        call_id="guided-income-zero",
    ) as session:
        session.flow_manager.state.update(_guided_state())
        await session.start()

        receiver = await session.send_user_turn("No one in my household has income")
        essential = await session.send_user_turn("We live with my parents")
        confirmed = await session.send_user_turn("Yes, that's right")

    assert receiver.current_node == "record_income_essential_expenses"
    assert essential.current_node == "confirm_income_summary"
    assert confirmed.current_node == "record_assets_presence"
    assert confirmed.state["income"]["essential_expenses"] == "We live with my parents."
    listing = confirmed.state["income"]["listing"]
    assert listing["Victoria Lynn Rodriguez"] == {
        "No Household Income": {"amount": 0, "period": "Monthly"}
    }
    assert listing["Michael"] == {
        "No Household Income": {"amount": 0, "period": "Monthly"}
    }
    assert listing["Sophie"] == {
        "No Household Income": {"amount": 0, "period": "Monthly"}
    }


@pytest.mark.asyncio
async def test_guided_income_correction_updates_only_target_entry():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                text="Which members of your household receive income or benefits?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_who_receives",
                    arguments={"receivers": ["Victoria Lynn Rodriguez"]},
                )
            ),
            ScriptedLLMResponse(
                text="What income or benefits do you receive, and how much and how often?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_source",
                    arguments={
                        "category": "Employment",
                        "amount": 1200,
                        "period": "Monthly",
                    },
                )
            ),
            ScriptedLLMResponse(text="Do you receive any other income or benefits?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_more", arguments={"has_more": False}
                )
            ),
            ScriptedLLMResponse(
                text=(
                    "Just to confirm, none of these household members receive "
                    "income or benefits: Michael, Sophie. Is that correct?"
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="confirm_income_no_other", arguments={"confirmed": True}
                )
            ),
            ScriptedLLMResponse(
                text=(
                    "Here is what I have: you receive $1,200 a month from Employment "
                    "and no income for Michael and Sophie. Is that correct?"
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="confirm_income_summary", arguments={"confirmed": False}
                )
            ),
            ScriptedLLMResponse(text="What would you like to change?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_correction",
                    arguments={
                        "person_name": "Victoria Lynn Rodriguez",
                        "category": "Employment",
                        "amount": 950,
                        "period": "Monthly",
                    },
                )
            ),
            ScriptedLLMResponse(
                text=(
                    "Here is what I have: you receive $950 a month from Employment "
                    "and no income for Michael and Sophie. Is that correct?"
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="confirm_income_summary", arguments={"confirmed": True}
                )
            ),
            ScriptedLLMResponse(
                text="Do you have any countable assets, such as money in bank accounts?"
            ),
        ]
    )

    async with TextSession(
        llm=llm,
        initial_node=node_income_who_receives(),
        call_id="guided-income-correction",
    ) as session:
        session.flow_manager.state.update(_guided_state())
        await session.start()

        await session.send_user_turn("Just me")
        await session.send_user_turn("$1,200 a month from my job")
        await session.send_user_turn("No")
        no_other = await session.send_user_turn("That's correct")
        rejection = await session.send_user_turn("That's incorrect")
        correction = await session.send_user_turn(
            "Change my job income to $950 a month"
        )
        confirmed = await session.send_user_turn("Yes, that's right")

    assert no_other.current_node == "confirm_income_summary"
    assert rejection.current_node == "record_income_correction"
    assert correction.current_node == "confirm_income_summary"
    assert confirmed.current_node == "record_assets_presence"
    listing = confirmed.state["income"]["listing"]
    assert listing["Victoria Lynn Rodriguez"] == {
        "Employment": {"amount": 950, "period": "Monthly"}
    }
    assert confirmed.state["income"]["monthly_amount"] == 950


@pytest.mark.asyncio
async def test_guided_assets_presence_skips_category_questions_when_none():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                text="Do you have any countable assets, such as money in bank accounts?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_assets_presence",
                    arguments={"has_countable_assets": False},
                )
            ),
            ScriptedLLMResponse(text="Are you a U.S. citizen?"),
        ]
    )

    async with TextSession(
        llm=llm,
        initial_node=node_assets_presence(),
        call_id="guided-assets-none",
    ) as session:
        session.flow_manager.state.update(_guided_state())
        await session.start()

        turn = await session.send_user_turn("No, nothing like that")

    assert turn.current_node == "record_citizenship"
    assert turn.state["assets"]["listing"] == []
    assert turn.state["assets"]["is_eligible"] is True
    assert turn.state["assets"]["total_value"] == 0


@pytest.mark.asyncio
async def test_guided_assets_presence_continues_to_benefits_question_when_yes():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                text="Do you have any countable assets, such as money in bank accounts?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_assets_presence",
                    arguments={"has_countable_assets": True},
                )
            ),
            ScriptedLLMResponse(
                text="Are you receiving Medicaid, SSI, or TANF benefits?"
            ),
        ]
    )

    async with TextSession(
        llm=llm,
        initial_node=node_assets_presence(),
        call_id="guided-assets-present",
    ) as session:
        session.flow_manager.state.update(_guided_state())
        await session.start()

        turn = await session.send_user_turn("I have a savings account")

    assert turn.current_node == "record_assets_receives_benefits"
    assert "assets" not in turn.state


@pytest.mark.asyncio
async def test_unconfirmed_income_draft_does_not_reach_persisted_state():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                text="Which members of your household receive income or benefits?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_who_receives",
                    arguments={"receivers": ["Victoria Lynn Rodriguez"]},
                )
            ),
            ScriptedLLMResponse(
                text="What income or benefits do you receive, and how much and how often?"
            ),
        ]
    )

    async with TextSession(
        llm=llm,
        initial_node=node_income_who_receives(),
        call_id="guided-income-draft-only",
    ) as session:
        session.flow_manager.state.update(_guided_state())
        await session.start()
        turn = await session.send_user_turn("Just me")

    assert turn.current_node == "record_income_source"
    assert "_income_interview" in turn.state
    assert "income" not in turn.state


@pytest.mark.asyncio
async def test_failed_guided_income_commit_keeps_previous_confirmed_income():
    from intake_bot.nodes.nodes import confirm_income_summary

    class _FlowManager:
        def __init__(self):
            self.state = {
                "language": {"language": "English"},
                "household_members": {
                    "members": [
                        {"name": "Victoria Lynn Rodriguez", "is_caller": True},
                    ]
                },
                "income": {
                    "is_eligible": True,
                    "monthly_amount": 1200,
                    "listing": {
                        "Victoria Lynn Rodriguez": {
                            "Employment": {"amount": 1200, "period": "Monthly"}
                        }
                    },
                    "household_size": 1,
                },
                "_income_interview": {
                    "recipient_ids": ["person-9"],
                    "entries": [
                        {
                            "person_id": "person-9",
                            "category": "Employment",
                            "amount": 100,
                            "period": "Monthly",
                        }
                    ],
                    "no_income_ids": [],
                    "current_recipient_index": 1,
                    "essential_expenses": "",
                },
            }

    flow_manager = _FlowManager()
    previous_income = dict(flow_manager.state["income"])

    result, next_node = await confirm_income_summary(flow_manager, True)

    assert result["status"] == "error"
    assert next_node is None
    assert flow_manager.state["income"] == previous_income
    assert "_income_interview" in flow_manager.state


@pytest.mark.asyncio
async def test_guided_income_preserves_unknown_amount_through_commit():
    llm = ScriptedLLMService(
        [
            ScriptedLLMResponse(
                text="Which members of your household receive income or benefits?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_who_receives",
                    arguments={"receivers": ["Victoria Lynn Rodriguez"]},
                )
            ),
            ScriptedLLMResponse(
                text="What income or benefits do you receive, and how much and how often?"
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_source",
                    arguments={
                        "category": "Income Not Provided",
                        "amount": 0,
                        "period": "Monthly",
                    },
                )
            ),
            ScriptedLLMResponse(text="Do you receive any other income or benefits?"),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="record_income_more", arguments={"has_more": False}
                )
            ),
            ScriptedLLMResponse(
                text=(
                    "Just to confirm, none of these household members receive "
                    "income or benefits: Michael, Sophie. Is that correct?"
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="confirm_income_no_other", arguments={"confirmed": True}
                )
            ),
            ScriptedLLMResponse(
                text=(
                    "Here is what I have: you receive income but did not provide "
                    "the amount and no income for Michael and Sophie. Is that correct?"
                )
            ),
            ScriptedLLMResponse(
                function_call=ScriptedFunctionCall(
                    name="confirm_income_summary", arguments={"confirmed": True}
                )
            ),
            ScriptedLLMResponse(
                text="Do you have any countable assets, such as money in bank accounts?"
            ),
        ]
    )

    async with TextSession(
        llm=llm,
        initial_node=node_income_who_receives(),
        call_id="guided-income-unknown-amount",
    ) as session:
        session.flow_manager.state.update(_guided_state())
        await session.start()

        await session.send_user_turn("Victoria receives income")
        source = await session.send_user_turn("I don't know how much")
        more = await session.send_user_turn("No")
        no_other = await session.send_user_turn("That's correct")
        confirmed = await session.send_user_turn("Yes, that's right")

    assert source.current_node == "record_income_more"
    assert more.current_node == "record_income_no_other"
    assert no_other.current_node == "confirm_income_summary"
    assert confirmed.current_node == "record_assets_presence"
    assert "essential_expenses" not in confirmed.state["income"]
    listing = confirmed.state["income"]["listing"]
    assert listing == {
        "Victoria Lynn Rodriguez": {
            "Income Not Provided": {"amount": 0, "period": "Monthly"}
        }
    }


@pytest.mark.asyncio
async def test_guided_income_records_multiple_sources_in_one_turn():
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")

    async with TextSession(
        llm=llm,
        initial_node=node_record_domestic_violence(),
        call_id="guided-multi-source",
    ) as session:
        session.flow_manager.state.update(
            {
                "_guided_intake": True,
                "language": {"language": "English"},
                "names": {
                    "names": [
                        {
                            "first": "Victoria",
                            "last": "Rodriguez",
                            "type": "Legal Name",
                        }
                    ]
                },
            }
        )
        await session.start()
        await session.send_user_turn("No")
        await session.send_user_turn("It's just me")
        await session.send_user_turn("Yes, that's correct")
        await session.send_user_turn("just me")
        multi = await session.send_user_turn(
            "I get $400 a month from SSI and $200 a month in food stamps"
        )
        more = await session.send_user_turn("No")
        summary = await session.send_user_turn("Yes, that's right")

    assert multi.current_node == "record_income_more"
    assert multi.assistant_text == ("Do you receive any other income or benefits?",)
    assert more.current_node == "confirm_income_summary"
    assert summary.current_node == "record_assets_presence"
    assert summary.state["income"]["listing"] == {
        "Victoria Rodriguez": {
            "SSI": {"amount": 400, "period": "Monthly"},
            "Food Stamps": {"amount": 200, "period": "Monthly"},
        }
    }
