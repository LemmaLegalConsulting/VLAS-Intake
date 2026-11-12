"""Ticket 10 replays: real PhoneLLM gate/FlowManager, scripted inference only."""

import copy
import json
from typing import Any

import pytest
from openai.types.chat import ChatCompletionChunk

from intake_bot.bot import PhoneLLMService
from intake_bot.guided_income import empty_interview
from intake_bot.nodes.nodes import (
    node_assets_presence,
    node_confirm_assets_over_limit,
    node_confirm_household_composition,
    node_confirm_income_over_limit,
    node_confirm_income_summary,
    node_income_correction,
    node_income_essential_expenses,
    node_income_more,
    node_income_no_other,
    node_income_source,
    node_income_who_receives,
    node_record_assets_cash_accounts,
    node_record_assets_investments,
    node_record_assets_list,
    node_record_assets_other_property,
    node_record_assets_receives_benefits,
    node_record_domestic_violence,
    node_record_dv_exclusion,
    node_record_household_composition,
    node_record_household_members,
)
from intake_bot.people import PeopleRegistry
from intake_bot.testing.text_pipeline import ScriptedFunctionCall, TextSession


def _state() -> dict[str, Any]:
    registry = PeopleRegistry()
    registry.register_caller(first="Victoria", last="Rodriguez")
    registry.register_household_member(name="Michael", relationship="roommate")
    registry.register_household_member(name="Sophie", relationship="daughter")
    return {
        "_guided_intake": True,
        "language": {"language": "English"},
        "names": {
            "names": [{"first": "Victoria", "last": "Rodriguez", "type": "Legal Name"}]
        },
        "people": registry.to_state(),
        "household_members": {"members": registry.to_household_members()},
        "household_composition": {"number_of_adults": 2, "number_of_children": 1},
    }


def _seeded_node(node, state=None):
    # The initial node has no preceding transition to attach collected state.
    node["task_messages"].insert(
        0, {"role": "developer", "content": json.dumps(state or _state())}
    )
    return node


def _phone(monkeypatch, reply: str | ScriptedFunctionCall):
    """Stub only the external OpenAI-compatible streaming API, not the gate."""
    llm = PhoneLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    requests = []

    async def create(**kwargs):
        requests.append(copy.deepcopy(kwargs))

        async def chunks():
            if isinstance(reply, ScriptedFunctionCall):
                delta = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "scripted-tool",
                            "type": "function",
                            "function": {
                                "name": reply.name,
                                "arguments": json.dumps(reply.arguments),
                            },
                        }
                    ]
                }
            else:
                delta = {"content": reply}
            yield ChatCompletionChunk(
                id="scripted",
                created=0,
                model="scripted",
                object="chat.completion.chunk",
                choices=[
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": "tool_calls"
                        if isinstance(reply, ScriptedFunctionCall)
                        else "stop",
                    }
                ],
            )

        return chunks()

    monkeypatch.setattr(llm._client.chat.completions, "create", create)
    return llm, requests


def _assert_delegated(requests, instruction: str):
    assert len(requests) == 1
    instructions = "\n".join(
        str(message.get("content", ""))
        for message in requests[0]["messages"][:-1]
        if message.get("role") != "assistant"
    )
    assert instruction.casefold() in instructions.casefold()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase", ["I'm not sure", "I don't know", "can you ask me later"]
)
async def test_guided_receivers_unknown_is_not_zero_or_caller_income(
    monkeypatch, phrase
):
    reply = "Which of Victoria, Michael, and Sophie receives income or benefits?"
    llm, requests = _phone(monkeypatch, reply)
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        turn = await session.send_user_turn(phrase)

    assert turn.current_node == "record_income_who_receives"
    assert turn.assistant_text == (reply,)
    assert "_income_interview" not in turn.state
    assert "income" not in turn.state
    _assert_delegated(requests, "can you ask me later")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase",
    ["half of us", "the two of us", "my roommate", "my mother", "my daughter's father"],
)
async def test_guided_receivers_relationships_and_subsets_require_identified_people(
    monkeypatch, phrase
):
    reply = "Which recorded household members do you mean?"
    llm, requests = _phone(monkeypatch, reply)
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        turn = await session.send_user_turn(phrase)
        clarified = await session.send_user_turn("Michael")

    assert turn.current_node == "record_income_who_receives"
    assert turn.assistant_text == (reply,)
    assert "_income_interview" not in turn.state
    assert clarified.current_node == "record_income_source"
    assert clarified.state["_income_interview"]["recipient_ids"] == ["person-2"]
    _assert_delegated(requests, '"my daughter\'s father"')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phrase", "expected_ids"),
    [
        ("just the adults", ["person-1", "person-2"]),
        ("nobody gets anything except me", ["person-1"]),
    ],
)
async def test_guided_receivers_unambiguous_groups_are_deterministic(
    monkeypatch, phrase, expected_ids
):
    llm, requests = _phone(monkeypatch, "Unexpected inference")
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        turn = await session.send_user_turn(phrase)

    assert turn.current_node == "record_income_source"
    assert turn.state["_income_interview"]["recipient_ids"] == expected_ids
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase",
    [
        "it varies",
        "sometimes $800 sometimes $1,200",
        "it depends on the month",
        "I get tips",
        "under the table",
        "seasonal work",
        "she stopped working in June",
        "he was laid off",
        "about $800 a month from work",
        "around $800 a month from work",
        "roughly $800 a month from work",
        "a little over $800 a month from work",
        "less than $800 a month from work",
        "between $800 and $1,200 a month from work",
        "eight fifty",
        "fifteen fifty",
    ],
)
async def test_guided_income_unclear_amounts_or_current_sources_are_not_invented(
    monkeypatch, phrase
):
    reply = "What single dollar amount, current income source, and frequency should I record?"
    llm, requests = _phone(monkeypatch, reply)
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        await session.send_user_turn("just me")
        turn = await session.send_user_turn(phrase)
        clarified = await session.send_user_turn("$800 a month from work")

    assert turn.current_node == "record_income_source"
    assert turn.assistant_text == (reply,)
    assert turn.state["_income_interview"]["entries"] == []
    assert turn.state["_income_interview"]["no_income_ids"] == []
    assert "income" not in turn.state
    assert clarified.current_node == "record_income_more"
    assert clarified.state["_income_interview"]["entries"] == [
        {
            "person_id": "person-1",
            "category": "Employment",
            "amount": 800,
            "period": "Monthly",
        }
    ]
    _assert_delegated(requests, "Do not choose an endpoint, midpoint, or rounding rule")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase",
    [
        "I have no job but get about $800 a month from SSI.",
        "I'm not working but my SSI varies each month",
        "I have no job but sometimes get $800 in benefits",
        "I have no job but get tips",
        "I don't work except seasonal work",
        "I have no income from work but get roughly $800 from SSI",
        "I don't know, I get around $800 from SSI each month",
        "I have no job but get SSI",
        "I have no income except SSI",
        "I'm not working but receive benefits",
    ],
)
async def test_guided_income_source_clarification_precedes_zero_income_fallbacks(
    monkeypatch, phrase
):
    reply = "What current source, single dollar amount, and frequency should I record?"
    llm, requests = _phone(monkeypatch, reply)
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        await session.send_user_turn("just me")
        previous = copy.deepcopy(session.flow_manager.state["_income_interview"])
        turn = await session.send_user_turn(phrase)

    assert turn.current_node == "record_income_source"
    assert turn.assistant_text == (reply,)
    assert turn.state["_income_interview"] == previous
    assert "income" not in turn.state
    _assert_delegated(requests, "Do not choose an endpoint, midpoint, or rounding rule")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase", ["I have no job", "I'm not working", "I have no income", "nothing"]
)
async def test_guided_income_source_simple_no_income_remains_deterministic(
    monkeypatch, phrase
):
    llm, requests = _phone(monkeypatch, "Unexpected inference")
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        await session.send_user_turn("just me")
        turn = await session.send_user_turn(phrase)

    assert turn.current_node == "record_income_no_other"
    assert turn.state["_income_interview"]["entries"] == []
    assert turn.state["_income_interview"]["no_income_ids"] == ["person-1"]
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase",
    [
        "no job but about $800 a month from SSI",
        "no work but sometimes $800 from SSI",
        "no job but tips",
        "no job but SSI",
        "no income except SSI",
    ],
)
async def test_guided_receivers_clarification_precedes_no_one_fallback(
    monkeypatch, phrase
):
    reply = "Which household members currently receive income or benefits?"
    llm, requests = _phone(monkeypatch, reply)
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        turn = await session.send_user_turn(phrase)

    assert turn.current_node == "record_income_who_receives"
    assert turn.assistant_text == (reply,)
    assert "_income_interview" not in turn.state
    assert "income" not in turn.state
    _assert_delegated(requests, "income or benefits")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phrase", "amount"),
    [
        ("I get eight fifty a month from work", 850),
        ("I get fifteen fifty a month from work", 1550),
    ],
)
async def test_guided_income_short_money_with_period_is_deterministic(
    monkeypatch, phrase, amount
):
    llm, requests = _phone(monkeypatch, "Unexpected inference")
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        await session.send_user_turn("just me")
        turn = await session.send_user_turn(phrase)

    assert turn.current_node == "record_income_more"
    assert turn.state["_income_interview"]["entries"][0]["amount"] == amount
    assert requests == []


@pytest.mark.asyncio
async def test_guided_income_exact_benefit_packet_precedes_no_job_fallback(monkeypatch):
    llm, requests = _phone(monkeypatch, "Unexpected inference")
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        await session.send_user_turn("just me")
        turn = await session.send_user_turn(
            "I have no job but get $800 a month from SSI"
        )

    assert turn.current_node == "record_income_more"
    assert turn.state["_income_interview"]["entries"] == [
        {
            "person_id": "person-1",
            "category": "SSI",
            "amount": 800,
            "period": "Monthly",
        }
    ]
    assert turn.state["_income_interview"]["no_income_ids"] == []
    assert requests == []


def _draft_state():
    state = _state()
    interview = empty_interview(["person-1", "person-2"])
    interview["entries"] = [
        {
            "person_id": "person-1",
            "category": "Employment",
            "amount": 1200,
            "period": "Monthly",
        },
        {
            "person_id": "person-2",
            "category": "Child Support",
            "amount": 200,
            "period": "Monthly",
        },
    ]
    interview["no_income_ids"] = ["person-3"]
    interview["current_recipient_index"] = 2
    state["_income_interview"] = interview
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phrase", "remaining_person"),
    [
        ("remove my job income", "person-2"),
        ("Michael doesn't get child support anymore", "person-1"),
    ],
)
async def test_guided_income_named_removals_preserve_other_entries(
    monkeypatch, phrase, remaining_person
):
    state = _draft_state()
    previous = copy.deepcopy(state["_income_interview"])
    llm, requests = _phone(monkeypatch, "Unexpected inference")
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_correction(), state)
    ) as session:
        session.flow_manager.state.update(state)
        await session.start()
        turn = await session.send_user_turn(phrase)

    assert turn.current_node == "confirm_income_summary"
    assert turn.state["_income_interview"]["entries"] == [
        entry for entry in previous["entries"] if entry["person_id"] == remaining_person
    ]
    assert "income" not in turn.state
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase", ["it's $950 not $1,200", "the child support is for Sophie"]
)
async def test_guided_income_ambiguous_corrections_do_not_change_draft(
    monkeypatch, phrase
):
    state = _draft_state()
    previous = copy.deepcopy(state["_income_interview"])
    reply = "Whose income source should change, and who actually receives the payment?"
    llm, requests = _phone(monkeypatch, reply)
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_correction(), state)
    ) as session:
        session.flow_manager.state.update(state)
        await session.start()
        turn = await session.send_user_turn(phrase)

    assert turn.current_node == "record_income_correction"
    assert turn.assistant_text == (reply,)
    assert turn.state["_income_interview"] == previous
    _assert_delegated(requests, '"the child support is for Sophie"')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase",
    [
        "everything is right except the child support",
        "that's not what I said",
        "go back to the amount",
        "yes ... wait",
    ],
)
async def test_guided_income_summary_correction_cues_do_not_commit(monkeypatch, phrase):
    state = _draft_state()
    previous = copy.deepcopy(state["_income_interview"])
    llm, requests = _phone(monkeypatch, "Unexpected inference")
    node = node_confirm_income_summary("you receive $1,200 and Michael receives $200")
    async with TextSession(llm=llm, initial_node=_seeded_node(node, state)) as session:
        session.flow_manager.state.update(state)
        await session.start()
        turn = await session.send_user_turn(phrase)

    assert turn.current_node == "record_income_correction"
    assert turn.state["_income_interview"] == previous
    assert "income" not in turn.state
    assert requests == []


@pytest.mark.asyncio
async def test_guided_household_named_mom_and_two_kids_have_explicit_counts(
    monkeypatch,
):
    llm, requests = _phone(monkeypatch, "Unexpected inference")
    async with TextSession(
        llm=llm, initial_node=node_record_household_composition()
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        turn = await session.send_user_turn("my mom and my two kids")

    assert turn.current_node == "confirm_household_composition"
    assert turn.state["_pending_household_composition"]["number_of_adults"] == 2
    assert turn.state["_pending_household_composition"]["number_of_children"] == 2
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase", ["a few adults", "several kids", "three of us total"]
)
async def test_guided_household_vague_or_total_counts_need_split(monkeypatch, phrase):
    reply = "Besides you, how many other adults and how many children under 18?"
    llm, requests = _phone(monkeypatch, reply)
    async with TextSession(
        llm=llm, initial_node=node_record_household_composition()
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        turn = await session.send_user_turn(phrase)
        clarified = await session.send_user_turn("one other adult and two children")

    assert turn.current_node == "record_household_composition"
    assert turn.assistant_text == (reply,)
    assert "_pending_household_composition" not in turn.state
    assert clarified.current_node == "confirm_household_composition"
    assert clarified.state["_pending_household_composition"]["number_of_adults"] == 2
    assert clarified.state["_pending_household_composition"]["number_of_children"] == 2
    _assert_delegated(requests, '"three of us total"')


@pytest.mark.asyncio
async def test_guided_household_roommates_daughter_needs_child_count(monkeypatch):
    llm, requests = _phone(monkeypatch, "Unexpected inference")
    async with TextSession(
        llm=llm, initial_node=node_record_household_composition()
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        turn = await session.send_user_turn("my roommate and her daughter")
        clarified = await session.send_user_turn("one child")

    assert turn.current_node == "record_household_composition"
    assert turn.assistant_text == (
        "How many children under 18 live in your household?",
    )
    assert "_pending_household_composition" not in turn.state
    assert clarified.current_node == "confirm_household_composition"
    assert clarified.state["_pending_household_composition"]["number_of_adults"] == 2
    assert clarified.state["_pending_household_composition"]["number_of_children"] == 1
    assert requests == []


@pytest.mark.asyncio
async def test_guided_income_answer_for_another_member_is_delegated_and_bound_correctly(
    monkeypatch,
):
    llm, requests = _phone(
        monkeypatch,
        ScriptedFunctionCall(
            name="record_income_source",
            arguments={
                "category": "SSI",
                "amount": 200,
                "period": "Monthly",
                "recipient_name": "Sophie",
            },
        ),
    )
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        await session.send_user_turn("just me")
        turn = await session.send_user_turn("Sophie gets $200 a month from SSI")

    assert turn.current_node == "record_income_more"
    assert turn.state["_income_interview"]["entries"] == [
        {"person_id": "person-3", "category": "SSI", "amount": 200, "period": "Monthly"}
    ]
    assert "income" not in turn.state
    _assert_delegated(requests, "set `recipient_name` to that person's recorded name")


_GUIDED_NODES = [
    node_record_domestic_violence(),
    node_record_dv_exclusion(),
    node_record_household_composition(),
    node_confirm_household_composition(2, 1),
    node_record_household_members(),
    node_income_who_receives(),
    node_income_source(),
    node_income_more(),
    node_income_no_other(),
    node_income_essential_expenses(),
    node_confirm_income_summary("you receive $1,200"),
    node_income_correction(),
    node_confirm_income_over_limit(),
    node_assets_presence(),
    node_record_assets_receives_benefits(),
    node_record_assets_cash_accounts(),
    node_record_assets_investments(),
    node_record_assets_other_property(),
    node_record_assets_list("$100 in savings"),
    node_confirm_assets_over_limit(),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("node", _GUIDED_NODES, ids=lambda node: node["name"])
async def test_guided_nodes_repeat_and_stop_preserve_financial_state(monkeypatch, node):
    state = _draft_state()
    previous = copy.deepcopy(state["_income_interview"])
    llm, requests = _phone(monkeypatch, "Which household members should I record?")
    async with TextSession(
        llm=llm, initial_node=_seeded_node(copy.deepcopy(node), state)
    ) as session:
        session.flow_manager.state.update(state)
        initial = await session.start()
        opening_requests = len(requests)
        repeated = await session.send_user_turn("repeat")
        stopped = await session.send_user_turn("stop")
        assert session.finished

    assert stopped.state["_income_interview"] == previous
    assert "income" not in stopped.state
    assert repeated.current_node == node["name"]
    assert repeated.assistant_text == initial.assistant_text
    assert repeated.state["_income_interview"] == previous
    assert "income" not in repeated.state
    assert len(requests) == opening_requests  # neither control needs inference


@pytest.mark.asyncio
async def test_guided_repeat_and_stop_immediately_after_source_tool(monkeypatch):
    llm, requests = _phone(monkeypatch, "Unexpected inference")
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        source = await session.send_user_turn("just me")
        repeat_source = await session.send_user_turn("repeat")
        more = await session.send_user_turn("$800 a month from work")
        repeat_more = await session.send_user_turn("repeat")
        await session.send_user_turn("stop")
        assert session.finished

    assert repeat_source.current_node == "record_income_source"
    assert repeat_source.assistant_text == source.assistant_text
    assert repeat_more.current_node == "record_income_more"
    assert repeat_more.assistant_text == more.assistant_text
    assert repeat_more.state["_income_interview"] == more.state["_income_interview"]
    assert requests == []


@pytest.mark.asyncio
async def test_guided_correction_immediately_after_answer_preserves_draft_until_summary(
    monkeypatch,
):
    reply = "That change has not been made. We can correct it at the income summary. Do you receive any other income?"
    llm, requests = _phone(monkeypatch, reply)
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        await session.send_user_turn("just me")
        recorded = await session.send_user_turn("$1,200 a month from work")
        turn = await session.send_user_turn("wait, correct that amount to $950")

    assert turn.current_node == "record_income_more"
    assert turn.assistant_text == (reply,)
    assert turn.state["_income_interview"] == recorded.state["_income_interview"]
    _assert_delegated(requests, "Do not claim a correction was applied")


@pytest.mark.asyncio
async def test_guided_separate_wait_after_confirmation_does_not_reopen_committed_income(
    monkeypatch,
):
    state = _draft_state()
    reply = "The income summary is already confirmed; I have not changed it. Do you have any countable assets?"
    llm, requests = _phone(monkeypatch, reply)
    node = node_confirm_income_summary("you receive $1,200 and Michael receives $200")
    async with TextSession(llm=llm, initial_node=_seeded_node(node, state)) as session:
        session.flow_manager.state.update(state)
        await session.start()
        confirmed = await session.send_user_turn("yes")
        # Two finalized text turns model the turn boundary, not audio pause timing.
        late = await session.send_user_turn("wait")

    assert confirmed.current_node == late.current_node == "record_assets_presence"
    assert late.assistant_text == (reply,)
    assert late.state["income"] == confirmed.state["income"]
    assert "_income_interview" not in late.state
    _assert_delegated(requests, "Do not reopen or mutate confirmed income")


@pytest.mark.asyncio
async def test_guided_income_zero_for_different_person_is_not_assigned_to_current_person(
    monkeypatch,
):
    reply = "You mentioned Sophie. What income or benefits do you receive?"
    llm, requests = _phone(monkeypatch, reply)
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        await session.send_user_turn("just me")
        turn = await session.send_user_turn("Sophie doesn't work")

    assert turn.current_node == "record_income_source"
    assert turn.assistant_text == (reply,)
    assert turn.state["_income_interview"]["entries"] == []
    assert turn.state["_income_interview"]["no_income_ids"] == []
    _assert_delegated(
        requests, "Ask only for the income information of the person in this question"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase",
    [
        "change my job income to about $950 a month",
        "change my job income to between $950 and $1,200 a month",
        "change my job income to $950 a month from tips",
        "change my job income to $950 a month from seasonal work",
        "remove my job income, I was laid off",
    ],
)
async def test_guided_income_qualified_correction_does_not_pick_an_exact_value(
    monkeypatch, phrase
):
    state = _draft_state()
    previous = copy.deepcopy(state["_income_interview"])
    reply = "What single whole-dollar amount should I record for your job income?"
    llm, requests = _phone(monkeypatch, reply)
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_correction(), state)
    ) as session:
        session.flow_manager.state.update(state)
        await session.start()
        turn = await session.send_user_turn(phrase)

    assert turn.current_node == "record_income_correction"
    assert turn.assistant_text == (reply,)
    assert turn.state["_income_interview"] == previous
    _assert_delegated(requests, "Do not normalize a qualified amount or range")


@pytest.mark.asyncio
async def test_guided_income_social_security_clarification_does_not_erase_amount_qualifier(
    monkeypatch,
):
    reply = "What single whole-dollar amount should I record for retirement?"
    llm, requests = _phone(monkeypatch, reply)
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives())
    ) as session:
        session.flow_manager.state.update(_state())
        await session.start()
        await session.send_user_turn("just me")
        await session.send_user_turn("I get about $800 a month from Social Security")
        turn = await session.send_user_turn("retirement")

    assert turn.current_node == "record_income_source"
    assert turn.assistant_text == (reply,)
    assert turn.state["_income_interview"]["entries"] == []
    _assert_delegated(requests, "Do not choose an endpoint, midpoint, or rounding rule")


@pytest.mark.asyncio
async def test_guided_receiver_mother_does_not_select_both_parents(monkeypatch):
    state = _state()
    registry = PeopleRegistry.from_state(state)
    registry.register_household_member(name="Helen", relationship="mother")
    registry.register_household_member(name="Robert", relationship="father")
    state["people"] = registry.to_state()
    state["household_members"] = {"members": registry.to_household_members()}
    reply = "Which recorded household member is your mother?"
    llm, requests = _phone(monkeypatch, reply)
    async with TextSession(
        llm=llm, initial_node=_seeded_node(node_income_who_receives(), state)
    ) as session:
        session.flow_manager.state.update(state)
        await session.start()
        turn = await session.send_user_turn("my mother")
        clarified = await session.send_user_turn("Helen")

    assert turn.current_node == "record_income_who_receives"
    assert turn.assistant_text == (reply,)
    assert "_income_interview" not in turn.state
    assert clarified.state["_income_interview"]["recipient_ids"] == ["person-4"]
    _assert_delegated(requests, "use only an unambiguous recorded relationship")
