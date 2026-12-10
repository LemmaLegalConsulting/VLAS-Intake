"""All-LLM intake through the real HTTP/tool-dispatch and text-pipeline seams."""

import json

import pytest

from intake_bot.all_llm_flow import prepare_node
from intake_bot.bot import AllLLMService
from intake_bot.nodes.nodes import (
    node_record_adverse_parties,
    node_record_assets_cash_accounts,
    node_record_assets_list,
    node_record_assets_receives_benefits,
    node_record_household_composition,
    node_record_income,
    node_record_name,
    node_record_phone_number,
)
from intake_bot.people import PeopleRegistry
from intake_bot.testing.text_pipeline import TextSession
from tests.fixtures.tool_stream import chunk, replay_client, tool_response


@pytest.mark.asyncio
async def test_all_llm_uses_compact_prompt_without_obsolete_tools_or_acknowledgment_script():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    response = [
        chunk({"content": "What is your full name?"}),
        chunk(finish_reason="stop"),
    ]
    async with replay_client(response) as (api, requests):
        llm._client = api
        async with TextSession(llm=llm, initial_node=node_record_name()) as session:
            turn = await session.start()
    prompt = json.dumps(requests[0]["messages"])
    assert "node_to_node" not in prompt
    assert "[Acknowledgment]" not in prompt
    assert "exactly one short acknowledgment" not in prompt
    assert len(prompt) < 4000
    assert not any(m["role"] == "developer" for m in requests[0]["messages"])
    assert len([m for m in requests[0]["messages"] if m["role"] == "user"]) == 1
    assert "Active intake step: record_name" in prompt
    assert turn.assistant_text == ("What is your full name?",)


@pytest.mark.parametrize(
    ("category", "programs"),
    [
        ("Employment", "Medicaid, SSI, or TANF"),
        ("SSI (Supplemental Security Income)", "Medicaid"),
        ("TANF", "Medicaid"),
    ],
)
def test_benefit_question_uses_known_income_programs(category, programs):
    state = {
        "income": {
            "listing": {"Caller": {category: {"amount": 100, "period": "Monthly"}}}
        }
    }
    prepared = prepare_node(node_record_assets_receives_benefits(), state)
    assert (
        f"Do you personally receive {programs}?"
        in prepared["task_messages"][0]["content"]
    )


def spoken(text):
    return [chunk({"content": text}), chunk(finish_reason="stop")]


@pytest.mark.asyncio
async def test_all_llm_records_flat_asset_facts_then_completes_category():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Do you have cash or bank accounts?"),
        tool_response(
            name="record_asset", arguments={"name": "savings account", "value": 2100}
        )[1:],
        spoken("Any other cash or bank accounts?"),
        tool_response(name="finish_asset_category", arguments={})[1:],
        spoken("Do you have non-retirement investments?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm,
            initial_node=node_record_assets_cash_accounts(),
            flush_timeout_secs=1,
        ) as session:
            await session.start()
            await session.send_user_turn("I have $2,100 in savings.")
            turn = await session.send_user_turn("No, nothing else.")
    assert turn.state["assets_cash_accounts"]["listing"] == [{"savings account": 2100}]
    assert turn.current_node == "record_assets_investments"
    assert turn.assistant_text == ("Do you have non-retirement investments?",)
    schemas = {
        t["function"]["name"]: t["function"]["parameters"] for t in requests[0]["tools"]
    }
    assert schemas["record_asset"]["properties"] == {
        "name": {"type": "string", "description": "Asset name, not JSON."},
        "value": {
            "type": "integer",
            "minimum": 0,
            "description": "Whole-dollar net value.",
        },
    }


@pytest.mark.asyncio
async def test_all_llm_asset_summary_correction_uses_flat_fields_and_requires_reconfirmation():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("You have $2,100 in savings. Is that right?"),
        tool_response(name="confirm_assets", arguments={"confirmed": False})[1:],
        spoken("What should change?"),
        tool_response(
            name="correct_asset",
            arguments={"name": "savings account", "value": 1900, "remove": False},
        )[1:],
        spoken("You have $1,900 in savings. Is that correct?"),
        tool_response(name="confirm_assets", arguments={"confirmed": True})[1:],
        spoken("Are you a US citizen?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm,
            initial_node=node_record_assets_list("savings account $2,100"),
            flush_timeout_secs=1,
        ) as session:
            session.flow_manager.state["assets_cash_accounts"] = {
                "listing": [{"savings account": 2100}]
            }
            await session.start()
            rejected = await session.send_user_turn("No, the amount is wrong.")
            updated = await session.send_user_turn("Savings should be $1,900.")
            turn = await session.send_user_turn("Yes.")
    assert "assets" not in rejected.state
    assert "assets" not in updated.state
    assert turn.state["assets"]["total_value"] == 1900
    assert turn.state["assets"]["listing"] == [{"savings account": 1900}]


@pytest.mark.asyncio
@pytest.mark.parametrize("expanded_name", [False, True])
async def test_all_llm_income_records_typed_packets_and_commits_only_after_confirmation(
    expanded_name,
):
    registry = PeopleRegistry()
    person = registry.register_caller(
        first="Avery", last="" if expanded_name else "Example"
    )
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income or benefits do you receive?"),
        tool_response(
            name="record_income_entry",
            arguments={
                "member_id": person.id,
                "category": "Employment",
                "amount": 1200,
                "period": "Monthly",
            },
        )[1:],
        spoken("Do you receive any other income or benefits?"),
        tool_response(
            name="finish_income_member",
            arguments={"member_id": person.id, "no_income": False},
        )[1:],
        spoken("You earn $1,200 a month. Is that correct?"),
        tool_response(name="confirm_income_summary", arguments={"confirmed": True})[1:],
        spoken("Do you receive Medicaid, SSI, or TANF?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(
                {
                    "people": registry.to_state(),
                    "household_members": {
                        "members": [
                            {
                                "name": "Avery Example",
                                "relationship": "self",
                                "is_caller": True,
                            }
                        ]
                    },
                    "household_composition": {
                        "number_of_adults": 1,
                        "number_of_children": 0,
                    },
                }
            )
            await session.start()
            draft = await session.send_user_turn("I earn $1,200 per month at my job.")
            summary = await session.send_user_turn("No, that's all.")
            committed = await session.send_user_turn("Yes, that's correct.")
    assert "income" not in draft.state
    assert "income" not in summary.state
    assert committed.state["income"]["monthly_amount"] == 1200
    assert committed.state["income"]["listing"] == {
        "Avery Example": {"Employment": {"amount": 1200, "period": "Monthly"}}
    }
    assert committed.current_node == "record_assets_receives_benefits"
    tools = {
        t["function"]["name"]: t["function"]["parameters"] for t in requests[0]["tools"]
    }
    assert tools["record_income_entry"]["properties"]["member_id"]["enum"] == [
        person.id
    ]
    assert any(
        m.get("content") == "I earn $1,200 per month at my job."
        for m in requests[4]["messages"]
    )
    summary_tools = {t["function"]["name"] for t in requests[4]["tools"]}
    assert (
        "record_income_entry" in summary_tools
    )  # Corrections must be recordable without an intermediate control call.
    # Keep the recording result so the model does not mistake the old answer
    # for an unrecorded fact when continuing this same conversation step.
    assert any(
        m.get("role") == "tool" and '"status": "success"' in m.get("content", "")
        for m in requests[2]["messages"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_field,bad_value",
    [
        ("member_id", "'person-1'"),
        ("amount", "1200"),
        ("category", "'Employment'"),
        ("period", "month"),
    ],
)
async def test_all_llm_does_not_silently_repair_malformed_income_arguments(
    bad_field, bad_value
):
    registry = PeopleRegistry()
    person = registry.register_caller(first="Avery", last="Example")
    valid = {
        "member_id": person.id,
        "category": "Employment",
        "amount": 1200,
        "period": "Monthly",
    }
    invalid = dict(valid, **{bad_field: bad_value})
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income do you receive?"),
        tool_response(name="record_income_entry", arguments=invalid)[1:],
        tool_response(name="record_income_entry", arguments=valid)[1:],
        spoken("Any other income or benefits?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(
                {
                    "people": registry.to_state(),
                    "household_members": {"members": registry.to_household_members()},
                }
            )
            await session.start()
            turn = await session.send_user_turn("I earn $1,200 monthly.")
    assert "income" not in turn.state
    assert turn.state["_llm_income"]["entries"] == [
        {
            "person_id": person.id,
            "category": "Employment",
            "amount": 1200,
            "period": "Monthly",
        }
    ]
    errors = [
        json.loads(m["content"])
        for m in requests[2]["messages"]
        if m.get("role") == "tool"
    ]
    assert errors[0]["status"] == "error"


@pytest.mark.asyncio
async def test_all_llm_preserves_volunteered_household_names_with_flat_tools():
    registry = PeopleRegistry()
    registry.register_caller(first="Avery", last="Example")
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("How many other adults and children live with you?"),
        tool_response(
            name="record_household_member",
            arguments={"name": "James", "relationship": "child"},
        )[1:],
        tool_response(
            name="record_household_member",
            arguments={"name": "Thomas", "relationship": "child"},
        )[1:],
        tool_response(
            name="propose_household_counts",
            arguments={"number_of_other_adults": 0, "number_of_children": 2},
        )[1:],
        spoken("One adult including you and two children. Correct?"),
        tool_response(
            name="confirm_household_composition", arguments={"confirmed": True}
        )[1:],
        spoken("What income or benefits do you receive?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm,
            initial_node=node_record_household_composition(),
            flush_timeout_secs=1,
        ) as session:
            session.flow_manager.state.update(
                {
                    "people": registry.to_state(),
                    "names": {
                        "names": [
                            {"first": "Avery", "last": "Example", "type": "Legal Name"}
                        ]
                    },
                }
            )
            await session.start()
            await session.send_user_turn("Just me and my children James and Thomas.")
            turn = await session.send_user_turn("Yes.")
    assert turn.state["household_composition"] == {
        "number_of_adults": 1,
        "number_of_children": 2,
    }
    assert [p["name"] for p in turn.state["household_members"]["members"]] == [
        "Avery Example",
        "James",
        "Thomas",
    ]
    assert turn.current_node == "record_income"


@pytest.mark.asyncio
@pytest.mark.parametrize("remove", [False, True])
async def test_all_llm_household_corrections_replace_or_remove_stale_members(remove):
    registry = PeopleRegistry()
    registry.register_caller(first="Avery", last="Example")
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("How many other adults and children live here?"),
        tool_response(
            name="record_household_member",
            arguments={"name": "James", "relationship": "child"},
        )[1:],
        tool_response(
            name="record_household_member",
            arguments={"name": "Thomas", "relationship": "child"},
        )[1:],
        tool_response(
            name="propose_household_counts",
            arguments={"number_of_other_adults": 0, "number_of_children": 2},
        )[1:],
        spoken("One adult and two children. Correct?"),
        tool_response(
            name="correct_household_member",
            arguments={"old_name": "James", "name": "Jamie", "remove": remove},
        )[1:],
        *(
            [
                tool_response(
                    name="propose_household_counts",
                    arguments={"number_of_other_adults": 0, "number_of_children": 1},
                )[1:]
            ]
            if remove
            else []
        ),
        spoken("Is this corrected household list right?"),
        tool_response(
            name="confirm_household_composition", arguments={"confirmed": True}
        )[1:],
        spoken("What income or benefits do you receive?"),
    ) as (api, _):
        llm._client = api
        async with TextSession(
            llm=llm,
            initial_node=node_record_household_composition(),
            flush_timeout_secs=1,
        ) as session:
            session.flow_manager.state.update(
                {
                    "people": registry.to_state(),
                    "names": {
                        "names": [
                            {"first": "Avery", "last": "Example", "type": "Legal Name"}
                        ]
                    },
                }
            )
            await session.start()
            await session.send_user_turn("Me and James and Thomas, my children.")
            await session.send_user_turn(
                "James does not live here." if remove else "James should be Jamie."
            )
            turn = await session.send_user_turn("Yes.")
    expected = (
        ["Avery Example", "Thomas"] if remove else ["Avery Example", "Jamie", "Thomas"]
    )
    assert [p["name"] for p in turn.state["household_members"]["members"]] == expected
    assert turn.state["household_composition"]["number_of_children"] == (
        1 if remove else 2
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("zero_as_entry", [False, True])
async def test_all_llm_zero_income_requires_expenses_and_summary_confirmation(
    zero_as_entry,
):
    registry = PeopleRegistry()
    person = registry.register_caller(first="Avery", last="Example")
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income or benefits do you receive?"),
        *(
            [
                tool_response(
                    name="record_income_entry",
                    arguments={
                        "member_id": person.id,
                        "category": "Employment",
                        "amount": 0,
                        "period": "Monthly",
                    },
                )[1:]
            ]
            if zero_as_entry
            else []
        ),
        tool_response(
            name="finish_income_member",
            arguments={"member_id": person.id, "no_income": not zero_as_entry},
        )[1:],
        spoken("How do you pay essential expenses?"),
        tool_response(
            name="record_essential_expenses",
            arguments={"explanation": "My family helps me."},
        )[1:],
        spoken("You have no income and family helps with expenses. Is that right?"),
        tool_response(name="confirm_income_summary", arguments={"confirmed": True})[1:],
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
            no_income = await session.send_user_turn("No income or benefits.")
            expenses = await session.send_user_turn("My family helps me.")
            turn = await session.send_user_turn("Yes.")
    assert "income" not in no_income.state
    assert "income" not in expenses.state
    assert turn.state["income"]["monthly_amount"] == 0
    assert turn.state["income"]["essential_expenses"] == "My family helps me."


@pytest.mark.asyncio
async def test_all_llm_unknown_income_is_not_recorded_as_zero_child_support():
    registry = PeopleRegistry()
    person = registry.register_caller(first="Avery", last="Example")
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income or benefits do you receive?"),
        tool_response(
            name="record_unknown_income",
            arguments={"member_id": person.id, "source": "Child Support"},
        )[1:],
        spoken("Do you receive any other income or benefits?"),
        tool_response(
            name="finish_income_member",
            arguments={"member_id": person.id, "no_income": False},
        )[1:],
        spoken("You receive child support, but its amount is unknown. Is that right?"),
        tool_response(name="confirm_income_summary", arguments={"confirmed": True})[1:],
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
                "I get child support but cannot provide its amount."
            )
            await session.send_user_turn("No other income or benefits.")
            turn = await session.send_user_turn("Yes.")
    assert turn.state["income"]["listing"] == {
        "Avery Example": {"Income Not Provided": {"amount": 0, "period": "Monthly"}}
    }
    assert "essential_expenses" not in turn.state["income"]


@pytest.mark.asyncio
async def test_all_llm_income_correction_is_reconfirmed_before_commit():
    registry = PeopleRegistry()
    person = registry.register_caller(first="Avery", last="Example")
    entry = {
        "member_id": person.id,
        "category": "Employment",
        "amount": 1200,
        "period": "Monthly",
    }
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income do you receive?"),
        tool_response(name="record_income_entry", arguments=entry)[1:],
        spoken("Anything else?"),
        tool_response(
            name="finish_income_member",
            arguments={"member_id": person.id, "no_income": False},
        )[1:],
        spoken("You earn $1,200 monthly. Correct?"),
        tool_response(name="confirm_income_summary", arguments={"confirmed": False})[
            1:
        ],
        spoken("What should change?"),
        tool_response(name="record_income_entry", arguments=dict(entry, amount=950))[
            1:
        ],
        spoken("You earn $950 monthly. Correct?"),
        tool_response(name="confirm_income_summary", arguments={"confirmed": True})[1:],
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
            await session.send_user_turn("I earn $1,200 monthly.")
            await session.send_user_turn("Nothing else.")
            await session.send_user_turn("No, wait.")
            corrected = await session.send_user_turn("My job income is $950 monthly.")
            turn = await session.send_user_turn("Yes.")
    assert "income" not in corrected.state
    assert turn.state["income"]["monthly_amount"] == 950


@pytest.mark.asyncio
async def test_all_llm_party_name_correction_replaces_instead_of_appending():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Who is on the other side?"),
        tool_response(
            name="record_individual_party", arguments={"first": "John", "last": "Smith"}
        )[1:],
        spoken("Do you know optional details?"),
        tool_response(name="finish_party_details", arguments={})[1:],
        tool_response(
            name="correct_party",
            arguments={"party_number": 1, "remove": False, "last": "Smyth"},
        )[1:],
        tool_response(
            name="finish_adverse_parties",
            arguments={"confirmed": True, "caller_quote": "Yes."},
        )[1:],
        spoken("Have you experienced domestic violence?"),
    ) as (api, _requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_adverse_parties(), flush_timeout_secs=1
        ) as session:
            await session.start()
            await session.send_user_turn("John Smith.")
            summary_turn = await session.send_user_turn("I don't know.")
            assert summary_turn.assistant_text == (
                "John Smith. Is the list complete and correct?",
            )
            corrected_turn = await session.send_user_turn(
                "The last name is Smyth, not Smith."
            )
            assert corrected_turn.assistant_text == (
                "John Smyth. Is the list complete and correct?",
            )
            turn = await session.send_user_turn("Yes.")
    assert turn.state["adverse_parties"]["adverse_parties"] == [
        {"first": "John", "last": "Smyth"}
    ]


@pytest.mark.asyncio
async def test_all_llm_collects_unknown_optional_party_details_without_validation_error():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Who is on the other side?"),
        tool_response(
            name="record_individual_party",
            # Undeclared model fields must not bypass the flat phone parameter.
            arguments={
                "first": "Aldous",
                "last": "Snow",
                "phones": [{"number": "+14345550147"}],
            },
        )[1:],
        spoken("Do you know his phone number, birth date, or suffix?"),
        tool_response(name="finish_party_details", arguments={})[1:],
        tool_response(
            name="finish_adverse_parties",
            arguments={"confirmed": True, "caller_quote": "Yes, and nobody else."},
        )[1:],
        spoken("Have you experienced domestic violence?"),
    ) as (api, _requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_adverse_parties(), flush_timeout_secs=1
        ) as session:
            await session.start()
            await session.send_user_turn("My husband Aldous Snow.")
            summary_turn = await session.send_user_turn(
                "I don't know any of those details."
            )
            assert summary_turn.assistant_text == (
                "Aldous Snow. Is the list complete and correct?",
            )
            turn = await session.send_user_turn("Yes, and nobody else.")
    assert turn.state["adverse_parties"]["adverse_parties"] == [
        {"first": "Aldous", "last": "Snow"}
    ]


@pytest.mark.asyncio
async def test_all_llm_multiple_adverse_parties_in_one_turn_queues_details_and_reads_back_both():
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Who is on the other side?"),
        tool_response(
            name="record_organization_party",
            arguments={"organization_name": "Franklin Properties LLC"},
        )[1:],
        tool_response(
            name="record_individual_party",
            arguments={"first": "Gerald", "last": "Franklin"},
        )[1:],
        spoken(
            "Do you know the business phone number or an individual contact for Franklin Properties LLC?"
        ),
        tool_response(name="finish_party_details", arguments={})[1:],
        spoken("Do you know Gerald Franklin's phone number, date of birth, or suffix?"),
        tool_response(name="finish_party_details", arguments={})[1:],
        tool_response(
            name="finish_adverse_parties",
            arguments={"confirmed": True, "caller_quote": "Okay, sounds good."},
        )[1:],
        spoken("Have you experienced domestic violence?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_adverse_parties(), flush_timeout_secs=1
        ) as session:
            await session.start()
            await session.send_user_turn("Franklin Properties LLC and Gerald Franklin.")
            await session.send_user_turn("I don't have that information.")
            summary_turn = await session.send_user_turn("I don't know.")
            assert summary_turn.assistant_text == (
                "Franklin Properties LLC; Gerald Franklin. Is the list complete and correct?",
            )
            turn = await session.send_user_turn("Okay, sounds good.")
    assert turn.state["adverse_parties"]["adverse_parties"] == [
        {"organization_name": "Franklin Properties LLC"},
        {"first": "Gerald", "last": "Franklin"},
    ]
    assert turn.current_node == "record_domestic_violence"
    assert not any(
        '"status": "error"' in m.get("content", "")
        for r in requests
        for m in r["messages"]
        if m.get("role") == "tool"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_phone", ["8665345243", "+14345550126"])
async def test_all_llm_proposes_valid_caller_id_on_phone_entry(caller_phone):
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    normalized = caller_phone if caller_phone.startswith("+1") else f"+1{caller_phone}"
    async with replay_client(
        tool_response(
            name="propose_callback_number",
            arguments={"phone_number": normalized},
        )[1:],
        tool_response(
            name="record_phone_number",
            arguments={
                "phone_number": normalized,
                "caller_quote": "Yes, that is correct.",
            },
        )[1:],
        spoken("Is that a mobile, home, work, or other number?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm,
            initial_node=node_record_phone_number(),
            caller_phone_number=caller_phone,
            flush_timeout_secs=1,
        ) as session:
            t0 = await session.start()
            assert t0.current_node == "record_phone_number"
            assert t0.assistant_text == (
                f"Your callback number is {' '.join(normalized.removeprefix('+1'))}. Is that correct?",
            )
            t1 = await session.send_user_turn("Yes, that is correct.")
    assert t1.current_node == "record_phone_type"
    assert t1.state["phone"] == {
        "is_valid": True,
        "phone_number": normalized,
    }
    entry_prompt = json.dumps(requests[0]["messages"])
    assert f"Caller ID callback number on file: {normalized}" in entry_prompt
    appended_tasks = [
        m["content"]
        for m in requests[1]["messages"][len(requests[0]["messages"]) :]
        if m.get("role") == "user"
    ]
    assert appended_tasks
    assert not any("Caller ID callback number on file" in msg for msg in appended_tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_phone", ["", "anonymous"])
async def test_all_llm_asks_for_callback_number_when_caller_id_missing_or_invalid(
    caller_phone,
):
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Could you please provide your callback number?"),
        tool_response(
            name="propose_callback_number",
            arguments={"phone_number": "4345550126"},
        )[1:],
        tool_response(
            name="record_phone_number",
            arguments={
                "phone_number": "4345550126",
                "caller_quote": "Yes, that is correct.",
            },
        )[1:],
        spoken("Is that a mobile, home, work, or other number?"),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm,
            initial_node=node_record_phone_number(),
            caller_phone_number=caller_phone,
            flush_timeout_secs=1,
        ) as session:
            t0 = await session.start()
            assert t0.current_node == "record_phone_number"
            assert t0.assistant_text == (
                "Could you please provide your callback number?",
            )
            t1 = await session.send_user_turn("434-555-0126")
            assert t1.current_node == "record_phone_number"
            t2 = await session.send_user_turn("Yes, that is correct.")
    assert t2.current_node == "record_phone_type"
    assert t2.state["phone"] == {
        "is_valid": True,
        "phone_number": "+14345550126",
    }
    entry_prompt = json.dumps(requests[0]["messages"])
    assert "No valid caller ID callback number is on file." in entry_prompt
    assert "Caller ID callback number on file" not in entry_prompt
