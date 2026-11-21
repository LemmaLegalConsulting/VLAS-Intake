"""Distinct income sources through HTTP/SSE, Pipecat dispatch and Flow turns."""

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
async def test_separate_jobs_in_one_category_survive_retry_and_confirmation():
    registry = PeopleRegistry()
    registry.register_caller(first="Avery", last="Example")
    cafe = {
        "member_id": "person-1",
        "category": "Employment",
        "source_label": "cafe job",
        "amount": 800,
        "period": "Monthly",
    }
    library = {**cafe, "source_label": "library job", "amount": 600}
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("What income or benefits do you receive?"),
        model_call("record_income_entry", cafe, "cafe"),
        model_call("record_income_entry", library, "library"),
        model_call("record_income_entry", library, "library-retry"),
        model_call(
            "finish_income_member",
            {"member_id": "person-1", "no_income": False},
            "done",
        ),
        spoken("Your cafe pays $800 and library pays $600 monthly. Correct?"),
        model_call("confirm_income_summary", {"confirmed": True}, "confirm"),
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
            draft = await session.send_user_turn(
                "My cafe job pays $800 and my library job pays $600 monthly. That is all."
            )
            assert "income" not in draft.state
            turn = await session.send_user_turn("Yes, correct.")
    assert turn.current_node == "record_assets_receives_benefits"
    assert turn.state["income"]["monthly_amount"] == 1400
    assert turn.state["income"]["listing"]["Avery Example"] == {
        "Employment": {"amount": 1400, "period": "Monthly"}
    }


def two_jobs():
    return summary_state(
        [
            {**entry("person-1", "Employment", 800), "source_label": "cafe job"},
            {**entry("person-1", "Employment", 600), "source_label": "library job"},
            entry("person-2", "Child Support", 200),
        ],
        [],
    )


async def income_correction(
    state, calls, caller_reply="Correct the library job.", *, confirm=True
):
    llm = AllLLMService(api_key="test-key", base_url="http://127.0.0.1:9/v1")
    async with replay_client(
        spoken("Your cafe pays $800 and library pays $600 monthly. Correct?"),
        *calls,
        spoken("Here is the corrected income summary. Is it correct?"),
        *(
            [
                model_call("confirm_income_summary", {"confirmed": True}, "confirm"),
                spoken("Do you receive Medicaid, SSI, or TANF?"),
            ]
            if confirm
            else []
        ),
    ) as (api, requests):
        llm._client = api
        async with TextSession(
            llm=llm, initial_node=node_record_income(), flush_timeout_secs=1
        ) as session:
            session.flow_manager.state.update(state)
            await session.start()
            draft = await session.send_user_turn(caller_reply)
            assert "income" not in draft.state
            turn = await session.send_user_turn("Yes, correct.") if confirm else draft
    return draft, turn, requests


@pytest.mark.asyncio
async def test_mixed_period_jobs_use_exact_annual_amount_before_monthly_conversion():
    state = two_jobs()
    state["_llm_income"]["entries"][1].update(amount=150, period="Weekly")
    _, turn, _ = await income_correction(state, [])
    # $800/month + $150/week = $17,400/year; Casey adds $200/month.
    assert turn.state["income"]["monthly_amount"] == 1650
    assert turn.state["income"]["listing"]["Avery Example"] == {
        "Employment": {"amount": 17400, "period": "Annually"}
    }


@pytest.mark.asyncio
async def test_correcting_one_job_keeps_other_job_and_other_member():
    arguments = {
        "member_id": "person-1",
        "category": "Employment",
        "source_label": "library job",
        "amount": 450,
        "period": "Monthly",
    }
    _, turn, _ = await income_correction(
        two_jobs(),
        [
            model_call("correct_income_entry", arguments, "correct"),
            model_call("correct_income_entry", arguments, "retry"),
        ],
        "The library job pays $450 monthly, not $600. The cafe is unchanged.",
    )
    assert turn.state["income"]["monthly_amount"] == 1450
    assert turn.state["income"]["listing"] == {
        "Avery Example": {"Employment": {"amount": 1250, "period": "Monthly"}},
        "Casey": {"Child Support": {"amount": 200, "period": "Monthly"}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("resolve", [False, True])
async def test_one_unavailable_job_keeps_other_known_job_and_exact_resolution(resolve):
    arguments = {
        "member_id": "person-1",
        "source": "Employment",
        "source_label": "library job",
        "income_status": "declined",
    }
    calls = [
        model_call("record_unknown_income", arguments, "unavailable"),
        model_call("record_unknown_income", arguments, "retry"),
    ]
    if resolve:
        calls.append(
            model_call(
                "correct_income_entry",
                {
                    "member_id": "person-1",
                    "category": "Employment",
                    "source_label": "library job",
                    "amount": 450,
                    "period": "Monthly",
                },
                "resolve",
            )
        )
    _, turn, _ = await income_correction(two_jobs(), calls)
    income = turn.state["income"]
    if resolve:
        assert income["monthly_amount"] == 1450
        assert not income.get("requires_review")
        assert not income.get("unprovided_details")
        assert income["listing"]["Avery Example"] == {
            "Employment": {"amount": 1250, "period": "Monthly"}
        }
    else:
        assert income["monthly_amount"] == 1000
        assert income["requires_review"] is True
        assert income.get("is_eligible") is None
        assert income["listing"]["Avery Example"] == {
            "Employment": {"amount": 800, "period": "Monthly"},
            "Income Not Provided": {"amount": 0, "period": "Monthly"},
        }
        assert income["unprovided_details"] == [
            {
                "person_id": "person-1",
                "source": "Employment",
                "source_label": "library job",
                "income_status": "declined",
            }
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable", [False, True])
async def test_removing_one_job_keeps_other_job_in_same_category(unavailable):
    calls = []
    if unavailable:
        calls.append(
            model_call(
                "record_unknown_income",
                {
                    "member_id": "person-1",
                    "source": "Employment",
                    "source_label": "library job",
                },
                "unknown",
            )
        )
    calls.extend(
        [
            model_call("confirm_income_summary", {"confirmed": False}, "correction"),
            model_call(
                "remove_income_entry",
                {
                    "member_id": "person-1",
                    "category": "Employment",
                    "source_label": "library job",
                    "source_no_longer_received": True,
                },
                "remove",
            ),
        ]
    )
    _, turn, _ = await income_correction(
        two_jobs(), calls, "I no longer have the library job."
    )
    assert turn.state["income"]["monthly_amount"] == 1000
    assert not turn.state["income"].get("unprovided_details")
    assert turn.state["income"]["listing"]["Avery Example"] == {
        "Employment": {"amount": 800, "period": "Monthly"}
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation",
    [
        "record_income_entry",
        "correct_income_entry",
        "record_unknown_income",
        "remove_income_entry",
    ],
)
@pytest.mark.parametrize("label", ["omitted", None, "", 42])
async def test_ambiguous_or_invalid_source_label_rejects_without_mutating_draft(
    operation, label
):
    state = two_jobs()
    if operation == "remove_income_entry":
        state["_llm_income"]["phase"] = "correction"
    arguments = {"member_id": "person-1"}
    if label != "omitted":
        arguments["source_label"] = label
    if operation == "record_unknown_income":
        arguments["source"] = "Employment"
    else:
        arguments.update(category="Employment", amount=450, period="Monthly")
    if operation == "remove_income_entry":
        arguments["source_no_longer_received"] = True
    expected = copy.deepcopy(state["_llm_income"])
    draft, turn, requests = await income_correction(
        state,
        [model_call(operation, arguments, "ambiguous")],
        "The employment needs a correction.",
        confirm=False,
    )
    assert draft.state["_llm_income"] == expected
    results = [
        json.loads(m["content"])
        for m in requests[-1]["messages"]
        if m["role"] == "tool"
    ]
    assert results[-1]["status"] == "error"
    assert "income" not in turn.state


@pytest.mark.asyncio
async def test_resolving_one_of_two_unavailable_jobs_retains_other_job_and_whole_refusal():
    state = two_jobs()
    state["_llm_income"]["entries"] = [
        entry("person-1"),
        entry("person-2", "Child Support", 200),
    ]
    state["_llm_income"]["unknown_sources"] = [
        {"person_id": "person-1", "income_status": "declined"},
        {"person_id": "person-1", "source": "Employment", "source_label": "cafe job"},
        {
            "person_id": "person-1",
            "source": "Employment",
            "source_label": "library job",
        },
    ]
    _, turn, _ = await income_correction(
        state,
        [
            model_call(
                "correct_income_entry",
                {
                    "member_id": "person-1",
                    "category": "Employment",
                    "source_label": "library job",
                    "amount": 600,
                    "period": "Monthly",
                },
                "known-library",
            )
        ],
    )
    income = turn.state["income"]
    assert income["monthly_amount"] == 800
    assert income["requires_review"] is True
    assert income.get("is_eligible") is None
    assert income["unprovided_details"] == [
        {"person_id": "person-1", "income_status": "declined"},
        {"person_id": "person-1", "source": "Employment", "source_label": "cafe job"},
    ]
    assert income["listing"]["Avery Example"] == {
        "Employment": {"amount": 600, "period": "Monthly"},
        "Income Not Provided": {"amount": 0, "period": "Monthly"},
    }


@pytest.mark.asyncio
async def test_explicit_no_income_correction_clears_all_jobs_only_for_corrected_member():
    draft, turn, _ = await income_correction(
        two_jobs(),
        [
            model_call(
                "finish_income_member",
                {"member_id": "person-1", "no_income": True},
                "none",
            )
        ],
        "Actually I receive no income or benefits at all; both job entries were mistaken. Casey is unchanged.",
    )
    assert draft.state["_llm_income"]["no_income_ids"] == ["person-1"]
    assert not any(
        e["person_id"] == "person-1" for e in draft.state["_llm_income"]["entries"]
    )
    assert turn.state["income"]["monthly_amount"] == 200
    # The existing downstream validator omits zero-only members in mixed listings.
    assert "Avery Example" not in turn.state["income"]["listing"]
    assert turn.state["income"]["listing"]["Casey"] == {
        "Child Support": {"amount": 200, "period": "Monthly"}
    }


@pytest.mark.asyncio
async def test_whole_member_unavailability_cannot_take_a_source_label():
    state = two_jobs()
    expected = copy.deepcopy(state["_llm_income"])
    draft, _, requests = await income_correction(
        state,
        [
            model_call(
                "record_unknown_income",
                {
                    "member_id": "person-1",
                    "income_status": "declined",
                    "source_label": "library job",
                },
                "invalid-scope",
            )
        ],
        confirm=False,
    )
    assert draft.state["_llm_income"] == expected
    results = [
        json.loads(m["content"])
        for m in requests[-1]["messages"]
        if m["role"] == "tool"
    ]
    assert results[-1]["status"] == "error"


@pytest.mark.asyncio
async def test_optional_completion_argument_tracks_whole_member_unavailability():
    _, turn, requests = await income_correction(
        two_jobs(),
        [
            model_call(
                "record_unknown_income",
                {"member_id": "person-1", "income_status": "declined"},
                "refusal",
            ),
            model_call(
                "finish_income_member",
                {
                    "member_id": "person-1",
                    "no_income": False,
                    "finances_now_complete": True,
                },
                "complete",
            ),
        ],
        "I changed my mind twice. The two reported jobs are now my complete financial information.",
    )

    def finish_properties(request):
        return next(
            t["function"]["parameters"]["properties"]
            for t in request["tools"]
            if t["function"]["name"] == "finish_income_member"
        )

    assert "finances_now_complete" not in finish_properties(requests[0])
    # Request 1 selects the refusal; request 2 follows its tool result.
    assert "finances_now_complete" in finish_properties(requests[2])
    assert "finances_now_complete" not in finish_properties(requests[3])
    assert turn.state["income"]["monthly_amount"] == 1600
    assert not turn.state["income"].get("unprovided_details")
