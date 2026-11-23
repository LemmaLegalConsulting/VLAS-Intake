"""Isolated household corrections while an all-LLM income draft is active.

Reuse the household operations against draft state. Only their successful
confirmation back to income publishes that state and reconciles income by stable
person ID. Caller interpretation and every tool choice remain model-owned.
"""

import copy
from typing import Any, cast

from pipecat.flows import FlowManager
from pipecat.flows.types import FlowsFunctionSchema

from intake_bot.people import PeopleRegistry

# The only household fields published by a confirmed review. Other intake facts
# and the suspended income draft are never replaced by the review's snapshot.
_HOUSEHOLD_KEYS = (
    "people",
    "household_composition",
    "household_members",
    "household_members_known",
    "household_identity_review",
    "_pending_household_composition",
)


class _ReviewFlow:
    def __init__(self, flow: FlowManager, state: dict[str, Any]):
        self.state = state
        self._flow = flow

    def __getattr__(self, name):
        return getattr(self._flow, name)


def review_tool():
    from intake_bot.all_llm_flow import _tool

    return _tool(
        "review_household",
        "Reopen the financial household when the caller corrects its members or counts. Do not remove income instead or assign a new person's income to an existing member.",
        {
            "correction": {
                "type": "string",
                "description": "Copy the caller's entire household correction verbatim, including all sentences about names, finances, sources, amounts and frequencies. Do not summarize or omit facts: the income interview resumes from this note.",
            }
        },
        ["correction"],
        _open_review,
    )


def guard_income_tools(tools):
    for tool in tools:
        tool.handler = _income_handler(tool.handler)
    return tools


def _income_handler(handler):
    async def apply(args, flow):
        from intake_bot.all_llm_flow import _error

        if "_llm_household_review" in flow.state:
            return _error(
                "Confirm the corrected household before changing or confirming income. The suspended income draft was not changed."
            )
        return await handler(args, flow)

    return apply


async def _open_review(args, flow):
    from intake_bot.all_llm_flow import _error
    from intake_bot.nodes.nodes import node_record_household_members

    correction = args.get("correction")
    if not isinstance(correction, str) or not correction.strip():
        return _error(
            "Supply the caller's actual household correction as a nonempty string."
        )
    if flow.current_node != "record_income" or "_llm_income" not in flow.state:
        return _error("Household review requires an active income interview.")
    if "_llm_household_review" not in flow.state:
        state = dict(flow.state)
        for key in _HOUSEHOLD_KEYS:
            if key in state:
                state[key] = copy.deepcopy(state[key])
        state.pop("_llm_income", None)
        state.pop("_pending_household_composition", None)
        registry = PeopleRegistry.from_state(state)
        state["_llm_household"] = copy.deepcopy(
            state.get("household_members", {}).get(
                "members", registry.to_household_members()
            )
        )
        # Named members need stable IDs too, especially when a name is corrected.
        for member in state["_llm_household"]:
            record = (
                registry.record_by_id(member["member_id"])
                if member.get("member_id")
                else registry.find_household_member(member["name"])
            )
            if record is not None:
                member["member_id"] = record.id
        flow.state["_llm_household_review"] = {"state": state, "correction": correction}
        flow.state["_llm_income"]["phase"] = "household_review"
        flow.state.pop("income", None)
    return {"status": "success"}, node_record_household_members()


def review_step(key, state):
    from intake_bot.all_llm_flow import _tool
    from intake_bot.all_llm_household import household_step
    from intake_bot.nodes import nodes

    review = state["_llm_household_review"]
    instruction, tools = household_step(key, review["state"])
    instruction = (
        "This is a correction to an already interviewed household. Apply the caller's household_correction_request with the household tools before confirming, not the old roster. Reuse all supplied facts; do not ask the caller to repeat them. "
        "When counts change, propose the corrected counts. Read back the entire corrected roster AND counts together before asking for confirmation. Income will be reconciled only after household confirmation, then separately reconfirmed. "
        + instruction
    )
    wrapped = []
    for tool in tools:
        if tool is nodes.confirm_household_composition:
            tool = _tool(
                "confirm_household_composition",
                "Confirm the corrected financial household roster and counts together.",
                {"confirmed": {"type": "boolean"}},
                ["confirmed"],
                _confirm_counts,
            )
        if not isinstance(tool, FlowsFunctionSchema):
            raise TypeError(
                "Household review requires a bounded recording or confirmation tool."
            )
        tool.handler = _review_handler(tool.name, tool.handler)
        wrapped.append(tool)
    return instruction, wrapped


async def _confirm_counts(args, flow):
    from intake_bot.nodes.nodes import confirm_household_composition

    return await confirm_household_composition(flow, confirmed=args["confirmed"])


def _review_handler(name, handler):
    async def apply(args, flow):
        from intake_bot.all_llm_flow import _error

        if name.startswith("confirm_") and type(args.get("confirmed")) is not bool:
            return _error(
                "confirmed must be an explicit boolean from the caller's answer."
            )
        if type(args.get("include_dv_excluded", False)) is not bool:
            return _error(
                "include_dv_excluded must be a boolean, not a string or number."
            )
        review = flow.state["_llm_household_review"]
        draft_flow = cast(FlowManager, _ReviewFlow(flow, review["state"]))
        result, next_node = await handler(args, draft_flow)
        if next_node is not None and next_node.get("name") == "record_income":
            _commit_review(flow, review)
        return result, next_node

    return apply


def _commit_review(flow, review):
    from intake_bot.all_llm_flow import _income_summary_phase

    state = review["state"]
    ids = [p.id for p in PeopleRegistry.from_state(state).household_member_records()]
    draft = flow.state["_llm_income"]
    changed_membership = set(draft["recipient_ids"]) != set(ids)
    for key in _HOUSEHOLD_KEYS:
        if key in state:
            flow.state[key] = state[key]
        else:
            flow.state.pop(key, None)
    for key in ("entries", "unknown_sources"):
        if key in draft:
            draft[key] = [item for item in draft[key] if item["person_id"] in ids]
    for key in ("completed_ids", "no_income_ids"):
        draft[key] = [member_id for member_id in draft[key] if member_id in ids]
    draft["recipient_ids"] = ids
    draft["current_recipient_index"] = 0
    if changed_membership:
        # The old household's expense explanation is not assumed to cover a
        # different household. The existing no-income rule decides if needed.
        draft["essential_expenses"] = ""
    draft["phase"] = (
        _income_summary_phase(draft)
        if all(p in draft["completed_ids"] for p in ids)
        else "collect"
    )
    draft["household_correction"] = review["correction"]
    flow.state.pop("_llm_household_review")
    flow.state.pop("_llm_household", None)
    flow.state.pop("income", None)
