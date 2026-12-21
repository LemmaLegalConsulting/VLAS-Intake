"""Flat household recording operations for the all-LLM Flow profile."""

from typing import Any

from pipecat.flows import FlowManager

from intake_bot.all_llm_flow import _error, _tool
from intake_bot.people import ROLE_HOUSEHOLD_MEMBER, PeopleRegistry


def _roster_complete(state: dict[str, Any]) -> bool:
    counts = state.get("household_composition", {})
    adults, children = counts.get("number_of_adults"), counts.get("number_of_children")
    members = state.get("_llm_household", [])
    return (
        type(adults) is int
        and type(children) is int
        and adults >= 1
        and children >= 0
        and len(members) == adults + children
        and all(
            p.get("relationship")
            and (p.get("name") or p.get("name_status") in ("unknown", "declined"))
            for p in members
        )
    )


def _after_recording(flow: FlowManager):
    from intake_bot.nodes.nodes import node_record_household_members

    if flow.current_node == "record_household_members" and _roster_complete(flow.state):
        return node_record_household_members()
    return None


def household_step(key: str, state: dict[str, Any]):
    from intake_bot.nodes import nodes

    if "_llm_household" not in state:
        registry = PeopleRegistry.from_state(state)
        known = state.get("household_members_known", {}).get("members", [])
        caller = registry.caller_record()
        members = list(known)
        if caller is not None and not any(p.get("is_caller") for p in members):
            members.insert(
                0,
                {
                    "name": caller.display_name,
                    "relationship": "self",
                    "is_caller": True,
                },
            )
        state["_llm_household"] = members
    record = _tool(
        "record_household_member",
        "Record one explicitly named member of the financial household. Do not add excluded_people.",
        {
            "caller_spellings": nodes.CALLER_SPELLINGS_PROPERTY,
            "name": {"type": "string"},
            "relationship": {
                "type": "string",
                "description": "Relationship to caller; use child if gender was not stated.",
            },
            "adverse_party_name": {
                "type": "string",
                "description": "Only an explicitly confirmed match to a named adverse party.",
            },
        },
        ["caller_spellings", "name", "relationship"],
        _record_member,
    )
    unnamed = _tool(
        "record_unnamed_household_member",
        "Record a real household member whose name is explicitly unknown or declined, without inventing a name or changing counts. Reuse their roster position on retries.",
        {
            "member_number": {
                "type": "integer",
                "minimum": 2,
                "description": "One-based position in household_draft, including caller at 1. Append at the next position; reuse it for the same unnamed member.",
            },
            "relationship": {
                "type": "string",
                "description": "The supplied relationship, or adult/child when only age group is known. Use adult, not other adult or unnamed adult, for an unspecified adult relationship.",
            },
            "name_status": {
                "type": "string",
                "enum": ["unknown", "declined"],
                "description": "Use declined when the caller chooses not to name this person. Use unknown when the caller says they do not know the name. Neither status describes income.",
            },
        },
        ["member_number", "relationship", "name_status"],
        _record_unnamed_member,
    )
    counts = _tool(
        "propose_household_counts",
        "Propose the financial household counts; the next step asks for confirmation.",
        {
            "number_of_other_adults": {
                "type": "integer",
                "minimum": 0,
                "description": "Excludes the caller and people excluded for causing harm.",
            },
            "number_of_children": {"type": "integer", "minimum": 0},
            "include_dv_excluded": {
                "type": "boolean",
                "description": "True only if caller explicitly requests re-inclusion, not just says the person lives here.",
            },
        },
        ["number_of_other_adults", "number_of_children"],
        _propose_counts,
    )
    correction = _tool(
        "correct_household_member",
        "Rename, correct the relationship of, or remove one existing draft member. Then reconfirm.",
        {
            "caller_spellings": nodes.CALLER_SPELLINGS_PROPERTY,
            "old_name": {
                "type": "string",
                "description": "Exact existing name in household_draft. Use member_number instead for an unnamed member.",
            },
            "member_number": {"type": "integer", "minimum": 2},
            "name": {"type": "string"},
            "relationship": {"type": "string"},
            "remove": {"type": "boolean"},
        },
        ["caller_spellings", "remove"],
        _correct_member,
    )
    if key == "confirm_household_composition":
        pending = state.get("_pending_household_composition", {})
        return (
            (
                f"Ask the caller to confirm these financial household totals, including the caller in adults: {pending}. "
                "On yes call confirm_household_composition(confirmed=true). For corrected counts call propose_household_counts; "
                "the new counts must be confirmed in a later turn. Keep the caller out of number_of_other_adults. "
                "If excluded_people are present, explain that these are people counted for the financial calculation, not everyone physically at the address. "
                "Explicitly say whom this calculation leaves out before asking for confirmation; do not ask to undo the exclusion. "
                "If another adult was reported but their identity is unclear, ask whether this is the excluded spouse before confirming the total; do not assume. "
                "A reply 'yes, excluding my spouse' still means leave that spouse out. Mere co-residence never requests re-inclusion. "
                "If the caller reports names, record each before proposing corrected counts. "
                "For an explicitly unknown or declined name, use record_unnamed_household_member; keep that person in the financial household. "
                "For a mistaken name or a person who should be removed, use correct_household_member rather than appending a new member."
            ),
            [nodes.confirm_household_composition, record, unnamed, correction, counts],
        )
    if key == "record_household_members":
        return (
            (
                f"The counts are already confirmed: {state.get('household_composition', {})}. "
                "Do not ask adult or child counts again unless the caller corrects them. "
                + (
                    "The household roster now covers the confirmed counts. Summarize this roster, including unnamed members, and ask for confirmation. There are no missing people to collect: do not ask new adult/child counts or whether any children live here. "
                    if _roster_complete(state)
                    else "Complete household_draft using those counts. Ask only for the missing people's names or relationships. "
                )
                + "The caller is already included; do not ask their name again. Use record_household_member for each new person. "
                "Match caller-spelled names by resemblance and use exact letters (copying spelled letters into caller_spellings). "
                "Do not assume an adverse party is a household member or re-add anyone in excluded_people. "
                "If an excluded person was mistakenly saved in household_draft, FIRST remove them with correct_household_member(remove=true), "
                "then propose corrected counts. Explain the financial calculation rather than asking to re-add them. "
                "Use correct_household_member to rename or remove mistaken entries, not record_household_member. "
                "If a name is unknown or declined, use record_unnamed_household_member with their roster position and actual relationship. "
                "Keep that person in the counts; never invent a name or drop them. Do not repeatedly request a refused or unknown name. "
                "Refer to unnamed people by relationship, not internal IDs or financial-listing labels. "
                "Read back the complete roster, including unnamed members and their name status, and ask for confirmation; then call confirm_household_members(confirmed=true). "
                "Do not ask income questions until the confirmation tool successfully starts the income step."
            ),
            [
                record,
                unnamed,
                correction,
                counts,
                _tool(
                    "confirm_household_members",
                    "Commit the complete household roster after caller confirmation.",
                    {
                        "confirmed": {"type": "boolean"},
                        "include_dv_excluded": {"type": "boolean"},
                    },
                    ["confirmed"],
                    _confirm_members,
                ),
            ],
        )
    return (
        (
            "Ask how many OTHER adults and how many children under 18 are in the financial household. "
            "The caller is added automatically, so 'me and my two children' is 0 other adults, 2 children. "
            "Leave out excluded_people even if they live here. Explain that this is the financial household calculation and name the excluded relationship gently. "
            "For example, a caller and an excluded spouse count as 0 other adults. Do not ask the caller to re-add them. "
            "If a name is explicitly unknown or declined, use record_unnamed_household_member with that person's roster position; do not invent names or drop people. "
            "If the caller volunteers names or relationships, FIRST save each with record_household_member, "
            "then call propose_household_counts with the stated counts. Do not stringify a member list. "
            "Retain the latest answer across tool calls; do not re-ask counts already provided. "
            "If a count is unclear, ask only for that count. No confirmation is required until the next step."
        ),
        [record, unnamed, correction, counts],
    )


async def _record_member(args: dict[str, Any], flow: FlowManager):
    name, relationship = args.get("name"), args.get("relationship")
    if (
        not isinstance(name, str)
        or not name.strip()
        or not isinstance(relationship, str)
        or not relationship.strip()
    ):
        return _error("Provide the actual member's name and relationship as strings.")
    from intake_bot.nodes.nodes import (
        _is_placeholder_household_member_name,
        unapplied_caller_spelling,
    )

    if _is_placeholder_household_member_name(name):
        return _error(
            "Do not invent a name. For an explicitly unknown or declined name, use record_unnamed_household_member with the person's roster position and relationship."
        )
    if spelled := unapplied_caller_spelling(args.get("caller_spellings"), [name]):
        return _error(
            f'Caller spelled "{spelled}", which is not used in "{name}". '
            f'Replace the matching name part with "{spelled}" and call record_household_member again.'
        )
    members = flow.state["_llm_household"]
    existing = next((p for p in members if p["name"] == name), None)
    if existing is not None:
        existing["relationship"] = relationship
        if args.get("adverse_party_name"):
            existing["adverse_party_name"] = args["adverse_party_name"]
    else:
        member = {"name": name, "relationship": relationship, "is_caller": False}
        if args.get("adverse_party_name"):
            member["adverse_party_name"] = args["adverse_party_name"]
        members.append(member)
    return {"status": "success", "household_draft": members}, _after_recording(flow)


async def _record_unnamed_member(args: dict[str, Any], flow: FlowManager):
    members = flow.state["_llm_household"]
    number, relationship, status = (
        args.get("member_number"),
        args.get("relationship"),
        args.get("name_status"),
    )
    if type(number) is not int or not 2 <= number <= len(members) + 1:
        return _error(
            "Use the existing unnamed member's one-based roster position or the next position to append; caller is position 1."
        )
    if (
        not isinstance(relationship, str)
        or not relationship.strip()
        or status not in ("unknown", "declined")
    ):
        return _error(
            "Supply the stated relationship and an explicit name_status of unknown or declined."
        )
    existing = members[number - 1] if number <= len(members) else None
    if existing is not None and not existing.get("name_status"):
        return _error(
            "That roster position already has a named person. Do not overwrite them or change the confirmed counts."
        )
    registry = PeopleRegistry.from_state(flow.state)
    record = registry.register_household_member(
        name="",
        relationship=relationship,
        name_status=status,
        member_id=existing.get("member_id") if existing else None,
    )
    member = {
        "name": "",
        "relationship": relationship,
        "is_caller": False,
        "name_status": status,
        "member_id": record.id,
    }
    if existing is None:
        members.append(member)
    else:
        members[number - 1] = member
    flow.state["people"] = registry.to_state()
    return {
        "status": "success",
        "household_draft": members,
        "confirmed_counts": flow.state.get("household_composition"),
        "next": "Retain this unnamed person in the already confirmed counts above. Do not ask for adult or child counts again. If the roster covers those counts, confirm the whole roster and use confirm_household_members after the caller confirms it; do not propose the same counts again. Unknown identity is flagged for review, not a completed human handoff.",
    }, _after_recording(flow)


async def _correct_member(args: dict[str, Any], flow: FlowManager):
    members = flow.state["_llm_household"]
    number = args.get("member_number")
    if number is not None:
        member = (
            members[number - 1]
            if type(number) is int and 2 <= number <= len(members)
            else None
        )
    else:
        member = next(
            (p for p in members if p.get("name") and p["name"] == args.get("old_name")),
            None,
        )
    if member is None or type(args.get("remove")) is not bool:
        return _error(
            "Use an exact existing old_name, or member_number for an unnamed person, and a boolean remove."
        )
    if member.get("is_caller"):
        return _error(
            "The caller cannot be removed or renamed through the household draft. Their legal name was confirmed separately."
        )
    name, relationship = (
        args.get("name", member["name"]),
        args.get("relationship", member["relationship"]),
    )
    if not args["remove"]:
        from intake_bot.nodes.nodes import (
            _is_placeholder_household_member_name,
            unapplied_caller_spelling,
        )

        if (
            not isinstance(name, str)
            or not name.strip()
            or _is_placeholder_household_member_name(name)
            or not isinstance(relationship, str)
            or not relationship.strip()
        ):
            return _error(
                "Use an actual corrected name and relationship, not a placeholder. Use record_unnamed_household_member to retain an unknown or declined name."
            )
        if spelled := unapplied_caller_spelling(args.get("caller_spellings"), [name]):
            return _error(
                f'Caller spelled "{spelled}", which is not used in "{name}". '
                f'Replace the matching name part with "{spelled}" and call correct_household_member again.'
            )
    if (
        any(p is not member and p["name"] == name for p in members)
        and not args["remove"]
    ):
        return _error(
            "That name already exists in the draft. Clarify which person should remain."
        )
    registry = PeopleRegistry.from_state(flow.state)
    record = (
        registry.record_by_id(member["member_id"])
        if member.get("member_id")
        else registry.find_household_member(member["name"])
    )
    if args["remove"]:
        members.remove(member)
        if record is not None:
            record.roles = [
                role for role in record.roles if role != ROLE_HOUSEHOLD_MEMBER
            ]
        flow.state.pop("_pending_household_composition", None)
    else:
        member.update(name=name, relationship=relationship)
        member.pop("name_status", None)
        if record is not None:
            registry.register_household_member(
                name=name, relationship=relationship, member_id=record.id
            )
        pending = flow.state.get("_pending_household_composition")
        if pending is not None:
            pending["known_members"] = [p for p in members if not p.get("is_caller")]
    flow.state["people"] = registry.to_state()
    return {
        "status": "success",
        "household_draft": members,
        "next": "Propose corrected counts if membership changed, then reconfirm the corrected roster.",
    }, None


async def _propose_counts(args: dict[str, Any], flow: FlowManager):
    from intake_bot.nodes.nodes import record_household_composition

    members = flow.state.get("_llm_household", [])
    adults, children = (
        args.get("number_of_other_adults"),
        args.get("number_of_children"),
    )
    if (
        type(adults) is not int
        or type(children) is not int
        or type(args.get("include_dv_excluded", False)) is not bool
    ):
        return _error(
            "Supply integer adult and child counts and a boolean include_dv_excluded if needed."
        )
    confirmed = flow.state.get("household_composition", {})
    if (
        flow.current_node == "record_household_members"
        and not args.get("include_dv_excluded", False)
        and confirmed.get("number_of_adults") == adults + 1
        and confirmed.get("number_of_children") == children
    ):
        return {
            "status": "success",
            "counts_unchanged": True,
            "household_draft": members,
            "next": "These counts are unchanged and already confirmed. Stay in the household roster step, not a new count-confirmation step. If the caller has confirmed this roster, use confirm_household_members; otherwise ask only for its missing information or confirmation.",
        }, None
    result, next_node = await record_household_composition(
        flow,
        number_of_other_adults=adults,
        number_of_children=children,
        known_members=[p for p in members if not p.get("is_caller")],
        include_dv_excluded=args.get("include_dv_excluded", False),
    )
    if isinstance(result, dict) and result.get("status") == "error":
        result = {
            **result,
            "recovery": "Review excluded_people and household_draft. An error is not permission to ask to undo an exclusion. If the caller only said an excluded person lives here, remove that person from the draft with correct_household_member, then propose counts for the remaining people. Only an explicit request to re-include changes that decision.",
        }
    return result, next_node


async def _confirm_members(args: dict[str, Any], flow: FlowManager):
    from intake_bot.nodes.nodes import (
        node_record_household_members,
        record_household_members,
    )

    if args.get("confirmed") is not True:
        return {"status": "success"}, node_record_household_members()
    result, next_node = await record_household_members(
        flow,
        members=flow.state["_llm_household"],
        include_dv_excluded=args.get("include_dv_excluded", False),
    )
    if next_node is not None:
        flow.state.pop("_llm_household", None)
    return result, next_node
