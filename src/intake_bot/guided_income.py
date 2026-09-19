"""Draft accumulation for the guided income interview.

The interview collects one bounded packet at a time and keeps every entry in a
draft until the caller confirms the summary. Only the compatibility adapter
(``to_income_listing``) converts the draft into the existing name-keyed
household-income shape, and that conversion happens at commit time.
"""

from __future__ import annotations

from typing import Any

INTERVIEW_STATE_KEY = "_income_interview"

NO_INCOME_CATEGORY = "No Household Income"
INCOME_NOT_PROVIDED_CATEGORY = "Income Not Provided"


def empty_interview(recipient_ids: list[str] | None = None) -> dict[str, Any]:
    return {
        "recipient_ids": list(recipient_ids or []),
        "entries": [],
        "no_income_ids": [],
        "current_recipient_index": 0,
        "essential_expenses": "",
    }


def load_interview(state: dict[str, Any]) -> dict[str, Any] | None:
    interview = state.get(INTERVIEW_STATE_KEY)
    if not isinstance(interview, dict):
        return None
    if not {"recipient_ids", "entries", "no_income_ids"} <= interview.keys():
        return None
    return interview


def start_interview(state: dict[str, Any], recipient_ids: list[str]) -> dict[str, Any]:
    interview = empty_interview(recipient_ids)
    state[INTERVIEW_STATE_KEY] = interview
    return interview


def clear_interview(state: dict[str, Any]) -> None:
    state.pop(INTERVIEW_STATE_KEY, None)


def current_recipient_id(interview: dict[str, Any]) -> str | None:
    recipients = interview.get("recipient_ids", [])
    index = interview.get("current_recipient_index", 0)
    if not isinstance(index, int) or index < 0 or index >= len(recipients):
        return None
    return recipients[index]


def advance_recipient(interview: dict[str, Any]) -> None:
    recipients = interview.get("recipient_ids", [])
    index = interview.get("current_recipient_index", 0)
    if isinstance(index, int) and index < len(recipients):
        interview["current_recipient_index"] = index + 1


def _entry_key(person_id: str, category: str) -> tuple[str, str]:
    return person_id, category.strip().casefold()


def add_entry(
    interview: dict[str, Any],
    person_id: str,
    category: str,
    amount: int,
    period: str,
) -> None:
    entries = interview.setdefault("entries", [])
    category = category.strip()
    target_key = _entry_key(person_id, category)
    for entry in entries:
        if _entry_key(entry["person_id"], entry["category"]) == target_key:
            entry["amount"] = amount
            entry["period"] = period
            unmark_no_income(interview, person_id)
            return
    entries.append(
        {
            "person_id": person_id,
            "category": category,
            "amount": amount,
            "period": period,
        }
    )
    unmark_no_income(interview, person_id)


def mark_no_income(interview: dict[str, Any], person_id: str) -> None:
    interview["entries"] = [
        entry
        for entry in interview.get("entries", [])
        if entry["person_id"] != person_id
    ]
    no_income_ids = interview.setdefault("no_income_ids", [])
    if person_id not in no_income_ids:
        no_income_ids.append(person_id)


def unmark_no_income(interview: dict[str, Any], person_id: str) -> None:
    interview["no_income_ids"] = [
        candidate
        for candidate in interview.get("no_income_ids", [])
        if candidate != person_id
    ]


def apply_correction(
    interview: dict[str, Any],
    person_id: str,
    category: str,
    amount: int | None = None,
    period: str | None = None,
    *,
    remove: bool = False,
) -> bool:
    """Update one income entry. Returns whether a matching entry was found."""
    entries = interview.setdefault("entries", [])
    target_key = _entry_key(person_id, category)
    for entry in entries:
        if _entry_key(entry["person_id"], entry["category"]) != target_key:
            continue
        if remove:
            entries.remove(entry)
            return True
        if amount is not None:
            entry["amount"] = amount
        if period is not None:
            entry["period"] = period
        return True
    if remove:
        return False
    add_entry(
        interview,
        person_id,
        category,
        amount if amount is not None else 0,
        period or "Monthly",
    )
    return True


def remaining_member_ids(
    interview: dict[str, Any], household_ids: list[str]
) -> list[str]:
    """Household members not yet classified as income recipients or no-income."""
    covered = set(interview.get("recipient_ids", [])) | set(
        interview.get("no_income_ids", [])
    )
    return [member_id for member_id in household_ids if member_id not in covered]


def has_any_positive_income(interview: dict[str, Any]) -> bool:
    return any(
        isinstance(entry.get("amount"), int) and entry["amount"] > 0
        for entry in interview.get("entries", [])
    )


def has_any_reported_income(interview: dict[str, Any]) -> bool:
    """Whether any member reported income, including an unknown amount.

    The essential-expenses follow-up is only required when the whole household
    reports no income. An ``Income Not Provided`` entry means income exists
    but the amount is unknown, so it must not trigger that follow-up.
    """
    return bool(interview.get("entries"))


def recipient_entries(
    interview: dict[str, Any], person_id: str
) -> list[dict[str, Any]]:
    return [
        entry
        for entry in interview.get("entries", [])
        if entry["person_id"] == person_id
    ]


def to_income_listing(
    interview: dict[str, Any], name_by_id: dict[str, str]
) -> dict[str, dict[str, dict[str, Any]]]:
    """Adapt the confirmed draft into the existing name-keyed listing shape."""
    listing: dict[str, dict[str, dict[str, Any]]] = {}
    for entry in interview.get("entries", []):
        name = name_by_id.get(entry["person_id"])
        if not name:
            continue
        listing.setdefault(name, {})[entry["category"]] = {
            "amount": entry["amount"],
            "period": entry["period"],
        }
    for person_id in interview.get("no_income_ids", []):
        name = name_by_id.get(person_id)
        if not name:
            continue
        listing[name] = {
            NO_INCOME_CATEGORY: {"amount": 0, "period": "Monthly"},
        }
    return listing


_PERIOD_PHRASES = {
    "Annually": "a year",
    "Monthly": "a month",
    "Weekly": "a week",
    "Biweekly": "every two weeks",
    "Semi-Monthly": "twice a month",
    "Quarterly": "each quarter",
}


def summary_sentences(
    interview: dict[str, Any],
    name_by_id: dict[str, str],
    caller_id: str | None,
) -> list[str]:
    """Build short spoken sentences for the one-time income summary."""
    sentences: list[str] = []

    for entry in interview.get("entries", []):
        name = name_by_id.get(entry["person_id"])
        if not name:
            continue
        if entry["category"] == INCOME_NOT_PROVIDED_CATEGORY:
            if entry["person_id"] == caller_id:
                sentences.append("you receive income but did not provide the amount")
            else:
                sentences.append(
                    f"{name} receives income but did not provide the amount"
                )
            continue
        period = _PERIOD_PHRASES.get(entry["period"], str(entry["period"]).lower())
        if entry["person_id"] == caller_id:
            sentences.append(
                f"you receive ${entry['amount']:,} {period} from {entry['category']}"
            )
        else:
            sentences.append(
                f"{name} receives ${entry['amount']:,} {period} from {entry['category']}"
            )

    for person_id in interview.get("no_income_ids", []):
        name = name_by_id.get(person_id)
        if not name:
            continue
        if person_id == caller_id:
            sentences.append("no income for you")
        else:
            sentences.append(f"no income for {name}")

    return sentences


def format_summary(sentences: list[str]) -> str:
    if not sentences:
        return ""
    if len(sentences) == 1:
        return sentences[0]
    return f"{', '.join(sentences[:-1])} and {sentences[-1]}"
