"""Income draft storage, source identity, and category-listing adapter.

The model supplies source labels; this module never interprets caller text.
Distinct jobs share a category, not an identity. Legacy unlabelled single-source
operations remain valid, but cannot silently target several labelled sources.
"""

from typing import Any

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


def _entry_key(person_id: str, category: str) -> tuple[str, str]:
    return person_id, category.strip().casefold()


def unmark_no_income(interview: dict[str, Any], person_id: str) -> None:
    interview["no_income_ids"] = [
        candidate
        for candidate in interview.get("no_income_ids", [])
        if candidate != person_id
    ]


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


def source_label(
    draft: dict[str, Any], member_id: str, category: str, args: dict[str, Any]
) -> str | None:
    if "source_label" in args:
        label = args["source_label"]
        if not isinstance(label, str) or not label.strip():
            raise ValueError("source_label must be a nonempty string when supplied.")
        return label.strip()
    labels = {
        item.get("source_label")
        for item in draft["entries"]
        if item["person_id"] == member_id and item["category"] == category
    } | {
        item.get("source_label")
        for item in draft.get("unknown_sources", [])
        if item["person_id"] == member_id and item.get("source") == category
    }
    if len(labels) > 1:
        raise ValueError(
            "Several sources share this category. Supply the exact source_label "
            "from income_draft; clarify which source if the caller did not say. "
            "Nothing was changed."
        )
    return next(iter(labels), None)


def matches_source(item, member_id, category, label, *, category_key="category"):
    return (
        item["person_id"] == member_id
        and item.get(category_key) == category
        and item.get("source_label") == label
    )


def record_source(draft, member_id, category, label, amount, period):
    entry = {
        "person_id": member_id,
        "category": category,
        "amount": amount,
        "period": period,
    }
    if label is not None:
        entry["source_label"] = label
    for index, previous in enumerate(draft["entries"]):
        if matches_source(previous, member_id, category, label):
            draft["entries"][index] = entry
            break
    else:
        draft["entries"].append(entry)
    unmark_no_income(draft, member_id)


def income_listing(draft, names):
    """Combine distinct sources only at the downstream category-listing seam.

    Same-period sources retain that period. Mixed periods use exact whole-dollar
    annual amounts, leaving monthly conversion to the existing income validator.
    No per-source monthly rounding or model-generated arithmetic is needed.
    """
    annual_payments = {
        "Annually": 1,
        "Quarterly": 4,
        "Monthly": 12,
        "Semi-Monthly": 24,
        "Biweekly": 26,
        "Weekly": 52,
    }
    groups = {}
    for entry in draft["entries"]:
        groups.setdefault((entry["person_id"], entry["category"]), []).append(entry)
    entries = []
    for (member_id, category), sources in groups.items():
        periods = {item["period"] for item in sources}
        period = sources[0]["period"] if len(periods) == 1 else "Annually"
        amount = sum(
            item["amount"]
            * (1 if len(periods) == 1 else annual_payments[item["period"]])
            for item in sources
        )
        entries.append(
            {
                "person_id": member_id,
                "category": category,
                "amount": amount,
                "period": period,
            }
        )
    return to_income_listing({**draft, "entries": entries}, names)
