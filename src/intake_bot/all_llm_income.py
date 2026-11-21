"""Source identity and category-listing adapter for the all-LLM income draft.

The model supplies source labels; this module never interprets caller text.
Distinct jobs share a category, not an identity. Legacy unlabelled single-source
operations remain valid, but cannot silently target several labelled sources.
"""

from typing import Any

from intake_bot.guided_income import to_income_listing, unmark_no_income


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
