"""Normalization shared by identity readbacks and name recording."""

import unicodedata
from collections.abc import Mapping, Sequence

from intake_bot.models.validator import NameTypeValue


def fold_name(text: str) -> str:
    """Ignore accents for matching, except ñ, which is a distinct letter."""
    decomposed = unicodedata.normalize("NFD", text)
    decomposed = decomposed.replace("n\u0303", "ñ").replace("N\u0303", "Ñ")
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def normalize_additional_names(
    names: Sequence[object], existing_names: Sequence[object]
) -> list[object]:
    """Inherit only the legal surname, and only for nicknames that omit one."""
    first = existing_names[0] if existing_names else None
    legal_last = first.get("last") if isinstance(first, Mapping) else None
    if not isinstance(legal_last, str) or not legal_last.strip():
        return list(names)
    return [
        {**name, "last": legal_last}
        if isinstance(name, Mapping)
        and name.get("type") == NameTypeValue.NICKNAME.value
        and not str(name.get("last") or "").strip()
        else name
        for name in names
    ]
