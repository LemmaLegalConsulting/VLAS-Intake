from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from intake_bot.utils.globals import DATA_DIR

LocalityInfo = dict[str, Any]

_NON_VA_STATE_NAMES: dict[str, str] = {
    "alabama": "Alabama",
    "al": "Alabama",
    "alaska": "Alaska",
    "ak": "Alaska",
    "arizona": "Arizona",
    "az": "Arizona",
    "arkansas": "Arkansas",
    "ar": "Arkansas",
    "california": "California",
    "ca": "California",
    "colorado": "Colorado",
    "co": "Colorado",
    "connecticut": "Connecticut",
    "ct": "Connecticut",
    "delaware": "Delaware",
    "de": "Delaware",
    "florida": "Florida",
    "fl": "Florida",
    "georgia": "Georgia",
    "ga": "Georgia",
    "hawaii": "Hawaii",
    "hi": "Hawaii",
    "idaho": "Idaho",
    "id": "Idaho",
    "illinois": "Illinois",
    "il": "Illinois",
    "indiana": "Indiana",
    "in": "Indiana",
    "iowa": "Iowa",
    "ia": "Iowa",
    "kansas": "Kansas",
    "ks": "Kansas",
    "kentucky": "Kentucky",
    "ky": "Kentucky",
    "louisiana": "Louisiana",
    "la": "Louisiana",
    "maine": "Maine",
    "me": "Maine",
    "maryland": "Maryland",
    "md": "Maryland",
    "massachusetts": "Massachusetts",
    "ma": "Massachusetts",
    "michigan": "Michigan",
    "mi": "Michigan",
    "minnesota": "Minnesota",
    "mn": "Minnesota",
    "mississippi": "Mississippi",
    "ms": "Mississippi",
    "missouri": "Missouri",
    "mo": "Missouri",
    "montana": "Montana",
    "mt": "Montana",
    "nebraska": "Nebraska",
    "ne": "Nebraska",
    "nevada": "Nevada",
    "nv": "Nevada",
    "new hampshire": "New Hampshire",
    "nh": "New Hampshire",
    "new jersey": "New Jersey",
    "nj": "New Jersey",
    "new mexico": "New Mexico",
    "nm": "New Mexico",
    "new york": "New York",
    "ny": "New York",
    "north carolina": "North Carolina",
    "nc": "North Carolina",
    "carolina del norte": "North Carolina",
    "carolina del sur": "South Carolina",
    "nueva york": "New York",
    "nuevo mexico": "New Mexico",
    "nueva jersey": "New Jersey",
    "pensilvania": "Pennsylvania",
    "virginia occidental": "West Virginia",
    "distrito de columbia": "District of Columbia",
    "north dakota": "North Dakota",
    "nd": "North Dakota",
    "ohio": "Ohio",
    "oh": "Ohio",
    "oklahoma": "Oklahoma",
    "ok": "Oklahoma",
    "oregon": "Oregon",
    "or": "Oregon",
    "pennsylvania": "Pennsylvania",
    "pa": "Pennsylvania",
    "rhode island": "Rhode Island",
    "ri": "Rhode Island",
    "south carolina": "South Carolina",
    "sc": "South Carolina",
    "south dakota": "South Dakota",
    "sd": "South Dakota",
    "tennessee": "Tennessee",
    "tn": "Tennessee",
    "texas": "Texas",
    "tx": "Texas",
    "utah": "Utah",
    "ut": "Utah",
    "vermont": "Vermont",
    "vt": "Vermont",
    "washington": "Washington",
    "washington state": "Washington",
    "wa": "Washington",
    "west virginia": "West Virginia",
    "wv": "West Virginia",
    "wisconsin": "Wisconsin",
    "wi": "Wisconsin",
    "wyoming": "Wyoming",
    "wy": "Wyoming",
    "district of columbia": "District of Columbia",
    "dc": "District of Columbia",
    "washington dc": "District of Columbia",
    "puerto rico": "Puerto Rico",
    "pr": "Puerto Rico",
    "guam": "Guam",
    "gu": "Guam",
    "us virgin islands": "U.S. Virgin Islands",
    "vi": "U.S. Virgin Islands",
    "american samoa": "American Samoa",
    "as": "American Samoa",
    "northern mariana islands": "Northern Mariana Islands",
    "mp": "Northern Mariana Islands",
}


def normalize_text(text: str) -> str:
    ascii_text = (
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    )
    return re.sub(r"\s+", " ", ascii_text.strip().lower())


def _locality_key(text: str) -> str:
    locality = re.sub(r"[, ]+(?:commonwealth of virginia|virginia|va)$", "", text)
    locality = re.sub(r"^(?:the|el|la)\s+", "", locality)
    for prefix, kind in (
        ("county of ", "county"),
        ("city of ", "city"),
        ("condado de ", "county"),
        ("ciudad de ", "city"),
    ):
        if locality.startswith(prefix):
            return f"{locality.removeprefix(prefix)} {kind}"
    return locality


def non_va_state_name(text: str) -> str | None:
    """Resolve an explicitly named state, never a state mentioned within a sentence."""
    state_key = normalize_text(text.replace(".", "").replace(",", " "))
    return _NON_VA_STATE_NAMES.get(state_key)


class ReferenceDataLoader:
    """
    Singleton-like loader for reference data used throughout the intake system.
    Loads once and caches all data to avoid repeated file I/O.
    """

    _instance = None
    _data: dict | None = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if ReferenceDataLoader._data is None:
            self._load_data()

    @classmethod
    def _load_data(cls):
        """Load all reference data from consolidated YAML file."""
        ref_file = Path(DATA_DIR) / "reference_data.yml"
        try:
            if not ref_file.exists():
                raise FileNotFoundError(
                    f"""Reference data file not found: {ref_file}"""
                )
            with open(ref_file) as f:
                ReferenceDataLoader._data = yaml.safe_load(f)
            logger.debug(f"""Loaded reference data from {ref_file}""")
        except Exception:  # noqa: BLE001 - unavailable reference data degrades to empty
            logger.error("Error loading reference data")
            ReferenceDataLoader._data = {}

    @property
    def virginia_localities(self) -> dict[str, LocalityInfo]:
        data = ReferenceDataLoader._data or {}
        return data.get("virginia_localities", {})

    @property
    def official_name_normalizations(self) -> dict[str, str]:
        data = ReferenceDataLoader._data or {}
        raw = data.get("official_name_normalizations", {})
        return {normalize_text(k): v for k, v in raw.items()}

    @property
    def ambiguous_names(self) -> dict[str, list[str]]:
        data = ReferenceDataLoader._data or {}
        raw = data.get("ambiguous_names", {})
        return {normalize_text(k): v for k, v in raw.items()}

    @property
    def income_categories(self) -> list[str]:
        data = ReferenceDataLoader._data or {}
        return data.get("income_categories", [])

    @property
    def legal_problem_codes(self) -> dict[str, str]:
        data = ReferenceDataLoader._data or {}
        return data.get("legal_problem_codes", {})

    def get_all(self) -> dict:
        return ReferenceDataLoader._data or {}

    @property
    def classifier_taxonomy(self) -> list[str]:
        return sorted(self.legal_problem_codes.keys())

    def label_for_legal_problem_code(self, code: str) -> str | None:
        code = code.strip()
        for label, full_entry in self.legal_problem_codes.items():
            if full_entry == code:
                return label
        for label, full_entry in self.legal_problem_codes.items():
            entry_prefix, _, _ = full_entry.partition(" ")
            if entry_prefix == code:
                return label
        return None

    def legal_problem_code_from_label(self, label: str) -> str | None:
        return self.legal_problem_codes.get(label.strip())

    def resolve_service_area(self, location: str) -> dict[str, Any]:
        """Look up the incident locality or a standalone incident state; never parse sentences."""
        result: dict[str, Any] = {
            "outcome": "unknown",
            "canonical_name": None,
            "fips": None,
            "is_eligible": None,
            "candidates": [],
            "match_type": None,
        }
        text = normalize_text(location).strip(".,!?;: ")
        if not text:
            return result

        locality = _locality_key(text)
        localities = self.virginia_localities
        canonical = next(
            (name for name in localities if normalize_text(name) == locality),
            self.official_name_normalizations.get(locality),
        )
        if canonical is not None and canonical in localities:
            info = localities[canonical]
            eligible = info["is_eligible"]
            return {
                **result,
                "outcome": "exact_match" if eligible else "unserved",
                "canonical_name": canonical,
                "fips": info["fips"],
                "is_eligible": eligible,
                "match_type": "canonical",
            }
        # Never scan a sentence for a state: it could describe residence.
        state_name = non_va_state_name(text)
        if state_name is not None:
            return {
                **result,
                "outcome": "unserved",
                "canonical_name": state_name,
                "is_eligible": False,
                "match_type": "state",
            }

        candidates = self.ambiguous_names.get(locality)
        if candidates:
            return {
                **result,
                "outcome": "ambiguous",
                "candidates": candidates,
                "match_type": "ambiguous",
            }

        # Bare matches can suggest a clarification, not decide coverage.
        candidates = [
            name
            for name in localities
            if normalize_text(name.rsplit(" ", 1)[0]) == locality
        ]
        if len(candidates) == 1:
            return {
                **result,
                "outcome": "suggested",
                "canonical_name": candidates[0],
                "candidates": candidates,
                "match_type": "bare_name",
            }
        if candidates:
            return {
                **result,
                "outcome": "ambiguous",
                "candidates": candidates,
                "match_type": "bare_name",
            }
        return {**result, "outcome": "unresolved_service_area"}
