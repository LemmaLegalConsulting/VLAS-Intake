"""Canonical people registry for guided intake.

The registry gives every individual or organization a stable identity within a
call so household, adverse-party, and income steps refer to the same person
instead of asking the caller to reintroduce them. It is intentionally the only
place that merges identities: matching names alone never links records, and an
adverse party is linked to a household member only when the caller explicitly
confirms that they are the same person.

The registry is not a replacement for the downstream models or the
LegalServer payload. ``to_household_members`` and ``to_adverse_parties`` are
the compatibility adapters that produce the existing shapes at the boundary.
"""

from __future__ import annotations

import unicodedata
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, TypeAdapter

PersonKind = Literal["individual", "organization"]
NameStatus = Literal["unknown", "declined"]


def household_income_key(member: dict[str, Any]) -> str:
    """Legacy financial-listing key, never a fabricated personal name."""
    if member.get("name_status") in ("unknown", "declined"):
        return f"Unnamed household member ({member['member_id']})"
    return member["name"]


ROLE_CALLER = "caller"
ROLE_HOUSEHOLD_MEMBER = "household_member"
ROLE_ADVERSE_PARTY = "adverse_party"
ROLE_DV_EXCLUDED = "dv_excluded"

_ROLE_ORDER = (
    ROLE_CALLER,
    ROLE_HOUSEHOLD_MEMBER,
    ROLE_ADVERSE_PARTY,
    ROLE_DV_EXCLUDED,
)


def normalize_person_name(name: str) -> str:
    normalized = (
        unicodedata.normalize("NFKD", name)
        .encode("ascii", "ignore")
        .decode("ascii")
        .casefold()
    )
    return " ".join(normalized.split())


def _join_name_parts(*parts: str | None) -> str:
    return " ".join(part.strip() for part in parts if part and part.strip())


class PersonRecord(BaseModel):
    """A confirmed person or organization in the current call."""

    id: str
    kind: PersonKind = "individual"
    full_name: str = ""
    name_status: NameStatus | None = None
    first: str | None = None
    middle: str | None = None
    last: str | None = None
    suffix: str | None = None
    organization_name: str | None = None
    dob: date | None = None
    phones: list[dict[str, Any]] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    relationship: str | None = None
    is_caller: bool = False
    roles: list[str] = Field(default_factory=list)
    linked_person_ids: list[str] = Field(default_factory=list)

    @property
    def display_name(self) -> str:
        return self.organization_name or self.full_name

    @property
    def income_key(self) -> str:
        return household_income_key(
            {
                "name": self.display_name,
                "name_status": self.name_status,
                "member_id": self.id,
            }
        )

    @property
    def normalized_name(self) -> str:
        return normalize_person_name(self.display_name)

    def has_role(self, role: str) -> bool:
        return role in self.roles

    def add_role(self, role: str) -> None:
        if role not in self.roles:
            self.roles.append(role)
            self.roles.sort(key=lambda value: _ROLE_ORDER.index(value))


class PeopleRegistry:
    """Stable identities for one call, serializable into ``state["people"]``."""

    STATE_KEY = "people"

    def __init__(self, people: list[PersonRecord] | None = None) -> None:
        self._records: list[PersonRecord] = [
            record.model_copy() for record in people or []
        ]
        self._next_index = self._next_person_index()

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> PeopleRegistry:
        raw = state.get(cls.STATE_KEY)
        if raw is None:
            return cls()
        if isinstance(raw, dict):
            raw = raw.get("people", [])
        if not isinstance(raw, list):
            return cls()
        records = []
        for item in raw:
            if isinstance(item, PersonRecord):
                records.append(item)
            elif isinstance(item, dict):
                records.append(PersonRecord.model_validate(item))
        return cls(records)

    def to_state(self) -> dict[str, Any]:
        return {
            "people": [
                record.model_dump(exclude_none=True, mode="json")
                for record in self._records
            ]
        }

    def records(self) -> list[PersonRecord]:
        return list(self._records)

    def record_by_id(self, member_id: str) -> PersonRecord | None:
        return next(
            (record for record in self._records if record.id == member_id), None
        )

    def caller_record(self) -> PersonRecord | None:
        return next((record for record in self._records if record.is_caller), None)

    def household_member_records(self) -> list[PersonRecord]:
        caller = self.caller_record()
        members = [
            record
            for record in self._records
            if record.has_role(ROLE_HOUSEHOLD_MEMBER) and record is not caller
        ]
        if caller is None:
            return members
        return [caller, *members]

    def household_member_names(self) -> list[str]:
        return [record.display_name for record in self.household_member_records()]

    def adverse_party_records(self) -> list[PersonRecord]:
        return [
            record for record in self._records if record.has_role(ROLE_ADVERSE_PARTY)
        ]

    def dv_excluded_records(self) -> list[PersonRecord]:
        return [record for record in self._records if record.has_role(ROLE_DV_EXCLUDED)]

    def _next_person_index(self) -> int:
        highest = 0
        for record in self._records:
            _, _, suffix = record.id.partition("-")
            if suffix.isdigit():
                highest = max(highest, int(suffix))
        return highest + 1

    def _new_id(self) -> str:
        person_id = f"person-{self._next_index}"
        self._next_index += 1
        return person_id

    @staticmethod
    def _name_matches(candidate: str, normalized_name: str) -> bool:
        if not candidate or not normalized_name:
            return False
        if candidate == normalized_name:
            return True
        candidate_tokens = set(candidate.split())
        query_tokens = set(normalized_name.split())
        return bool(candidate_tokens) and (
            candidate_tokens <= query_tokens or query_tokens <= candidate_tokens
        )

    @staticmethod
    def _normalized_names(record: PersonRecord) -> list[str]:
        names = [record.normalized_name]
        names.extend(normalize_person_name(alias) for alias in record.aliases)
        return [name for name in names if name]

    def _matches(self, record: PersonRecord, normalized_name: str) -> bool:
        return any(
            self._name_matches(candidate, normalized_name)
            for candidate in self._normalized_names(record)
        )

    def _find_unique(
        self, records: list[PersonRecord], name: str
    ) -> PersonRecord | None:
        normalized_name = normalize_person_name(name)
        if not normalized_name:
            return None
        exact = [
            record
            for record in records
            if normalized_name in self._normalized_names(record)
        ]
        candidates = exact or [
            record for record in records if self._matches(record, normalized_name)
        ]
        if len(candidates) != 1:
            return None
        return candidates[0]

    def find_household_member(self, name: str) -> PersonRecord | None:
        return self._find_unique(self.household_member_records(), name)

    def find_adverse_party(self, name: str) -> PersonRecord | None:
        return self._find_unique(self.adverse_party_records(), name)

    def find_dv_excluded(self, name: str) -> PersonRecord | None:
        return self._find_unique(self.dv_excluded_records(), name)

    def register_caller(
        self,
        first: str,
        middle: str | None = None,
        last: str = "",
        suffix: str | None = None,
    ) -> PersonRecord:
        full_name = _join_name_parts(first, middle, last, suffix)
        caller = self.caller_record()
        if caller is None:
            caller = PersonRecord(id=self._new_id(), full_name=full_name)
            self._records.append(caller)
        caller.full_name = full_name
        caller.first = first or None
        caller.middle = middle or None
        caller.last = last or None
        caller.suffix = suffix or None
        caller.is_caller = True
        caller.relationship = caller.relationship or "self"
        caller.add_role(ROLE_CALLER)
        caller.add_role(ROLE_HOUSEHOLD_MEMBER)
        return caller

    def register_household_member(
        self,
        name: str,
        relationship: str | None = None,
        *,
        is_caller: bool = False,
        adverse_party_name: str | None = None,
        member_id: str | None = None,
        name_status: NameStatus | None = None,
    ) -> PersonRecord:
        if member_id is not None and self.record_by_id(member_id) is None:
            raise ValueError(
                "member_id must identify an existing person; never silently replace an unknown ID."
            )
        if name_status is None and not name.strip():
            raise ValueError(
                "An unnamed member needs an explicit unknown or declined name status."
            )
        if name_status is not None:
            if name_status not in ("unknown", "declined"):
                raise ValueError("Use an unknown or declined name status.")
            if name.strip() or is_caller or adverse_party_name:
                raise ValueError(
                    "An unnamed household identity cannot supply a name or adverse-party link or be the caller."
                )
            member = self.record_by_id(member_id) if member_id else None
            if member is not None and (member.full_name or member.is_caller):
                raise ValueError("Cannot replace a named identity with an unnamed one.")
            if member is None:
                member = PersonRecord(id=self._new_id(), name_status=name_status)
                self._records.append(member)
            member.name_status = name_status
            member.relationship = relationship
            member.add_role(ROLE_HOUSEHOLD_MEMBER)
            return member
        identified = self.record_by_id(member_id) if member_id else None
        if identified is not None and not identified.is_caller:
            identified.full_name = name.strip()
            identified.name_status = None
            identified.relationship = relationship or identified.relationship
            identified.add_role(ROLE_HOUSEHOLD_MEMBER)
            return identified
        caller = self.caller_record()
        normalized_name = normalize_person_name(name)
        matches_caller = caller is not None and (
            is_caller
            or caller.normalized_name == normalized_name
            or self._matches(caller, normalized_name)
        )

        if is_caller and caller is None:
            member = PersonRecord(
                id=self._new_id(),
                full_name=name.strip(),
                is_caller=True,
                relationship=relationship or "self",
            )
            self._records.append(member)
        elif matches_caller:
            member = caller
            assert member is not None  # narrowed by matches_caller
            member.is_caller = True
            member.relationship = relationship or member.relationship or "self"
        else:
            existing = self.find_household_member(name)
            if existing is None:
                existing = PersonRecord(id=self._new_id(), full_name=name.strip())
                self._records.append(existing)
            if relationship and relationship.strip():
                existing.relationship = relationship.strip()
            member = existing

        member.add_role(ROLE_HOUSEHOLD_MEMBER)
        if adverse_party_name:
            adverse = self.find_adverse_party(adverse_party_name)
            if adverse is not None:
                self.link(member, adverse)
        return member

    def register_adverse_party(self, party: dict[str, Any]) -> PersonRecord:
        organization_name = party.get("organization_name")
        organization_name = (
            organization_name.strip()
            if isinstance(organization_name, str) and organization_name.strip()
            else None
        )
        first = _clean_optional(party.get("first"))
        middle = _clean_optional(party.get("middle"))
        last = _clean_optional(party.get("last"))
        suffix = _clean_optional(party.get("suffix"))
        if organization_name:
            full_name = organization_name
            kind: PersonKind = "organization"
        else:
            full_name = _join_name_parts(first, middle, last, suffix)
            kind = "individual"

        existing = self.find_adverse_party(full_name)
        if existing is None:
            existing = PersonRecord(id=self._new_id(), full_name=full_name, kind=kind)
            self._records.append(existing)

        existing.kind = kind
        existing.full_name = full_name
        existing.first = first if kind == "individual" else None
        existing.middle = middle if kind == "individual" else None
        existing.last = last if kind == "individual" else None
        existing.suffix = suffix if kind == "individual" else None
        existing.organization_name = organization_name
        dob = party.get("dob")
        if dob is not None:
            existing.dob = TypeAdapter(date).validate_python(dob)
        phones = party.get("phones")
        if isinstance(phones, list):
            existing.phones = [phone for phone in phones if isinstance(phone, dict)]
        existing.add_role(ROLE_ADVERSE_PARTY)
        return existing

    def register_alias(self, record: PersonRecord, alias: str) -> None:
        """Add a nickname or alternate name used for matching only."""
        cleaned = alias.strip()
        if not cleaned:
            return
        normalized = normalize_person_name(cleaned)
        if not normalized or normalized == record.normalized_name:
            return
        if normalized in {
            normalize_person_name(existing) for existing in record.aliases
        }:
            return
        record.aliases.append(cleaned)

    def register_dv_excluded(
        self, name: str, relationship: str | None = None
    ) -> PersonRecord:
        """Record someone excluded from household/income calculations.

        The caller can never be excluded. If the person was previously a
        household member, the household role is removed so they cannot be
        counted or asked about income until the caller explicitly includes
        them again.
        """
        caller = self.caller_record()
        normalized_name = normalize_person_name(name)
        if caller is not None and (
            caller.normalized_name == normalized_name
            or self._matches(caller, normalized_name)
        ):
            return caller

        record = self.find_dv_excluded(name)
        if record is None:
            record = self.find_household_member(name)
        if record is None:
            record = PersonRecord(id=self._new_id(), full_name=name.strip())
            self._records.append(record)
        if relationship and relationship.strip():
            record.relationship = relationship.strip()
        record.roles = [role for role in record.roles if role != ROLE_HOUSEHOLD_MEMBER]
        record.is_caller = False
        record.add_role(ROLE_DV_EXCLUDED)
        return record

    def include_dv_excluded(self, record: PersonRecord) -> None:
        """Explicitly re-include an excluded person in the household."""
        record.roles = [role for role in record.roles if role != ROLE_DV_EXCLUDED]
        record.add_role(ROLE_HOUSEHOLD_MEMBER)

    def link(self, person: PersonRecord, other: PersonRecord) -> None:
        if person.id == other.id:
            return
        if other.id not in person.linked_person_ids:
            person.linked_person_ids.append(other.id)
        if person.id not in other.linked_person_ids:
            other.linked_person_ids.append(person.id)

    def linked_records(self, person: PersonRecord) -> list[PersonRecord]:
        by_id = {record.id: record for record in self._records}
        return [
            by_id[linked_id]
            for linked_id in person.linked_person_ids
            if linked_id in by_id
        ]

    def to_household_members(self) -> list[dict[str, Any]]:
        members: list[dict[str, Any]] = []
        for record in self.household_member_records():
            member: dict[str, Any] = {
                "name": record.display_name,
                "is_caller": record.is_caller,
            }
            if record.name_status is not None:
                member.update(member_id=record.id, name_status=record.name_status)
            if record.relationship:
                member["relationship"] = record.relationship
            linked_adverse = next(
                (
                    linked
                    for linked in self.linked_records(record)
                    if linked.has_role(ROLE_ADVERSE_PARTY)
                ),
                None,
            )
            if linked_adverse is not None:
                member["adverse_party_name"] = linked_adverse.display_name
            members.append(member)
        return members

    def to_adverse_parties(self) -> list[dict[str, Any]]:
        parties: list[dict[str, Any]] = []
        for record in self.adverse_party_records():
            if record.organization_name:
                party: dict[str, Any] = {"organization_name": record.organization_name}
            else:
                party = {
                    key: value
                    for key, value in (
                        ("first", record.first),
                        ("middle", record.middle),
                        ("last", record.last),
                        ("suffix", record.suffix),
                    )
                    if value
                }
            if record.dob is not None and record.kind == "individual":
                party["dob"] = record.dob
            if record.phones:
                party["phones"] = record.phones
            parties.append(party)
        return parties


def _clean_optional(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None
