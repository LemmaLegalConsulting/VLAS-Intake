from intake_bot.people import PeopleRegistry, PersonRecord


def _caller_registry() -> PeopleRegistry:
    registry = PeopleRegistry()
    registry.register_caller(
        first="Victoria", middle="Lynn", last="Rodriguez", suffix=None
    )
    return registry


def test_caller_registration_creates_stable_identity():
    registry = _caller_registry()

    caller = registry.caller_record()

    assert caller is not None
    assert caller.id == "person-1"
    assert caller.display_name == "Victoria Lynn Rodriguez"
    assert caller.is_caller is True
    assert "caller" in caller.roles
    assert "household_member" in caller.roles


def test_household_member_registration_reuses_existing_person():
    registry = _caller_registry()

    first = registry.register_household_member(name="Michael", relationship="son")
    second = registry.register_household_member(
        name="Michael", relationship="son", is_caller=False
    )

    assert first.id == second.id
    assert first.id == "person-2"
    assert len(registry.records()) == 2


def test_household_member_registration_short_name_matches_full_caller_name():
    registry = _caller_registry()

    member = registry.register_household_member(
        name="Victoria Rodriguez", relationship="self"
    )

    caller = registry.caller_record()
    assert caller is not None
    assert member.id == caller.id
    assert member.is_caller is True
    assert member.relationship == "self"
    assert len(registry.records()) == 1


def test_adverse_party_and_household_member_stay_distinct_without_explicit_link():
    registry = _caller_registry()
    registry.register_household_member(name="Tommy Vance", relationship="brother")
    registry.register_adverse_party({"first": "Tommy", "last": "Vance"})

    household = registry.find_household_member("Tommy Vance")
    adverse = registry.find_adverse_party("Tommy Vance")

    assert household is not None
    assert adverse is not None
    assert household.id != adverse.id
    assert household.linked_person_ids == []
    assert adverse.linked_person_ids == []


def test_explicit_adverse_party_name_links_household_and_adverse_records():
    registry = _caller_registry()
    registry.register_adverse_party({"first": "Tommy", "last": "Vance"})

    member = registry.register_household_member(
        name="Tommy Vance",
        relationship="brother",
        adverse_party_name="Tommy Vance",
    )

    adverse = registry.find_adverse_party("Tommy Vance")
    assert adverse is not None
    assert adverse.id in member.linked_person_ids
    assert member.id in adverse.linked_person_ids


def test_registry_round_trips_through_call_state():
    registry = _caller_registry()
    registry.register_household_member(name="Michael", relationship="son")
    registry.register_adverse_party({"organization_name": "Acme Property LLC"})
    state = {"people": registry.to_state()}

    restored = PeopleRegistry.from_state(state)

    assert [record.id for record in restored.records()] == [
        record.id for record in registry.records()
    ]
    assert restored.caller_record() is not None
    assert restored.caller_record().display_name == "Victoria Lynn Rodriguez"
    adverse = restored.find_adverse_party("Acme Property LLC")
    assert adverse is not None
    assert adverse.kind == "organization"


def test_to_household_members_matches_confirmed_roster_shape():
    registry = _caller_registry()
    registry.register_household_member(name="Michael", relationship="son")
    registry.register_household_member(name="Sophie", relationship="daughter")

    members = registry.to_household_members()

    assert members == [
        {
            "name": "Victoria Lynn Rodriguez",
            "relationship": "self",
            "is_caller": True,
        },
        {"name": "Michael", "relationship": "son", "is_caller": False},
        {"name": "Sophie", "relationship": "daughter", "is_caller": False},
    ]


def test_to_adverse_parties_matches_validated_party_shape():
    registry = _caller_registry()
    registry.register_adverse_party(
        {
            "first": "Tommy",
            "last": "Vance",
            "phones": [{"number": "+18045551234", "type": "mobile"}],
        }
    )
    registry.register_adverse_party({"organization_name": "Acme Property LLC"})

    parties = registry.to_adverse_parties()

    assert parties == [
        {
            "first": "Tommy",
            "last": "Vance",
            "phones": [{"number": "+18045551234", "type": "mobile"}],
        },
        {"organization_name": "Acme Property LLC"},
    ]


def test_income_recipients_are_resolved_against_household_members():
    registry = _caller_registry()
    registry.register_household_member(name="Michael", relationship="son")

    recipients = registry.household_member_names()

    assert recipients == ["Victoria Lynn Rodriguez", "Michael"]


def test_find_household_member_returns_none_when_name_is_ambiguous():
    registry = _caller_registry()
    registry.register_household_member(name="Michael Rodriguez", relationship="son")
    registry.register_household_member(name="Michael Vance", relationship="nephew")

    assert registry.find_household_member("Michael") is None


def test_caller_can_be_created_from_household_registration_without_names_step():
    registry = PeopleRegistry()

    caller = registry.register_household_member(
        name="Victoria Rodriguez", relationship="self", is_caller=True
    )

    assert caller.is_caller is True
    assert registry.caller_record() is caller
    assert registry.household_member_names() == ["Victoria Rodriguez"]


def test_register_household_member_does_not_match_adverse_party_only():
    registry = _caller_registry()
    registry.register_adverse_party({"first": "Tommy", "last": "Vance"})

    member = registry.register_household_member(
        name="Tommy Vance", relationship="brother"
    )

    assert member.id != registry.find_adverse_party("Tommy Vance").id
    assert len(registry.records()) == 3


def test_person_record_requires_kind_consistency():
    record = PersonRecord(
        id="person-9",
        kind="organization",
        organization_name="Acme Property LLC",
    )

    assert record.display_name == "Acme Property LLC"
    assert record.normalized_name == "acme property llc"


def test_dv_excluded_person_is_not_a_household_member():
    registry = _caller_registry()

    excluded = registry.register_dv_excluded("Tommy Vance", "brother")

    assert excluded.has_role("dv_excluded") is True
    assert excluded.has_role("household_member") is False
    assert registry.household_member_names() == ["Victoria Lynn Rodriguez"]
    assert registry.dv_excluded_records() == [excluded]
    assert registry.find_dv_excluded("Tommy Vance") is excluded
    assert registry.find_household_member("Tommy Vance") is None
    assert registry.to_household_members() == [
        {
            "name": "Victoria Lynn Rodriguez",
            "relationship": "self",
            "is_caller": True,
        }
    ]


def test_dv_excluded_record_survives_state_round_trip():
    registry = _caller_registry()
    registry.register_dv_excluded("Tommy Vance", "brother")

    restored = PeopleRegistry.from_state({"people": registry.to_state()})

    excluded = restored.find_dv_excluded("Tommy Vance")
    assert excluded is not None
    assert excluded.relationship == "brother"
    assert excluded.has_role("dv_excluded") is True


def test_include_dv_excluded_restores_household_membership():
    registry = _caller_registry()
    excluded = registry.register_dv_excluded("Tommy Vance", "brother")

    registry.include_dv_excluded(excluded)

    assert excluded.has_role("dv_excluded") is False
    assert excluded.has_role("household_member") is True
    assert registry.household_member_names() == [
        "Victoria Lynn Rodriguez",
        "Tommy Vance",
    ]


def test_register_dv_excluded_does_not_exclude_caller():
    registry = _caller_registry()

    record = registry.register_dv_excluded("Victoria Rodriguez", "self")

    caller = registry.caller_record()
    assert record is caller
    assert record.has_role("dv_excluded") is False


def test_alias_matching_resolves_nickname():
    registry = _caller_registry()
    caller = registry.caller_record()
    registry.register_alias(caller, "Vicky")
    registry.register_alias(caller, "Vic")

    assert registry.find_household_member("Vicky") is caller
    assert registry.find_household_member("Vicky Rodriguez") is caller
    assert registry.find_household_member("Victoria") is caller


def test_alias_ambiguity_returns_none():
    registry = _caller_registry()
    first = registry.register_household_member(
        name="Michael Rodriguez", relationship="son"
    )
    second = registry.register_household_member(
        name="Michael Vance", relationship="nephew"
    )
    registry.register_alias(first, "Mikey")
    registry.register_alias(second, "Mikey")

    assert registry.find_household_member("Mikey") is None


def test_aliases_round_trip_through_state():
    registry = _caller_registry()
    registry.register_alias(registry.caller_record(), "Vicky")

    restored = PeopleRegistry.from_state({"people": registry.to_state()})

    caller = restored.caller_record()
    assert caller is not None
    assert caller.aliases == ["Vicky"]
    assert restored.find_household_member("Vicky") is caller


def test_register_alias_ignores_display_name_duplicates_and_blanks():
    registry = _caller_registry()
    caller = registry.caller_record()

    registry.register_alias(caller, "Victoria Lynn Rodriguez")
    registry.register_alias(caller, "Vicky")
    registry.register_alias(caller, "vicky")
    registry.register_alias(caller, "   ")

    assert caller.aliases == ["Vicky"]


def test_matching_is_unchanged_without_aliases():
    registry = _caller_registry()
    caller = registry.caller_record()

    assert caller.aliases == []
    assert registry.find_household_member("Victoria Rodriguez") is caller
    assert registry.find_household_member("Vicky") is None
