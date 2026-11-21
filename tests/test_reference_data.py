import pytest

from intake_bot.services.reference_data import ReferenceDataLoader


@pytest.fixture(scope="module")
def loader():
    return ReferenceDataLoader()


def test_classifier_taxonomy_is_sorted_list_of_labels(loader):
    taxonomy = loader.classifier_taxonomy
    assert isinstance(taxonomy, list)
    assert len(taxonomy) > 0
    assert taxonomy == sorted(taxonomy)
    assert "Private Landlord/Tenant" in taxonomy


def test_label_for_legal_problem_code_by_full_entry(loader):
    label = loader.label_for_legal_problem_code("63 Private Landlord/Tenant")
    assert label == "Private Landlord/Tenant"


def test_label_for_legal_problem_code_by_numeric_prefix(loader):
    label = loader.label_for_legal_problem_code("63")
    assert label == "Private Landlord/Tenant"


def test_label_for_legal_problem_code_unknown(loader):
    label = loader.label_for_legal_problem_code("999")
    assert label is None


def test_label_for_legal_problem_code_empty(loader):
    label = loader.label_for_legal_problem_code("")
    assert label is None


def test_legal_problem_code_from_label(loader):
    code = loader.legal_problem_code_from_label("Private Landlord/Tenant")
    assert code == "63 Private Landlord/Tenant"


def test_legal_problem_code_from_label_unknown(loader):
    code = loader.legal_problem_code_from_label("Nonexistent Problem")
    assert code is None


@pytest.mark.parametrize(
    "location,expected_outcome,expected_name,expected_fips,expected_eligible",
    [
        # -- exact canonical --
        ("Amelia County", "exact_match", "Amelia County", 51007, True),
        ("Danville City", "exact_match", "Danville City", 51595, True),
        ("Franklin City", "exact_match", "Franklin City", 51630, True),
        ("Lynchburg City", "exact_match", "Lynchburg City", 51680, True),
        ("Suffolk City", "exact_match", "Suffolk City", 51800, True),
        ("Isle of Wight County", "exact_match", "Isle of Wight County", 51093, True),
        ("Prince Edward County", "exact_match", "Prince Edward County", 51147, True),
        # -- covered locality forms --
        ("Virginia Beach", "exact_match", "Virginia Beach City", 51810, True),
        ("Virginia Beach City", "exact_match", "Virginia Beach City", 51810, True),
        # -- bare names require confirmation --
        ("Amelia", "suggested", "Amelia County", None, None),
        ("Danville", "suggested", "Danville City", None, None),
        ("Emporia", "suggested", "Emporia City", None, None),
        ("Halifax", "suggested", "Halifax County", None, None),
        ("Isle of Wight", "suggested", "Isle of Wight County", None, None),
        ("Prince Edward", "suggested", "Prince Edward County", None, None),
        ("Danville VA", "suggested", "Danville City", None, None),
        ("Danville, Virginia", "suggested", "Danville City", None, None),
        ("Condado de Hálifax, Virginia", "exact_match", "Halifax County", 51083, True),
        (
            "el condado de Halifax, Virginia",
            "exact_match",
            "Halifax County",
            51083,
            True,
        ),
        ("Ciudad de Franklin", "exact_match", "Franklin City", 51630, True),
        ("la ciudad de Danville", "exact_match", "Danville City", 51595, True),
        ("The City of Franklin, Virginia", "exact_match", "Franklin City", 51630, True),
        ("the County of Amelia", "exact_match", "Amelia County", 51007, True),
        # A state name must be submitted on its own to request confirmation.
        ("North Carolina", "unserved", "North Carolina", None, False),
        ("West Virginia", "unserved", "West Virginia", None, False),
        ("NC!", "unserved", "North Carolina", None, False),
        ("wv", "unserved", "West Virginia", None, False),
        ("D.C.", "unserved", "District of Columbia", None, False),
        ("Washington, D.C.", "unserved", "District of Columbia", None, False),
        ("Washington DC", "unserved", "District of Columbia", None, False),
        ("Washington State", "unserved", "Washington", None, False),
        ("I live in South Carolina now", "unresolved_service_area", None, None, None),
        ("We moved from Ohio", "unresolved_service_area", None, None, None),
        (
            "It happened in Danville City, but I live in NC.",
            "unresolved_service_area",
            None,
            None,
            None,
        ),
        (
            "Vivo en Carolina del Norte, pero pasó en la ciudad de Danville.",
            "unresolved_service_area",
            None,
            None,
            None,
        ),
        ("Danville, NC.", "unresolved_service_area", None, None, None),
        ("South Boston, VA", "unresolved_service_area", None, None, None),
        ("Prince Ed Word County", "unresolved_service_area", None, None, None),
        # -- unknown/unresolved --
        ("Nonexistent Place", "unresolved_service_area", None, None, None),
        ("", "unknown", None, None, None),
    ],
)
def test_resolve_service_area_real(
    loader, location, expected_outcome, expected_name, expected_fips, expected_eligible
):
    result = loader.resolve_service_area(location)
    assert result["outcome"] == expected_outcome, (
        f"Location '{location}': expected outcome {expected_outcome}, got {result['outcome']}"
    )
    assert result.get("canonical_name") == expected_name, (
        f"Location '{location}': expected canonical_name {expected_name!r}, got {result.get('canonical_name')!r}"
    )
    assert result.get("fips") == expected_fips, (
        f"Location '{location}': expected fips {expected_fips!r}, got {result.get('fips')!r}"
    )
    assert result.get("is_eligible") is expected_eligible, (
        f"Location '{location}': expected is_eligible {expected_eligible!r}, got {result.get('is_eligible')!r}"
    )


@pytest.mark.parametrize("location", ["Franklin", "Franklin, VA", "Franklin, Virginia"])
def test_ambiguous_franklin_candidates(loader, location):
    result = loader.resolve_service_area(location)
    assert result["outcome"] == "ambiguous"
    assert set(result.get("candidates", [])) == {"Franklin City", "Franklin County"}


def test_franklin_city_resolves_exact(loader):
    result = loader.resolve_service_area("Franklin City")
    assert result["outcome"] == "exact_match"
    assert result["canonical_name"] == "Franklin City"
    assert result["fips"] == 51630
    assert result["is_eligible"] is True


def test_franklin_county_not_resolved(loader):
    result = loader.resolve_service_area("Franklin County")
    assert result["outcome"] == "unresolved_service_area"
    assert result["candidates"] == []
    assert result["is_eligible"] is None


def test_washington_county_is_not_misclassified_as_a_state(loader):
    for location in ("Washington County", "Washington County, Virginia"):
        result = loader.resolve_service_area(location)
        assert result["outcome"] == "unresolved_service_area"


def test_known_served_localities_all(loader):
    served = [n for n, i in loader.virginia_localities.items() if i["is_eligible"]]
    for name in served:
        result = loader.resolve_service_area(name)
        assert result["outcome"] in ("exact_match", "unserved"), (
            f"Served locality '{name}' not resolved"
        )
        assert result["fips"] is not None


def test_no_configured_locality_asserts_uncovered(loader):
    assert all(
        info["is_eligible"] is True for info in loader.virginia_localities.values()
    )


def test_official_name_normalizations_only(loader):
    assert set(loader.official_name_normalizations) == {"virginia beach"}
    for alias, canonical in loader.official_name_normalizations.items():
        result = loader.resolve_service_area(alias)
        assert result["outcome"] in ("exact_match", "unserved"), (
            f"Alias '{alias}' resolving to '{canonical}' got {result['outcome']}"
        )
        assert result["canonical_name"] == canonical


def test_no_whole_sentence_alias_match(loader):
    result = loader.resolve_service_area("I was in Amelia last week")
    assert result["outcome"] == "unresolved_service_area"
    assert result["candidates"] == []


def test_commonwealth_of_virginia_suffix_resolves_locality(loader):
    result = loader.resolve_service_area("Amelia County, Commonwealth of Virginia")

    assert result["outcome"] == "exact_match"
    assert result["canonical_name"] == "Amelia County"
    assert result["fips"] == 51007


def test_bare_virginia_does_not_suggest(loader):
    result = loader.resolve_service_area("Virginia")
    assert result["outcome"] == "unresolved_service_area"
    assert result.get("canonical_name") is None

    result2 = loader.resolve_service_area("va")
    assert result2["outcome"] == "unresolved_service_area"
    assert result2.get("canonical_name") is None


def test_county_of_pattern(loader):
    result = loader.resolve_service_area("County of Amelia")
    assert result["outcome"] == "exact_match"
    assert result["canonical_name"] == "Amelia County"


def test_city_of_pattern(loader):
    result = loader.resolve_service_area("City of Danville")
    assert result["outcome"] == "exact_match"
    assert result["canonical_name"] == "Danville City"


def test_no_sentence_extraction(loader):
    result = loader.resolve_service_area(
        "The legal incident happened in Amelia County."
    )
    assert result["outcome"] not in ("exact_match", "unserved"), (
        f"Sentence must not resolve: {result['outcome']}"
    )


def test_no_extra_word_wrapper(loader):
    result = loader.resolve_service_area("Amelia County City")
    assert result["outcome"] not in ("exact_match", "unserved")
