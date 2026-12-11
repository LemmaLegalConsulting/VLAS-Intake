import importlib.util
import json
from pathlib import Path

import pytest
import yaml


def _load_test_manager_module():
    module_path = (
        Path(__file__).resolve().parents[1] / "client" / "python" / "test_manager.py"
    )
    spec = importlib.util.spec_from_file_location(
        "client_python_test_manager", module_path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_test_runner_defaults_use_canonical_intake_bot_logs():
    module = _load_test_manager_module()

    runner = module.TestRunner()

    assert Path(runner.results_file) == module.DEFAULT_RESULTS_FILE
    assert Path(runner.flow_manager_state_file) == module.DEFAULT_STATE_FILE


def test_test_runner_relative_paths_resolve_from_repo_roots():
    module = _load_test_manager_module()

    runner = module.TestRunner(
        results_file="logs/client_test_results.json",
        flow_manager_state_file="logs/flow_manager_state.json",
        scripts_file="scripts.yml",
    )

    assert Path(runner.results_file) == module.DEFAULT_RESULTS_FILE
    assert Path(runner.flow_manager_state_file) == module.DEFAULT_STATE_FILE
    assert "victoria" in runner.scripts


def test_state_validator_ignores_storage_only_tts_voice_extra_key():
    module = _load_test_manager_module()

    validator = module.StateValidator()

    passed, mismatches = validator.compare_states(
        actual_state={"language": "en", "tts_voice": "aura-2-mars-en"},
        expected_state={"language": "en"},
    )

    assert passed is True
    assert mismatches == []


def test_supplemental_expense_notes_are_optional_but_checked_when_expected():
    validator = _load_test_manager_module().StateValidator()
    actual = {"income": {"monthly_amount": 0, "essential_expenses": "Family helps."}}
    passed, mismatches = validator.compare_states(
        actual, {"income": {"monthly_amount": 0}}
    )
    assert passed and not mismatches
    passed, mismatches = validator.compare_states(
        actual, {"income": {"monthly_amount": 0, "essential_expenses": "Savings."}}
    )
    assert not passed
    assert mismatches[0]["path"] == "income.essential_expenses"


def test_state_validator_ignores_internal_turn_counter():
    validator = _load_test_manager_module().StateValidator()

    assert validator.compare_states({"_user_turn_started_count": 40}, {}) == (True, [])


def test_state_validator_ignores_internal_prompt_section_metadata():
    validator = _load_test_manager_module().StateValidator()
    passed, mismatches = validator.compare_states(
        {
            "language": {"language": "English"},
            "_llm_active_section": "record_address",
            "_case_type_draft": {
                "issue": "Eviction",
                "phase": "recorded",
                "version": 1,
            },
        },
        {"language": {"language": "English"}},
    )
    assert passed and not mismatches


def test_state_validator_normalizes_phone_number_formatting():
    module = _load_test_manager_module()

    validator = module.StateValidator()

    passed, mismatches = validator.compare_states(
        actual_state={
            "phone": {"phone_number": "+18665345243"},
            "adverse_parties": {
                "adverse_parties": [{"phones": [{"number": "+18665345256"}]}]
            },
        },
        expected_state={
            "phone": {"phone_number": "(866) 534-5243"},
            "adverse_parties": {
                "adverse_parties": [{"phones": [{"number": "(866) 534-5256"}]}]
            },
        },
    )

    assert passed is True
    assert mismatches == []


def test_state_validator_ignores_service_area_metadata():
    module = _load_test_manager_module()

    validator = module.StateValidator()

    passed, mismatches = validator.compare_states(
        actual_state={
            "service_area": {
                "location": "Amelia County",
                "outcome": "exact_match",
                "candidates": [],
                "match_type": "canonical",
            },
            "household_members": {"members": []},
        },
        expected_state={"service_area": {"location": "Amelia County"}},
    )

    assert passed is True
    assert mismatches == []


@pytest.mark.asyncio
async def test_test_runner_validates_in_memory_state(tmp_path):
    module = _load_test_manager_module()
    runner = module.TestRunner(
        results_file=tmp_path / "results.json",
        flow_manager_state_file=tmp_path / "state.json",
    )

    passed, mismatches = await runner.validate_state(
        call_id="text-1",
        script_name="celeste",
        actual_state={"language": {"language": "English"}},
        expected_state={"language": {"language": "English"}},
    )

    assert passed is True
    result = json.loads((tmp_path / "results.json").read_text())
    assert result["text-1"]["state_file"] == str(tmp_path / "state.json")
    assert mismatches == []


def test_state_validator_ignores_assets_benefits_answer():
    validator = _load_test_manager_module().StateValidator()
    passed, mismatches = validator.compare_states(
        actual_state={
            "assets_benefits_answer": False,
            "assets": {
                "listing": [{"savings account": 4200}, {"truck": 12000}],
                "total_value": 16200,
                "receives_benefits": False,
                "is_eligible": False,
            },
        },
        expected_state={
            "assets": {
                "listing": [{"Savings account": 4200}, {"truck": 12000}],
                "total_value": 16200,
                "receives_benefits": False,
                "is_eligible": False,
            },
        },
    )
    assert passed is True
    assert mismatches == []


def test_shared_asset_aliases_hold_only_language_normalization():
    module = _load_test_manager_module()

    assert "extra truck" not in module._ASSET_NAME_ALIASES
    assert module._normalize_asset_label("Extra Truck") == "extra truck"
    assert module._normalize_asset_label("cuenta de ahorros") == "savings account"
    assert module._normalize_asset_label("joyas") == "jewelry"


def test_scenario_asset_label_alias_applies_only_within_its_scenario():
    validator = _load_test_manager_module().StateValidator()
    actual_state = {
        "assets": {
            "listing": [{"savings account": 4200}, {"extra truck": 12000}],
            "total_value": 16200,
            "receives_benefits": False,
            "is_eligible": False,
        },
    }

    passed, mismatches = validator.compare_states(
        actual_state,
        {
            "assets": {
                "listing": [{"Savings account": 4200}, {"truck": 12000}],
                "label_aliases": {"extra truck": "truck"},
                "total_value": 16200,
                "receives_benefits": False,
                "is_eligible": False,
            },
        },
    )

    assert passed is True
    assert mismatches == []

    passed, mismatches = validator.compare_states(
        actual_state,
        {
            "assets": {
                "listing": [{"Savings account": 4200}, {"truck": 12000}],
                "total_value": 16200,
                "receives_benefits": False,
                "is_eligible": False,
            },
        },
    )

    assert passed is False
    assert mismatches[0]["path"] == "assets.listing"
    assert mismatches[0]["issue"] == "list_item_missing"


def test_raymond_scenario_declares_its_extra_truck_alias():
    module = _load_test_manager_module()
    scripts_path = (
        Path(__file__).resolve().parents[1] / "client" / "python" / "scripts.yml"
    )
    scripts = yaml.safe_load(scripts_path.read_text(encoding="utf-8"))

    expected_state = scripts["raymond"]["expected_state"]

    assert expected_state["assets"]["label_aliases"] == {"extra truck": "truck"}
    assert module._scenario_asset_label_aliases(expected_state) == {
        "extra truck": "truck"
    }
    assert module._scenario_asset_label_aliases({"assets": {"listing": []}}) == {}
