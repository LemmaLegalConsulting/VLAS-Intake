import json

import pytest

from scripts.rescore_text_run import rescore_run


@pytest.mark.parametrize("amount,passed", [(1200, True), (950, False)])
def test_rescoring_only_ignores_metadata_and_never_counts_partial_calls(
    tmp_path, amount, passed
):
    original = {"complete": {"script": "demo", "passed": False}}
    (tmp_path / "results.json").write_text(json.dumps(original))
    (tmp_path / "state.json").write_text(
        json.dumps(
            {
                "complete": {
                    "_llm_active_section": "record_address",
                    "income": {"monthly_amount": amount},
                    "case_type": {"code": "stub"},
                },
                "partial": {"income": {"monthly_amount": 1200}},
            }
        )
    )
    scripts = tmp_path / "scripts.yml"
    scripts.write_text("demo:\n  expected_state:\n    income: {monthly_amount: 1200}\n")
    results = rescore_run(tmp_path, scripts, stub_case_type=True)
    assert set(results) == {"complete"}
    assert results["complete"]["passed"] is passed
    assert json.loads((tmp_path / "results.json").read_text()) == original
