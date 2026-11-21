"""Compare completed text intakes with the current scorer, preserving raw results.

Partial failed-session snapshots are never scored as completions. This is useful
when an evaluation discovers a bookkeeping/scorer bug rather than a bot change.
Always report rescoring and keep the original results alongside the new file.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "client" / "python"))

from scenarios import SCRIPTS_FILE, load_scripts
from test_manager import StateValidator


def rescore_run(
    directory: Path, scripts_file: Path, *, stub_case_type: bool = False
) -> dict[str, Any]:
    original = json.loads((directory / "results.json").read_text())
    states = json.loads((directory / "state.json").read_text())
    scripts = load_scripts(scripts_file)
    rescored = {}
    for call_id, record in original.items():
        expected = copy.deepcopy(scripts[record["script"]]["expected_state"])
        actual = copy.deepcopy(states[call_id])
        if stub_case_type:
            expected.pop("case_type", None)
            actual.pop("case_type", None)
        passed, errors = StateValidator().compare_states(actual, expected)
        rescored[call_id] = {
            "script": record["script"],
            "passed": passed,
            "mismatch_count": len(errors),
            "mismatches": errors,
            "original_passed": record["passed"],
            "rescored": True,
        }
    return rescored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scripts-file", type=Path, default=SCRIPTS_FILE)
    parser.add_argument("--stub-case-type", action="store_true")
    args = parser.parse_args()
    results = rescore_run(
        args.directory, args.scripts_file, stub_case_type=args.stub_case_type
    )
    output = args.directory / "domain-results.json"
    output.write_text(json.dumps(results, indent=2, ensure_ascii=True) + "\n")
    print(
        f"Rescored {len(results)} completed intakes; {sum(r['passed'] for r in results.values())} passed. Raw results unchanged. Output: {output}"
    )


if __name__ == "__main__":
    main()
