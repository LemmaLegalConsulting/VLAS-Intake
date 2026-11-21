"""Summarize text intake artifacts without counting errors repeated in history."""

from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any

TOOL_CALL = re.compile(r"Calling function \[([^:]+):([^\]]+)\] with arguments (.*)")


def _read_json(path: Path, default: Any) -> Any:
    return json.loads(path.read_text()) if path.exists() else default


def summarize_run(directory: Path, results_file: Path | None = None) -> dict[str, Any]:
    results_file = results_file or directory / "results.json"
    results = _read_json(results_file, {})
    starts: dict[str, deque] = defaultdict(deque)
    latencies = []
    requests = set()
    tools: Counter[str] = Counter()
    outcomes = []
    native = recovered = deterministic = rejections = repeated = request_starts = 0
    previous_call = None
    for line in (directory / "run.log").open():
        if line.startswith(("PASS ", "FAIL ", "ERROR ")):
            outcomes.append(line.strip())
        if " - Conversational LLM request:" in line:
            request_starts += 1
            identity = line.split("call_id=", 1)[1].split(" model=", 1)[0]
            starts[identity].append(datetime.fromisoformat(line[:23]))
        if " - llm_response_metadata " in line:
            record = json.loads(line.split(" - llm_response_metadata ", 1)[1])
            if record.get("event") == "end" and record["request_id"] not in requests:
                requests.add(record["request_id"])
                pending = starts[record.get("call_id", "")]
                if pending:
                    latencies.append(
                        (
                            datetime.fromisoformat(line[:23]) - pending.popleft()
                        ).total_seconds()
                    )
        if " - AllLLM tool rejection:" in line:
            rejections += 1
        match = TOOL_CALL.search(line)
        if match:
            name, identity, raw = match.groups()
            tools[name] += 1
            if identity.startswith("phone-deterministic-"):
                deterministic += 1
            elif identity.startswith("all-llm-markup-"):
                recovered += 1
            else:
                native += 1
            try:
                arguments = json.dumps(ast.literal_eval(raw), sort_keys=True)
            except (ValueError, SyntaxError):
                arguments = raw
            signature = (name, arguments)
            repeated += int(signature == previous_call)
            previous_call = signature
    failures = []
    turns_path = directory / "results.turns.jsonl"
    if turns_path.exists():
        for line in turns_path.open():
            event = json.loads(line)
            if event["event"] == "failure":
                failures.append(
                    {k: event[k] for k in ("call_id", "stage", "error", "turn")}
                )
    ordered = sorted(latencies)
    return {
        "directory": str(directory),
        "results_file": str(results_file),
        "outcomes": outcomes,
        "completed_scenarios": len(results),
        "scored_passes": sum(r["passed"] for r in results.values()),
        "scored_failures": sum(not r["passed"] for r in results.values()),
        "runtime_errors": sum(o.startswith("ERROR ") for o in outcomes),
        "failures": failures,
        "mismatches": {
            r["script"]: r.get("mismatches", [])
            for r in results.values()
            if not r["passed"]
        },
        "model_requests": request_starts,
        "response_streams": len(requests),
        "native_tool_calls": native,
        "markup_recovered_tool_calls": recovered,
        "deterministic_tool_calls": deterministic,
        "explicit_tool_rejections": rejections,
        "adjacent_identical_tool_arguments": repeated,
        "tools": dict(tools),
        "request_latency_seconds": {
            "count": len(latencies),
            "median": round(statistics.median(latencies), 3) if latencies else None,
            "p95": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 3)
            if ordered
            else None,
            "max": round(max(latencies), 3) if latencies else None,
        },
        "notes": [
            "Self-play unless caller fixtures were used; classifier accuracy is not measured.",
            "Explicit tool rejection logging was added during this work; earlier runs do not expose every rejection as an independent event.",
            "Adjacent identical arguments are a loop signal, not proof: callers may legitimately repeat facts.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--results-file",
        type=Path,
        help="Summarize a separately rescored result file without replacing raw artifacts.",
    )
    args = parser.parse_args()
    report = summarize_run(args.directory, args.results_file)
    filename = (
        f"{args.results_file.stem}.analysis-summary.json"
        if args.results_file
        else "analysis-summary.json"
    )
    path = args.directory / filename
    path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "completed_scenarios",
                    "scored_passes",
                    "scored_failures",
                    "runtime_errors",
                    "model_requests",
                    "native_tool_calls",
                    "deterministic_tool_calls",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
