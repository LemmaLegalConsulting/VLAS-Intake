"""Structured telemetry for the guided intake flow.

Telemetry records interaction quality signals — step transitions, validation
and repair counts, corrections, fallbacks, turn latency, and completion — as
JSON log lines. It deliberately records only state keys, node ids, fixed
reasons, and durations. Caller text, names, and collected values must never be
passed to this module.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from loguru import logger

TERMINAL_NODES = frozenset(
    {
        "complete_intake",
        "end_conversation",
        "referral_end",
        "caller_ended_conversation",
        "service_area_unserved",
        "service_area_unresolved",
        "case_type_ineligible",
    }
)


class TelemetryRecorder:
    """In-memory counters plus one structured log line per event."""

    def __init__(self, call_id: str = "", provider: str = "", model: str = "") -> None:
        self.call_id = call_id
        self.provider = provider
        self.model = model
        self.step_counts: Counter[str] = Counter()
        self.validation_counts: Counter[str] = Counter()
        self.repair_counts: Counter[str] = Counter()
        self.correction_counts: Counter[str] = Counter()
        self.fallback_counts: Counter[str] = Counter()
        self.extraction_counts: Counter[str] = Counter()
        self.turn_latencies: list[float] = []
        self._last_step: str | None = None

    def _emit(self, event: str, **fields: Any) -> None:
        record = {
            "event": event,
            "call_id": self.call_id,
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            **fields,
        }
        logger.info("intake_telemetry {}", json.dumps(record, separators=(",", ":")))

    def record_step(self, node_id: str) -> None:
        self._last_step = node_id
        self.step_counts[node_id] += 1
        self._emit("step", node=node_id, count=self.step_counts[node_id])

    def record_validation(self, subject: str, succeeded: bool) -> None:
        outcome = "success" if succeeded else "error"
        self.validation_counts[f"{subject}:{outcome}"] += 1
        self._emit("validation", subject=subject, outcome=outcome)

    def record_repair(self, subject: str) -> None:
        self.repair_counts[subject] += 1
        self._emit("repair", subject=subject, count=self.repair_counts[subject])

    def record_correction(self, subject: str) -> None:
        self.correction_counts[subject] += 1
        self._emit("correction", subject=subject, count=self.correction_counts[subject])

    def record_fallback(self, reason: str, node: str = "") -> None:
        self.fallback_counts[reason] += 1
        self._emit(
            "fallback",
            reason=reason,
            node=node or self._last_step or "",
            count=self.fallback_counts[reason],
        )

    def record_turn_latency(self, seconds: float) -> None:
        self.turn_latencies.append(round(seconds, 3))
        self._emit("turn_latency", seconds=round(seconds, 3))

    def record_extraction(self, source: str, tool: str = "") -> None:
        key = f"{source}:{tool}" if tool else source
        self.extraction_counts[key] += 1
        self._emit(
            "extraction",
            source=source,
            tool=tool,
            count=self.extraction_counts[key],
        )

    def record_completion(self) -> bool:
        completed = self._last_step in TERMINAL_NODES
        self._emit("completion", completed=completed, last_step=self._last_step or "")
        return completed

    def snapshot(self) -> dict[str, Any]:
        latencies = self.turn_latencies
        return {
            "call_id": self.call_id,
            "provider": self.provider,
            "model": self.model,
            "completed": self._last_step in TERMINAL_NODES,
            "last_step": self._last_step,
            "steps": dict(self.step_counts),
            "validations": dict(self.validation_counts),
            "repairs": dict(self.repair_counts),
            "corrections": dict(self.correction_counts),
            "fallbacks": dict(self.fallback_counts),
            "extractions": dict(self.extraction_counts),
            "turn_latency_seconds": {
                "count": len(latencies),
                "mean": round(sum(latencies) / len(latencies), 3) if latencies else 0,
                "max": max(latencies) if latencies else 0,
            },
        }


def get_telemetry(flow_manager: Any) -> TelemetryRecorder | None:
    recorder = getattr(flow_manager, "_telemetry", None)
    return recorder if isinstance(recorder, TelemetryRecorder) else None
