# Retire `DeduplicatingExternalUserTurnStopStrategy`

Status: resolved

## Context

`src/intake_bot/turn_strategies.py` holds a single subclass whose purpose was to
suppress repeated end-of-turn decisions for the same buffered transcript:

> The external stop strategy can retry its timeout check while transcript state
> remains buffered. This variant only re-arms after new final transcription text
> arrives.

Pipecat 1.15's turn-strategy rework
([PR #6346](https://github.com/pipecat-ai/pipecat/pull/6346)) made that
redundant, and the subclass no longer runs at all:

- `ExternalUserTurnStopStrategy` replaced `_maybe_trigger_user_turn_stopped()`
  with `_maybe_report_user_turn_stopped()`. The override at
  `src/intake_bot/turn_strategies.py:48` is now dead code — pipecat never calls
  it — and `super()._maybe_trigger_user_turn_stopped()` (line 56) would raise
  `AttributeError` if it did.
- Upstream added its own `_decided` guard, which is the dedup this subclass
  existed to provide.

Verified on 1.15.0 with the frame sequence from
`tests/test_turn_strategies.py` (`UserStartedSpeaking` → `Transcription` →
`UserStoppedSpeaking`, then a second turn):

```
base     : (1, 2)     # ExternalUserTurnStopStrategy
subclass : (1, 2)     # DeduplicatingExternalUserTurnStopStrategy
```

Identical counts, so the test passes with either implementation and no longer
guards anything. `tests/test_turn_strategies.py` is the only consumer besides
`build_context_aggregator()` in `src/intake_bot/bot.py:615`.

The fourth `pyrefly` error is this dead override:

```
ERROR Object of class `ExternalUserTurnStopStrategy` has no attribute `_maybe_trigger_user_turn_stopped` [missing-attribute]
  --> src/intake_bot/turn_strategies.py:56:19
```

## Required work

1. Delete `src/intake_bot/turn_strategies.py` and its import.
2. In `build_context_aggregator()` (`src/intake_bot/bot.py:612-619`), use
   `ExternalUserTurnStopStrategy(timeout=external_turn_stop_timeout_secs)`
   directly. `wait_for_transcript` defaults to `True`, which is what the
   subclass relied on; nothing else changes. The single-element `stop=[]` list
   means the 1.15 `stop_mode=StrategyMode.ALL` default is a no-op here, but note
   it in a comment so a second stop strategy is not added casually later.
3. Rewrite `tests/test_turn_strategies.py` against
   `pipecat.turns.user_stop.external_user_turn_stop_strategy.ExternalUserTurnStopStrategy`,
   keeping both cases (one decision per buffered transcript; a transcript-free
   turn stop still fires with `wait_for_transcript=False`). Rename the module
   only if the file is still worth keeping — otherwise fold the two tests into
   `tests/test_empty_turn_retry.py` and delete it. Prefer keeping them: they are
   the regression guard for the `EXTERNAL_TURN_STOP_TIMEOUT_SECS` behaviour that
   `test_empty_turn_retry.py` depends on.
4. Confirm no reference remains: `grep -rn "DeduplicatingExternalUserTurnStopStrategy\|_maybe_trigger_user_turn_stopped" src tests`.

## Acceptance

- `src/intake_bot/turn_strategies.py` is gone; `build_context_aggregator()`
  constructs the upstream strategy.
- The rewritten tests fail if the strategy is replaced with one that triggers on
  every `_maybe_report_user_turn_stopped()` call (i.e. still guard the dedup).
- `uv run pyrefly check` reports no `missing-attribute` error.
- `uv run pytest -q` stays at 937 passed (one fewer test file only if tests were
  folded rather than deleted).

## Results

- Removed the local subclass; the shared context aggregator uses the upstream
  strategy with the same timeout/default transcript policy. Added the `ALL`
  stop-mode constraint comment.
- Kept both upstream-strategy regressions, using public lifecycle/frame methods
  and events. They exercise the transcript timer and repeated stop signals.
- Mutation check (`uv run python /tmp/pipecat-stop-mutation.py`): a temporary
  pytest plugin reset `_decided` before each `_maybe_report_user_turn_stopped`
  check. **Both tests failed** (3 rather than 1 decisions for buffered text;
  2 rather than 1 for a transcript-free turn). No installed source was changed.
- `uv run pyrefly check` — **0 errors**.
- `uv run pytest -q tests/test_turn_strategies.py tests/test_empty_turn_retry.py
  tests/test_text_pipeline.py tests/test_text_client.py` — **88 passed**, 4 warnings.
- Focused Ruff lint/format checks passed. Source-only grep for the removed
  subclass and method returned no matches (grep exit 1).
- Full-suite/integrated acceptance is delegated to the parent; one new ticket 01
  regression intentionally increases the historical 937-test count.
