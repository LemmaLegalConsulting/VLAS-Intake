# Record the 1.15 upgrade review and the 2.0 horizon

Status: resolved

## Context

`docs/pipecat-1.11.0-review.md` is the existing precedent: a short record of
which release changes were checked, what was done about them, and what was
validated. It ends with

> Validation: `uv lock --check` — passed; `uv run pytest -q` — 803 passed

which is now stale in two ways (the suite is 937 tests, and the release is
1.15.0). There is no record of the 1.12–1.15 upgrade at all.

## Required work

1. Add `docs/pipecat-1.15.0-review.md`, following the shape of the 1.11.0 file:
   result, relevant release changes (only those that touch this repository),
   what was changed locally, and the validation commands with their real output.
   Reference ticket outcomes from this directory rather than duplicating them.
2. Replace the contents of `docs/pipecat-1.11.0-review.md` with a one-line
   pointer to the new file (or delete it and mention the deletion in the new
   file's changelog section — pick one, do not leave two overlapping reviews).
3. Add a short "Pipecat 2.0.0 horizon" section listing what 2.0.0 will remove
   that this repository depends on today, so the next upgrade is scoped before
   it starts:
   - `pipecat.adapters.schemas.*` (moved to `pipecat.adapters.llm.schemas.*`)
   - `AggregatedTextFrame.aggregated_by` (→ `text_type`)
   - `trigger_user_turn_started()` / `trigger_user_turn_stopped()` /
     `trigger_user_turn_finalized()` (→ `report_user_turn_*`)
   - `trigger_user_turn_inference_triggered()` (→ `start_user_turn_speculation`)
   - `deferred()` / `DeferredUserTurnStopStrategy` / `ProcessFrameResult`
   - `ExternalUserTurnCompletionStopStrategy`
   - `LLMSettings.filter_incomplete_user_turns` / `user_turn_completion_config`
   - RTVI `user-transcription`, `bot-llm-text`, `bot-tts-text`
     (→ `user-input` / `*-raw-text`), which the bundled TypeScript client still
     consumes.
4. State the dependency policy this upgrade settled on (the `>=1.15.0,<2` cap
   from ticket 04) and where it is enforced (`pyproject.toml`, `uv.lock`,
   `Dockerfile`'s `uv sync --locked`).
5. Record the warning policy chosen in ticket 03, including which three
   warnings are accepted as upstream and why.

## Acceptance

- `docs/pipecat-1.15.0-review.md` exists, is accurate against the tree at the
  time of closing, and its validation section shows commands that were actually
  run with their output.
- A reader can tell, from the repository alone, which pipecat release is
  supported, what is deprecated, and when the next breaking upgrade is due.

## Results

- Added [the 1.15 review](../../../docs/pipecat-1.15.0-review.md), recording the
  actual lock/install/static/focused-test evidence, accepted upstream warnings,
  dependency cap, source migrations, negative checks, and pending manual gates.
- Replaced the 1.11 review with a single-line pointer, not a second overlapping
  compatibility claim.
- The 2.0 horizon distinguishes already-migrated local APIs from framework and
  bundled-client compatibility work still to recheck.
- Ticket 05 remains `needs-info` (offline verification complete; no live call,
  websocket audio/text, or browser validation). Finding 07 is `ready-for-human`
  for the error-fallback/language policy; default manual switching is unchanged.
- Documentation was checked against the installed 1.15.0 source, current local
  code and recorded command output. Full-suite/integrated review remains a
  parent-owned gate, not a result fabricated in this review.
