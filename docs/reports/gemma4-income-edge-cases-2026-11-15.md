# Gemma 4: financial-information transition edge cases

Date: 2026-11-15. Local model: `gemma-4-26b-a4b-it-8bit`.

## Result and scope

Continued from the refusal-recovery handoff. Three additional bot issues were
reproduced and corrected: unavailable replacement amounts becoming zero,
contradictory unavailable-status reasons, and complete later disclosure retaining
an obsolete whole-member refusal. A prompt-context regression discovered during
validation was also corrected. Gemma still interprets callers, chooses tools,
and writes questions; no deterministic caller-text extraction, forced dialogue,
semantic argument repair, classifier change, or deployment-default change was added.

Final validation of the retained code:

| Check | Result | Evidence under experiment directory |
| --- | --- | --- |
| New edge catalog, 11 cases, two repetitions | **22/22** | `edges-validated.json` |
| Existing refusal catalog, 16 cases | **16/16** | `refusals-validated.json` |
| Broader checkpoints, fresh execution after fixture correction | **19/19** | `main-fixture-corrected.json` |
| Full offline suite | **1340 passed, 3 xfailed**, 15 warnings, 31.78s | `pytest-fixture-corrected.txt` |

Suites overlap; these are not additive independent scenarios. Earlier exploratory
runs are not extra validation trials. These are synthetic text results, not voice,
interruption, classifier, adversarial, or production-readiness evidence.

No commits. Inherited tracked/untracked work, historical reports, classifier jobs,
and classifier artifacts were preserved. Experiment directory:
`logs/gemma4-edge-cases-2026-11-15/` (ignored by Git). Retain it with this report.

## Feedback loop and failures

Confirmed the configured local model was available without printing credentials.
The original strict refusal checkpoint passed live; the existing refusal/recovery
HTTP/Flow tests passed **31/31** (`baseline-live.json`, `baseline-offline.txt`).

The new catalog uses the existing fixed-caller evaluator and real all-LLM text
pipeline. No caller model or classifier was invoked. The initial seven-case run
(`edges-initial.json`, `fixtures-initial.yml`) had three genuine bot failures,
one evaluator-fixture failure, and three passes:

1. **Known amount becomes unavailable.** After recording $1,200 employment, the
   caller explicitly says that amount was mistaken and cannot be provided.
   Gemma calls `correct_income_entry(amount=0)` and asks how expenses are paid.
   The amount is unknown, not an explicit zero-income report.
2. **Unknown becomes declined.** The caller explicitly corrects the reason.
   Gemma selects the right recording operation, but the handler appends a second
   whole-member status, persisting both `unknown` and `declined`.
3. **Refusal becomes complete known finances.** The caller supplies their only
   source, $900 employment, and explicitly replaces the refusal with complete
   information. Gemma records it and finishes, but the old refusal persists and
   eligibility remains pending.
4. **New fixture defect.** An optional `amount|much` clarification matcher consumed
   a valid summary containing “amounts.” The intended later $300 correction was
   never supplied. Restricted the optional branch so it cannot consume a summary
   confirmation; the same scenario then passed without a bot change.

`capture.py` is a diagnostic-only script in the experiment directory. It captures
only whitelisted JSON request-body fields, never URLs, headers, or credentials.
`captured-results.json` and the four `*-requests.json` files reproduce the three
bot failures and confirm the corrected fixture. The captures contain synthetic
facts, not permission to capture or publish real-call data.

### Diagnosis and minimization

Ranked predictions, stated before changing code:

- Append-only status storage predicts two incompatible reasons after one typed
  correction, even when Gemma chooses correctly.
- A finish operation without an explicit disclosure-resolution signal predicts
  that complete disclosure cannot clear a whole-member refusal safely, while
  automatically clearing it for one amount would incorrectly erase partial privacy.
- Missing-value correction instructions insufficiently distinguish “not yet
  supplied” from “explicitly unavailable,” predicting zero substitution.

Seeded summary drafts minimized the handler failures at the actual
HTTP/SSE → Pipecat dispatch → Flow → text seam. No model inference is involved in
these deterministic regressions; they verify orchestration, not Gemma capability.
They also exposed a second amount problem: even if Gemma correctly selected
`record_unknown_income(source=Employment)`, the old known amount remained in the
subtotal. The source-specific regression went red on that stale subtotal.

Red/green evidence:

- `status-red.txt`: four failures; `status-green.txt`: four passes.
- `amount-red.txt`: two failures; `amount-green.txt`: six cumulative passes.
- `complete-red.txt`: explicit completion fails, omission/false controls pass;
  `complete-green.txt`: nine cumulative passes.
- Final transition matrix: **13 HTTP/Flow tests**, including strict-boolean,
  unresolved-source, no-known-source, partial-disclosure, identity/scope isolation,
  retry/idempotence, arithmetic, and confirmation-before-commit assertions.

Reproduce the fast deterministic loop:

```sh
INTAKE_BOT_ENV_FILE=/dev/null uv run pytest -q tests/test_all_llm_income_transitions.py
```

## Retained implementation

Changes in `src/intake_bot/all_llm_flow.py`:

- An unavailable reason is upserted by `(person_id, source)` rather than appended
  by entire detail value. Whole-member and source-specific scopes remain distinct;
  other members and sources are retained.
- Explicit source-specific unavailability supersedes that source's former known
  amount. It does not delete other income. Missing finances still produce review
  flags and a known-income subtotal, not eligibility approval or zero income.
- `finish_income_member` has optional boolean `finances_now_complete`. The model
  may set it only when the caller explicitly replaces earlier whole-member
  unavailable finances with complete information. Known entries must exist and
  source-specific unavailable amounts must already be resolved. Omitted/false
  leaves whole-member status intact; strings/null are rejected without mutation.
- The existing explicit no-income correction continues to clear the corrected
  member's unavailable details and require expense follow-up where appropriate.
- Tool/phase instructions distinguish a merely missing replacement value from an
  explicit inability/refusal to provide it. The latter uses unavailable recording,
  never a synthetic zero. Updated summaries still require caller confirmation.

The optional flag deepens the existing finish operation rather than adding a new
resolution tool or silently treating one supplied amount as complete finances.
Automatic finishing of whole-member unavailable coverage does not set this flag.
Household policy and the ADR are unchanged.

## Follow-up: prompt-context regression and rejected option

Transition fixes initially passed **30/30** development/validation runs and the
refusal catalog **16/16**, but the broader run exposed Spanish “no **other** income”
being interpreted as no income. The validator correctly rejected replacing known
income with zero; the model asked an unnecessary contradiction clarification.

Controlled comparison (`spanish-before.json`, `spanish-reproduced.json`): the saved
pre-request module passed **2/2**, the changed module failed **2/2**. This is a
regression introduced during this work, not a historical failure hidden by scoring.
The evidence supports sensitivity to the changed prompt/tool context; it does not
identify a unique internal model mechanism or attribute it to one added token.

Two process-local options each passed that Spanish case **2/2**:

| Option | Evidence |
| --- | --- |
| Add collect-task guidance that denial of other income retains recorded income | `spanish-wording.json` |
| Add equivalent guidance to the `no_income` field description | `spanish-schema.json` |

The schema-only candidate was provisionally selected, then rejected: it failed
`income_retract_unknown_source` in the broad run and **2/2** focused repetitions
(`main-landed.json`, `schema-retraction.json`). It claimed recording/completion in
prose while leaving coverage unfinished. The wording-only alternative passed both
Spanish completeness and source retraction **2/2** each
(`wording-only-comparison.json`). The retained code uses collect-task guidance,
not the schema-only addition. Final catalog and broad-suite results above are
fresh executions after this choice, not rescores of the rejected runs.

The catalog's Spanish unavailable-amount and other-member completion cases were
frozen after the main transition fixes and did not drive those fixes. A fresh
Spanish no-additional-income paraphrase was added after selecting the wording
follow-up. All 11 cases remain in the final catalog; no failing case was deleted.

## Evaluator improvements and fixture corrections

**Use one runner, not another near-duplicate script.** Added
`client/python/income_edge_checkpoints.yml`, used by the existing
`scripts/evaluate_all_llm_checkpoints.py`. The catalog covers known/unavailable
transitions, complete versus partial disclosure, explicit no income, multiple
unknown sources, all-unavailable households, biweekly conversion, and Spanish.
A separate deterministic HTTP/Flow regression matrix locks down state behavior.
This separates model-choice evidence from orchestration evidence.

The evaluator previously allowed stop-node arrival with required caller replies
unused. `FixtureCaller.assert_complete()` now rejects this, permitting only
explicitly optional remaining steps. Public caller regressions cover the guard.
`fixture-red.txt` records red-before-green evidence.

This stricter check exposed a fixture that required a redundant second household
confirmation after counts were already confirmed for a caller-only household with
an excluded spouse. Marked only that trailing step optional; replies and expected
financial household state are unchanged. `dv-fixture-red.txt` records the regression.
The original broad run with this fixture was **17/19** (`main-final.json`), including
the actual Spanish bot regression described above; neither failure was erased.

After the wording follow-up, a broad run was **18/19** (`main-validated.json`). Its
only failure was another matcher defect: “Is that all the income you receive?”
was rejected by `other|else|more`. Added only the question-context alternative
`is that all[^?]*\?` for that fixture. Its public caller regression went red first
(`completeness-fixture-red.txt`). All existing caller replies and expected states
remain unchanged. The final **19/19** is a new execution, not a rescore.

The original refusal fixture and refusal catalog were not changed. Checkpoint
comparison remains recursive expected-subset matching, not full state equality;
exact stale-entry removal is separately asserted in the HTTP/Flow regressions.

## Reproduction and checks

Use external credentials and a new output directory. Configure the all-LLM
OpenAI-compatible path with `GUIDED_INTAKE_ENABLED=false`, per README.

```sh
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/income_edge_checkpoints.yml --repeats 2 --output <new-run>/edges.json
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/income_refusal_checkpoints.yml --output <new-run>/refusals.json
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --output <new-run>/main.json
INTAKE_BOT_ENV_FILE=/dev/null uv run pytest -q
INTAKE_BOT_ENV_FILE=/dev/null uv run pyrefly check
uv run ruff check .
```

Ruff lint, changed-Python-file formatting, Pyrefly and `git diff --check` passed.
No whole-repository formatting claim: the unrelated classifier-report formatting
finding from the handoff remains outside scope. Parent source/test inspection was
performed; no independent-review subagents were launched or claimed.

`source-hashes.json`, `request-delta.patch`, and `experiment-summary.json` identify
the final sources and evidence. Saved `*-before` snapshots preserve inherited
source for request-scoped comparison. Intermediate filenames containing “final”
or “landed” are retained historical candidate runs, **not** the final verdict;
the table at the start identifies the authoritative validation artifacts.

## Remaining limits and next useful tests

Prompt/tool changes demonstrably affect unrelated model decisions, even at fixed
temperature. Keep broader checkpoints in every iteration; focused green tests are
not a universal reliability claim. No nine-scenario self-play rescore was performed;
the historical Raymond asset-label mismatch remains unresolved.

Next high-value additions to the same catalog/seams: multiple jobs sharing one
income category, longer correction/refusal chains, household changes after income
coverage, and interruption/reconnect during confirmation. Reconnect/voice testing
needs a different transport seam rather than another copy of the text evaluator.
Any policy ambiguity exposed by those probes should be resolved with the operator,
not by silently changing household/financial rules to make fixtures pass.
