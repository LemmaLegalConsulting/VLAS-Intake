# Gemma 4: refusal carryover investigation and recovery

Date: 2026-11-15. Model: `gemma-4-26b-a4b-it-8bit`, local endpoint.

## Result

The original strict `income_unnamed_declined` checkpoint went from **0/5 passes**
to **10/10 passes** with the landed code. The focused catalog passed **32/32**
(16 cases, two repetitions), including six fresh validation cases not used to
select the candidate. The broader checkpoint suite passed **19/19** after separately
correcting two Spanish caller-fixture defects. Full offline validation:
**1323 passed, 3 xfailed**.

These are bounded synthetic text results, not proof that every refusal or long
conversation is reliable. No classifier or caller model was used. No production
voice, interruption, adversarial, classifier-accuracy, or new nine-scenario sweep
claim is made. Earlier reports and failed runs remain unchanged.

No commits were made. Inherited work and classifier artifacts were preserved.
The request-specific baseline and experiments are under
`logs/gemma4-refusal-recovery-2026-11-15/` (ignored by Git; retain with this report).
HEAD remains `d9f1e4577d257af65b7469bc06a5df755b12677a`.

## Feedback loop and minimization

The unchanged original fixed caller says its own employment is $1,200 monthly,
that this is all its income, and that it declines financial information for the
other adult. Baseline Gemma records/completes the caller, then asks the other
adult's finances again. The strict fixture stops rather than supplying another
refusal or inventing a fallback answer.

Baseline command, already run before implementation:

```sh
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python \
  scripts/evaluate_all_llm_checkpoints.py --only income_unnamed_declined \
  --repeats 5 --output <run>/baseline.json
```

Result: **five errors**, all the same unexpected financial re-question; typical
runtime was about 3.5 seconds. This was not a network/runtime exception.

A diagnostic request hook captured only whitelisted JSON body fields—no URL,
authorization header, or credentials. Replaying the exact failing request against
local Gemma reproduced the same question **3/3** times. The explicit refusal was
still in history; it had not been dropped by the pipeline.

Removing an empty assistant message preserved failure. Removing the initial
question, initial task snapshot, prior recording pair, or prior finish pair each
changed the next decision to unavailable-status recording in two probes. Thus the
small retained failing sequence consists of the actual question/answer, two native
operation/result pairs, and the updated current-person task. This is a minimized
conversation/request sequence, not a claim that every token is indispensable.
Deleting those history blocks is not a safe fix: they carry genuine interview
history, and the broader compaction experiment did not generalize sufficiently.

Artifacts: `captured-request.json`, `captured-requests.json`, `capture-result.json`,
`raw-baseline.json`, and the `min-*-results.json` files. These contain synthetic
caller facts and must not be generalized into permission to publish real calls.

## Causes and alternatives

The observations support an **action/ordering problem**, not merely lost facts or
inability to understand a refusal. A named-member baseline variant even says it
will mark the refusal complete, while leaving that member unfinished in the draft.

Two implementation/interface issues were actionable:

1. Recording whole-member unavailable finances previously required another model
   finish operation before coverage was complete. That exposed another
   current-person question opportunity and allowed narrative completion without
   corresponding coverage state.
2. The collect instruction unconditionally said to ask about other income when a
   source was already recorded—even when the caller had already supplied the
   completeness answer. This conflicted with the general instruction to reuse
   earlier answers.

Context layout also matters: deleting history can flip a temperature-zero decision.
The experiments do not identify a unique attention/tokenization mechanism or prove
that prompt wording alone explains every failure.

### Controlled single-request probes

Each variant changed one message/interface aspect of the captured request, leaving
caller facts intact; two repetitions per variant:

| Variant | Desired unavailable-status selection |
| --- | ---: |
| Reuse-first instruction in current task | 2/2 |
| Refusal-specific finish-result guidance | 2/2 |
| Neutral finish-result continuation guidance | 0/2 |
| More readable unnamed-member label | 0/2 |
| Status-only tool-schema ablation | 0/2 |
| Separate unavailable-finances tool | 0/2 |
| Remove superseded host task snapshot | 2/2 |

The neutral control failing while refusal-specific guidance passed is evidence
against explaining that comparison solely as adding arbitrary text. Label/schema
simplification was not sufficient for this captured request. These raw probes test
one next decision, not complete intake correctness or a general interface verdict.

### Actual-pipeline option comparison

Ten development cases covered named/unnamed members, different refusal wording,
unknown versus declined finances, caller versus another member, multiple members,
Spanish, ordinary income/correction, and a negative control: withholding a name
must not imply withholding finances. The same strict callers and expected states
were used across options; no caller model was involved.

| Process-local option | Passes / 10 |
| --- | ---: |
| Baseline | 4 |
| Reuse-first task wording | 8 |
| Finish-result guidance | 6 |
| Superseded-task compaction | 7 |
| Task tagging without compaction | 4 |
| Task wording plus compaction | 5 |
| Record all volunteered facts before finishing | 8 |
| Atomic whole-member unavailable-status coverage | 9 |
| Record-first plus atomic coverage | 9 |
| Conditional additional-source question | 9 |
| **Atomic coverage plus conditional question** | **10** |

The last combination then passed **30/30** development repetitions. Each component
alone still had a failing variant, so the retained change is the combination, not
an assertion that either alone fixed all cases. The atomic candidate included both
its documented semantics and handler behavior; the experiment does not separately
attribute the effect of those two parts.

All failed options remain in `*-comparison.json` and corresponding logs. The
exploratory `options.py` loads the trusted saved pre-fix module in that subprocess
only, allowing comparisons to be reproduced without rewriting the working tree.
`frozen-baseline-verification.json` confirms the saved baseline still reproduces
the original failure after the winning code was landed.

## Landed change

Production changes are confined to the all-LLM income module:

- `record_unknown_income(member_id, income_status=unknown|declined)` with **no
  source** now records the explicit whole-member status and completes that member's
  coverage through the ordinary finish handler. It does not create a synthetic
  model/native finish call.
- A **source-specific** unknown amount does not close the source list, even when
  its amount was declined. A missing/invalid status is still rejected by ordinary
  validation. This is not a default from absent data or an interpretation of prose.
- Missing finances retain their unavailable details, household size, known-income
  subtotal, and review-required/undetermined eligibility. Summary confirmation is
  still required before persistence. Coverage completion is not eligibility approval.
- Additional-source questioning is conditional on whether completeness has already
  been answered, not merely whether the draft has a recorded source.

Gemma still interprets the caller, writes questions, and chooses tools. No caller-text
extraction, forced question/tool choice, silent semantic argument repair, new tool,
name-label change, or context-compaction machinery was added. Whole-member status
and source-specific missing amount remain distinct operations within the existing
typed interface. A name-only refusal does not automatically become financial refusal.

Seven new HTTP/SSE/Pipecat regressions in `tests/test_all_llm_refusals.py` cover
unknown/declined status, both recording orders, deferred persistence, review flags,
source-specific non-completion, and a native sibling batch that retains all results
with one continuation/transition. The four atomic-coverage cases failed before the
fix. These tests prove orchestration, not Gemma's independent choices.

## Validation and scoring transparency

### Live validation of landed code

| Suite | Result | Artifact |
| --- | --- | --- |
| Original unchanged strict refusal case, ten repetitions | 10/10 | `original-regression.json` |
| Refusal catalog, 16 cases, two repetitions | 32/32 | `landed-validation.json` |
| Original broader suite with old Spanish matchers | 17/19 | `main-checkpoints.json` |
| Fresh broader suite after matcher corrections | 19/19 | `main-checkpoints-corrected.json` |

The focused catalog is `client/python/income_refusal_checkpoints.yml`. Its six fresh
validation cases cover sibling privacy, unknown unnamed finances, refusal after a
member-specific question, two different unavailable statuses, supplied finances
with a withheld name, and a new Spanish privacy formulation. They were generated
and frozen after candidate selection, then tested without tuning those cases.
The 12 passes from those six cases are included in 32/32, not additional trials.
The suites overlap; their counts should not be summed into a fictitious number of
independent scenarios.

### Spanish fixture defects, not hidden bot failures

The first broad run rejected two valid outputs:

- `income_spanish`: the bot asked “¿Tiene alguna **otra** fuente de ingresos o
  beneficios?” The matcher accepted masculine `otro`, not feminine `otra`.
- `spanish_multi_source_household`: a correct complete summary named Sophie and
  Emma. A broad optional child-question regex matched the summary, causing the
  caller fixture to reply with redundant child information instead of confirming
  the summary. It also failed legitimate questions with income before the name.

Only those question matchers were corrected: accept both grammatical forms, and
require a question context for optional other-income/child-income branches.
Four public `FixtureCaller` regressions went red before these changes and green
afterward. All main-suite caller replies and expected states are unchanged; the
original refusal fixture is unchanged as YAML data. The old 17/19 artifact was not
rescored or overwritten. The 19/19 result is a **new execution** using corrected
matchers, not a claim that bot changes fixed those evaluator defects.

### Offline and review

- **1323 passed, 3 xfailed**, 15 warnings, 31.33 seconds: `pytest-final.txt`.
- Ruff lint, changed-Python-file format, Pyrefly, and `git diff --check`: clean.
  No whole-repository formatting claim is made; the unrelated classifier-report
  code-fence formatting issue documented previously remains untouched.
- No commits, classifier changes, deployment-default changes, caller-model jobs,
  or edits to previous reports. No live evaluation/review children remain active.

#### Standards

Independent read-only review found no hard documented violations or actionable
smells in the request-specific delta. Verdict: **OK with notes**; reviewers did not
execute tests and did not treat model checks as production proof.

#### Spec

Independent read-only review found no missing/incorrect requirements in this
scope. It confirmed the whole-member/source distinction, absence of synthetic
model calls, pending eligibility, and the narrow fixture corrections. Verdict:
**OK with notes**; actual validation was performed by the parent after/as review ran.

Summary: Standards **0 findings**; Spec **0 findings**. Reports are under `reviews/`
in the experiment directory. This does not establish universal refusal reliability,
real-call/voice readiness, or behavior for untested long/adversarial dialogues.

## Reproduction

Use a new output directory; preserve the existing artifacts. Credentials stay in an
external env file. Select the all-LLM OpenAI-compatible path and
`GUIDED_INTAKE_ENABLED=false` as documented in README.

```sh
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python \
  scripts/evaluate_all_llm_checkpoints.py --only income_unnamed_declined \
  --repeats 10 --output <new-run>/original.json

INTAKE_BOT_ENV_FILE=<external-local-env> uv run python \
  scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/income_refusal_checkpoints.yml --repeats 2 \
  --output <new-run>/refusals.json

INTAKE_BOT_ENV_FILE=<external-local-env> uv run python \
  scripts/evaluate_all_llm_checkpoints.py --repeats 1 \
  --output <new-run>/main.json

INTAKE_BOT_ENV_FILE=/dev/null uv run pytest -q
INTAKE_BOT_ENV_FILE=/dev/null uv run pyrefly check
uv run ruff check .
```

For the preserved pre-fix comparison, run `logs/gemma4-refusal-recovery-2026-11-15/options.py`
with `--option baseline` or a recorded option and a new `--output` path. It uses the
saved trusted `before/src/intake_bot/all_llm_flow.py` snapshot by default, in memory
only. The request-level `probe.py replay` uses the captured old request, so that
old immutable payload remains a diagnostic of the baseline, not the landed fix.
