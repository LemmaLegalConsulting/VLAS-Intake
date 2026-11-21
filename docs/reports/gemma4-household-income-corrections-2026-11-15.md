# Gemma 4: confirmed household corrections during income collection

Date: 2026-11-15. Local model: `gemma-4-26b-a4b-it-8bit`.

## Result

Closed the next gap identified in the
[income follow-up report](gemma4-income-followups-2026-11-15.md): the model can now
reopen the household during an active income draft, edit and confirm the corrected
roster/counts, and resume income against the corrected stable identities. A new
income summary still requires separate confirmation. Removed members' financial
facts no longer survive the correction; additions are not attributed to the caller.

Final retained-code results:

| Check | Result | Evidence |
| --- | --- | --- |
| New household/income catalog, 7 cases twice | **14/14** | `household-final.json` |
| Existing full follow-up catalog, 9 cases twice, including original addition/removal | **18/18** | `followups-final.json` |
| Existing income edge catalog | **11/11** | `edges-final.json` |
| Existing refusal catalog | **16/16** | `refusals-final.json` |
| Broader checkpoints | **19/19** | `main-final.json` |
| New HTTP/SSE → Pipecat → Flow/text matrix | **23/23** | `household-matrix-final.txt` |
| Full offline suite | **1394 passed, 3 xfailed**, 15 warnings | `pytest-final.txt` |

Ruff lint, changed-Python formatting, Pyrefly, and `git diff --check` passed.
Catalogs and suites overlap; these numbers are not additive independent scenarios.
The experiment directory is
`logs/gemma4-household-corrections-20261115-174047/` (ignored by Git).
Retain it with this report. `*-final` artifacts in the table identify the final
verdict; earlier failures and rejected prompt candidates remain preserved.

No commits, classifier requests/changes, caller-model requests, deployment-default
changes, or new household policy. The previous reports and captures remain
historical evidence, not rewritten successes.

## Reproduction and diagnosis

The configured local model was available; credentials remained external and were
not displayed or copied. The original callers were rerun unchanged:

```sh
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/income_followup_checkpoints.yml \
  --only household_member_removed_after_income_coverage household_member_added_after_income_coverage \
  --output <new-run>/original-household-cases.json
```

Both failed again (`baseline-live.json`). Removal could not revise the roster;
addition reached the checkpoint before the required updated income confirmation.
The prior report separately records the incorrect saved household sizes and
attribution. It was not necessary to reconstruct that investigation.

The minimal HTTP regression starts with a completed two-member income draft,
requests Casey's removal, confirms the corrected household, then separately
confirms income. It asserts that confirmed people/counts/roster and the income
entries remain untouched before household confirmation. It went red in **0.46s**
because the income interface had no review route (`removal-red.txt`), then green
in **0.54s** (`removal-green.txt`). The live callers provide interpretation evidence;
the scripted HTTP tests provide deterministic orchestration evidence.

Ranked causes, stated before implementation:

1. Income tools cannot edit the household roster; another income operation cannot
   fix household membership or counts.
2. Existing household edit handlers update their registry while editing. Reusing
   those handlers directly against confirmed state could expose unconfirmed edits.
3. Income entries and completion coverage need reconciliation by stable ID after
   the corrected household is confirmed; otherwise removed members or stale
   eligibility can remain.

The retained design addresses these together behind one model-selected transition,
rather than interpreting caller text, forcing tool selection, or treating income
source removal as household-member removal.

## Retained implementation

### Isolated review and explicit confirmation

`src/intake_bot/all_llm_household_review.py` provides the bounded review operation:

- `review_household(correction=...)` accepts the model's record of the caller's
  correction and volunteered financial facts. It requires an active income draft
  and a nonempty string. The handler does not parse caller prose or repair facts.
- The current confirmed roster is copied into a household draft, retaining stable
  IDs for named and unnamed members. Household identity/count/roster fields are
  copied for isolation; the suspended income draft is not edited through that copy.
- Existing household recording, correction, exclusion validation, count proposal,
  and confirmation handlers run against the isolated state through a small Flow
  adapter. The normal initial-household interview remains unchanged.
- The model reads back the corrected roster and counts. The existing count
  confirmation can complete the roster when it is complete; otherwise the existing
  roster-completion/confirmation path continues. Only a successful confirmation
  returning to income publishes the household fields. An incomplete or rejected
  proposal does not publish them.
- Confirmation and exclusion flags are strictly boolean in this review path.
  Co-residence or a string `"true"` does not re-include an excluded person. Explicit
  re-inclusion retains the excluded person's stable identity and still waits for
  household confirmation.

An obsolete income assessment is invalidated when review starts. Income tool
handlers are guarded while review is active; the suspended draft cannot be
committed as a current assessment. Stale unoffered tools are also blocked by the
actual dispatch path in the public regressions. These tests assert unchanged
state, not one particular framework error encoding.

### Income reconciliation and resumption

On successful household confirmation:

- Publish only household-related fields, never the review snapshot's unrelated
  intake fields or its copy of an old assessment.
- Filter entries, unavailable details, no-income markers, and completed IDs to the
  corrected household's stable IDs. Preserve retained members' actual source
  amounts, privacy scopes, and identities; keep departed people as registry records
  without household membership rather than deleting their identities.
- Additions remain unfinished until their supplied income, explicit no income,
  or explicitly unavailable finances are recorded. One new household member is
  not silently considered financially covered.
- Reset the old household's expense explanation if membership changes. The
  existing zero-income rule decides whether the corrected household needs that
  follow-up; no new financial policy is introduced.
- Recompute the income phase and retain the correction note for Gemma to reuse
  volunteered financial facts across the context reset. The new summary is not a
  committed income result until the caller confirms it separately.

`all_llm_flow.py` exposes the operation, renders confirmed facts separately from
household draft facts, and supplies state-specific review/resumption guidance.
A genuinely new correction after resumption remains possible; no deterministic
"never reopen" gate was added. Both the HTTP matrix and a live two-correction
chain cover that behavior.

## Live follow-ups and controlled comparisons

The first implementation passed both original live callers and **19/19** broader
checkpoints (`first-live.json`, `main-first.json`). Six additional fixed callers
were then frozen: unavailable-member removal, unnamed addition with declined
finances, later naming without income loss, removal of the only earner, child
addition with explicit no income, and Spanish adult addition.

Their first run was **4 PASS, 2 ERROR** (`holdouts-first.json`):

- Gemma re-asked finances already supplied for the unnamed adult and the child.
  Inspection showed the saved correction note contained those facts, so this was
  not persistence loss.
- It also invented `Robin Example` from the supplied name `Robin`. A specific
  expected-roster assertion was added to catch that error independently; the
  caller's supplied name and financial facts were not changed. Both fixture
  snapshots are retained.

The process-local `compare_resume.py` compared the options separately, twice per
case (`resume-comparison.json`):

| Guidance | Result on the two affected cases |
| --- | --- |
| Explicitly resume the existing income interview | Unnamed adult 2/2; child 0/2 because invented surname remained |
| Use only the caller-supplied names | 0/4; repeated financial questions remained |
| Both | **4/4** |

Both narrow instructions were retained. They guide model interpretation; handlers
still neither extract facts nor append/remove a surname automatically.

The next full sweep passed all six new cases twice, but the original named-adult
addition failed twice (`household-validated.json`, `followups-validated.json`).
The household had already been published correctly; Gemma opened a second review
from the old correction note instead of proceeding to income. This was an actual
repeated-review loop, not grounds to loosen the caller fixture or accept redundant
confirmations.

`compare_confirmed.py` reproduced it and added an explicit distinction: the prior
household correction is already applied and confirmed; only a **new** correction
from the latest caller answer should reopen it. The original addition and both
previously affected new cases passed twice each with that instruction
(`confirmed-comparison.json`: **6/6**, versus the captured baseline failure).
The final catalog also adds a genuine second-correction case after resumption.
The final results table is a fresh execution after retaining this guidance.

Diagnostic captures whitelist synthetic JSON request-body fields, not URLs,
credentials, or headers. Context resets can remove previous tool calls from later
request histories; the captures are not a complete transport/response trace.
Failed candidates were neither overwritten nor rescored into successes.

## Regression coverage and evidence limits

`tests/test_all_llm_household_corrections.py` exercises the actual HTTP/dispatch/
Flow/text seam. Its 23 cases cover:

- No early publication, separate household/income confirmations, exact removal,
  and attribution of a new adult's income to their new ID.
- Named/unnamed additions with known, declined, or explicit no income; identity
  privacy and financial privacy remain separate.
- Named and unnamed identity correction with stable IDs and retained income.
- Removal of only the departed member's unavailable details, retaining another
  member's refusal; recalculated zero income with a fresh expense explanation.
- Pending financial coverage for additions; false/invalid confirmation; exclusion
  preservation and explicit stable-ID re-inclusion; stale income operations.
- A genuine second household correction, without resurrecting the departed
  member or reusing their ID for the newly added child.

The existing main, edge, refusal, and follow-up catalog files were left unchanged.
Checkpoint comparison remains expected-subset matching, not full equality. Exact
state isolation/removal is separately asserted in the HTTP tests. The original
final live addition/removal saved listings were additionally checked directly:
Avery retains $1,000, Casey receives their own $500 on addition, and Casey is absent
from the corrected removal listing (`state-verification.json`). These checks use
the saved final runs and are not extra independent live trials.

One intermediate safety test expected a structured application error for stale
unoffered tools, but the framework encoded the rejection as a string. The state
assertions already passed. Corrected that test to assert the actual unchanged-state
contract rather than a private error format; no production repair was needed
(`safety-matrix.txt`, `safety-matrix-green.txt`).

Parent review checked the request-scoped changes for documented standards and
scope: draft isolation, existing exclusion/identity policy, stable-ID arithmetic,
confirmation ordering, and caller/model ownership. No independent reviewers or
subagents were launched or claimed. Changed-Python formatting was checked, not
whole-repository formatting; the inherited unrelated formatting limitation remains
outside scope.

## Reproduction and remaining priorities

Use fresh outputs and the README's all-LLM OpenAI-compatible flags, with guided
intake disabled and credentials in an external env file:

```sh
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/household_income_checkpoints.yml --repeats 2 --output <new-run>/household.json
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/income_followup_checkpoints.yml --repeats 2 --output <new-run>/followups.json
INTAKE_BOT_ENV_FILE=/dev/null uv run pytest -q tests/test_all_llm_household_corrections.py
INTAKE_BOT_ENV_FILE=/dev/null uv run pytest -q
INTAKE_BOT_ENV_FILE=/dev/null uv run pyrefly check
uv run ruff check .
```

This change covers corrections while an income draft is active, not arbitrary
reopening after finalized intake or downstream persistence. It does not establish
interruption, reconnect, voice, STT/TTS, adversarial, classifier, or production
reliability. No new nine-scenario self-play sweep was run; the historical Raymond
asset-label mismatch remains unresolved. The next transport priority is still
interruption/reconnect during confirmation, using a real transport seam rather
than another copy of the text evaluator.

Prompt/tool-context sensitivity remains material even with fixed temperature.
Keep broader checkpoints in future iterations, and do not turn these synthetic
passes into universal semantic-correctness claims. `baseline-hashes.json`,
`before/`, `source-hashes.json`, `request-delta.patch`, and `experiment-summary.json`
separate this request from the substantial inherited tracked/untracked worktree.
