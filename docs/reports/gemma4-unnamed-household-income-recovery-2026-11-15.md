# Unnamed household members and income recovery

Date: 2026-11-15. Local model: `gemma-4-26b-a4b-it-8bit`.

## Scope and policy

The operator approved retaining real unnamed household members, recording unknown
or declined identity separately, collecting available finances, and flagging
unresolved information without inventing names, silently reducing counts, or
claiming eligibility. See `docs/adr/0001-unnamed-household-members.md` and
`GLOSSARY.md`.

**No commits.** Existing tracked/untracked work was preserved. No classifier code,
classifier reports, credentials, deployment defaults, or main caller-script
expectations were changed by this request. The earlier investigation report and
its raw failure evidence remain unchanged.

Artifacts are in `logs/gemma4-unnamed-income-2026-11-14/` (ignored by Git; preserve
with this report for reproduction). The directory retains the original request
start date although later work ran on November 15. `before/`, `baseline/`, and
`request-delta.patch` distinguish this request from inherited changes at HEAD
`d9f1e4577d257af65b7469bc06a5df755b12677a`.

## Implemented behavior

### Explicit unnamed identities

- `record_unnamed_household_member` records a real person with an empty actual
  name, stable member ID, relationship, and `name_status=unknown|declined`.
  Its one-based roster position makes retries idempotent and distinguishes
  multiple unnamed people. The caller cannot be overwritten.
- Named placeholders are rejected before draft recording, rather than accepted
  and rejected only on final roster submission. Foreign/duplicate stable IDs are
  rejected, not silently replaced or merged.
- A subsequently supplied name resolves the same identity through the registry;
  it does not create another person. Name refusal does not imply financial refusal
  or zero income. Unnamed people remain in counts and financial coverage.
- Financial-listing labels such as `Unnamed household member (person-2)` are
  compatibility keys, not personal names. Prompts instruct Gemma to use the
  relationship naturally and never speak IDs or treat those keys as names.
- Unresolved identity produces `household_identity_review`. Persistence includes
  an `Intake Review` note; persistence failure still follows existing failure and
  consolidated-fallback handling. No human assignment or handoff is fabricated.

The household Flow now explicitly enters roster confirmation when recorded
people cover the already confirmed counts. This is ordinary scheduling based on
structured state, not caller-text extraction or a forced question. Gemma still
writes the confirmation and selects tools. Reproposing unchanged confirmed counts
from the roster step is a no-op rather than another count-confirmation loop.
Initial all-LLM nodes also receive their seeded structured context; previously
that context was omitted on the first node.

### Income corrections and unavailable information

- `correct_income_entry` replaces an existing amount/period atomically, retaining
  completion status and requiring the updated summary to be confirmed.
- Summary tools no longer offer destructive source removal. A vague wrong amount
  goes to clarification without deleting the old entry. Actual source removal is
  available in the correction phase and requires an explicit
  `source_no_longer_received=true` assertion.
- A reported source with unknown amount and entirely unknown/declined finances
  are distinct inputs to `record_unknown_income`. Whole-member refusal needs no
  invented source. Reported source categories use the same reference-driven
  vocabulary as correction/removal.
- A later known amount resolves only its exact previously reported unknown
  source. Retraction of a source with an unknown amount is also supported; other
  unresolved sources and other people's information are retained. An explicit
  correction to no income clears that person's obsolete unavailable metadata.
- Source removal that leaves coverage incomplete returns to collection; it does
  not infer zero income. Removal or amount correction that establishes all-zero
  income enters the essential-expenses follow-up before summary confirmation.
  Incomplete member coverage or a missing required expenses explanation cannot
  be committed as a completed income interview.
- The internal zero-valued `Income Not Provided` compatibility marker remains
  distinguishable from known zero income, including when another source is zero.
  `monthly_amount` is then the **known-income subtotal**, `requires_review=true`,
  and `is_eligible` is undetermined/omitted—not approval or an over-income decision.
  Unavailable details are retained with the committed result.
- LegalServer receives the review information and no false over-income rejection
  for undetermined eligibility. The final review-required message says unresolved
  information needs review and explicitly disclaims an eligibility decision,
  instead of saying intake is complete.

Two older zero-fanout test fixtures included an unavailable-income marker in a
report supposedly establishing all income as known zero. Those fixtures now use
known zero categories. New HTTP/frame regressions separately require unavailable
amounts to survive alongside zero amounts. No real caller scenario amounts,
eligibility expectations, or scorer rules were changed to obtain a pass.

### Structural response and error handling

The all-LLM response path validates a complete bounded response before releasing
prose or native tool calls. Empty output, missing/truncated completion, malformed
native calls, and mixed native/textual tool markup cannot be emitted or dispatched
as valid responses. Structural/transient failures receive one additional inference
attempt using unchanged caller facts. Permanent provider errors are not retried;
a batch that may already have produced effects is never replayed.

Exhaustion emits a language-correct technical response and a pipeline error.
`TextTurnResult.error` makes that failure explicit; the live scenario/checkpoint
runners do not count the technical fallback as an ordinary successful turn.
Withheld partial text—including a rejected first attempt followed by an empty
second attempt—is retained separately as `uncommitted_assistant_text`, never as
caller-heard transcript. Text-session diagnostics reset at the next caller turn.

Markup compatibility now parses only supported strict JSON envelopes and preserves
argument types. It does not reuse PhoneLLM's schema-directed coercion: a string
income amount remains a string and is rejected by the ordinary validator, not
silently converted to a number. No deterministic caller-text extraction, forced
recording-tool selection, or semantic argument repair was introduced.

This trades early-token TTS latency for validated output. Production voice latency
and voice reliability were not measured. Nor is this a semantic verifier of every
model utterance or a redesign of every cancellation/referral outcome. Existing
caller cancellation remains available.

## Validation and limitations

### Offline

Final full suite after review fixes: **1312 passed, 3 xfailed**, 15 warnings,
28.59 seconds. Artifact: `pytest-after-review.txt`.

- New regressions use the established real OpenAI HTTP/SSE, Pipecat dispatch,
  Flow/text-output, and existing LegalServer HTTP seams.
- `review-findings-red.txt` demonstrates five deterministic failing cases before
  the independent-review fixes; subsequent focused tests pass.
- Ruff lint is clean, changed-Python-file format checks are clean, and Pyrefly
  reports zero errors. `git diff --check` is clean.
- A whole-repository format check flags an unrelated Python code fence in
  `docs/reports/classifier-flash-granite-low-reasoning-2026-11-14.md`. That classifier
  report was deliberately left untouched. See `format-whole-repo.txt`; do not
  describe the entire repository's format check as green.

Scripted HTTP responses prove orchestration and validation, not that Gemma will
always select the demonstrated responses or tools.

### Live fixed callers

The local model was confirmed available before live work. Credentials remained in
the existing external env file. Runs were serial, text-only, with no classifier or
caller-model requests.

| Evidence | Result | Interpretation |
| --- | --- | --- |
| Early household probes | Failures retained | Redundant count questions/confirmation; not hidden |
| Targeted four-case candidate, three repetitions | 12/12 passed | Unknown identity, declined identity/finances, amount correction |
| New review-derived income cases | 3/3 passed once each | Unknown-source retraction, removal to zero, per-member metadata cleanup |
| Final expanded suite after review fixes | **18/19 passed; 1 error** | Strict result, not rounded to full success |

The final result is `checkpoints-after-review.json`. The remaining
`income_unnamed_declined` failure is **model-level refusal handling**: Gemma asks for
that adult's finances again after the caller already declined them. The evaluator
stops on this unexpected question; the draft remains incomplete for that member
and is not represented as a completed income result. Earlier successful repetitions
of that case do not supersede this final failure. No fixture relaxation or forced
host-side response was added to conceal it.

The supported unknown/declined recording operation works when selected, but these
results do not establish reliably honoring every refusal or production readiness.

### Corrected Raymond caller script

A fresh self-play run of the corrected main script reached the ending in 29 turns.
The unchanged scorer recorded **FAIL**, with one asset-label mismatch:
expected `truck`, actual `extra truck`, both $12,000. Counts, amounts, totals and
other scored fields matched; that does not turn the strict result into a pass.

Artifacts: `raymond/results.json`, `raymond/state.json`,
`raymond/results.turns.jsonl`, and `raymond.log`. This used Gemma for both bot and
caller and a classifier stub. It is not independent caller evidence. No fresh
nine-scenario sweep or updated aggregate historical score is claimed.

## Independent review

Both axes reviewed the request-specific delta against the preserved pre-request
worktree, not all inherited changes since HEAD. Review artifacts are under
`reviews/` in the experiment directory.

### Standards

Initial findings: one diagnostic-retention contract violation and one
identity-ownership/Feature Envy recommendation. Both were addressed. Follow-up
review: no hard documented violations and no new actionable smells; initial
findings confirmed fixed. Reviewer verdict: **OK** for the follow-up scope.

### Spec

Initial findings: unknown-source retraction, source-removal expense follow-up,
obsolete per-member unavailable metadata, and lost withheld diagnostics. All were
reproduced at the real HTTP/frame seam and fixed. Follow-up review confirmed all
four addressed and reported no remaining source-derived issues; verdict **OK**.
Reviewers inspected source/tests but did not execute live jobs; this does not
supersede the remaining strict live-checkpoint failure above.

Summary: Standards **2 initial, 0 open**; Spec **4 initial, 0 open**. The overlapping
diagnostic finding is counted separately by axis, not presented as two distinct
bugs. A later lint-only conditional consolidation did not change behavior.

## Reproduction

From the repository root, use a new artifact directory rather than overwriting the
retained evidence:

```sh
INTAKE_BOT_ENV_FILE=/dev/null uv run pytest -q
INTAKE_BOT_ENV_FILE=/dev/null uv run pyrefly check
uv run ruff check .

INTAKE_BOT_ENV_FILE=<external-local-env> uv run python \
  scripts/evaluate_all_llm_checkpoints.py --repeats 1 \
  --output <new-run>/checkpoints.json

INTAKE_BOT_ENV_FILE=<external-local-env> uv run python \
  client/python/text_client.py --script raymond --caller-provider local \
  --stub-case-type --scenario-attempts 1 --max-turns 65 \
  --results-file <new-run>/results.json --state-file <new-run>/state.json
```

The evaluation env must select the all-LLM OpenAI-compatible path with
`GUIDED_INTAKE_ENABLED=false`; see README. Test fixtures block external networking
and credentials. The retained transcripts use synthetic callers; do not publish
real-call artifacts or credentials.
