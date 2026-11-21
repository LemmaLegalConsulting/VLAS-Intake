# Gemma 4: multiple jobs, longer corrections, and household-change probes

Date: 2026-11-15. Local model: `gemma-4-26b-a4b-it-8bit`.

## Result

Continued the next priorities from the income-edge handoff. Fixed a confirmed
same-category overwrite: two jobs described correctly as $800 + $600 were saved
as only $600. Added source-specific regression coverage and longer live
correction/refusal chains. **Household changes during the income summary remain
broken**; both failing probes are retained, not scored as expected successes.

Final retained-source evidence:

| Check | Result | Artifact |
| --- | --- | --- |
| Follow-up catalog, all 9 cases twice | **14 PASS, 4 ERROR** | `followup-accepted.json` |
| Of those: 5 multi-job and 2 longer-chain cases, twice each | **14/14** | same artifact, not additional trials |
| Of those: household addition/removal, twice each | **0/4** | same artifact |
| Existing income edge catalog | **11/11** | `edges-accepted.json` |
| Existing refusal catalog | **16/16** | `refusals-accepted.json` |
| Broader checkpoints | **19/19** | `main-accepted.json` |
| Full offline suite | **1371 passed, 3 xfailed**, 15 warnings | `pytest-accepted.txt` |

Ruff lint, changed-Python formatting, Pyrefly, and `git diff --check` passed.
Results overlap and must not be added into independent scenario counts.
The ignored experiment directory is
`logs/gemma4-next-priorities-20261115-162911/`; retain it with this report.
Only the `*-accepted` results above identify the final verdict. Earlier files
named `final`, `retained`, or `validated` are intermediate candidates.

No commits, classifier changes, classifier requests, caller-model requests,
deployment-default changes, or new household policy. Prior reports and saved
runs remain historical evidence. No interruption/reconnect or voice evaluation
was performed.

## Initial feedback loop

Confirmed the configured local model was available without displaying credentials.
The existing 13 HTTP/SSE → Pipecat dispatch → Flow/text transition regressions
passed (`baseline-offline.txt`). The new fixed callers use the existing
`scripts/evaluate_all_llm_checkpoints.py`, not another application runner.

The first six-case run (`probes-initial.json`, `fixtures-initial.yml`) found:

- Both two-job cases failed: one answer containing both jobs and a second job
  volunteered in a later turn each saved $600 instead of $1,400. In both cases,
  the spoken summary correctly described the two separate jobs.
- Known → unknown → declined → known and refusal → partial → complete chains
  passed without needing a new financial-status operation.
- Both household-change cases failed: removal led back to income collection for
  the departed member; addition had no way to add the missing member.

`capture.py`, `captured-results.json`, and `*-requests.json` preserve synthetic
body captures. They whitelist model/messages/tools/temperature/tool_choice,
not URLs, credentials, or headers. This is not permission to capture real calls.
The two-job capture contains successive `record_income_entry` calls with the
same member/category and amounts 800 and 600. The old interface had no way to
identify the separate jobs.

Ranked hypotheses, stated before the fix:

1. Member/category draft keys replace the first job when recording the second.
2. The category-keyed downstream listing can also overwrite distinct sources,
   so changing draft storage alone is insufficient.
3. Model interpretation might mistake the second job for a correction; the
   spoken summary and captures argue against that explanation for these cases.

The actual HTTP/Flow/text regression went red in 0.67s, saving 600 instead of
1400 (`multiple-jobs-red.txt`). It then passed together with the 13 existing
transition tests (`multiple-jobs-green.txt`). The tests script tool responses;
they prove orchestration, not Gemma interpretation.

## Retained source interface and arithmetic

`src/intake_bot/all_llm_income.py` supplies source identity and the category-listing
adapter for this profile. `all_llm_flow.py` uses it through the existing income
operations; guided intake is unchanged.

- Optional `source_label` is a caller-provided job/source description. Gemma
  supplies it and copies the same label on updates/retries. No caller-text
  extraction, invented source identity, or deterministic dialogue was added.
- Distinct labels in one member/category retain separate draft entries. The same
  label is upserted, not appended again on retry.
- Omitting the label retains legacy single-source behavior. If multiple known
  or unavailable sources match, an unlabelled operation is rejected without
  mutation instead of overwriting or removing several jobs. Invalid labels and
  labels on whole-member unavailability are also rejected.
- Correction, unavailable reasons, resolution, and source removal target the
  identified source. Other jobs, other members, and whole-member refusals remain
  intact. One resolved amount still cannot clear a member's refusal.
- At commit, amounts with the same category and period are summed. Mixed periods
  use exact integer annual amounts, then the existing validator converts to
  monthly income. For example, $800 monthly + $150 weekly becomes $17,400 annually
  and $1,450 monthly. No model arithmetic or per-job monthly rounding is used.
- Existing amount validation and confirmation-before-commit remain in effect.
  The downstream listing is still category-keyed; source labels are draft
  identities and unavailable-detail metadata, not a new LegalServer listing shape.

`tests/test_all_llm_multiple_jobs.py` has 27 HTTP/Flow/text tests covering retries,
mixed periods, correction, known/unavailable isolation, removal, missing/invalid
labels, partial resolution of two unavailable jobs, whole-member privacy,
explicit no-income correction, and optional completion-schema availability.
Exact stale-entry and unavailable-detail removal are asserted here, independently
of live checkpoint subset scoring.

One added no-income test initially expected a zero-only member in a mixed-income
listing. Corrected that assertion to the existing validator's behavior: the draft
records explicit no income, while the downstream mixed listing omits zero-only
members. No policy or validator change was made to satisfy the assertion.

## Prompt-context regressions and controlled options

The first multi-job implementation passed its focused live checks but exposed
unrelated failures during broader validation. Failed runs and candidates were
retained, never overwritten or rescored into successes.

1. **Extra label metadata.** Two edge cases had correct unknown-income state but
   the evaluator compared entire detail objects inside lists. The additional
   `source_label` made those exact-list comparisons fail.
2. **Source-retraction completion.** Gemma sometimes claimed completion in prose
   while coverage remained unfinished. Captures include a finish call missing
   `member_id`, and inappropriate `finances_now_complete=true` with a still
   unavailable source amount. Rejected calls preserved the draft; the model
   nevertheless failed to recover.
3. **Unknown amount becoming zero.** A later, small description correction
   reintroduced zero substitution in the known-to-unavailable case. This was a
   real semantic regression, not a scoring issue. Another failed case merely
   used “do not know the amounts” where its strict matcher expected “unknown” or
   similar wording; its saved unavailable-source draft was correct. No existing
   fixture was relaxed to hide either result.

Controlled evidence and decisions:

| Option | Outcome / evidence |
| --- | --- |
| Shorten source-label description | Retraction 2/2 versus original long-description 0/2 in `comparison-results.json`; retained |
| Add more collect-phase finish wording | Retraction 0/2 in that comparison; rejected |
| Correct the misleading “all fields required” description alone | Unknown-to-zero failure and later retraction failures; not sufficient (`edges-retained.json`, `description-comparison.json`) |
| Offer the completion flag only when a whole-member unavailable status exists | Retraction 2/2, but unavailable-amount correction 0/2; insufficient alone (`conditional-completion.json`) |
| Clarify the amount field alone | Unavailable-amount correction 2/2, retraction 0/2; insufficient alone (`amount-guidance.json`) |
| Combine conditional completion schema and exact-amount guidance | Five focused cases twice, **10/10**, then the fresh final catalogs above (`combined-guidance.json`) |

The retained recording description correctly says all fields **except
source_label** are required. The amount field explicitly distinguishes reported
zero from unknown/declined amounts. The optional `finances_now_complete` argument
is exposed only while a whole-member unavailable status exists; all existing
recording and finish operations remain available. No caller text determines this
schema, and no semantic arguments are repaired. The handler's unresolved-source
and strict-boolean guards are unchanged. Whole-member refusal recovery still has
access to the explicit completion argument after recording that refusal.

A regression at the HTTP seam went red on the always-exposed schema
(`schema-red.txt`), and final offline validation confirms that exposure follows
whole-member status. One intermediate test assertion indexed the pre-tool request
instead of the post-tool request; that assertion was corrected, not production
behavior (`schema-green.txt` preserves the intermediate failure).

These comparisons support prompt/tool-context sensitivity, not a unique internal
model mechanism. An original-description repeat also varied between pass/fail;
a few green fixed-temperature trials do not establish deterministic reliability.

## Evaluator change

`mismatches` now recursively compares expected fields inside list objects as it
already did for ordinary dictionaries. List lengths and order remain exact;
incorrect source/member values and extra detail entries still fail. This permits
optional label metadata without rewriting existing callers or expected finances.
The four public evaluator regressions use the real HTTP/Flow/text pipeline:
`comparator-red.txt` records the subset case failing while the three incorrect
expectations correctly fail scoring. Final offline results include all four.

Expected-subset scoring is still not full state equality. Required-step completion
also remains enforced. All original broad, edge, and refusal catalog files were
left unchanged. The new follow-up catalog's exact internal label spelling is not
scored; HTTP tests independently assert exact labelled-source isolation.

## Open high-priority defect: household changes after income coverage

The two failing cases remain in `client/python/income_followup_checkpoints.yml`.
Both fail twice on the final code. They are genuine application gaps, not merely
fixtures requiring an unnecessary second confirmation:

- **Removal:** the initial capture removed Casey's income but left Casey in the
  roster and reopened collection for Casey. An intermediate run verbally
  described the caller-only household but committed the old two-person $1,500
  assessment. The final run instead asks whether to remove Casey's income
  because it cannot edit household members. That is not the requested household
  correction, and the strict caller stops there.
- **Addition:** final Gemma output describes Avery's $1,000 and Casey's $500, then
  advances without a supported roster correction or the required updated income
  confirmation. It saves **one adult, household size 1, and $1,500 under Avery**.
  The two-job capability does not authorize attributing another person's income
  to the caller. The checkpoint completion guard catches the early arrival;
  the saved state separately proves the count/recipient error.

The interface gap already existed before the fix; its manifestation changes
across prompt contexts. Do not characterize these runs as safely stopping or
ready for deployment. Income-source removal is not household-member removal.

**Next implementation priority:** a model-selected route back to household
correction, with existing exclusion/unnamed-identity rules, explicit corrected
counts/roster confirmation, stable IDs, and reconciliation of income coverage
before a newly confirmed assessment. Preserve remaining members' supplied facts;
collect finances for additions; drop removed members' entries/unavailable flags
only as part of the confirmed roster correction. Do not add forced questions,
caller-text extraction, or silent reassignment to the caller to make these pass.
This route was not implemented in this request.

## Reproduce and remaining limits

Use an external credential file and fresh output names. Configure the all-LLM
OpenAI-compatible path with guided intake disabled, as described in README.
The entire follow-up catalog is intentionally **not all green**:

```sh
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/income_followup_checkpoints.yml --repeats 2 --output <new-run>/followups.json
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/income_edge_checkpoints.yml --output <new-run>/edges.json
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/income_refusal_checkpoints.yml --output <new-run>/refusals.json
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --output <new-run>/main.json
INTAKE_BOT_ENV_FILE=/dev/null uv run pytest -q
INTAKE_BOT_ENV_FILE=/dev/null uv run pyrefly check
uv run ruff check .
```

Labels and caller interpretation remain model-owned: these trials do not prove
correct source identity under every paraphrase. Reconnect/interruption during
confirmation still needs a transport seam, not another text evaluator. The
historical Raymond asset-label mismatch remains unresolved. There was no new
nine-scenario self-play sweep, classifier evaluation, adversarial evaluation,
STT/TTS test, or production reliability/latency claim.

Parent source/test review was performed; no independent reviewers or subagents
were launched. Changed-Python formatting was checked, not whole-repository
formatting. The inherited unrelated formatting limitation remains outside scope.
`baseline-hashes.json`, `before/`, `source-hashes.json`, `request-delta.patch`, and
`experiment-summary.json` identify this request separately from the substantial
inherited tracked/untracked worktree. Diagnostic scripts remain ignored,
process-local experiments, not additional supported application interfaces.
