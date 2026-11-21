# Local Gemma all-LLM intake: prompt and Flow improvement

Date: 2026-11-14. Model: `gemma-4-26b-a4b-it-8bit`, local OpenAI-compatible endpoint.
No commits were made. Existing handoff changes were preserved; classifier code,
classifier reports, credentials and deployment defaults were not edited.

## Scope and interpretation

Gemma owns question wording, answer interpretation, clarification, recording-tool
selection and confirmation decisions. There is no PhoneLLM deterministic
question/extraction gate, regex extraction of caller facts, forced tool choice,
or automatic repair of quoted keys/stringified semantic arguments.

Ordinary schema/data validation, persistence adapters, eligibility arithmetic,
serial tool execution and Flow sequencing remain. These are not a replacement
for model interpretation. The initial bilingual language-selection announcement
remains fixed infrastructure, as in the handoff. Provider stream/markup
compatibility inherited from the handoff remains separately observable.

Runs used `CONVERSATIONAL_LLM_MODE=all_llm`,
`CONVERSATIONAL_LLM_PROVIDER=openai-compatible`,
`OPENAI_COMPATIBLE_DISABLE_THINKING=true`, `GUIDED_INTAKE_ENABLED=false` and an
external local env file. The legal-category classifier was stubbed and excluded
from scoring. The nine full scripts use Gemma as both bot and caller: **self-play**,
not independent caller validation. Model runs were serialized.

## Implementation

- Separate compact all-LLM prompt profile; existing PhoneLLM behavior is preserved.
  Static instructions are in `src/intake_bot/data/all_llm_prompts.yml`; dynamic
  phase instructions are beside their tool schemas in `all_llm_flow.py` and
  `all_llm_household.py`.
- One explicit current-task message, including recorded language and structured
  state. Multiple developer messages after a reset were substantially less reliable
  in fixed-caller comparisons. History is retained within a section, reset between
  sections, and recording a fact does not reset away its tool result.
- Income: stable household IDs, one typed source packet per operation, explicit
  no-income and unknown-amount operations, essential-expense follow-up for an
  all-zero household, and summary/correction before persistence. Allowed categories
  come from the consolidated reference data, not another hand-maintained list.
- Assets: flat name/value recording, explicit category completion, and flat
  corrections followed by a new confirmation. Models no longer construct dynamic
  one-key-object arrays for asset submission.
- Parties: identify, optional details, complete-list confirmation; no intentional
  validation-error round trip. Targeted corrections/removal do not append a second
  copy of a mistyped person. Organization and individual tools are separate.
- Household: flat volunteered-name recording, other-adult counts, explicit
  confirmation, targeted rename/removal, and prompts distinguishing financial
  membership from physical co-residence after a DV disclosure.
- Flow compatibility: reproduced and fixed duplicate model continuations after
  serial sibling tool calls. Both state-only and mixed transition batches now
  retain every result and produce one continuation/transition. This changes
  scheduling, not the model's tool names or arguments.
- Text evaluation: no full transition timeout after a non-transition recording
  call; partial streamed transcript/state retention; separate bot/caller/turn-limit
  attribution; per-call telemetry; fixed callers with question assertions rather
  than invented fallback replies. Custom `--scripts-file` paths are resolved
  relative to invocation CWD before both execution and scoring, fixing a discovered
  mismatch that could otherwise discard a completed diagnostic's score.

## Experiments and results

Artifacts: `logs/gemma4-flow-improvement-2026-11-14/`.
Original handoff artifacts: `logs/gemma4-all-llm-all-2026-11-14/`.

| Run | Scored passes | Scored failures | Runtime errors |
| --- | ---: | ---: | ---: |
| Original handoff | 0 | 1 | 8 |
| First incremental sweep, raw scorer | 0 | 5 | 4 |
| Second sweep | 5 | 1 | 3 |
| Final sweep, raw scorer loaded before metadata fix | 0 | 9 | 0 |
| Final sweep, corrected domain scorer | 7 | 2 | 0 |
| Same captured states, user-confirmed Angela fixture correction | 8 | 1 | 0 |

The unchanged Sarah reproduction and compact-prompt-only Sarah run both failed.
The first incremental sweep exposed array serialization, context loss and
caller-fidelity problems; it is retained, not represented as a success.

Fixed-caller evidence:

- Before the message-layout change, the selected stable checkpoints passed 1/4
  (positive income), failing zero-income, correction and Spanish continuation.
- After one explicit current-task message: 8/9 initial checkpoints passed. The
  remaining correction case revealed that Gemma *said* it updated an amount without
  a recording call. Exposing correction operations directly at the summary step
  fixed that case in three consecutive targeted runs.
- Expanded checkpoint suite: **36/39 passed** (13 cases, three repetitions).
  All three failures were the income-correction fixture expecting the updated
  summary immediately: the draft correctly contained $950, but Gemma asked again
  whether there were other sources. The strict fixture deliberately did not
  supply another answer, so these remain errors rather than claimed successes.
  A final minimal collect-phase completion example also failed 0/3 on that
  strict fixture and was reverted. More emphatic wording alone did not resolve
  the redundant source-confirmation question. This remains an open dialogue-
  efficiency/protocol issue, not a claimed passing correction test.

The fixtures and HTTP regressions cover ambiguous Social Security, numeric/explicit zero,
unknown amounts, corrections, organization details, unspecified phone type,
co-resident DV exclusion, volunteered names and Spanish multi-member income.
Optional clarification branches use the same fixed facts; unexpected questions
still fail. Fixtures are not model-generated callers.

### Scoring transparency

Raw `results.json`, transcripts and snapshots are preserved. Supplemental
`income.essential_expenses` notes have no canonical wording in older scenarios;
they are ignored only as unexpected extras, and still checked when explicitly
expected. `_llm_active_section` is prompt-history bookkeeping, not an intake
answer. Its missing exclusion was discovered while the final sweep's process was
already running with the previous scorer.

`domain-results.json` is a separately named re-comparison of **completed** states
using the corrected scorer; partial error snapshots never become completions.
No economic amount, recipient, category, household count, adverse-party identity,
phone type, language or final intake field is excluded to obtain a pass. Raw and
domain scores are reported separately where they differ.

After reviewing the household-size mismatch, the operator confirmed that excluding
Derek was intended and the script was mistaken. Angela's caller facts now explicitly
distinguish physical co-residence from financial membership; expected adults and
income household size are both one. Re-comparing the same captured states against
that approved correction yields **8/9 passes**, with no new model calls or bot-code
changes. This is saved separately as `full-3/policy-corrected-results.json`; the
original 7/9 comparison is retained.

Request/tool/latency summaries use actual request and result events, not repeated
error strings inside accumulated conversation history. `model_requests` counts
starts; `response_streams` counts final stream records, including error records.
Adjacent identical arguments are a loop signal, not proof of a loop. Earlier logs
do not expose every rejection as an independent event, so rejection-rate
comparisons are not claimed.

The final sweep made **488 model requests and 256 native tool calls**, versus
459 requests and 175 native calls in the handoff. The more incremental interface
performs more operations while reaching substantially more valid states. Both
runs had **zero deterministic tool IDs and zero markup-recovered calls**. Model
request latency was median 1.039 s / p95 2.205 s / max 6.281 s in the final sweep,
versus 2.506 s / 5.307 s / 55.184 s in the handoff. These are observations on a
shared local endpoint with changing cache/workload conditions, not a controlled
hardware speedup claim. The unmodified nine-script domain pass rate improved
from 0/9 to 7/9; runtime errors fell from eight to zero.

## Final full-sweep findings and limits

The unmodified nine scripts produced seven domain passes: Celeste, Sarah,
Victoria, Victoria Spanish, Marcus, Denise and Vicky. All nine runs terminated
without runtime exceptions, but a terminal run is not necessarily a completed
intake: Raymond ended with missing fields and correctly remains a failure.

1. **Raymond: caller underspecification plus genuine model drift.** The scenario
   expects one adult and two children but does not state the living arrangement.
   In sweep two the caller added his ex-wife; in the final sweep it insisted on an
   extra adult whose name it could not provide. Gemma proposed an `Unknown Adult`,
   failed roster validation, then drifted into unsupported case questions and
   claimed completion without the remaining intake fields. The invented caller
   fact explains the count mismatch; it does **not** excuse the bot's subsequent
   drift and false completion. The original scenario was not rewritten for that run. A
   separately labelled clarified-caller diagnostic subsequently **passed in 32
   turns** with the expected state unchanged, after stating that only Noah and
   Olivia live with Raymond. It is not merged into the original score. Its first
   attempt reached the final state but exposed the custom relative-path scoring
   bug; the passing rerun is in `raymond-clarified-2/` after that harness fix.
2. **Angela: fixture error, subsequently resolved by operator confirmation.**
   The profile excluded Derek, the disclosed person who caused harm, yielding one
   adult and household size one. The old fixture expected two for both counts;
   those were its only mismatches. The operator confirmed that exclusion was the
   intended rule and the script was mistaken. The fixture now expects one adult
   and household size one, while retaining that Derek physically lives there.
   Angela passes the separately saved re-comparison. The original result remains
   available; this was an approved expected-state correction, not a model rerun.

Afterward, the operator requested a consistent, completable Raymond script.
`client/python/scripts.yml` now specifies that only Raymond and his two minor
children live together, Patricia lives elsewhere, neither child receives income
or benefits, and the listed income sources and assets are exhaustive. The extra
truck is explicitly not primary transportation and its $12,000 value is net of
the remaining loan. Unknown opposing-party details, benefits and alternate names
are also specified. Raymond's complete expected state is unchanged. No bot or
error-handling code was changed for this fixture correction, and no model rerun
is claimed; the scores above remain historical measurements.

**This is a substantial improvement, not proof of fully reliable intake without
conversational guardrails.** Text-only results do not establish voice/STT/TTS
performance, classifier accuracy, adversarial robustness, legal-advice refusal
reliability or production readiness. State agreement is not a comprehensive
spoken-instruction audit. Additional independent callers and explicit handling
of unknown household identities remain necessary.

## Validation and review

- Full offline suite after the caller-fixture regressions: **1287 passed, 3 xfailed**, with external networking and
  credentials blocked by the test fixtures; `INTAKE_BOT_ENV_FILE=/dev/null`.
- Ruff check/format, Pyrefly and `git diff --check`: clean at candidate validation.
- HTTP/frame regressions exercise the actual OpenAI stream adapter, Pipecat tool
  dispatch, Flow transitions and text output. They prove orchestration, not that
  Gemma independently chooses the scripted responses.

### Standards review

Initial independent review found no hard documented-standard violations. Its two
maintainability findings (duplicated income vocabulary and inactive YAML phase
prose) were addressed. Follow-up review was attempted but failed with provider
usage-limit errors; no final independent sign-off is claimed.

### Spec review

Initial independent review blocked on household/party corrections, numeric-zero
expense handling and incomplete failed-turn transcript retention. All four were
addressed with regression coverage. Its follow-up also hit the provider usage
limit. Later native multi-call scheduling and context-retention changes were
covered by direct HTTP/frame tests and local-model evaluation, not independently
signed off.

## Reproduction

Use an external env file containing the local settings above; do not put the key
on the command line or copy it into the workspace.

```sh
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python client/python/text_client.py \
  --all --caller-provider local --stub-case-type --scenario-attempts 1 \
  --continue-on-failure --results-file <run>/results.json --state-file <run>/state.json

INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --repeats 3 --output <checkpoint-run>/results.json

uv run python scripts/summarize_all_llm_run.py <run>
uv run python scripts/rescore_text_run.py <run> --stub-case-type
uv run python scripts/summarize_all_llm_run.py <run> --results-file <run>/domain-results.json
```

Logs contain synthetic scenario facts in these runs, but the same artifact paths
can contain sensitive caller data in real usage. Do not publish real-call logs.
