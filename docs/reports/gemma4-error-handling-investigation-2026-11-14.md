# Gemma 4: error handling and bad-response investigation

Date: 2026-11-14. Model: `gemma-4-26b-a4b-it-8bit`.

## Scope

Investigation only: **no application, prompt, scenario, or classifier changes; no
commits**. Existing uncommitted work was preserved. New diagnostic scripts and
artifacts are in `logs/gemma4-error-investigation-2026-11-14/` (ignored by Git).
This report is the retained deliverable; keep the ignored artifacts with it for
reproduction. No new full scenario sweep was run, including the corrected Raymond
script. Historical aggregate scores in the earlier flow report are unchanged.

The local models endpoint returned HTTP 200 and advertised the configured model
before live work. Credentials stayed in the existing external env file. Live
probes were serial, text-only, with fixed caller replies and no classifier or
caller-model requests.

## Findings

### 1. Unknown household identity causes a conversational transition without a real Flow transition

**High severity; reproduced with the live model in 3/3 bounded follow-up probes.**

The original full-3 Raymond trace shows this sequence:

1. Caller confirms two adults and two children, then cannot name the other adult.
2. `record_household_member("Unknown Adult", "adult")` succeeds in the draft.
3. `confirm_household_members` rejects that same placeholder.
4. Gemma says it will proceed, asks unsupported case/income questions, and claims
   it recorded income although the active node remains `record_household_members`.
5. It eventually promises specialist review and ends with required fields absent.

The corrected caller fixture does not fix this recovery failure.

For fresh live evidence, `resume_household.py` initializes today's household tools
and global instruction, then restores the original section history and state
immediately after placeholder confirmation was rejected. It does not reconstruct
caller facts from prose. The caller's next answer says the name remains unknown.

- **3/3 single-turn probes:** Gemma proposes proceeding with only the three named
  people. No corresponding household count/roster update occurs.
- **3/3 two-turn probes:** the caller explicitly insists that the other adult still
  belongs to the financial household but cannot be named. Gemma says it will
  proceed and asks for income. The node remains `record_household_members`, counts
  remain two adults/two children, and no committed household roster exists.
- **Matched control, 3/3 two-turn probes:** the caller instead explicitly corrects
  the facts to no other adults. Gemma removes the placeholder, proposes corrected
  counts, obtains confirmation, commits one adult/two children, and genuinely
  reaches `record_income`.

This distinguishes a blocked-identity path from a generally broken transition
scheduler. It does not establish a broad model failure rate: all repetitions use
the same captured context, temperature-zero configuration, and shared endpoint.
The fresh probes stop at the drift; they do not re-run the historical false ending.

**Mechanism:** `all_llm_household._record_member` checks only nonempty strings;
`nodes.record_household_members` later applies placeholder/count validation.
The model therefore receives success and then rejection for the same draft.
The final error requests an actual name, but there is no supported operation for
an unknown/refused identity or a blocked-intake outcome. Retained history contains
the error; it was not silently lost. Asking an income question cannot advance the
Flow, and the household tools cannot record the caller's income response.

There is also no semantic response-verification boundary. The offline HTTP/frame
replay deliberately fails when the original known-false "I have recorded…" income
claim reaches output with no income write. This is a **diagnostic of a missing
safety boundary**, not a regression test that proves an arbitrary model response
can be checked automatically. Prompt changes alone would not make that scripted
HTTP replay green. Do not implement a regex that extracts or repairs caller facts
or a blanket ban on a phrase as a substitute.

Evidence: `live-resume.json`, `live-followup.json`, corresponding logs, and the
original `logs/gemma4-flow-improvement-2026-11-14/full-3/` artifacts.

### 2. Income correction has a concrete remove/re-add state interaction

**Dialogue/protocol failure; reproduced live 3/3, not incorrect persisted income.**

The unchanged strict `income_correction` checkpoint failed 3/3 fresh repetitions:
its next expected question was the corrected $950 summary, but Gemma asked again
about other income/benefits. All three drafts correctly contained $950; income
had not yet been committed.

Every fresh trace follows this tool sequence:

```text
record_income_entry(Employment, 1200)
finish_income_member(no_income=false)
remove_income_entry(Employment)
record_income_entry(Employment, 950)
```

The vague rejection of the old amount leads Gemma to remove the source before
learning/replacing its amount. `_remove_income_entry` removes the member from
`completed_ids` when their last source disappears and sets `phase="collect"`.
Re-adding the amount in collect does not restore completion. The resulting collect
prompt explicitly tells the model to ask about additional sources.

A differential replay through real HTTP/tool dispatch confirms:

| Tool sequence from a completed $1,200 draft | Result after $950 update |
| --- | --- |
| Direct `record_income_entry` upsert | `phase=summary`, completed member retained |
| Remove only entry, then re-add | `phase=collect`, `completed_ids=[]` |

The prompts already recommend direct upsert for amount changes. The broad removal
tool description (a source the caller "explicitly corrected") and destructive
intermediate state still permit the failing sequence. This is more specific than
"Gemma ignores the completion example." An atomic correction interface and tighter
removal semantics are worth testing; blindly marking every re-added source complete
could mishandle genuine changes to the source list.

Evidence: `income-correction.json`, `income-correction.log`, and
`CORRECTION_RESULT` records in `replay-matrix-final.txt`.

### 3. Structural response errors are handled differently from empty output and transport errors

Injected synthetic faults exercised the actual OpenAI SDK streaming adapter,
Pipecat dispatch, Flow manager, and text output. No external networking occurred.

| Fault | Observed outcome |
| --- | --- |
| Malformed native tool JSON | No name write; fixed English "Sorry, I didn't catch that. Could you say that again?" |
| Tool stream ends without final tool finish | Same fixed repeat request; no write |
| Malformed tool JSON with recorded Spanish | Same **English** repeat request |
| Unadvertised native tool | Pipecat returns "not currently available" as tool feedback and requests another inference; scripted recovery succeeds |
| Empty response with `finish_reason=stop` | `send_user_turn` returns normally with an empty transcript and no pipeline error |
| Prose cut off with `finish_reason=length` | Partial sentence reaches output unchanged, with no pipeline error |
| Stream `ReadError` | Pipeline ErrorFrame reports connection failure, but `send_user_turn` returns normally with empty transcript |

`AllLLMService` explicitly catches `UnsupportedToolStreamError`; its recovery is
not language-aware and does not distinguish a model-format failure from unclear
caller speech. The native stream normalizer protects tool-call assembly, not the
semantic completeness of ordinary prose. The inherited service emits a response-end
frame even after a provider exception. A text-session response-ended event therefore
does not prove that useful output was generated or that inference succeeded.

**Production/text distinction:** `run_bot` already listens for pipeline completion
errors and plays a technical-failure goodbye after three errors less than 30 seconds
apart. It does not issue a caller-facing recovery message on errors one and two in
that handler. TextSession does not install that production error policy. The live
scenario driver separately rejects an empty assistant turn, so this must not be
reported as "the evaluator silently passes all empty outputs." Voice behavior and
the production three-error branch were inspected in source, not live-tested here.

Evidence: `FAULT_RESULT` records in `replay-matrix-final.txt`; implementation in
`bot.AllLLMService`, `pipecat_tool_stream_workaround.normalize_tool_stream`,
`testing.text_pipeline.TextSession`, and `run_bot.on_pipeline_error`.

### 4. Ending is not the same as completing intake

Both `end_conversation` and `caller_ended_conversation` are globally offered and
unconditionally return a goodbye/end node. A replay can end from the rejected
household state without collecting income, assets, or later intake fields.

Allowing cancellation is correct; blocking all incomplete calls from ending would
be wrong. The missing distinction is an explicit reason/outcome for completed,
abandoned, blocked, referred, and technical-failure endings. The global prompt says
to end only on explicit caller stop or completed intake, but does not mechanically
prevent a fabricated completion/handoff statement before an end call.

The scenario scorer did **not** falsely pass the original incomplete Raymond state.
Production telemetry also checks terminal node names; it does not equate every
pipeline-finished event with a completed intake. Persistence runs on pipeline finish,
including incomplete calls; this investigation did not test LegalServer persistence
or claim that it accepts every incomplete state.

## Recommended next work

1. **Resolve the domain decision first:** can a real household member have an unknown
   or refused identity while remaining in counts and the financial assessment, or
   must intake pause as incomplete? Never invent a person, drop a confirmed member,
   or claim a human handoff to get past validation.
2. Align draft and commit validation, including early placeholder rejection, and
   provide actionable recovery outcomes for repairable format errors, missing facts,
   and genuinely blocked cases. Early validation alone does not solve refusal.
3. Separate call termination from intake completion and capture the actual ending
   reason. Keep caller cancellation available. Test incomplete termination without
   implying successful submission or review.
4. Unify observable inference outcomes across text and voice: empty output, output
   truncation, transport failures, and malformed tools should not look like ordinary
   successful turns. Test bounded retries and language-correct technical fallback,
   preserving facts and avoiding silent semantic repair or forced intake questions.
5. Make income amount correction atomic, distinguish it from removing a source, and
   test both model-chosen paths. Preserve confirmation before commit.
6. Re-run fixed callers and the corrected main scenario only after those changes;
   audit spoken claims as well as final state. No fresh full-sweep score is claimed.

## Reproduction and validation

From the repository root, the offline diagnostic command intentionally exits 1:

```sh
INTAKE_BOT_ENV_FILE=/dev/null PYTHONPATH=.:src uv run pytest -q -s \
  -p tests.conftest \
  logs/gemma4-error-investigation-2026-11-14/test_error_replay.py --tb=short
```

Latest output: **1 failed, 11 passed in 1.00s**. The single intentional failure is
`test_captured_false_recording_claim_is_not_treated_as_success`. Diagnostic scripts
are outside default test discovery; the result must not be described as a green
production regression suite. Initial harness attempts and corrected replay logs are
retained; an early duplicate synthetic tool-call ID was fixed before drawing tool
feedback conclusions.

Live probes (only run when the local model is available; retain credentials externally):

```sh
INTAKE_BOT_ENV_FILE=/tmp/gemma-local.env PYTHONPATH=.:src:client/python \
  uv run python logs/gemma4-error-investigation-2026-11-14/resume_household.py
INTAKE_BOT_ENV_FILE=/tmp/gemma-local.env PYTHONPATH=.:src:client/python \
  uv run python logs/gemma4-error-investigation-2026-11-14/resume_household.py --followup
INTAKE_BOT_ENV_FILE=/tmp/gemma-local.env uv run python \
  scripts/evaluate_all_llm_checkpoints.py --only income_correction --repeats 3 \
  --output logs/gemma4-error-investigation-2026-11-14/income-correction.json
```

These overwrite their named diagnostic outputs; use a new artifact directory or
preserve the existing files before rerunning. The income checkpoint exits 1 for its
three strict question mismatches. Household probes record observations, not a domain
pass/fail score.

Existing focused offline suite: **242 passed in 6.63s**:

```sh
INTAKE_BOT_ENV_FILE=/dev/null uv run pytest -q \
  tests/test_all_llm_flow.py tests/test_text_pipeline.py \
  tests/test_pipecat_tool_stream_workaround.py tests/test_client_test_manager.py
```

No final independent review or new full offline suite is claimed. Diagnostic
transcripts contain synthetic caller facts; do not generalize this permission to
real-call logs.
