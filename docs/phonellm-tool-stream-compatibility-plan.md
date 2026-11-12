# Tool-stream compatibility plan and Pipecat 1.16.0 check

## Status

Investigation and dependency-floor update complete. **The production tool-stream
fix is proposed, not implemented.** Diagnostic logging remains enabled. No `.env`
file, installed package source, oMLX settings, or intake behavior was changed.

## Findings

### What the Cloudflare trace establishes

After name confirmation, Cloudflare emitted:

1. A `record_name` fragment with an ID, **index 2**, and no argument characters.
2. An argument-only fragment with **index 2** and 49 argument characters.
3. Normal completion with `finish_reason: tool_calls`.

The model/provider did emit the intended tool. The supplied metadata does not
reveal argument values, so it cannot establish whether those values would pass
validation. The call is lost **before** that validation happens.

The earlier missing/null-index theory was too narrow. Those shapes also expose
parser weaknesses, but the actual captured failure has a present integer index.

`record_name` is also the third advertised function, which makes a schema-position
interpretation plausible, but **we have not established why Cloudflare chose 2**.
Do not encode that interpretation or select handlers by index. Function names
select handlers; indices correlate fragments within a response.

### Why Pipecat drops it

In `BaseOpenAILLMService._process_context`, the assembler starts with
`func_idx = 0`. On an index mismatch it flushes its accumulators and runs
`func_idx += 1` rather than tracking the received index:

| Fragment | Incoming index | Counter before | Outcome |
|---|---:|---:|---|
| Function name | 2 | 0 | Counter becomes 1; stores `record_name` |
| Arguments | 2 | 1 | Counter becomes 2; flushes/resets name; stores arguments |
| End | — | 2 | Final name is empty; dispatch of all buffered calls is skipped |

This produces the observed acknowledgment followed by silence, with no dispatched
call or argument-validation error. `PhoneLLMService` inherits this assembler. Its
content-markup recovery cannot recover discarded structured tool fragments.

A synthetic HTTP/SSE replay through the real OpenAI SDK, `TextSession`,
`PhoneLLMService`, name handler, and flow transition reproduces it:

- Index 0: name persisted; next node `record_service_area`.
- Observed two-fragment index-2 shape: name not persisted; node stays `record_name`;
  no pipeline error.

The standalone Cloudflare benchmark uses a different collector, keyed by index.
Its successes therefore do not validate the production assembler.

## Installed Pipecat 1.16.0

Checked the installed wheel and the local upstream repository's release tags:

- Installed `pipecat-ai`: **1.16.0**; installed OpenAI SDK: **3.49.0**.
- Upstream v1.16.0 tag: `7cf75afc37f321ecce1822901351bc5fdc372e0b`.
- The `_process_context` AST is **identical between v1.15.0 and v1.16.0**, and the
  installed method matches the tagged 1.16.0 method.
- The index-2 replay still fails on 1.16.0. **Upgrading alone does not fix it.**
- A diagnostic-only application shim mapping stable incoming indices to dense
  first-seen indices passes index-0, index-1, index-2, and supported text-markup
  replays under 1.16.0. This proves the local seam is viable, not that the prototype
  handles every tool-stream shape.

Relevant release changes:

- OpenAI-compatible content-filter errors are classified more appropriately;
  the tool assembler itself is unchanged.
- Flow actions now await awaitable results from callable objects/sync wrappers.
  The three built-in handlers still have legacy one-argument signatures, so our
  existing signature-compatibility shim is still applicable.
- Core resampling moves to `pipecat-resampler`; default stream/file resamplers
  change, and `resampy`/`numba`/`llvmlite` and `soxr` leave core dependencies.
  This warrants an actual 8 kHz English/Spanish audio smoke test, not audio-quality
  claims based on text tests.
- WebSocket cancellation cleanup and Flux reconnect-argument fixes are relevant
  to call teardown. An upgrade is not a substitute for live shutdown checks.

Both main and dev Pipecat floors are now **`>=1.16.0,<2`**. The lock pins 1.16.0.
The scoped lock update includes required dependency changes; the user's other
preexisting lockfile upgrades are preserved separately in the working tree.

## Recommended local approach

### Optional provider diagnosis: explain the unusual index

With a synthetic Cloudflare request, reorder the advertised tools while requesting
one fixed function. Check whether its emitted index follows its definition's
position. Also request two sequential calls to that same function and compare
indices and IDs. This distinguishes a schema-slot interpretation from response
call identity and tells us whether repeated calls reuse index 2. It is not a
prerequisite to fixing the already reproduced single-call failure. Do not send
real caller data or infer the answer from this one trace.

### 1. Add a regression at the real text-session seam

Use synthetic SSE with the exact observed shape, synthetic name arguments, and
an acknowledgment before the call. Assert **state persistence and next-node
transition**, not just the existence of model text or a function-name fragment.
The test must fail under the unchanged 1.16.0 parser.

Keep a canonical index-0 control. The same request/context must reach the same
validated result in both cases. No provider credentials are needed for these
regressions, and `.env` loading must stay disabled during collection and tests.

### 2. Add a small application-owned stream adapter

Put a private normalization module, for example `intake_bot/tool_stream.py`, behind
`PhoneLLMService.get_chat_completions`. Its interface is an async iterator of SDK
chunks in and an async iterator out; it owns per-response index bookkeeping and
cleanup, not intake decisions or configuration.

The ordering should be:

```text
provider SDK stream
  -> existing metadata observer (original wire indices)
  -> local index normalizer (copy-on-write)
  -> inherited Pipecat assembler
  -> existing tool validation/handlers and flow transitions
```

For **unambiguous, sequential calls** with stable nonnegative integer indices,
map each choice's first-seen index to 0, 1, ... for that response:
`2 -> 0`, or sequential `2, 7 -> 0, 1`. Reset the mapping for every response.
Preserve call identity, function names, argument fragments, content, usage, finish
reasons, ordering, and stream cleanup. Do not mutate the original chunk observed
by logging. Do not hard-code `record_name`, Gemma, Cloudflare, or one model name.

Also retain the first established ID for each call. Pipecat assigns `tool_call_id`
whenever a name fragment arrives, even if that fragment has no ID. For example,
`(id="abc", name="record_")` followed by `(id=None, name="name")` otherwise replaces
`"abc"` with `None`. On such a name-continuation fragment, propagate the established
ID into the normalized copy. Never invent a provider ID or merge conflicting IDs.
This is sticky identity propagation, not a change to which function is called.
Assert that both dispatch and assistant/tool-result context retain the same ID.

**Do not set every index to zero.** That merges distinct tool calls and can corrupt
financial-intake updates. Do not merely change `func_idx += 1` in `.venv`: that is
not reproducible in deployment and does not address other assembler assumptions.

The initial adapter must have an explicit supported-stream contract. Pipecat also
only reads the first tool in a delta and cannot correctly reassemble interleaved
calls. Remapping alone does not solve these cases. Detect multiple tools in one
delta, returns to an earlier call after a later call began, conflicting IDs for
one index, missing/null/non-integer indices, an absent ID with no established call
identity to carry forward, and unexplained multiple choices. Do not silently
merge or drop them. Return a typed unsupported-stream failure
before any dispatch from that response. Supporting those patterns belongs in a
proper keyed assembler, not a growing collection of ad hoc remaps.

### 3. Make unsupported streams visible and recoverable

Handle the typed compatibility failure in the existing inference/recovery path:

- Log only response identity and structural metadata, never argument values.
- Keep the current node and intake state unchanged.
- Ask one bounded, appropriate clarification/retry question instead of going
  silent. Do not claim the name was saved or infer missing caller information.
- No automatic replay of a tool whose side effects may already have occurred.
- Confirm that cancellation never dispatches a partial call.

Keep the metadata observer separate from normalization, so a later Cloudflare
change remains visible rather than being hidden by rewritten indices.

### 4. Test and accept the fix

| Area | Required check |
|---|---|
| Observed failure | Name-only then argument-only fragments at index 2; normal tool finish; name saved exactly once and next question delivered |
| Canonical/local | Index 0 remains unchanged; oMLX name confirmation still advances |
| Sparse indices | Starting indices 1, 2, and 7; sequential calls 2 then 7 |
| Fragmentation | One complete fragment and many name/argument fragments; ID present only on first fragment; original ID retained in dispatch and assistant/tool-result context |
| Multiple calls | Sequential supported calls each execute exactly once, including repeated calls to the same function name |
| Ambiguity | Interleaving, multiple tools per delta, index reuse with conflicting IDs, and missing indices fail visibly without dispatch |
| Schema errors | Invalid JSON/unknown tool/invalid name reach an explicit existing or added error/repair policy, never false success |
| Mixed output | Acknowledgment plus tools; repeated finish/usage events; metadata retains original index |
| Isolation | Mapping resets between responses and calls; one conversation cannot affect another |
| Lifecycle | Interruption/cancellation and SDK errors close iterators/HTTP streams; no partial execution |
| Existing features | Deterministic early steps, native markup recovery, metrics, muting, and context transitions remain intact |
| Privacy | New diagnostics contain no names, caller text, argument values, or credentials |

After offline tests: one Cloudflare interactive text run and one voice run through
name confirmation; repeat against local oMLX. Also listen to English/Spanish audio
at the configured phone rate because 1.16 changed resampling. Live model results
must be checked for argument correctness as well as dispatch/transition.

### 5. Submit upstream and define removal criteria

File a minimal Pipecat issue/PR with the observed index-2 fixture and the silent
empty-name dispatch gate. The durable upstream implementation should group all
fragments by actual call identity, process every tool entry, handle interleaving,
and dispatch completed buffers independently of the last fragment's name.

Until such a release is installed and passes our regression, retain the local
adapter. Do not remove it merely because a newer Pipecat version exists. Avoid a
complete copy/fork of `_process_context`, which would inherit future metrics,
error-classification, and cancellation drift.

## Options considered

| Option | Assessment |
|---|---|
| Update to 1.16 only | Already checked; still fails |
| Use local oMLX temporarily | Observed to work in three earlier name-confirmation runs; manual provider selection only, and memory admission can block it |
| Narrow local adapter + guards | **Recommended first fix**; demonstrated seam, no installed-package edits, explicit limits |
| Application-owned full keyed assembler | Handles broader patterns, but more maintenance; prefer upstream unless those patterns are needed now |
| Patch installed source or globally monkeypatch Pipecat | Reject: ephemeral/global behavior and difficult rollback |
| Force tool choice after every answer | Reject as a workaround: confirmation/clarification still matters, and a tool choice does not repair stream assembly |
| Make name parsing deterministic | Reject as the root fix: later LLM-driven tools can hit the same parser flaw |

## Validation performed for this change

On Python 3.12.15/macOS arm64 with installed Pipecat 1.16.0 and OpenAI 3.49.0:

- Existing suite: **1,192 passed, 1 xfailed**.
- Typecheck: **0 errors**.
- Working lock: `uv lock --check --offline` passed.
- Index-0 control passed; observed index-2 replay failed as expected.
- Diagnostic-only normalization prototype passed indices 0/1/2 and markup recovery.

No Cloudflare live request or new real-audio acceptance run was performed for this
version check. The new regression/production adapter are implementation steps,
not changes delivered by this planning work.

## Sources

- [Pipecat 1.16 OpenAI stream parser](https://github.com/pipecat-ai/pipecat/blob/v1.16.0/src/pipecat/services/openai/base_llm.py)
- [Pipecat 1.15–1.16 comparison](https://github.com/pipecat-ai/pipecat/compare/v1.15.0...v1.16.0)
- [Pipecat 1.16 release notes](https://github.com/pipecat-ai/pipecat/blob/v1.16.0/CHANGELOG.md)
- Local integration: `src/intake_bot/bot.py`,
  `src/intake_bot/utils/llm_response_logging.py`,
  `src/intake_bot/testing/text_pipeline.py`, and `tests/test_text_pipeline.py`.
- User-provided Cloudflare metadata capture at 19:56 on November 11, 2026;
  arguments deliberately excluded from the logs.
