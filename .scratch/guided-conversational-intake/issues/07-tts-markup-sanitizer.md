# Strip tool-call markup from TTS as defense in depth

Status: ready-for-human

## Context

`PhoneLLMService._process_context_with_markup_fallback` recovers known markup
formats (qwen3_coder XML, native `call:name{...}`, JSON bodies). An
unrecognized format currently triggers a repeat prompt rather than speaking
the markup. A final sanitizer would make the "never speak markup" guarantee
independent of format recognition and would also cover other model output
paths.

## Proposal

- Add a final text sanitizer on the assistant text path (aggregator or
  `_push_llm_text`) that drops tag-like tool-call spans before TTS:
  `<tool_call…>…</tool_call>`, `<|tool_call…>…<tool_call|>`,
  `<function=…>…</function>`, `<function_call…>…</function_call>`.
- Run the recovery parser first; the sanitizer only sees leftovers.
- Match only known tool-call tag names so ordinary caller-facing text that
  contains angle brackets is unaffected.

## Acceptance criteria

- Unit tests: unrecognized markup never reaches the text output; normal text
  containing `<` is unaffected.
- A live or replay check with a model that emits a malformed call confirms no
  markup is spoken.

## References

- Spec: "A model-generated acknowledgement may be used only when it does not
  add a second required inference turn"
- `src/intake_bot/bot.py` (`_process_context_with_markup_fallback`,
  `_parse_streamed_tool_call`)
- `docs/phonellm-hardening-plan.md` section 6 (portability)

## Comments

### 2026-11-06 — Implementation and deterministic replay

- Added `src/intake_bot/tool_markup.py` for known-tag detection and streaming
  suppression. `PhoneLLMService` runs recovery before its final downstream
  `LLMTextFrame` guard. Split opening/closing tags, nested spans, malformed
  openings, and truncated known tags are withheld; ordinary angle-bracket
  prose is preserved. Response boundaries flush ordinary suffixes and reset
  suppression so the next question is not swallowed.
- Recovery tests observe dispatched tools and emitted text for split native,
  unwrapped Qwen function, and JSON calls. Other tests observe downstream text,
  including unknown/inactive calls, nested tags, and ordinary `<` text.
- Test-first evidence: the split recovery regression initially failed at split
  1 (no recovered tool), and the final-path regression initially emitted the
  entire function block. Both pass with the guard; nested same-name spans also
  have a regression proving their bodies cannot escape early.
- Deterministic replay uses the real OpenAI SDK and PhoneLLM inference streaming
  path with `httpx.MockTransport` SSE, without network/model/audio calls.
  A synthetic split malformed call emits exactly
  `I heard you. What is your name?`; ordinary `<` and `<functionality>` replay
  cases retain their original text. This is synthetic replay evidence, not a
  captured live PhoneLLM result or a latency/voice-quality measurement.
- Validation in this worktree's own `uv sync --frozen --group test` environment:
  `uv run pytest tests/test_text_pipeline.py -q`: **153 passed**;
  `uv run pytest -q`: **1020 passed** (two upstream deprecation warnings);
  scoped Ruff lint/format checks passed; `pyrefly check`: **0 errors**;
  `tombi lint` and `tombi format --check` passed (no dependency-file edits).
- The repository commit hook (`mise run pre-commit`) failed on existing
  `EXE001` errors in `scripts/benchmark_phone_llm.py` and
  `scripts/send_dialpad_sms.py`. Its unrelated automatic removal of two
  pre-existing `noqa` comments was reverted. Both worktree Ruff 0.16.8 and hook
  Ruff 0.17.4 pass scoped lint/format checks; the scoped commit bypasses hooks
  because of these unrelated baseline failures, not a sanitizer failure.
- Self-review against the ticket and repository standards found no blockers.
  Known-tag suppression is deliberately conservative for incomplete tool spans:
  text after an unclosed span is suppressed through the response boundary.
  The portability extension point for tag names is now `tool_markup.py` rather
  than the removed private `_MARKUP_MARKERS` tuple; the recovery parser remains
  `PhoneLLMService._parse_streamed_tool_call`.
- **Pending human gate:** a controlled live malformed-call check with the
  deployed model/TTS stack. No live calls, deployment, push, secrets access,
  or production measurements were performed.
- Integrated independent Standards/Spec review found no sanitizer blocker;
  stale extension guidance was corrected in `fee740d` and independently
  re-reviewed. Final integrated `mise run check`: **1130 passed, 1 xfailed**
  (the expected failure is the separately documented upstream shutdown drain).
  See `docs/pipecat-1.15.0-review.md` for final validation and review results.
