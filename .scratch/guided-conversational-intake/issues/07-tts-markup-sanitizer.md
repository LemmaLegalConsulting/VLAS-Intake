# Strip tool-call markup from TTS as defense in depth

Status: ready-for-agent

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
