# Fix the text harness for the Pipecat 1.15 signatures

Status: resolved

## Context

Two of the four `pyrefly` errors come from
`src/intake_bot/testing/text_pipeline.py`, the deterministic text-mode harness
used by `tests/test_text_pipeline.py` and `tests/test_text_client.py`. Both are
mechanical: pipecat 1.15 changed two signatures that this file overrides or
constructs.

```
ERROR Class member `ScriptedLLMService.run_inference` overrides parent class `LLMService` in an inconsistent manner [bad-override]
   --> src/intake_bot/testing/text_pipeline.py:101:15
ERROR Missing argument `text_type` in function `pipecat.frames.frames.TTSTextFrame.__init__` [missing-argument]
   --> src/intake_bot/testing/text_pipeline.py:216:36
ERROR Unexpected keyword argument `aggregated_by` in function `pipecat.frames.frames.TTSTextFrame.__init__` [unexpected-keyword]
   --> src/intake_bot/testing/text_pipeline.py:216:49
```

## Required work

1. `run_inference` (line 101) — `LLMService.run_inference` is now

   ```
   (self, context, max_tokens=None, system_instruction=None, response_schema=None) -> str | None
   ```

   Add `response_schema: dict[str, Any] | None = None` to the override so the
   signature matches. Keep the body as `raise NotImplementedError(...)` — this
   service only ever runs inside the pipeline.

2. `TTSTextFrame` (line 216) — `aggregated_by` was renamed to `text_type` in
   1.13.0 and is a required positional field:

   ```
   TTSTextFrame: (self, text, text_type, context_id=None, raw_text=None, segment_id=None, *, delivery=None)
   ```

   Replace

   ```python
   tts_text = TTSTextFrame(frame.text, aggregated_by="sentence")
   ```

   with

   ```python
   tts_text = TTSTextFrame(frame.text, text_type=TextType.SENTENCE)
   ```

   importing `TextType` from `pipecat.utils.text.base_text_aggregator`
   (`TextType.SENTENCE == "sentence"`, so behaviour is unchanged). The
   remaining attribute assignments (`includes_inter_frame_spaces`,
   `append_to_context`, `context_id`) stay as they are.

## Acceptance

- `uv run pyrefly check` no longer reports the three errors above.
- `uv run pytest -q tests/test_text_pipeline.py tests/test_text_client.py` passes.
- The `AggregatedTextFrame.aggregated_by is deprecated since 1.13.0` warning no
  longer appears in `uv run pytest -q` output.

## Results

- Added a regression calling `ScriptedLLMService.run_inference(response_schema=...)`:
  red with `TypeError` before the signature fix; green afterward (still rejects
  out-of-pipeline inference with `NotImplementedError`).
- `uv run pytest -q tests/test_text_pipeline.py tests/test_text_client.py` —
  **81 passed**, 4 warnings; no `aggregated_by` warning.
- `uv run pyrefly check` — the three harness errors are gone; only ticket 02's
  dead strategy override remains.
