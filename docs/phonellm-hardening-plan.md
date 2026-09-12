# PhoneLLM Hardening Plan

## Goal

Make the intake flow reliable with local PhoneLLM while preserving low latency and keeping Azure/GPT behavior available for comparison.

## 1. Eliminate flow/context races

- Ensure node tools, task messages, and current-node state are installed before user turns can reach PhoneLLM.
- Guard or queue input while node transitions are still being applied, especially during initial language selection.
- Add regression coverage for an interruption or user turn arriving before a transition finishes.

**Exit criteria:** every LLM request has the expected node instructions and tools; no early turn is answered using the previous node's context.

## 2. Create PhoneLLM-specific prompts

- Create compact prompts with one clear objective per node.
- Reduce layered global instructions, repeated rules, examples, and GPT-4.1-specific assumptions.
- Prefer explicit, short tool-use rules and plain user-role task messages where compatible.
- Keep the existing Azure/GPT prompts available for comparison until the local prompt profile is validated.

**Exit criteria:** materially lower prompt-token counts without losing required flow behavior.

## 3. Move bounded decisions out of the model

Handle finite choices deterministically wherever practical, including:

- English/Spanish selection
- Yes/no confirmations
- Phone type
- Other bounded enumerations

Keep PhoneLLM for extraction, spelling, normalization, and open-ended interpretation.

**Exit criteria:** bounded choices do not depend on unreliable local tool selection.

## 4. Benchmark local inference variants

Build a fixed transcript/request harness and compare:

- 6-bit versus higher-precision models
- oMLX versus alternative local serving backends
- Tool-call validity and extraction accuracy
- First-token/tool-call latency
- Prompt and completion token usage
- Output stability across repeated runs

**Exit criteria:** choose a local model/backend based on measured correctness and latency rather than assumptions about MLX or quantization.

Run the harness with one or more variants:

```bash
uv run python scripts/benchmark_phone_llm.py \\
  --variant 'phonellm-6bit|http://127.0.0.1:8000/v1|phonellm-alpha-1-mlx-6Bit' \\
  --runs 5
```

Repeat `--variant` for additional models or serving backends. The JSON report defaults to `logs/phone_llm_benchmark.json`.

Initial three-run 6-bit oMLX baseline (`2026-09-12`): language and phone-type tool calls were valid, while the boolean case returned plain text on every run (`0%` tool-call validity). Mean total latency was `0.9s` for language, `0.8s` for phone type, and `0.45s` for the failed boolean response. A higher-precision or alternate-backend comparison is still required.

## 5. End-to-end validation

- Test PhoneLLM, Ornith, and Azure paths.
- Run live websocket calls covering interruption, language selection, confirmations, phone data, and names.
- Add regression tests for missing tools, premature turns, malformed tool calls, and prompt-size-sensitive behavior.
- Run the complete test suite and lint checks.
- Select the production model/configuration from the measured results.

**Exit criteria:** the selected configuration completes representative intake flows reliably within the production latency target.

## Current evidence

The latest live log showed that the initial prompt delivery works, but an early turn was processed before the language node's tools/context were installed. Later PhoneLLM requests successfully called `record_phone_number` and `record_phone_type`, so the model is not categorically unable to use tools. The evidence currently favors fixing application sequencing and prompt/model compatibility before blaming 6-bit MLX inference.
