# Cloudflare Workers AI: Spanish voice-intake LLM options

Research snapshot: **2026-11-07 UTC**. Public Cloudflare and model-owner sources only; no inference, paid calls, credentials, configuration changes, or prompt changes. These are text LLMs behind the existing speech pipeline, not replacement STT/TTS services.

## Recommendation

Evaluate these three, retaining PhoneLLM for English:

1. **`@cf/mistralai/mistral-small-3.1-24b-instruct` — balanced first choice.** Owner explicitly lists Spanish, native function calling, fast-response conversational agents and low-latency function calling. Cloudflare documents function calling and SSE streaming. Prefer this conventional instruct model over a reasoning-first model for short spoken turns. Owner speed claims are **not Cloudflare latency measurements**. [C2] [O2]
2. **`@cf/ibm-granite/granite-4.0-h-micro` — efficiency-first challenger.** A 3B instruct model with explicit Spanish and tool-calling support. Its size makes lower generation cost/latency plausible, **not proven**. IBM warns multilingual performance may lag English and suggests few-shot examples; test intake accuracy carefully rather than dismissing Spanish from generic benchmark results. [C1] [O1]
3. **`@cf/meta/llama-3.3-70b-instruct-fp8-fast` — multilingual quality/control candidate.** Spanish is one of eight explicitly supported languages; Cloudflare exposes tool calling and an FP8 “optimized to be faster” deployment. The larger model may cost more compute, but cannot be ranked slower from size alone. Useful as an accuracy comparator, not a promised PhoneLLM-speed replacement. [C3] [O3]

**Also take `@cf/openai/gpt-oss-120b` seriously as a quality-focused test candidate**, not a model to dismiss from its total parameter count: it is MoE with 5.1B active parameters and native tools. Its Spanish fit and CF low-effort behavior still need validation; see the dedicated section below. [C8] [O8]

**No untested candidate has measured latency here.** None is established to meet the English PhoneLLM baseline. Spanish support is not proof of Spanish intake accuracy, correct tool arguments, guided-flow compliance, or robustness to noisy speech transcripts.

## Six catalog candidates screened

Exact IDs below were verified against the current [Cloudflare catalog][CAT] and individual model pages. **All six pages label function calling “Yes” and document `stream: true` SSE**; this is documented capability, not an observed successful streamed tool round trip.

| Exact Cloudflare ID | Owner evidence and voice fit | Thinking control / disposition | CF price: USD per 1M input / output tokens |
| --- | --- | --- | --- |
| `@cf/ibm-granite/granite-4.0-h-micro` | Spanish explicitly supported; 3B instruct; tool calling. [O1] | No separate thinking mode/control documented in fetched CF page. **Leading efficiency candidate.** [C1] | $0.017 / $0.112 [C1] |
| `@cf/mistralai/mistral-small-3.1-24b-instruct` | Spanish explicitly supported; 24B; native tools; owner targets fast conversation. [O2] | Conventional instruct model; no separate thinking toggle documented in fetched CF page. **Leading balanced candidate.** [C2] | $0.351 / $0.555 [C2] |
| `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | Spanish explicitly supported; multilingual dialogue; owner documents tool use. [O3] | No separate thinking toggle documented in fetched CF page. **Leading quality comparator.** [C3] | $0.293 / $2.253 [C3] |
| `@cf/qwen/qwen3-30b-a3b-fp8` | Qwen lists Spanish among 119 languages/dialects; owner card: 30.5B total / 3.3B activated, tools in thinking and non-thinking modes. [O4] [O5] | Owner: `enable_thinking=False` hard switch; `/no_think` soft instruction. CF exposure of hard switch **unverified**. **Do not choose for a new deployment: planned deprecation November 20, 2026.** [C4] | $0.0509 / $0.335 [C4] |
| `@cf/google/gemma-4-26b-a4b-it` | Owner: MoE, 4B active, native function calling; 35+ out-of-box languages / 140+ pretraining languages. **Spanish is not explicitly named in the fetched owner card.** [O6] | CF streaming schema explicitly supports `chat_template_kwargs: {"enable_thinking": false}` (default true). Attractive efficient non-thinking experiment, **not yet a confirmed Spanish recommendation**. [C5] [S5] | $0.10 / $0.30 [C5] |
| `@cf/openai/gpt-oss-120b` | Owner: 117B total / 5.1B active MoE; native tools, production/general-purpose positioning. **Explicit Spanish support unverified in fetched owner README; Spanish intake unmeasured.** [O8] | CF lists `low`, `medium` (default), `high`; no documented true off mode. **Serious quality-focused test candidate**, with low-effort mapping caveat below. [C8] [S8] | $0.35 / $0.75 [C8] |

Prices are the model-page unit rates at this snapshot, not whole-call costs or speed proxies. Other Qwen sizes/checkpoints must not be assumed available because the owner publishes them. Reasoning-first QwQ/DeepSeek distill and coding-specific models were not prioritized; a conversational model without CF tool support is not a drop-in substitute.

## What about GPT-OSS 120B?

**Yes: evaluate `@cf/openai/gpt-oss-120b` for tool/instruction quality, checking whether its measured latency meets voice requirements.** CF explicitly supports function calling and SSE. Unlike the incomplete schemas noted below for some other models, its fetched streaming-input schema has a **Messages branch with both `tools` and `stream`**, accepting OpenAI-shaped function definitions. That strengthens the documented integration case, but is not a tested streamed tool round trip. [C8] [S8]

- **Not a dense 120B latency prediction:** OpenAI reports 117B total and **5.1B active** parameters. Efficient routing makes this a credible candidate, but does not prove it faster than Mistral, Granite, Llama, Qwen, or PhoneLLM on CF. Neither its Spanish accuracy nor latency was measured here. The fetched owner README gives no explicit Spanish guarantee; this is uncertainty, not evidence of inability. [O8]
- **Use Chat Completions for streaming:** `POST https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions`, model `@cf/openai/gpt-oss-120b`, `stream: true`, and OpenAI-shaped `tools`. CF's GPT-OSS **Responses endpoint does not stream**. [API] [C8] [S8]
- **Low reasoning is not off:** CF lists `low` / `medium` (default) / `high`. OpenAI documents a system instruction such as **`Reasoning: low`**. However, the fetched CF streaming schema exposes **neither `reasoning_effort` nor `effort`**; CF Chat Completions acceptance/effect of a dedicated effort field, or of that owner system instruction through CF's template, remains **unverified**. Do not present `reasoning_effort: "low"` as a confirmed CF setting. [C8] [S8] [O8]
- **Existing harness caveat:** the [builder](../src/intake_bot/bot.py) and [benchmark](../scripts/benchmark_phone_llm.py) send the PhoneLLM-style `chat_template_kwargs.enable_thinking=false` hint, not a GPT-OSS low-effort selection. Benchmark `--enable-thinking` merely omits that hint; it does not choose `low`. A deliberate, provider-appropriate setting addition would be needed once its CF behavior is established; none was made. The benchmark's **256-token cap** may also be too small if reasoning consumes the generation budget before final speech/tool arguments; this is a possible confound, **not a measured failure**. CF itself documents a 256-token default. [C8]

The sibling **`@cf/openai/gpt-oss-20b`** remains an efficient comparison option (21B total / 3.6B active; CF $0.20 input / $0.30 output per million tokens), not a substitute for investigating 120B. Its owner positions it for lower latency; that is not a measured CF ranking or Spanish guarantee. [C6] [O7]

## Existing Qwen result: keep latency and Spanish quality separate

User-supplied measurements for **`@cf/qwen/qwen3.8-27b`**: median TTFT **524 ms**, total **1,488 ms**, with **5/27 requests over 5 seconds**; English PhoneLLM **210 ms / 448 ms**. These are supplied results, not independently reproduced or evidence that Spanish itself failed.

The current CF page confirms this exact ID, tools, SSE, and `reasoning_effort` values `low`, `medium`, `xhigh` (**default `xhigh`**). Trying `low` is a future latency hypothesis, **not a reasoning-disable switch or a demonstrated fix**; the supplied benchmark's effective reasoning setting is unknown. No owner Spanish-support source for this exact Qwen 3.8 checkpoint was established in this bounded research; do not transfer Qwen3 family evidence automatically. [C7]

## API compatibility and remaining verification

- **OpenAI route:** CF documents base URL `https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1` with `/chat/completions`; each shortlisted model page advertises OpenAI compatibility. Use the exact model ID. Compatibility does not establish complete parameter or response-shape parity. [API] [C1] [C2] [C3] [C4] [C5] [C6] [C7] [C8]
- **Tools and streaming:** CF traditional function calling defines tools and returns `tool_calls`; the application executes the selected function. Native `AI.run` examples use `{name, description, parameters}`, whereas owner examples commonly use OpenAI `{type: "function", function: {...}}`. Do not interchange these wire formats blindly. [TOOLS] [O1] [O2]
- **Documentation gap:** fetched streaming-input schemas for [Granite](https://developers.cloudflare.com/workers-ai/models/granite-4.0-h-micro/streaming-input.json), [Mistral](https://developers.cloudflare.com/workers-ai/models/mistral-small-3.1-24b-instruct/streaming-input.json), and [Llama](https://developers.cloudflare.com/workers-ai/models/llama-3.3-70b-instruct-fp8-fast/streaming-input.json) expose prompt/stream fields but do not enumerate `tools`. Their model pages nevertheless explicitly advertise function calling (and show `tool_calls` outputs). Thus **combined streaming tool deltas, call IDs, argument assembly, tool-result continuation and forced tool selection remain unverified**, not declared unsupported. No live compatibility test was performed.
- **Thinking settings are model/provider-specific:** the Qwen3 owner hard switch is a chat-template setting, not proof that CF accepts it. The fetched [Qwen3 CF streaming schema](https://developers.cloudflare.com/workers-ai/models/qwen3-30b-a3b-fp8/streaming-input.json) does not expose it. Gemma4 explicitly does. GPT-OSS CF overview lists effort levels, but its rendered parameter schema does not specify a corresponding request field; mapping that setting needs verification. Do not assume the application's existing `chat_template_kwargs` hint works identically for every CF model. [C4] [C5] [C6] [S5] [O4] [O7]
- **GPT-OSS exception:** CF `/v1/responses` is GPT-OSS-only and **non-streaming** (`stream: false`). Both GPT-OSS model pages document SSE for generation; choose Chat Completions for a streaming evaluation, not Responses. [API] [C6] [C8]

**Latency expectations are speculative:** short outputs without reasoning and smaller active parameter counts are sensible efficiency hypotheses, but CF scheduling, queueing, prompt length, network placement and tool round trips can dominate. TTFT to a reasoning token is not necessarily time to first speakable Spanish text. No p95, tail-latency ranking or latency SLA for these candidates was established from the fetched sources.

## Application boundary and next step (not implemented)

[`record_language`](../src/intake_bot/nodes/nodes.py) currently updates the STT language hint and TTS service/voice only. [`_build_conversational_llm`](../src/intake_bot/bot.py) builds the globally configured model; selecting Spanish does not select a Spanish LLM. Keeping English PhoneLLM plus another Spanish model needs explicit per-call/language LLM routing. The [Spanish guided-flow issue](../.scratch/guided-conversational-intake/issues/09-guided-flow-spanish.md) remains **needs-info**, records the branch's English-only decision and removed localization. Guided prompt/gate localization must also be verified; changing TTS alone is insufficient.

Next authorized experiment: compare **Mistral Small, Granite Micro, and Llama 3.3 FP8-fast**, adding **GPT-OSS 120B as a serious quality-focused arm** after establishing its CF low-effort configuration, with improved Spanish instructions and representative intake/tool schemas. Evaluate extraction and correct tool selection separately from conversational fluency; include corrections, numbers/names, code-switching and guided income/assets/citizenship gates. Measure first **speakable** token, completion, tool round trips and >5-second outliers under matched conditions. Prompt quality remains a tunable variable; generic benchmark failure is not Spanish incompetence. No such experiment was run for this note.

## Primary sources

All cited sources were fetched successfully with `curl -fLsS -H 'Accept: text/markdown'` (the parent supplied the fetched CF 120B page and streaming schema). The optional GPT-OSS launch-blog temporary file was unavailable during local parsing, and an attempted CF 120B `/input.json` URL returned 404; neither is used as evidence. Missing Spanish evidence above means **not verified from fetched primary sources**, not proof of no support.

[CAT]: https://developers.cloudflare.com/workers-ai/models/
[API]: https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/
[TOOLS]: https://developers.cloudflare.com/workers-ai/features/function-calling/traditional/
[C1]: https://developers.cloudflare.com/workers-ai/models/granite-4.0-h-micro/
[C2]: https://developers.cloudflare.com/workers-ai/models/mistral-small-3.1-24b-instruct/
[C3]: https://developers.cloudflare.com/workers-ai/models/llama-3.3-70b-instruct-fp8-fast/
[C4]: https://developers.cloudflare.com/workers-ai/models/qwen3-30b-a3b-fp8/
[C5]: https://developers.cloudflare.com/workers-ai/models/gemma-4-26b-a4b-it/
[C6]: https://developers.cloudflare.com/workers-ai/models/gpt-oss-20b/
[C7]: https://developers.cloudflare.com/workers-ai/models/qwen3.8-27b/
[C8]: https://developers.cloudflare.com/workers-ai/models/gpt-oss-120b/
[S8]: https://developers.cloudflare.com/workers-ai/models/gpt-oss-120b/streaming-input.json
[O8]: https://huggingface.co/openai/gpt-oss-120b/raw/main/README.md
[S5]: https://developers.cloudflare.com/workers-ai/models/gemma-4-26b-a4b-it/streaming-input.json
[O1]: https://huggingface.co/ibm-granite/granite-4.0-h-micro/raw/main/README.md
[O2]: https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/raw/main/README.md
[O3]: https://raw.githubusercontent.com/meta-llama/llama-models/main/models/llama3_3/MODEL_CARD.md
[O4]: https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/README.md
[O5]: https://qwenlm.github.io/blog/qwen3/
[O6]: https://ai.google.dev/gemma/docs/core/model_card_4
[O7]: https://huggingface.co/openai/gpt-oss-20b/raw/main/README.md
