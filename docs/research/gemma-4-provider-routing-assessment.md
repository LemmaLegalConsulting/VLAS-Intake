# Gemma 4 provider routing: EN/ES, thinking off

## Scope and snapshot

Research only; no inference requests (paid, free, or authenticated), credentials, `.env` reads, or bot/config changes. Public official pages/APIs were retrieved **2026-11-08, 01:23–01:27 UTC**. Availability and advertised statistics are snapshots, not service guarantees.

- Provider metadata: supplied `/tmp/vlas-gemma-openrouter-endpoints.json`, saved 01:23:43 UTC; independently fetched the same public endpoint at 01:24:16 UTC. [2]
- Advertised performance table below: supplied original `:nitro` page HTML, saved **01:24:19 UTC**, `/tmp/vlas-gemma-openrouter-page.html`. [1]
- An independent page fetch at 01:24:06 UTC returned different numbers (e.g. AkashML 115 rather than 113 tok/s; CoreWeave 0.28 rather than 0.19 seconds). Treat these as variable public snapshots, not a stable ranking. The page/API metrics need not share a window or cache.
- Model catalog, free-route inventory and ZDR inventory checked at 01:25 UTC. [3, 4, 14]

## Bottom line

**Keep direct Cloudflare Gemma-off as the measured baseline; investigate pinned alternatives, not an automatic `:nitro` migration.** The existing evaluation compared models/settings **on Cloudflare**, not competing providers. It does not establish Cloudflare as the fastest Gemma host.

Our [Cloudflare report](../reports/cloudflare-llm-evaluation-2026-11-07.md) measured Gemma off at EN **39/39**, median TTFT **574 ms**, median total **885 ms**, p95 total **2,072 ms**; ES **39/39**, **539 / 881 / 3,942 ms**, respectively. Thinking on had the same automated scores and substantially higher latency. These are narrow synthetic extraction/clarification results, not end-to-end voice or bilingual-human validation.

The public OpenRouter page **does expose numerical provider throughput and latency**, despite null 30-minute API metrics. Several routes advertise lower latency than Cloudflare. Those figures do **not** establish better EN/ES accuracy, actual thinking-off latency, or comparable TTFT.

## 1. What `:nitro` actually selects

- `google/gemma-4-26b-a4b-it:nitro` is a **routing variant**, not another checkpoint or a dedicated provider. It sorts eligible endpoints by **throughput** and also admits priority service-tier endpoints. `provider.sort: "throughput"` sorts without that additional tier eligibility. Priority pricing can apply; all 15 supplied endpoints currently have `service_tier: null`. [5, 6]
- For an explicitly latency-oriented dynamic route, use base model `google/gemma-4-26b-a4b-it` with **`"provider": {"sort": "latency"}`**, rather than assuming `:nitro` means lowest TTFT. For provider comparisons, pin a route instead of sorting. [6]
- OpenRouter's throughput documentation says TPS includes first-token delay: output tokens divided by provider-request start through response end. Aggregates exclude very short completions. Thus displayed TPS is **not pure decode speed**, and dividing our short output length by displayed TPS does not predict intake latency. [7]
- The original page help explicitly defines **Latency as total round-trip time**, separately defining **TTFT**. Its table contains a Latency column, not a per-provider TTFT column. The performance view shows P50 / 1 week; this is not the API's `*_last_30m` window. Keep the advertised label: **do not rename these values TTFT**. [1]

## 2. Exact model, variants and route capabilities

The catalog identifies `google/gemma-4-26b-a4b-it`, canonical slug `google/gemma-4-26b-a4b-it-20260403`, Hugging Face ID `google/gemma-4-26B-A4B-it`: Google's instruction-tuned MoE, advertised as 25.2B total / 3.8B active parameters. It is not Gemma 4 31B, an E-series model, or a fine-tune. Shared catalog identity is **not proof of identical weight revision, template, quantization, serving behavior or quality** across hosts. [2, 3]

Below are exact endpoint `tag` values to use as specific routing slugs, not provider display names. Base slugs can match multiple variants/regions; use full tags and re-fetch inventory before a run. Context is tokens. `tools` means both `tools` and `tool_choice` appear in `supported_parameters`; flags list the true `supports_tool_choice` modes: **N** none, **A** auto, **R** required, **F** named function. These are advertised metadata, not tested behavior. [2, 6]

| Provider | Specific pin | Quantization | Context | tools | Choice flags |
| --- | --- | --- | ---: | --- | --- |
| Prime Intellect | `primeintellect/bf16` | bf16 | 262144 | yes | N A R F |
| Darkbloom | `darkbloom` | unknown | 131072 | yes | N A R F |
| DekaLLM | `dekallm/bf16` | bf16 | 262144 | yes | A |
| NextBit | `nextbit/bf16` | bf16 | 262144 | yes | N A |
| AkashML | `akashml/fp4` | fp4 | 131072 | yes | N A |
| DeepInfra | `deepinfra/fp8` | fp8 | 262144 | yes | A R F |
| Makora | `makora` | unknown | 256000 | yes | A |
| io.net | `io-net/bf16` | bf16 | 262142 | yes | A |
| CoreWeave | `coreweave/bf16` | bf16 | 262144 | **absent** | N A R F |
| Cloudflare | `cloudflare` | unknown | 256000 | yes | A R F |
| Venice | `venice/bf16` | bf16 | 256000 | yes | N A |
| Parasail | `parasail/bf16` | bf16 | 262144 | **absent** | N |
| NovitaAI | `novita/bf16` | bf16 | 262144 | yes | N A R F |
| SiliconFlow | `siliconflow/fp8` | fp8 | 262144 | **absent** | N A R F |
| Google Vertex | `google-vertex/global` | unknown | 262144 | yes | N A R F |

**Metadata caution:** CoreWeave and SiliconFlow advertise tool-choice flags while omitting the tool parameters; Parasail also lacks tool parameters and has no auto/required/function flag. Do not qualify these for tool-driven intake from latency alone. All 15 advertise `reasoning` and `include_reasoning`, which does not prove specific disable-value translation. [2]

**Streaming:** OpenRouter documents `stream: true` for any model, with SSE, error events and a final usage chunk. The endpoint inventory has no per-route streaming-support boolean. Streaming tool-call delivery, parsing, termination and reasoning suppression still require a synthetic compatibility test for each pin. Cloudflare and DeepInfra separately document streaming for this exact native model. [8, 11, 12]

**Free is a different route pool:** `google/gemma-4-26b-a4b-it:free` currently lists only `google-ai-studio`, unknown quantization, 262144 context, 32768 max completion, tools and all four choice flags. Do not assume the 15 paid routes are available under `:free`, or use free availability as a paid-route reliability/privacy control. `:nitro` uses base-model metadata and is not a separate models-API entry. [3–6]

## 3. Public performance: useful leads, not our measurements

Page snapshot [1], **01:24:19 UTC**, P50 performance view showing **1 week**. Page order is throughput-oriented; no controlled-intake ranking is implied. Endpoint API [2] has **null `latency_last_30m` and `throughput_last_30m` for all 15**: null is not zero and supplies no alternative numerical ranking.

| Provider | Advertised “Latency” (s) | Advertised throughput (tok/s) |
| --- | ---: | ---: |
| AkashML | 0.31 | 113 |
| Makora | 0.42 | 102 |
| io.net | 0.63 | 100 |
| DekaLLM | 0.43 | 89 |
| NovitaAI | 0.78 | 86 |
| SiliconFlow | 1.27 | 74 |
| Darkbloom | 0.54 | 73 |
| Google Vertex | 0.28 | 70 |
| Parasail | 0.41 | 68 |
| Venice | 0.81 | 67 |
| NextBit | 0.36 | 66 |
| DeepInfra | 0.48 | 57 |
| Cloudflare | 0.59 | 49 |
| Prime Intellect | 0.62 | 44 |
| CoreWeave | 0.19 | 32 |

The page advertises NovitaAI uptime **84.09%** and Google Vertex **94.35%** in this snapshot, versus different short-window endpoint-API uptime values. Do not mix uptime windows or promote a low-latency but tool-incompatible route. Neither page data nor null API fields tell us no-thinking settings, EN/ES mix, prompt/output lengths, geography, concurrency or sampling comparability. **No measurable per-provider TTFT was established from the original page.**

## 4. “Thinking off”: what is verified and what is not

- OpenRouter's unified controls document `reasoning.enabled` and describe `reasoning.effort: "none"` as disabling reasoning. Request **`"reasoning": {"enabled": false}`** as the explicit off intent; an effort-none arm is an alternative only after checking model/provider acceptance, not an extra contradictory knob. The catalog reports Gemma `mandatory: false`, `default_enabled: false`, but does not list `supported_efforts`. Do not infer Gemma effort-none support from generic documentation alone. [3, 9]
- **`reasoning.exclude: true` and legacy `include_reasoning: false` only hide reasoning. They do not disable computation or its billing/latency.** A blank reasoning field, low token count, or faster response is not alone proof of effective no-thinking. [9]
- Google's official Gemma thinking guide uses native `enable_thinking` in `apply_chat_template`. Google's published template defaults it to false, inserts the enabling token only when true, and pre-fills an empty thought channel for a normal generation prompt when false. This verifies the **native template mechanism**, not any host's deployed template version. [10]
- Cloudflare's exact-model schema exposes `chat_template_kwargs`; DeepInfra's exact-model API also exposes it and conditionally describes `reasoning_effort: "none"`. These are native provider surfaces, not evidence OpenRouter forwards arbitrary `chat_template_kwargs`. [11, 12]
- **Gemma-specific OpenRouter → native mapping remains unverified for every route here.** The official OpenRouter reasoning guide reviewed gives no Gemma-specific translation, and its Chat API schema does not enumerate `enabled`/`exclude` even though the guide describes them. `require_parameters` checks advertised support, not the semantics of nested values. [6, 9, 13]
- For a later authorized **synthetic-only** probe, OpenRouter documents streaming `debug.echo_upstream_body: true` to inspect the transformed upstream request. Confirm the actual disable field/template with the provider, then test streaming/tools. Do not enable request-body debug on real intake. No such probe was run here. [13]

The existing global OpenAI-compatible adapter's optional `extra_body.chat_template_kwargs.enable_thinking=false` is a native-style hint (`src/intake_bot/bot.py`, `_build_openai_compatible_settings`), **not verified OpenRouter no-thinking support**. This assessment does not implement or authorize an adapter change.

## 5. Reproducible provider-pinned evaluation design

Illustrative request shape only—not executed; substitute fixed synthetic messages and the existing benchmark's exact tool schema. [6, 9, 13]

```json
{
  "model": "google/gemma-4-26b-a4b-it",
  "messages": [{"role": "user", "content": "Synthetic intake fixture"}],
  "stream": true,
  "temperature": 0,
  "max_tokens": 2048,
  "reasoning": {"enabled": false},
  "provider": {
    "only": ["deepinfra/fp8"],
    "order": ["deepinfra/fp8"],
    "allow_fallbacks": false,
    "require_parameters": true,
    "data_collection": "deny",
    "zdr": true
  }
}
```

- `only` restricts eligibility; `order` sets priority, **not exclusion by itself**; `allow_fallbacks: false` prevents backup routes outside that order. Use one exact pin in both, no fallback model list, no `:nitro`, and no adaptive sort for a measured arm. Account/provider/privacy restrictions can make the pin unavailable: record failure rather than relaxing controls. [6]
- `require_parameters: true` rejects providers missing advertised request parameters instead of silently ignoring unsupported ones. Still test the exact `tool_choice` modes: e.g. AkashML does not advertise required/named-function support; DeepInfra/Cloudflare do not advertise none. Do not simplify production-required tool behavior merely to admit a provider. [2, 6]
- Record actual response **provider attribution**, requested pin, returned model, service tier, request/generation ID, timestamps and usage. Preserve `provider` when present in streamed responses; it is not guaranteed by the reviewed success-response schema. Correlate the generation ID (`X-Generation-Id` is documented) with later `GET /api/v1/generation?id=…` **`provider_name` and `provider_responses`**, including fallback/endpoint details when supplied. Do not infer the serving provider from request configuration alone. These later authenticated metadata queries were not performed here. [8, 13, 15]

### Small shortlist and controls

1. **Controls:** rerun direct Cloudflare `@cf/google/gemma-4-26b-a4b-it`, native thinking off, and OpenRouter base Gemma pinned to **`cloudflare`**. This tests the extra routing/normalization path; differences are not automatically pure proxy overhead or identical backend deployments.
2. **NextBit `nextbit/bf16` and DekaLLM `dekallm/bf16`:** BF16 latency/throughput challengers (respectively 0.36 s / 66 tok/s and 0.43 s / 89 tok/s). Both advertise tools and auto choice, matching the current benchmark's auto mode; neither advertises required/named-function choice. Qualify against the actual bot's needed modes before treating them as runtime replacements.
3. **AkashML `akashml/fp4`:** throughput/latency challenger (113 tok/s, 0.31 s), only if auto/none tool modes suffice. Quantization and lower context require a fresh exactness check; do not assume CF's scores transfer.
4. **DeepInfra `deepinfra/fp8`:** additional alternative with advertised tools/required/function support and native streaming docs; page latency 0.48 s versus Cloudflare 0.59 s is a hypothesis to test, not a measured win.
5. **Prime Intellect `primeintellect/bf16`:** additional BF16 comparison with all choice modes, including none; precision/control challenger, **not** an advertised latency winner (0.62 s).

A budgeted first sweep could use five arms: direct CF, OpenRouter-CF, NextBit, DekaLLM and AkashML. At the existing 13 cases × two languages × three repetitions, that is **390 requests**, after synthetic compatibility/no-thinking probes qualify each route. DeepInfra and Prime Intellect can be added as compatibility/precision controls. This is a proposed experiment, not an executed run.

Defer CoreWeave/Parasail/SiliconFlow pending tool-metadata resolution; Vertex pending strict-retention eligibility; Darkbloom pending ZDR eligibility. Novita's advertised uptime warrants investigation before prioritizing it. This is a small **test shortlist**, not a production provider recommendation.

For a later authorized run, reuse matched EN/ES fixtures, prompts, tool schemas, token cap, sampling, timeout and no-retry policy; interleave pins, keep client region/concurrency fixed and repeat across time windows. Log errors, caps, refusals, malformed/leaked protocol text, exact typed tool arguments and clarification language quality. Report per-language pass rates, all-attempt failures/tails, first useful content/tool-delta latency, first speakable text, completion time, reasoning usage when available, cost and cache state separately. Never count SSE comments, role-only chunks or hidden reasoning as usable TTFT. Validate Spanish with a bilingual reviewer and then the real STT → guided flow → tools → TTS path before production.

## 6. Sensitive legal-intake privacy gate

- Use synthetic/redacted fixtures only until organizational review of OpenRouter **and each specific endpoint's** contracts, retention, subprocessors, region and access controls. Adding OpenRouter adds another processing party; no legal, confidentiality, privilege or compliance assurance is established here.
- Official routing docs describe `data_collection: "deny"` as excluding collecting providers, based on OpenRouter's best knowledge. It is not a substitute for endpoint-specific retention review or a contractual guarantee. [6]
- **`provider.zdr: true` alone does not guarantee strict ZDR:** current official docs allow Safety Retention endpoints when account/guardrail settings permit them; self-serve defaults allow Safety Retention. Select **ZDR only** for applicable model groups and verify the actual endpoint. Safety Retention is not training permission, but it is still retention. [16]
- The public ZDR inventory currently includes **14 of the 15 paid Gemma routes**: `darkbloom` is absent; `google-vertex/global` is marked **`safety_retention: true`**, the other 13 false. Membership alone therefore does not prove strict ZDR. The free AI Studio route is absent from this inventory. Recheck before any run. [14]
- OpenRouter says prompt/response logging and its own input/output use are opt-in/off by default, but stores request metadata. Current docs also describe in-flight CSAM screening, including ZDR traffic, with potential flagged-content retention/review/legal preservation; the ZDR page still labels the screening update “planned.” Do not promise absolute non-retention. [17, 16]
- OpenRouter treats in-memory prompt caching as compatible with ZDR. Plugins/server tools have separate policies not covered by inference-routing ZDR. Keep those disabled for this comparison and review application/benchmark logs independently. [16]

## Official sources

All URLs below were accessed in the snapshot window above; documentation Markdown representations were used where available. Public GETs only.

1. Original model/variant page: https://openrouter.ai/google/gemma-4-26b-a4b-it:nitro
2. Paid endpoint inventory: https://openrouter.ai/api/v1/models/google/gemma-4-26b-a4b-it/endpoints
3. Public model catalog (identity, defaults, reasoning metadata): https://openrouter.ai/api/v1/models
4. Free endpoint inventory: https://openrouter.ai/api/v1/models/google/gemma-4-26b-a4b-it:free/endpoints
5. Nitro semantics: https://openrouter.ai/docs/guides/routing/model-variants/nitro.md
6. Routing, exact slugs, parameter/data-policy filters: https://openrouter.ai/docs/guides/routing/provider-selection.md
7. Throughput definition and latency phases: https://openrouter.ai/docs/guides/best-practices/latency-and-performance.md
8. Streaming, usage and generation IDs: https://openrouter.ai/docs/api/reference/streaming.md
9. Unified reasoning controls and hiding distinction: https://openrouter.ai/docs/guides/best-practices/reasoning-tokens.md
10. Google native thinking guide: https://ai.google.dev/gemma/docs/capabilities/thinking ; Google-owned canonical template: https://huggingface.co/google/gemma-4-26B-A4B-it/raw/main/chat_template.jinja
11. Cloudflare exact-model API/schema: https://developers.cloudflare.com/workers-ai/models/gemma-4-26b-a4b-it/
12. DeepInfra exact-model API/schema: https://deepinfra.com/google/gemma-4-26B-A4B-it/api
13. OpenRouter Chat API/schema, upstream-body debug: https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion.md
14. Public ZDR endpoint inventory: https://openrouter.ai/api/v1/endpoints/zdr
15. Generation attribution schema: https://openrouter.ai/docs/api/api-reference/generations/get-request-&-usage-metadata-for-a-generation.md
16. ZDR tiers, Safety Retention, caching and exceptions: https://openrouter.ai/docs/guides/features/zdr.md
17. OpenRouter collection/logging/metadata: https://openrouter.ai/docs/guides/privacy/data-collection.md
