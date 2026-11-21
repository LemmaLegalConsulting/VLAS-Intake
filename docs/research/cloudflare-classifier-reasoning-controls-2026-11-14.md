# Cloudflare reasoning / JSON controls — primary-source findings

Snapshot: **2026-11-14 UTC**.

**Scope:** Documentation/source inspection only. This research did not make inference requests, access credentials or `.env`, or change application files. Existing repository notes supplied context, not authority. **“Advertised” below means documented/schema/type support, not verified runtime behavior.** Live observations are recorded separately in the [classifier evaluation](../reports/classifier-flash-granite-low-reasoning-2026-11-14.md).

## 1. `@cf/openai/gpt-oss-20b`

- **Chat Completions advertised control:** top-level **`"reasoning_effort":"low"`**, also `medium` / `high`; default **`medium`**. Cloudflare's exact model-specific `Base_Ai_Cf_Openai_Gpt_Oss_20B` input type explicitly declares these values, allows `null`, and states **“Reasoning cannot be disabled.”** Its `chat_template_kwargs.enable_thinking` accepts only literal **`true`**, not false. `none` / `off` are not advertised values; `null` is not documented as disabling. [CF-T20]
- **No advertised true no-thinking mode.** The model page lists only low / medium (default) / high, and its batch schema also explicitly says reasoning cannot be disabled. Low means reduced effort, **not off**. [CF-GPT] [CF-GB]
- **Owner system instruction:** OpenAI documents low / medium / high and setting the level in a system prompt, e.g. `Reasoning: high`; the corresponding low instruction is **`Reasoning: low`**. However, owner template source builds its own system message with `Reasoning: medium` when the **template argument** `reasoning_effort` is absent, and renders an incoming first `system`/`developer` message separately as a developer message. Thus a caller's system-text prefix alone is **not proof that Cloudflare selected low**; Cloudflare's actual template/mapping must be verified. [OA-CARD] [OA-TEMPLATE]
- **Important documentation mismatch:** fetched CF `sync-input.json` and `streaming-input.json` enumerate Prompt / Messages branches, `response_format`, `raw`, `stream`, and sampling fields, but **neither enumerates `reasoning_effort` nor `reasoning`**. This is an omission relative to the exact CF SDK source, not sufficient evidence that the API rejects/ignores low. The source explains that per-model reasoning types derive from ConfigAPI metadata. [CF-GS] [CF-GSTREAM] [CF-TMETA] [CF-T20]

### Native `/ai/run` sync versus batch

| Surface | Advertised request shape / distinction |
|---|---|
| Native sync schema | `{"messages":[{"role":"system","content":"Reasoning: low"},{"role":"user","content":"…"}]}` or `{"prompt":"…"}`; no `requests` wrapper. Sync/streaming schemas omit a dedicated effort field. Their `max_tokens` default is **256**. [CF-GS] [CF-GSTREAM] |
| Current Workers SDK type | Exact 20B type advertises **either Responses input** (`input`, `reasoning:{effort:"low"}`) **or Chat Completions input** (`messages`, `reasoning_effort:"low"`). This is broader than the fetched native sync schema; probe the actual route rather than treating those documents as consistent. [CF-T20] |
| Native asynchronous batch schema | **`{"requests":[{"input":"…","reasoning":{"effort":"low"}}]}`**. Each item requires `input` (string or array); effort is nested under `reasoning`, not top-level `reasoning_effort`. Allowed effort values low / medium / high; default medium. Optional `reasoning.summary` is auto / concise / detailed, **not a thinking-disable switch**. [CF-GB] |
| Batch transport | CF's REST batch instructions use `/ai/run/{model}?queueRequest=true`; submission returns a request ID and retrieval posts that ID. Do not confuse this with ordinary synchronous `/ai/run`. [CF-BATCH] |
| `/ai/v1/responses` | CF documents GPT-OSS-only support and **nonstreaming only** (`stream:false`). Keep Responses `input`/`reasoning` distinct from Chat `messages`/`reasoning_effort`. [CF-API] [CF-T20] |

## 2. `@cf/zai-org/glm-4.7-flash`

- **Exact Cloudflare disable field:** **`"chat_template_kwargs":{"enable_thinking":false}`**. Both native sync and streaming schemas expose it, with **default `true`**. They expose **`clear_thinking` default `false`** (“If false, preserves reasoning context between turns”). Clearing prior reasoning is not the same as disabling new reasoning. [CF-LS] [CF-LSTREAM]
- CF's exact GLM SDK type is Chat Completions-shaped, **omits `reasoning_effort`**, and explicitly says this model has **no reasoning effort levels**, while allowing boolean `enable_thinking`. This supports using the same nested kwargs on CF Chat Completions and native APIs; it does **not** verify their runtime effect. [CF-TGLM]
- Owner's exact Flash template corroborates the switch: generation begins with `</think>` when `enable_thinking` is defined and false, otherwise `<think>`. The template's `clear_thinking` governs retention of earlier reasoning. [ZA-TEMPLATE]
- **Do not confuse provider APIs:** Z.ai's own hosted API documents **`"thinking":{"type":"disabled"}`**, and says GLM-4.7-series thinking is activated by default. That is **Z.ai's wire format**, not the disable field enumerated by CF. Z.ai also gives different preservation defaults for its standard versus Coding Plan endpoints; those are not CF defaults. [ZA-THINK] No CF primary source fetched here establishes `thinking.type=disabled` as a CF alias.
- **JSON advertised:** CF sync/stream schemas enumerate `response_format` variants **`text`**, **`json_object`**, and **`json_schema`**. GLM's schema form for the last is OpenAI-style `{"type":"json_schema","json_schema":{"name":"result","schema":{…},"strict":true}}` (`name` required; `strict` optional). Actual enforcement is unverified. [CF-LS] [CF-LSTREAM]
- **Schema discrepancy:** GLM raw schemas require `prompt` and omit `messages`, although its model page's native REST example sends `messages` and SDK type accepts Chat Completions messages. Use this as a documentation caveat, not grounds to declare messages unsupported. [CF-GLM] [CF-LS] [CF-TGLM]

## 3. `@cf/ibm-granite/granite-4.0-h-micro`

- **Spanish explicitly supported by IBM.** Exact model card lists 12 languages: English, German, **Spanish**, French, Japanese, Portuguese, Arabic, Czech, Italian, Korean, Dutch, Chinese; intended capabilities include multilingual dialogue, classification, extraction, and function calling. This is owner capability evidence, not a Spanish accuracy guarantee. [IBM-CARD]
- **Owner caveat:** instruction-response tuning is mostly English plus multilingual data; multilingual performance may differ from English, and a few examples can improve accuracy. [IBM-CARD] (“Ethical Considerations and Limitations”)
- **Reasoning defaults/controls:** fetched CF model page and sync/stream schemas document **no dedicated thinking flag or reasoning effort setting**. IBM's exact chat template contains no `enable_thinking` / `reasoning_effort` switch or separate reasoning channel; its default system prompt is “You are a helpful assistant. Please ensure responses are professional, accurate, and safe.” Classify this as an instruct model with **no documented selectable thinking mode**, not as a verified guarantee that it never reasons or never emits reasoning text. Do not invent `reasoning_effort:"none"` or borrow another model's kwargs. [CF-GRANITE] [CF-IS] [CF-ISTREAM] [IBM-TEMPLATE]
- **JSON advertised by per-model schemas:** sync and streaming schemas contain `response_format.type` = **`json_object` / `json_schema`**, with an unconstrained `json_schema` property. Native schema requires `prompt`; it does not enumerate messages, despite the model page's native messages example. Minimal JSON-object mode avoids schema-envelope ambiguity. Enforcement and compatible-route parity remain unverified. [CF-IS] [CF-ISTREAM] [CF-GRANITE]

## Minimal request bodies (not executed by this research)

Cloudflare documents the Chat Completions route as `POST https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions`, with model in the body. Native model pages use `POST https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{exact-model-id}`. [CF-API] [CF-GPT] [CF-GLM] [CF-GRANITE]

**GPT-OSS Chat: advertised low field** [CF-T20]
```json
{"model":"@cf/openai/gpt-oss-20b","messages":[{"role":"user","content":"Return JSON: {\"ok\":true}"}],"reasoning_effort":"low","response_format":{"type":"json_object"}}
```
**Separate owner-system-only control arm:** remove `reasoning_effort` and prepend `{"role":"system","content":"Reasoning: low"}`. Do not label this arm confirmed low. For a native sync Chat-shaped field probe, remove `model` from the first body and put its exact value in the `/ai/run/` path; SDK advertises the field but fetched sync schema omits it. [OA-CARD] [OA-TEMPLATE] [CF-T20] [CF-GS]

**GPT-OSS native batch body** (queued route, not an ordinary sync latency comparison) [CF-GB] [CF-BATCH]
```json
{"requests":[{"input":"Reply briefly in Spanish.","reasoning":{"effort":"low"}}]}
```
**GLM Chat: exact disable** [CF-LS] [CF-TGLM]
```json
{"model":"@cf/zai-org/glm-4.7-flash","messages":[{"role":"user","content":"Return JSON: {\"ok\":true}"}],"chat_template_kwargs":{"enable_thinking":false},"response_format":{"type":"json_object"}}
```
**GLM native schema-conforming prompt alternative** (model in path) [CF-LS]
```json
{"prompt":"Return JSON: {\"ok\":true}","chat_template_kwargs":{"enable_thinking":false},"response_format":{"type":"json_object"}}
```
**Granite Chat: no invented thinking control** [CF-API] [CF-GRANITE] [CF-IS]
```json
{"model":"@cf/ibm-granite/granite-4.0-h-micro","messages":[{"role":"user","content":"Devuelve JSON: {\"ok\":true}"}],"response_format":{"type":"json_object"}}
```
**Granite native schema-conforming alternative:** model in path, body `{"prompt":"Devuelve JSON: {\"ok\":true}","response_format":{"type":"json_object"}}`. [CF-IS]

These bodies isolate controls, not production token budgets. Set an explicit output budget in actual comparisons; the GPT/Granite native schemas default `max_tokens` to 256. GLM schema labels `max_tokens` deprecated in favor of `max_completion_tokens`. [CF-GS] [CF-IS] [CF-LS]

### Cross-cutting JSON and unsupported-value caveats

CF's generic JSON guide **does not list any of these three in its supported-model list**, although all three model-specific schemas expose `response_format`. It also says **JSON mode currently does not support streaming** and warns of `JSON Mode couldn't be met` errors. Therefore use **nonstreaming probes first** and report per-model schema advertisement separately from observed JSON validity/enforcement; a field in a streaming-input schema does not establish working streaming JSON. [CF-JSON] [CF-GS] [CF-LS] [CF-IS]

Do not present **`none`**, **`off`**, string **`"false"`**, or Z.ai's hosted `thinking` object as universal controls. GPT explicitly cannot disable; GLM uses a boolean disable flag; Granite exposes no documented switch in the inspected sources. HTTP acceptance alone would not prove a field took effect. [CF-T20] [CF-TGLM] [CF-IS]

## Primary sources

Cloudflare SDK source is pinned to commit `ebd585e5246afbb027396f5d5c13c9f5aaaff338`; fetched pinned file matched fetched `main` byte-for-byte. Other URLs are live documentation/model-owner source snapshots, not immutable deployment contracts.

[CF-TMETA]: https://github.com/cloudflare/workerd/blob/ebd585e5246afbb027396f5d5c13c9f5aaaff338/types/defines/ai.d.ts#L524-L533
[CF-T20]: https://github.com/cloudflare/workerd/blob/ebd585e5246afbb027396f5d5c13c9f5aaaff338/types/defines/ai.d.ts#L4766-L4792
[CF-TGLM]: https://github.com/cloudflare/workerd/blob/ebd585e5246afbb027396f5d5c13c9f5aaaff338/types/defines/ai.d.ts#L5872-L5884
[CF-GPT]: https://developers.cloudflare.com/workers-ai/models/gpt-oss-20b/
[CF-GS]: https://developers.cloudflare.com/workers-ai/models/gpt-oss-20b/sync-input.json
[CF-GSTREAM]: https://developers.cloudflare.com/workers-ai/models/gpt-oss-20b/streaming-input.json
[CF-GB]: https://developers.cloudflare.com/workers-ai/models/gpt-oss-20b/batch-input.json
[CF-BATCH]: https://developers.cloudflare.com/workers-ai/features/batch-api/rest-api/
[CF-API]: https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/
[CF-JSON]: https://developers.cloudflare.com/workers-ai/features/json-mode/
[CF-GLM]: https://developers.cloudflare.com/workers-ai/models/glm-4.7-flash/
[CF-LS]: https://developers.cloudflare.com/workers-ai/models/glm-4.7-flash/sync-input.json
[CF-LSTREAM]: https://developers.cloudflare.com/workers-ai/models/glm-4.7-flash/streaming-input.json
[CF-GRANITE]: https://developers.cloudflare.com/workers-ai/models/granite-4.0-h-micro/
[CF-IS]: https://developers.cloudflare.com/workers-ai/models/granite-4.0-h-micro/sync-input.json
[CF-ISTREAM]: https://developers.cloudflare.com/workers-ai/models/granite-4.0-h-micro/streaming-input.json
[OA-CARD]: https://huggingface.co/openai/gpt-oss-20b/raw/main/README.md
[OA-TEMPLATE]: https://huggingface.co/openai/gpt-oss-20b/raw/main/chat_template.jinja
[ZA-TEMPLATE]: https://huggingface.co/zai-org/GLM-4.7-Flash/raw/main/chat_template.jinja
[ZA-THINK]: https://docs.z.ai/guides/capabilities/thinking-mode
[IBM-CARD]: https://huggingface.co/ibm-granite/granite-4.0-h-micro/raw/main/README.md
[IBM-TEMPLATE]: https://huggingface.co/ibm-granite/granite-4.0-h-micro/raw/main/chat_template.jinja
