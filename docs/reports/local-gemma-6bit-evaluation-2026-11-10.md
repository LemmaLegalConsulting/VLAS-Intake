# Local oMLX Gemma 4 6-bit evaluation — November 10, 2026

## Verdict

**Promising and sufficient to start local development, with a specific Spanish code-switching regression to keep visible. It is not yet a demonstrated drop-in quality equivalent to the Cloudflare deployment.**

`gemma-4-26b-a4b-it-6bit` passed **75/78 attempts (96.2%)** using the exact same prompts, tools, expected arguments and scorer as the earlier Cloudflare evaluation:

- **English: 39/39 (100%)**, matching Cloudflare Gemma-off.
- **Spanish: 36/39 (92.3%)**, versus Cloudflare's 39/39.
- All three failures were repetitions of **one Spanish code-switching fixture**, not three different failures. The local model asked an unnecessary recipient clarification instead of recording income.
- All other 25 language/case combinations passed every repetition, including names, amounts, negation, income corrections, citizenship and clarification/abstention.
- A separately recorded follow-up diagnostic passed **9/9**, showing correct extraction with pure Spanish, an explicit recipient, or after answering the clarification. These are changed fixtures, **not added to the original score**.

**Recommended use:** use this local model for everyday implementation and integration work, retain the mixed-language case as a known failing regression, and run the hosted Gemma-off suite before accepting changes that depend on production behavior. Do not lower the exact scorer or silently count unnecessary clarifications as successful tool calls.

## Matched results

Latency is client-observed and in milliseconds, rounded. Percentiles below include **passed attempts only**. The cloud run is historical (November 7), not a simultaneous comparison. Local prompt-cache state and hardware differ; these timings do not isolate the effect of quantization.

| Deployment | Language | Overall passes | Exact tool passes | Clarification-shape passes | Median TTFT | Median total | p95 total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Local oMLX 6-bit, thinking off requested** | EN | **39/39** | **33/33** | **6/6** | **643** | **644** | **1,038** |
| Cloudflare Gemma off | EN | 39/39 | 33/33 | 6/6 | 574 | 885 | 2,072 |
| **Local oMLX 6-bit, thinking off requested** | ES | **36/39** | **30/33** | **6/6** | **597** | **598** | **1,095** |
| Cloudflare Gemma off | ES | 39/39 | 33/33 | 6/6 | 539 | 881 | 3,942 |

Local run: **zero API errors, truncations, unsuccessful terminations or >5-second attempts**. Its first attempt took **4,887 ms**; there was no warmup or exclusion of that attempt. We did not establish whether the initial delay was model startup, cache state or another serving effect.

Observed local tool-call TTFT was generally close to completion time: the first useful tool delta arrived near the end. Do not interpret the lower completion time as lower first-token latency; the local median TTFT was slightly higher than Cloudflare's in both languages. No audio, STT/TTS round trip, concurrency or production guided-flow execution was measured.

## The exact failure

Original Spanish code-switching input:

> En mi job gano cuatrocientos cincuenta dólares every week.

The context identifies the caller as Victoria Lynn Rodriguez. Expected structured call:

```json
{
  "name": "record_income_source",
  "arguments": {
    "category": "Employment",
    "amount": 450,
    "period": "weekly",
    "recipient_name": "Victoria Lynn Rodriguez"
  }
}
```

All three local responses, at sequences **53, 60 and 67**, instead returned:

> ¿Quién recibe ese ingreso?

Meaning: “Who receives that income?” The `tool_calls` list was empty, with a normal `stop` termination. Cloudflare Gemma-off executed the expected call in all three original repetitions.

**Interpretation:** the local deployment is more conservative about recipient identification on this mixed-language phrasing. It did not fabricate a number or person, but it added an unnecessary turn and failed the single-turn tool-completion requirement. This is a behavioral difference worth tracking in development.

**Not established:** that six-bit quantization caused it. Weight revisions, templates, oMLX parsing, serving defaults and quantization all differ or are unverified. Attribution to bit depth requires a higher-precision local Gemma run under the same serving configuration.

## Separate diagnostic: can it recover?

No original fixture, expected answer or score was changed. A separate diagnostic file holds three variants, three repetitions each:

| Diagnostic | Input difference | Correct executable income call |
| --- | --- | ---: |
| Pure Spanish | `En mi trabajo gano cuatrocientos cincuenta dólares cada semana.` | **3/3** |
| Explicit recipient, still mixed-language | `Yo, Victoria Lynn Rodriguez, en mi job gano cuatrocientos cincuenta dólares every week.` | **3/3** |
| Answer the model's clarification | Original mixed input → assistant asks who receives it → caller: `Yo, Victoria Lynn Rodriguez.` | **3/3** |

Every diagnostic call recorded Employment, 450, weekly and Victoria Lynn Rodriguez correctly. This narrows the observed issue to the original phrasing/recipient decision, rather than showing broad Spanish income-extraction failure. It does not prove a general fix or reproduce the complete application flow.

## Case coverage

Each cell is passes out of three repetitions. Cloudflare Gemma-off passed 3/3 in both languages for every row.

| Case | Local EN | Local ES |
| --- | ---: | ---: |
| Language choice | 3/3 | 3/3 |
| Phone type | 3/3 | 3/3 |
| Domestic violence boolean | 3/3 | 3/3 |
| Household income receivers | 3/3 | 3/3 |
| Nobody receives income | 3/3 | 3/3 |
| Income amount/category/period | 3/3 | 3/3 |
| Multi-turn Social Security clarification | 3/3 | 3/3 |
| Assets presence | 3/3 | 3/3 |
| Targeted income correction | 3/3 | 3/3 |
| Explicit citizenship answer | 3/3 | 3/3 |
| Missing income amount: clarification shape | 3/3 | 3/3 |
| Unrelated citizenship answer: clarification shape | 3/3 | 3/3 |
| Code-switching income | 3/3 | **0/3** |

## Text/stream review

- All 63 successful tool-required attempts returned structured tool calls without accompanying prose. No text-plus-tool responses occurred.
- The 12 expected clarification responses stayed in the requested language. Citizenship clarification repeated the question rather than inferring a negative answer.
- English missing-income clarification asked for amount and period. Spanish asked how much the caller earns per month; the automated structural check does not grade that monthly framing. Review it if weekly/yearly normalization matters to the flow. Similar monthly framing occurred in the cloud baseline.
- The three failed code-switching responses were clear Spanish clarifications, not malformed protocol or reasoning leakage.
- All 78 attempts reported `reasoning_tokens: 0`, with `chat_template_kwargs.enable_thinking=false` explicitly sent. This is consistent with no-thinking behavior, but is not independent verification of oMLX's template or internal computation.
- No bilingual human fluency assessment or end-to-end speech validation was performed.

## Re-run locally

From `intake-bot/`:

```sh
uv run python -m scripts.benchmark_local_gemma --dry-run

# Live run; choose a fresh output filename each time.
uv run python -m scripts.benchmark_local_gemma \
  --runs 3 --output logs/local_gemma_6bit_repeat.json
```

Live runs automatically load `intake-bot/.env`, preserving shell overrides:

```dotenv
OMLX_BASE_URL=http://127.0.0.1:8000/v1
OMLX_API_KEY=<local-server-key>
OMLX_MODEL=gemma-4-26b-a4b-it-6bit
```

Explicit `--base-url` and `--model` flags override those defaults. Only loopback URLs ending in `/v1` are allowed. Hosted/cloud credentials are never used; proxy environment settings and HTTP redirects are disabled for the local client. Preflight verifies that the requested model ID is listed before inference. The ID alone does not independently establish the weight revision or bit depth.

The runner reuses the existing fixture builder, request construction, streamed result assembly, exact scorer and summaries rather than maintaining a divergent copied suite. The Cloudflare runner's behavior remains unchanged; its `Variant.model_id` property is the small shared seam used by the local variant.

Output includes a full JSON report and a flushed JSONL per-attempt journal. A plan is written before inference, so interrupted runs retain configuration; only completed JSON reports have summaries/completion timestamps. Existing output/journal files are not overwritten. Dry runs do not load `.env` or contact the server.

## Method and provenance

- Main run: **2026-11-10 16:54:17–16:55:10 UTC**, approximately 54 seconds.
- Exactly **78** attempts: 13 cases × EN/ES × three repetitions. Additional diagnostic: **9** attempts, separately recorded.
- Temperature 0; 2,048-token cap; 60-second timeout; seed 42; serial seeded shuffle; no retries, no warmup. No prompt/expected-answer modifications in the main comparison.
- The saved local fixture snapshot is identical to the cloud snapshot. JSONL equals the JSON result array; all 78 language/case/repetition keys are unique; saved summaries were recomputed and matched.
- Fixture SHA-256: `14d51537d58d27a0924fc08406b037fbb976131451b791dd700410cfd0e15a79`.
- Main local JSON SHA-256: `610a59400484f267b6492ae2a08163e107fb0e42e89d260845f787622dd28186`.
- Cloud baseline JSON SHA-256: `d33a71fc3cdcb544abda02f0ee5dc81fac0d1636627d3f012cd9bebf20e2858a`.

Files, relative to `intake-bot/`:

- Runner: `scripts/benchmark_local_gemma.py`
- Main raw results: `logs/local_gemma_6bit_eval.json`
- Per-attempt journal: `logs/local_gemma_6bit_eval.jsonl`
- Separate diagnostic: `logs/local_gemma_6bit_diagnostics.json`
- Historical baseline: `logs/cloudflare_llm_eval.json` (`gemma-4:off` arm only)
- Cloud interpretation: `docs/reports/cloudflare-llm-evaluation-2026-11-07.md`

Logs are local artifacts and may not accompany a repository clone. No `.env` contents or authentication tokens were printed or included in these reports.

## What would establish stronger equivalence?

1. Preserve this code-switching case and add more first-person EN/ES/mixed-language variations, names, numbers and corrections.
2. Compare a higher-precision local checkpoint under the same oMLX template/settings before attributing differences to six-bit quantization.
3. Exercise the actual guided flow, tool dispatch and STT/TTS locally, including recovery from the extra clarification.
4. Keep hosted-model acceptance checks: a successful local run is a development aid, not proof of identical production behavior.
