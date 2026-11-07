# Cloudflare multi-model EN/ES evaluations

Run from the `intake-bot/` root. This standalone benchmark does **not** change the bot, production prompts, or language routing. All cases use synthetic caller data. The existing local-model benchmark is unchanged.

## Matrix

| CLI model alias | Exact Cloudflare model | Thinking settings | Languages |
| --- | --- | --- | --- |
| `gpt-oss-20b` | `@cf/openai/gpt-oss-20b` | `low`, `medium`, `high` | EN, ES |
| `gpt-oss-120b` | `@cf/openai/gpt-oss-120b` | `low`, `medium`, `high` | EN, ES |
| `gemma-4` | `@cf/google/gemma-4-26b-a4b-it` | `off`, `on` | EN, ES |
| `phonellm` | `@cf/daily-co/phonellm-mini-alpha-2` | `off`, optionally `on` | EN only |

- **Quick (default):** both GPT-OSS models at low, Gemma off, PhoneLLM off. 4 variants, **273 requests** at 3 repetitions.
- **Full:** both GPT-OSS models at low/medium/high, Gemma off/on, PhoneLLM off. 9 variants, **663 requests** at 3 repetitions.
- PhoneLLM Spanish is explicitly skipped, never scored as a failure. PhoneLLM on is an opt-in diagnostic arm, not part of the standard sweep.
- `--thinking MODEL=LEVEL[,LEVEL]` **replaces** the selected model's profile settings. Invalid combinations (e.g. GPT-OSS off or Gemma low) fail before inference. Each model may have one override.

## Thinking controls: requested versus verified

**No live inference has been performed as part of setting up this harness.** Reports preserve each variant's requested setting, wire transport and verification status. Acceptance of an HTTP request alone does not prove that a provider honored a thinking setting.

- **Gemma / PhoneLLM:** send `chat_template_kwargs: {"enable_thinking": false/true}` in the request body. Both Cloudflare streaming schemas explicitly expose this field. This is documented, not live-tested here.
- **GPT-OSS (default):** prefix the system message with `Reasoning: low`, `Reasoning: medium`, or `Reasoning: high`, as documented by the model owner. Cloudflare's fetched streaming schema does **not** document the effort mapping, so reports mark it **`owner_documented_cf_mapping_unverified`**. This must not be described as a verified effective CF setting.
- **GPT-OSS alternative:** `--gpt-effort-transport reasoning_effort` sends the OpenAI-style `reasoning_effort` field instead, without the system prefix. Its Cloudflare support is also **unverified** and clearly labeled. Do a separate pilot before relying on it; errors remain failures, with no silent fallback to a different transport or level.
- Low is **not off** for GPT-OSS. Never send Gemma/PhoneLLM's boolean thinking toggle to GPT-OSS.

Before a serious sweep, pilot the transport with low versus high under an adequate token budget; inspect provider evidence, token usage (including reasoning tokens when returned), truncation and raw responses. Timing differences alone are not proof of enforcement. If the provider cannot confirm the effective setting, present results as **requested-effort arms**, not a calibrated reasoning-level comparison. Use separate output files when testing transports.

Sources checked during implementation:

- [GPT-OSS owner: reasoning levels](https://huggingface.co/openai/gpt-oss-120b#reasoning-levels)
- [Cloudflare GPT-OSS 120B streaming schema](https://developers.cloudflare.com/workers-ai/models/gpt-oss-120b/streaming-input.json)
- [Cloudflare Gemma streaming schema](https://developers.cloudflare.com/workers-ai/models/gemma-4-26b-a4b-it/streaming-input.json)
- [Cloudflare PhoneLLM streaming schema](https://developers.cloudflare.com/workers-ai/models/phonellm-mini-alpha-2/streaming-input.json)
- [Cloudflare OpenAI-compatible endpoint](https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/)

## Run

Preview the full plan, including request count and thinking controls, **without credentials or inference**:

```sh
uv run python -m scripts.benchmark_cloudflare_llm --profile full --dry-run
```

The benchmark automatically loads `intake-bot/.env` for live runs, without overriding existing shell variables. Dry runs do not read it. Set these in that file (never put a token in CLI arguments):

```dotenv
CLOUDFLARE_ACCOUNT_ID=<account-id>
CLOUDFLARE_API_TOKEN=<workers-ai-token>
```

The token may alternatively come from `CLOUDFLARE_AUTH_TOKEN` or `OPENAI_COMPATIBLE_API_KEY`, in that order. There is no fallback to a local oMLX key. Use a token authorized for Workers AI inference on the selected account.

Small quick-profile pilot, **91 paid inference requests**:

```sh
uv run python -m scripts.benchmark_cloudflare_llm \
  --runs 1 --output logs/cf-pilot.json
```

Full thinking sweep, **663 requests**:

```sh
uv run python -m scripts.benchmark_cloudflare_llm \
  --profile full --runs 3 --max-tokens 2048 \
  --output logs/cf-full.json
```

Custom comparisons (model IDs are selected via aliases above):

```sh
uv run python -m scripts.benchmark_cloudflare_llm \
  --model gpt-oss-120b --model gemma-4 --model phonellm \
  --thinking gpt-oss-120b=low,high --thinking gemma-4=off,on \
  --runs 5 --english-weight 0.7 --output logs/cf-custom.json
```

Use `--languages en` or `--languages es` to narrow a run. An ES-only run produces no shared/split routing comparison because it has no measured EN arm. `--timeout 60` bounds each attempt, including stream consumption. The output cap defaults to **2,048** tokens across all arms, rather than the old benchmark's 256; reasoning can consume this budget. Increase it consistently if you see `finish_reason: length`. Failed/truncated responses are never treated as fast successes. Only terminal `stop`/`tool_calls` responses can pass; missing finish reasons and content-filtered streams fail even if partial output looks correct.

## What is measured

Thirteen matched cases per language in [`scripts/cloudflare_eval_cases.py`](../scripts/cloudflare_eval_cases.py): language choice, phone type, domestic violence, household income receivers/no income, income numbers/periods, multi-turn Social Security clarification, assets, targeted income correction, citizenship, missing-income clarification, unrelated citizenship answers, and code-switching. Tools retain canonical English keys/enums in both languages; Spanish conversation turns are translated. Every case includes a distractor tool so wrong-step selection is observable.

These are bounded schemas inspired by intake tools, **not a replay of the complete current application schemas or guided prompts**. Fixed English system instructions identify the caller's language equally for both suites; prompt localization/tuning is a separate experiment.

- **Tool argument accuracy:** correct single tool, exact typed argument values, no extra keys. Receiver order is ignored. A wrong number, inverted boolean or malformed JSON fails, even if all required keys exist.
- **Clarification shape:** no tool and nonempty text on two incomplete/unrelated-answer cases. This is deliberately only a structural check. **Correct clarification, EN/ES language adherence, fluency, pronunciation and conversational naturalness need human review.** A structural pass alone is not evidence of usable Spanish.
- **TTFT:** client-observed first nonempty content or tool function-name/argument delta. Role-only events, call IDs and separate reasoning fields do not count. `first_text_ms` excludes tools. Inline reasoning in content would count as text; inspect responses before calling this speakable latency. No audio is synthesized.
- **Total:** generation/stream completion, not tool execution or a complete spoken turn. Includes network and queueing.
- **Summary:** per variant/language pass rate, exact tool accuracy, API errors, truncations, unsuccessful terminations, >5-second attempts, valid-response p50/p95 TTFT and total, and valid-response mean total. Error/truncation counts use **all attempts**; latency percentiles use **passed attempts only**.

Requests run serially in seeded shuffled order (`--seed 42`), temperature 0, retries disabled, with identical caps and timeout. This reduces ordering bias and prevents hidden retries from masking tail latency; it is not a load test, and provider determinism/cache behavior is not guaranteed. Three repetitions are a pilot, not a reliable p95 estimate. Repeat at different times and use more samples before deciding.

## Reports and shared-versus-separate models

`--output logs/cf-full.json` writes:

- `cf-full.json`: fixture snapshot/hash, configuration, requested thinking controls, explicit skips, every raw result, per-language summary and `routing_comparison`.
- `cf-full.jsonl`: flushed per-attempt journal, retained if interrupted. Existing outputs are rejected to avoid mixing experiments. Choose a new `.json` output path for every run. Interrupted journals are diagnostic data, not complete policy comparisons; automatic resume is not implemented.

Raw results include request hash, sequence/repetition, text, assembled tool arguments, expected values, finish reason, returned usage and timings. Provider errors retain class/status, not potentially sensitive exception bodies. No API keys are serialized. Keep any future real caller fixtures/results private; the shipped fixtures are synthetic.

`routing_comparison` enumerates every matched EN/ES pair:

- **`shared_model`:** same model checkpoint for EN and ES; thinking level may differ by language.
- **`separate_models`:** distinct checkpoints, including PhoneLLM EN plus each Spanish candidate.

It reports per-language pass rates and p95 total, plus traffic-weighted pass rate and valid mean total (`--english-weight`, default 0.5). This is not combined p95, and success-conditioned means can be misleading when failure rates differ. No automatic winner or production routing change is made.

Decision procedure:

1. Reject arms with unresolved API compatibility, excessive truncation, unacceptable exact-tool accuracy or poor human-reviewed Spanish. Do not pool EN/ES scores to hide a weak language.
2. Set your voice-latency and quality thresholds; compare each language's tail latency, not just weighted means.
3. Compare the best qualifying shared-checkpoint policy against PhoneLLM-EN + best qualifying ES and other split pairs. Require a meaningful quality/latency benefit before paying the complexity cost of separate models.
4. Validate finalists in the actual bilingual guided flow with STT/TTS and tool round trips. This benchmark cannot establish end-to-end call quality or whether existing prompts/routing are localized correctly.

Offline tests:

```sh
uv run pytest -q tests/test_benchmark_cloudflare_llm.py
```
