# Clef Flash for Pipecat intake decisions

Researched 2026-11-07. Primary official sources only; public documentation/source inspection, **no authenticated or paid inference calls**. Scope: external capabilities, not a review or implementation of this bot's routing logic.

## Bottom line

**A plausible bounded-decision sidecar, not a replacement for the speaking LLM or a general extractor.** Cloudflare's native API accepts state plus typed questions and returns named choices/probabilities, not generated dialogue or arbitrary tool arguments. Pipecat already provides an async Clef classifier. Keeping the speaker on Cloudflare PhoneLLM (or another provider) is architecturally independent. Sharing a provider does **not** establish co-location, zero network overhead, or lower end-to-end latency. [1–4, 7–9]

Fast, schema-valid output is not evidence of correct intake actions. Cloudflare reports Clef Flash **38.8 ms median / 122.4 ms p95** in its internal Decision Index run, but also **65.6% When2Call MCQ accuracy** and **66.8% CLINC150+OOS macro-F1**. These are vendor benchmarks, not Spanish intake or telephone measurements. [4–5]

## Verified interface and limits

“Verified” below means confirmed in the published interface/source, not exercised against hosted inference.

| Item | Published contract / finding |
| --- | --- |
| Model | `@cf/cloudflare/clef-flash`; body selector `"model": "clef-flash"`. Model card describes a 9B Qwen3.5-9B-derived decision model. [1, 4] |
| Endpoint | Native `POST https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/cloudflare/clef-flash`, bearer Workers AI token. Worker alternative: `env.AI.run("@cf/cloudflare/clef-flash", body)`. [1] |
| Input | Required `model`, `state`, `questions`. State can be text or structured object/array. Questions are keyed by caller-defined IDs, **1–64 per request**. [2] |
| Choice | `type: "choice"`, `instructions`, `criteria` mapping option IDs to descriptions; **2–255 options**. Returns `{type: "choice", choice: string, probabilities: {option_id: number}, confidence: number}`. `choice` is the highest-probability option; distribution is documented to sum to 1. [2–3] |
| Yes/no | `type: "noul"`, `instructions`, optional descriptions under `criteria.true` / `.false`. Returns **an object** `{type: "noul", noul: number}`; `noul` is probability of yes in [0,1], not an independent confidence or Boolean. [2–3] |
| Score | `type: "score"`, `instructions`, ordered `criteria` array, **2–10 levels**, lowest first, indexed from 0. Returns `{type: "score", score: number, legend: {"0": description, ...}, probabilities: {"0": number, ...}, confidence: number}`. Score is a probability-weighted level, can be fractional; it is **not** probability of correctness. [2–3] |
| Response | Model payload is `{model, answers: {question_id: typed_answer}, usage: {input_tokens, output_tokens}}`. REST wraps this in Cloudflare's `result` envelope; Pipecat explicitly unwraps it. Worker binding example returns the payload directly. [1, 3, 9] |
| Context/truncation | Hosted model page: **24,576 tokens**, shared by state, questions and media. Media/questions exceeding the window cause failure; otherwise **text state is truncated to the remaining space**. Do not treat 24,576 as a transcript-only budget. Hosted truncation direction is unspecified. Released local encoder retains the state prefix (`state_ids[:budget]`) and defaults to 16,384 total tokens—local defaults are not the hosted contract. [1–2, 6] |
| Media | Hosted schema exposes optional embedded PNG/JPEG/WebP images (max 4); not needed for text intake. Although model card/overview mention video, this hosted request schema does not expose a video field. [1–2, 4] |

Caveat: some constraints, including Choice's 2–255 range, appear in schema **descriptions** rather than machine-enforced JSON Schema bounds. Schema validation alone is not a complete server-behavior test. [2]

### Concrete documented request (not executed)

This is the Cloudflare model-page example reduced to its Choice question, with an explicit JSON content-type header. No inference output is invented here. [1–2]

```bash
curl "https://api.cloudflare.com/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID/ai/run/@cf/cloudflare/clef-flash" \
  -H "Authorization: Bearer $CLOUDFLARE_AUTH_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "clef-flash",
    "state": "Checkout has been failing for every customer for the last hour.",
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this request?",
        "criteria": {
          "billing": "Payments, invoices, and refunds",
          "technical": "Outages, errors, and configuration",
          "sales": "Plans and upgrades"
        }
      }
    }
  }'
```

## Confidence, calibration, and extraction: important qualifications

**Verified source facts:** The hosted output schema defines `confidence` only as “How certain the model is, derived from the probabilities.” It does not publish an exact formula. Cloudflare's released `systemone_answer()` instead makes Choice confidence the selected probability and Score confidence the maximum level probability (rounded to four decimals). It computes Score as `sum(index * probability)`; Noul returns probability of true. [3, 6]

**Do not transfer Jev thresholds blindly:** TypeSafe documents Choice confidence as `(p_max - 1/n) / (1 - 1/n)` and a distance-based formula for Score. Those are **not** the formulas in Cloudflare's released implementation. Jev/System One API compatibility establishes a similar request/response shape, not identical uncertainty semantics or accuracy. Hosted Clef's exact confidence formula remains untested here. [4, 6, 12]

**Vendor calibration claim:** Cloudflare says it trains with Brier loss “to refine probability calibration,” plus reinforcement learning for calibrated decisions. This is not an application-specific calibration guarantee. Softmax probabilities and a high confidence value alone do not establish that a 0.9 score is correct 90% of the time on Spanish, ASR-corrupted intake turns. No such validation was found in the reviewed owner sources. [4–6]

**Extraction limit:** There is no free-form string/number extraction primitive in the hosted schema: Choice selects a supplied option, Score rates a supplied rubric, Noul evaluates a statement. The released model scores allowed options, without free-form text generation. For arbitrary names, addresses, dates or narratives, an application would need candidate generation/normalization in code or a generative extractor; Clef can choose/check supplied candidates but cannot return an unlisted exact span through these primitives. This is an interface-derived assessment, not a proposed code change. [2–4]

**Abstention:** A Choice always picks an available option; no automatic refusal/null answer is documented. Supply an explicit clarification/none option or separate Noul suitability check and enforce an uncertainty policy in code. TypeSafe itself warns that “none of the above” can work poorly and documents companion Noul screening; that is an architecture pattern, not proof of Clef behavior. [2–3, 13]

## Async Python / Pipecat integration

**Verified:** Pipecat v1.15.0 includes `pipecat.classifiers.cloudflare.clef.classifier.ClefClassifier`; docs install via `pipecat-ai[cloudflare]`. Explicitly set `model="clef-flash"` because the default is **`clef`**, not Flash. Its `ask()` / `choice()` / `yes_no()` / `score()` APIs are awaitable; mixed questions share one state/request. The v1.15 adapter converts `ChoiceQuestion.options` to native `criteria` and maps native answers to typed results. [7–9]

Illustrative integration shape, not executed:

```python
from pipecat.classifiers.base_classifier import ChoiceQuestion
from pipecat.classifiers.cloudflare.clef.classifier import ClefClassifier

classifier = ClefClassifier(
    account_id=account_id,
    api_key=api_token,
    model="clef-flash",
)
try:
    answers = await classifier.choice(
        state,
        {
            "team": ChoiceQuestion(
                instructions="Which team should handle this request?",
                options={"billing": "Payments", "technical": "Outages"},
            ),
        },
    )
    decision = answers["team"]  # choice, probabilities, confidence
finally:
    await classifier.cleanup()
```

The inspected `ClefClient` uses `httpx.AsyncClient`, HTTP/2 and a persistent connection pool; `connect()` prewarms via model-schema GET, `close()` releases resources. Default timeout is **10 seconds**, with up to **3 retries on HTTP 429** and backoff; these defaults do not constitute a voice-turn latency budget. Classifiers can share a client; shared-client lifetime is caller-owned. Component-managed setup can prewarm it; handle timeout/error/fallback and stale-turn cancellation at the application boundary rather than assuming awaitable I/O makes the whole pipeline latency-safe. [7, 9]

**OpenAI compatibility distinction:** Cloudflare's general OpenAI endpoints document Chat Completions and embeddings (Responses only for GPT-OSS), but do not establish that Clef accepts `messages`, returns chat chunks/tool calls, or supports `OpenAILLMService` as a drop-in speaker. Clef's owner documents the native run endpoint and Jev/System One typed payload instead. Use that interface/adapter; OpenAI Chat Completions support for this model is **not verified**. No streaming decision contract was found. [1–4, 10]

## Vendor performance/price claims versus unknowns

- **Published price:** **$0.038 per million input tokens**, no output-token charge. Questions and state both consume input context; media is converted to input tokens too. At that listed rate a 1,000-input-token decision is $0.000038, excluding any other service costs. Pricing page also lists 3,455 neurons/M input tokens; free allocation/paid-plan rules still apply. [1, 11]
- **Owner measurements, not independently reproduced:** Cloudflare's internal Decision Index 0.2.1 reports median/p95 **38.8/122.4 ms** and the task-quality figures above. Its launch blog describes measurements across 43 eval benchmarks, not a defined p95 SLA for this deployment. Geography, traffic, payload, concurrency and network conditions for the intake bot were not established. [4–5]
- **Accuracy tradeoff:** Same model card reports stronger performance on some tasks and weaker on others; e.g. Clef Flash When2Call 65.6% versus Jev 81.0%, CLINC150+OOS 66.8% versus larger Clef 97.4%. Do not infer a universal advantage from overall speed or typed output. [4]
- **Multilingual unknown:** No Clef Flash Spanish/code-switching/telephone-ASR quality or calibration results were found in these sources. A multilingual backbone is not evidence of preserved routing accuracy after post-training. Evaluate representative Spanish/English mixed turns, negation, correction, ambiguous/out-of-scope requests, and action-vs-mention distinctions before deciding thresholds. [4–5]
- **Context caveat:** The launch blog's larger-Clef “64k” wording is not Flash's hosted context contract; use Flash's **24,576** model page. Adding questions is not free of input-token/context cost, and no fixed-latency guarantee follows from parallel option scoring. [1–2, 5]

## Privacy: Workers AI is not Jev hosting

**Cloudflare's published policy commitment (not a security audit):** Model page marks ZDR **Yes**. Workers AI data-usage policy states that, for standard stateless inference, it does not retain input/output Customer Content after it is no longer needed to process the request and deliver the response, and does not use that content to train AI models. [1, 14]

**Material exceptions/boundaries:** Operational metadata (model/account IDs, timings, sizes, usage, request source/status) may be retained, excluding Customer Content under that section. Storage you direct, AI Gateway logging/caching, application logs, uploads/batch/stateful features have their own retention lifecycles; safety/security/legal obligations may also require content analysis/retention. Third-party providers connected through AI Gateway have separate terms. Thus “ZDR” is not “nothing is logged anywhere” or an unconditional zero-retention promise for the entire bot. Python `async` I/O is not itself the policy's stateful/batch inference feature. [14]

**Jev contrast only:** TypeSafe's legal docs say enterprise ZDR is offered by arrangement; do not assume it is the default for its hosted Jev service. Those terms neither weaken nor replace Workers AI's applicable policy when using hosted Clef. No claim is made here about regulatory suitability, regional processing guarantees, or the bot's separate STT/TTS/transcript logs. [15]

## Intake-bot code assessment

Parent review of the current working tree (including existing uncommitted work); no runtime code changed:

- [`PhoneLLMService._deterministic_function_requests()`](../../src/intake_bot/bot.py) already handles many bounded choices and some open-value extraction without inference. `_process_context()` dispatches through `run_function_calls()` and only invokes the conversational model for unresolved cases. `_opening_prompt()` also avoids model inference for many next-step questions. This behavior applies to the OpenAI-compatible speaker path, not the separate Azure conversational adapter.
- [`nodes/nodes.py`](../../src/intake_bot/nodes/nodes.py) owns stateful handlers and transitions; [`nodes/validator.py`](../../src/intake_bot/nodes/validator.py) owns validation. Preserve these as the authority rather than letting a decision model jump directly between nodes. The [`people.py`](../../src/intake_bot/people.py) registry supplies stable per-call identities that can become bounded selection options.
- Recommended first seam: after deterministic handling fails, before the existing model fallback in `_process_context()`. Only enable Clef for selected supported questions. Return an allowed proposed action or abstention, then use existing function dispatch. Initially run in shadow mode against human-labelled expected behavior; current rules are a comparator, not ground truth.
- Confirmed by reading the installed package: **the current environment already contains `ClefClassifier` and `ClefClient`** under `pipecat.classifiers.cloudflare.clef`. Reuse them rather than writing a custom HTTP client. Explicitly select `model="clef-flash"`; set voice-appropriate total deadlines and retry policy. Declare the documented Cloudflare extra when integrating rather than relying on incidental installed dependencies.
- The existing [`testing/text_pipeline.py`](../../src/intake_bot/testing/text_pipeline.py) harness exercises real flow dispatch and transitions without speech/network dependencies. Relevant suites passed: 173 tests across text pipeline, guided income, telemetry and turn strategies; 180 across classifier, validator and node utilities (**353 total**). No live Clef or audio latency tests were performed.
- Existing `turn_latency` is measured from user-turn **start** to assistant-turn **stop** (`run_bot()`), not end-of-speech to first audible output. Add the latter plus decision/extraction/tool durations, warm/cold latency, fallback rates and action correctness before comparing with Discord numbers.

Estimated effort for one engineer familiar with this code: **2–4 engineering days** for a narrow client-wiring/shadow experiment; **1–2 weeks** for a bounded integration with labelled evaluation, lifecycle/cancellation, fallbacks and telemetry; **2–4+ weeks** for a full tool-free-speaker/separate-extractor architecture. These are scope estimates, not measured delivery commitments; vendor/privacy review and dataset preparation can extend them.

**Recommendation:** keep the current zero-inference fast paths; trial Clef on selected unresolved decisions. Do not add a mandatory remote call to already-resolved turns. Do not initially race unrestricted speech against state-changing decisions, replace the multi-provider legal classifier, or cache caller-specific argument values across calls. Missing facts require clarification, not model invention. English, Spanish, corrections, negation and action-versus-mention need separate evaluation.

## Remaining acceptance work (not performed)

Use a human-labelled intake replay set to measure action correctness, out-of-scope/clarification behavior, per-question calibration and destructive-action false positives. Separately measure warm/cold end-to-end latency, p95/p99, 429/error behavior and stale-turn handling using the actual host/network. Inspect truncation exposure and logging/Gateway settings before sending sensitive intake data. None of those results follows from this documentation research.

## Primary sources

1. Cloudflare [Clef Flash model page](https://developers.cloudflare.com/workers-ai/models/clef-flash/): model ID, native examples, price, context, ZDR flag, truncation.
2. Cloudflare [hosted input schema](https://developers.cloudflare.com/workers-ai/models/clef-flash/schema-input.json).
3. Cloudflare [hosted output schema](https://developers.cloudflare.com/workers-ai/models/clef-flash/schema-output.json).
4. Cloudflare [official model card](https://huggingface.co/Cloudflare/clef-flash/blob/fb4417d31c1d0f9e7e77f1141b40aaede7491e00/README.md): architecture, internal Decision Index results, local serving, API compatibility.
5. Cloudflare [Clef announcement](https://blog.cloudflare.com/clef-decision-models/): benchmark claims, training/calibration description, deployment claims.
6. Cloudflare [released model implementation](https://huggingface.co/Cloudflare/clef-flash/blob/fb4417d31c1d0f9e7e77f1141b40aaede7491e00/joint_schema_model.py), particularly `encode_record()` and `systemone_answer()`; fetched main source matched this pinned revision.
7. Pipecat [ClefClassifier docs](https://docs.pipecat.ai/api-reference/server/classifiers/clef.md) and [classifier overview](https://docs.pipecat.ai/api-reference/server/classifiers/overview.md).
8. Pipecat [v1.15.0 Clef classifier source](https://github.com/pipecat-ai/pipecat/blob/v1.15.0/src/pipecat/classifiers/cloudflare/clef/classifier.py): native question/result mapping and lifecycle.
9. Pipecat [pinned ClefClient source](https://github.com/pipecat-ai/pipecat/blob/f1e0b182f327dae9fc9686cafd12f5fe814bfaf6/src/pipecat/classifiers/cloudflare/clef/client.py): async HTTP, envelope, retries, connection setup.
10. Cloudflare [OpenAI-compatible endpoints](https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/).
11. Cloudflare [Workers AI pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/).
12. TypeSafe [confidence definitions/formulas](https://docs.typesafe.ai/confidence).
13. TypeSafe [Choice/abstention advice](https://docs.typesafe.ai/primitives/choice) and [companion Noul pattern](https://docs.typesafe.ai/patterns/companion-noul).
14. Cloudflare [Workers AI data usage](https://developers.cloudflare.com/workers-ai/platform/data-usage/): apply the policy exceptions, not just the launch-blog shorthand.
15. TypeSafe [legal/ZDR summary](https://docs.typesafe.ai/legal).
