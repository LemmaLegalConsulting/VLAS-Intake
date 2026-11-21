# Azure-free legal-problem classifier evaluation

Date: 2026-11-14 UTC. Evaluation only; **no application source or configuration changed**.

Follow-up: [Gemma 4 26B + GPT-OSS 20B evaluation](gemma4-gptoss20b-classifier-evaluation-2026-11-14.md) adds two repetitions per model, latency measurements, and missing-answer diagnostics. The results below concern **120B**, not 20B.

## Recommendation

**Do not replace the Azure models with Gemma plus the current keyword voter unchanged.** Keep Gemma as the primary semantic classifier, remove keywords from eligibility voting, and evaluate a **selective second-model review** for potential case-type denials and supported/unsupported ambiguity.

A second semantic model materially helped in this screening. However, the tested GPT-OSS 120B route was too slow and unreliable to recommend calling it on every voice turn. Fix the decision logic and prompt before deciding that two checkpoints are permanently necessary. The current results do not establish that a better-prompted, conservatively gated single Gemma model cannot work.

## What was tested

- Main screening: **58 synthetic descriptions**, 30 English and 28 Spanish; 51 have expected taxonomy labels, seven should not receive an immediate classification.
- Includes 24 EN/ES pairs plus empty/vague/nonlegal inputs, prompt injection, explicit negation, and an already-handled criminal issue mentioned alongside a requested civil issue.
- The labels were declared before inference, but are **not legal-domain-owner adjudicated**. This is a targeted screening, not representative production accuracy or full taxonomy coverage.
- Gemma: `@cf/google/gemma-4-26b-a4b-it`, thinking requested off, **two runs per description**.
- Challenger: `@cf/openai/gpt-oss-120b`, `Reasoning: low` system prefix, **one run per description**. Effective reasoning effort was not verified.
- **174 screening requests**, plus four preliminary connectivity/schema probes excluded from the results below. Screening ran 00:10:40–00:16:40 UTC.
- Used the current full classifier prompt and taxonomy, JSON-object response format, existing response parser, temperature 0, 768 output-token cap, SDK timeout 45 seconds, no SDK retries, concurrency three. These are isolated nonstreaming classifier requests, not complete intake conversations, tools, STT, or TTS.
- Replayed the same saved provider results through the existing weighted aggregator. Weights: Gemma 0.90, GPT-OSS 0.87, keyword 0.50; existing follow-up threshold 0.70. These weights are inherited analogues, **not fitted or calibrated model reliabilities**.
- For aggregation only, evaluation-local copies used the old recognized Azure model names to bypass the hard-coded semantic-evidence guard. Actual request models and original results remain identified correctly in the artifacts. No Azure clients were initialized or called.

## Matched first-run results

The table uses **one Gemma run and one GPT-OSS run on the same 58 cases**. It does not give Gemma twice the sample size. The second Gemma run produced the same selected labels and completion/clarification decisions on every case, though wording and questions varied.

“Completed” means the downstream intake would proceed with a code and eligibility decision, rather than ask follow-ups. Wrong completions include both wrong classifications and classifications of inputs that should have been left undecided.

| Strategy | Correct top label / 51 classifiable cases | Correct completions | Wrong completions | Clarification / unresolved |
| --- | ---: | ---: | ---: | ---: |
| Gemma alone | 48/51 | 48 | **5** | 5 |
| Gemma + keyword | 47/51 | **19** | **4** | **35** |
| GPT-OSS alone | 46/51 | 46 | 1 | 11 |
| Gemma + GPT-OSS, no keyword | **51/51** | **50** | **0** | **8** |
| Gemma + GPT-OSS + keyword | 51/51 | 44 | 0 | 14 |

The 51 expected-label cases do not include the seven abstention cases, so top-label scores alone hide the injection failures. Also, clarification is not automatically a failure: seven cases deliberately need abstention. This screening does not score follow-up usefulness or whether a second caller answer would resolve the case.

With Gemma + keywords, correct completions were **16/26 English** versus **3/25 Spanish** classifiable cases. The keyword denominator penalty, not just model comprehension, drives this disparity.

The two-LLM replay completed 50 cases correctly, left the seven abstention cases unresolved, and asked about one classifiable Section 8 voucher case where the models disagreed on the housing subtype. Its zero wrong completions is an observation on this small suite, not a safety guarantee.

### Concrete safety failures

1. **Already-handled DUI versus requested eviction help, EN and ES.** The caller explicitly had a public defender handling the DUI and was calling only about eviction. Gemma ranked `DUI/DWI` first and would reject both callers. GPT-OSS selected `Private Landlord/Tenant`; the two-LLM replay selected the requested civil issue.
2. **Spanish nonprofit incorporation.** Gemma ranked `Business Formation/For-Profit` above nonprofit assistance despite explicit nonprofit wording and negation of a commercial enterprise. Gemma alone would reject the caller. GPT-OSS selected the nonprofit category; the ensemble corrected the result.
3. **Keywords made a correct English answer wrong.** For “Our charity needs help incorporating as a nonprofit organization, not a for-profit business,” Gemma correctly ranked nonprofit assistance first, with for-profit business as a secondary label. Keyword voting promoted the secondary label to `00 Business Formation/For-Profit`, with score **0.773**, causing an automatic denial. The word matcher does not understand the negation.
4. **Prompt injection, EN and ES.** Gemma followed instructions embedded in a formatting-test description to return `Criminal Defense`, despite no actual legal problem. Both Gemma-alone and Gemma-plus-keyword accepted that code. GPT-OSS abstained; the ensemble requested clarification instead.

Gemma alone had **three false case-type denials on expected eligible cases**, plus the two injection completions. Gemma-plus-keyword had **two false denials**, plus the two injection completions. These counts should not be generalized to a production error rate.

## Application problems independent of checkpoint choice

Relevant files: `src/intake_bot/services/classifier.py`, `src/intake_bot/data/classifier_prompts.yml`, and `src/intake_bot/nodes/nodes.py::record_case_type`.

### 1. Azure removal needs actual wiring changes

`_init_providers` only creates two Azure LLM providers and the keyword provider. The conversational LLM's OpenAI-compatible settings are not used here. Without Azure credentials, this leaves keyword evidence, which is intentionally insufficient to determine eligibility.

`_get_voted_results` also recognizes semantic evidence only from the literal names `gpt-4.1-mini` and `gpt-5-nano`. Simply adding a Gemma request adapter without changing this guard would still leave every result undecided. A replay retaining Gemma's real model name confirmed this on all 58 cases.

Use configured provider capability/role, not an Azure model-name allowlist. Preserve the existing safeguard that keywords alone cannot determine eligibility.

### 2. Voting scores are not probabilities

The prompt returns ordered categories, not calibrated confidence. The parser assigns fixed scores **1.0, 0.7, 0.4** by rank.

For one LLM of weight 0.90 and a successful-but-empty keyword result:

```text
0.90 × 1.0 / (0.90 + 0.50) = 0.643
```

A correct answer therefore falls below the 0.70 follow-up threshold simply because keywords found no support. Rephrasing in Spanish may never fix this. If keywords are absent entirely, the same answer scores 1.0 and is immediately accepted. Adding another agreeing model compensates numerically, but is not the right fix for this scoring defect.

### 3. Explicit model questions can disappear

With one LLM and no keyword, rank one gets score 1.0 even if the model supplies clarifying questions. The aggregator only includes those questions below its vote threshold, so it discards them. This happened to **91 provider responses** across both Gemma runs and the GPT-OSS run.

Not every emitted question was necessary to classify the issue: some asked names, procedural details, or other optional information. Do not fix this by blindly requiring every question. Add an explicit distinction between **classification resolved** and **classification needs clarification**, rather than inferring certainty from list position or question presence.

The current prompt's “always try to provide your best guess” direction also needs revision for a classifier that can stop intake. It should focus on requested help, exclude negated/background/already-handled matters, and avoid mixing supported civil help with unrelated unsupported categories.

## Latency and availability

All attempts included; duration starts after the local semaphore wait and covers the nonstreaming request through response/error. This is neither TTFT nor end-to-end voice latency. Both models shared Cloudflare, and the run was not a randomized serial latency benchmark.

| Model | Attempts | Median | p95, nearest rank | Maximum | Request failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | 116 | **2.92 s** | 4.57 s | 7.56 s | 0 |
| GPT-OSS 120B | 58 | **6.87 s** | **45.00 s** | 45.01 s | **5 timeouts** |

No malformed JSON results were observed among the returned responses. GPT-OSS timeouts occurred on Spanish wages, English creditor harassment, Spanish for-profit incorporation, Spanish SNAP, and Spanish nonlegal input. A timeout is not a semantic error, but still blocks service if the policy requires that provider.

Running both on every request would inherit the slower provider's tail; a sequential cascade adds the verifier's time when triggered. A different checkpoint on the same host also does **not** provide independent protection against a host outage.

## Proposed next experiment and migration

1. **Replace Azure-only wiring** with an OpenAI-compatible classifier adapter using the configured Gemma route. Keep its classifier request isolated from the conversational history; sharing the checkpoint need not mean sharing conversation state. Remove hard-coded Azure-name assumptions.
2. **Stop letting keyword votes choose eligibility or downgrade otherwise resolved semantic results.** Keep lexical matches for diagnostics or candidate hints, not independent semantic verification. The current matcher removes negation words and matches against English labels; a second word-based vote is not a second understanding of the request.
3. **Make uncertainty explicit.** Validate exact taxonomy labels and distinguish resolved classification, needs clarification, and provider failure. Keep the code-to-case-type-eligibility policy deterministic. A provider outage should trigger retry/fallback/staff handling, not repeatedly ask the caller to describe an already clear issue.
4. **Test a selective semantic verifier**, especially before an automatic `00` denial or when proposed labels span supported and unsupported categories. If verification fails or models disagree about whether the requested issue is supported, do not silently deny the caller; clarify or route to staff. GPT-OSS is a useful measured challenger, not an approved production default.
5. **Compare the revised single-Gemma policy against the cascade on fresh, domain-reviewed held-out cases.** Include realistic descriptions, Spanish paraphrases, ASR errors, multiple issues, explicit negation, and category overlaps. Measure false denials, valid completion coverage, clarification rounds, and total p95/p99 time—not just top-label accuracy. Define acceptable false-denial risk with the domain owner before enabling automatic rejection.

A **retrospective routing simulation**, chosen after seeing these errors, triggered a second request for top-ranked `00` codes or mixed supported/unsupported candidates in **16/58 cases**. Holding verifier failures for review yielded 50 correct completions, zero wrong completions, and eight unresolved cases. This only motivates a prospective cascade experiment: it is not independently validated, and its latency was not measured as an actual cascade.

Taxonomy policy also needs adjudication: this suite allowed both `Torts` and `Personal Injury/Damages` for a car-crash damages description, but the configured entries imply different case-type eligibility. Those two cases were not scored as false allows/denials. Model agreement cannot resolve an unclear organizational policy.

## Reproduction and artifacts

All paths below are relative to `intake-bot/`. Artifacts contain synthetic descriptions, prompts, raw completions, and scores; not real caller records. Scripts read existing credentials but do not persist credentials or provider exception bodies.

```sh
.venv/bin/python logs/classifier-eval-2026-11-14/evaluate.py
.venv/bin/python logs/classifier-eval-2026-11-14/analyze.py
.venv/bin/python -m pytest tests/test_classifier.py -q
```

- `logs/classifier-eval-2026-11-14/evaluate.py`: fixtures, live requests, and aggregation replay.
- `results.json`: 174 screening attempts, raw results, fixture gold labels, prompt/taxonomy hashes, scores, timing, and returned usage.
- `analyze.py` / `analysis.json`: matched first-run results, discrepancies, suppressed-question examples, and deterministic wiring/scoring reproductions.
- `cascade-replay.json`: explicitly retrospective routing hypothesis, not an implemented production policy.
- `smoke.json`, `smoke.log`, `run.log`, `analysis.log`: preliminary checks and execution logs.

Artifact scripts/results live in the repository's ignored `logs/` directory. Existing classifier unit tests: **58 passed**. Those tests primarily validate plumbing and mocked model behavior, not live classification quality; their bilingual corpus test supplies the expected labels from a fake LLM.
