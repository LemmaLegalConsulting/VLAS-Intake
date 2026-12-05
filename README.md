# VLAS Intake Bot

Virginia Legal Aid Society (VLAS) LawLine telephone intake bot built on Pipecat 1.18+.

This project has two local entrypoints:

- `bot.py` for Daily and Pipecat Cloud runtime flows
- `server.py` for local WebSocket testing (not copied into the Docker image)

The production telephony path uses Daily PSTN dial-in. Local WebSocket testing does not use Twilio.

## Production Stack

- **Main conversational LLM:** AWS Bedrock Mantle OpenAI-compatible Chat Completions (`https://bedrock-mantle.<AWS_REGION>.api.aws/openai/v1`), model `google.gemma-4-26b-a4b` (`BEDROCK_LLM_MODEL`), configurable service tier (`BEDROCK_SERVICE_TIER`, default `default`) and project (`BEDROCK_PROJECT_ID`, default `default`), authenticated via `AWS_BEARER_TOKEN_BEDROCK`.
- **Conversation architecture:** Model-owned `AllLLMService` with compact prompts (`src/intake_bot/data/all_llm_prompts.yml`) and typed incremental tools (`all_llm_flow.py`, `all_llm_household.py`, `all_llm_household_review.py`, `all_llm_income.py`). Responses are validated before speaking so empty, truncated, or malformed tool markup never reaches TTS; structural/transient errors get one bounded retry.
- **Case-type classifier:** App-owned `GemmaCaseClassifier` (`services/gemma_classifier.py`, `nodes/case_type.py`, `data/case_classifier_catalog_v1.json`) sharing the configured Bedrock Mantle model, endpoint, credentials, and `service_tier` over a dedicated non-streaming client and clean context. At most one targeted clarification question is asked per issue; unresolved issues, potential exclusions, and classifier outages continue intake as uncoded `requires_review` intakes (`Incomplete Intake` with an `Intake Review` note in LegalServer).
- **Speech-to-text (STT):** Deepgram Flux (`DeepgramFluxSTTService`) starting on `flux-general-multi` with `[EN, ES]` hints. After language selection:
  - English switches to `flux-general-en` (controlled by `DEEPGRAM_STT_SWITCH_TO_ENGLISH_ONLY`, default `true`) or narrows hints to `[EN]` when disabled.
  - Spanish stays on `flux-general-multi` with narrowed `[ES]` hints.
  - Flux owns turn boundaries via external start/stop strategies.
- **Text-to-speech (TTS):** One Deepgram Flux TTS service uses `DEEPGRAM_TTS_VOICE` (English, default `flux-alexis-en`) and `DEEPGRAM_TTS_VOICE_ES` (Spanish, default `flux-carmen-es`). It speaks each opening question in its own voice and then uses the caller's selected voice for the rest of the call.
- **Persistence & referrals:** LegalServer Core API v2 (`services/legalserver.py`) and Dialpad SMS (`services/dialpad.py`). Incomplete-call review notes require a creatable matter with a verified first and last name. Without one, unverified replies are retained in session state only, not sent to LegalServer. At the SSN step, an unconfirmed answer is not submitted in a structured field, note, or raw reply; the `ssn` field is populated only after a caller-owned SSN last-four readback is explicitly confirmed (matching DOB, phone, and name readback confirmation). Other intake steps are not screened for voluntarily disclosed identifiers.

## Intake-bot control flow diagram

```mermaid
flowchart TD
    start[Start Intake Screening]
    get_language[Select Language]
    get_phone[Get Phone Number]
    get_phone_type[Get Phone Type]
    get_name[Get Name]
    location{Service Area}
    case_type{Case Type Classifier}
    case_desc_clarify[One Targeted Clarification]
    adverse_parties[Get Adverse Parties]
    dv[Check Domestic Violence]
    household[Get Household Composition]
    household_confirm{Confirm Household Counts}
    household_members[Confirm Household Members]
    income{Income Check}
    confirm_income[Confirm Over Income Limit]
    receives_benefits{Receives Benefits?}
    assets_cash[Cash Accounts]
    assets_invest[Investments]
    assets_other[Other Property]
    assets_list[Confirm Asset List]
    assets_over_limit[Confirm Over Asset Limit]
    citizenship[Get Citizenship]
    ssn[Get SSN Last 4]
    dob[Get Date of Birth]
    addl_names[Get Additional Names]
    address[Get Address]
    thankyou[Complete / Review Ending]
    referral_general[General Referral]
    decide_delivery{Choose Delivery}
    sms_attempt[SMS Attempt]
    fallback_phone[Fallback: Phone Read]
    end[(End Call)]
    persist[LegalServer Persist]
    persist_outcome{Persistence Result}

    start --> get_language
    get_language --> get_phone
    get_phone --> get_phone_type
    get_phone_type --> get_name
    get_name --> location

    location -- Exact match served --> case_type
    location -- Suggested --> location_confirm{Confirm?}
    location_confirm -- Yes, covered --> case_type
    location_confirm -- Yes, out of state --> referral_general
    location_confirm -- No or correction --> location
    location -- Ambiguous --> location_pick{Which city or county?}
    location_pick -- Named choice --> location
    location -- Unresolved --> location_retry{Second unresolved attempt?}
    location_retry -- No, clarify --> location
    location_retry -- Yes, offer resources without denying coverage --> referral_general

    case_type -- Matched or Review Required --> adverse_parties
    case_type -- Needs Clarification (max 1) --> case_desc_clarify
    case_desc_clarify --> case_type

    adverse_parties --> dv
    dv --> household
    household --> household_confirm
    household_confirm -- Yes --> household_members
    household_confirm -- Re-enter counts --> household
    household_members --> income

    income -- Eligible or Review --> receives_benefits
    income -- Over limit --> confirm_income
    confirm_income -- Continue --> receives_benefits
    confirm_income -- Refer --> referral_general

    receives_benefits -- Yes --> citizenship
    receives_benefits -- No --> assets_cash
    assets_cash --> assets_invest
    assets_invest --> assets_other
    assets_other --> assets_list
    assets_list -- Eligible --> citizenship
    assets_list -- Over limit --> assets_over_limit
    assets_over_limit -- Continue --> citizenship
    assets_over_limit -- Refer --> referral_general

    citizenship --> ssn
    ssn --> dob
    dob --> addl_names
    addl_names --> address
    address --> thankyou

    referral_general --> decide_delivery
    decide_delivery -- text --> sms_attempt
    sms_attempt -- Accepted --> end
    sms_attempt -- Failed --> fallback_phone
    fallback_phone --> end
    decide_delivery -- phone --> end

    thankyou --> end

    subgraph Pipeline_Finalization
        end --> persist
        persist --> persist_outcome
        persist_outcome -- Complete/Degraded/Skipped --> log[Log Result]
        persist_outcome -- Failed --> log
    end
```

## Federal Poverty Scale

The Federal Poverty Scale data is static and must be updated annually. `src/intake_bot/data/federal_poverty_scale.json` comes from [docassemble-PovertyScale](https://github.com/SuffolkLITLab/docassemble-PovertyScale/blob/main/docassemble/PovertyScale/data/sources/federal_poverty_scale.json). Starting in January, the deployment test warns if the bundled data is from an earlier year. Check the [published HHS poverty guidelines](https://aspe.hhs.gov/topics/poverty-economic-mobility/poverty-guidelines) and update the file once the new guidelines are available.

## Development

1. Install dependencies:

   ```bash
   uv sync --group dev
   ```

2. Copy `.env.dist` to `.env` and fill in your credentials (`AWS_BEARER_TOKEN_BEDROCK`, `DEEPGRAM_API_KEY`, `LEGAL_SERVER_*`, `DIALPAD_*`).

3. Run offline lint, type-check, and tests:

   ```bash
   mise run check
   ```

   Or run tests directly (all offline; outbound network is blocked in `tests/conftest.py`):

   ```bash
   uv run pytest -q
   ```

4. Run the WebSocket server for browser or automated client testing (listens on all interfaces, port 8765):

   ```bash
   mise run dev:server
   ```

5. Run the browser WebSocket client in a separate terminal:

   ```bash
   mise run dev:browser
   ```

6. Run the Python WebSocket audio test client, with optional client flags:

   ```bash
   mise run dev:client --validate
   ```

7. Deploy to Pipecat Cloud:

   ```bash
   mise run set-secrets
   mise run deploy
   ```

## Household, Income, and Review Policies

- A household member whose name is unknown or declined keeps a stable identity and remains in household counts and the income interview; no personal name is invented. Unresolved identity is flagged in an `Intake Review` LegalServer note. See [docs/adr/0001-unnamed-household-members.md](docs/adr/0001-unnamed-household-members.md).
- Unknown/declined finances are not zero income: the recorded total is known income only, income eligibility remains undetermined, and the unresolved information is included in the `Intake Review` note.
- Separate jobs in the same income category use optional caller-provided `source_label` values and are combined at the downstream category-listing seam.
- During an active income interview, household corrections use `review_household(correction=...)` against an isolated draft and reconcile income by stable person ID once confirmed.

## Testing & Evaluation Tools

### In-process text client (`client/python/text_client.py`)

`TextSession` (`src/intake_bot/testing/text_pipeline.py`) exercises the real `FlowManager`, node handlers, state transitions, and context aggregation without audio, Deepgram, or WebSocket transport.

```bash
# Interactive text chat against the configured Bedrock Mantle bot
uv run python client/python/text_client.py --interactive

# Automated scenario run (see caller policy below)
uv run python client/python/text_client.py --script standard_english --caller-model openai.gpt-oss-20b
```

### Caller policy for Gemma 4 intake tests

- Use **fixed, question-checked caller replies** (`scripts/evaluate_all_llm_checkpoints.py` + `client/python/*_checkpoints.yml`) for debugging Gemma 4 as the intake bot and for pass/fail regression tests. Answer only an expected question, fail on unexpected questions, and check saved intake state. The checkpoint runner always sets `BEDROCK_SERVICE_TIER=flex` after loading the environment file.
- Use **`openai.gpt-oss-20b` as the only automated caller model** for exploratory or dynamic tests (`--caller-model openai.gpt-oss-20b`). Keep the caller separate from the Gemma bot (on Mantle, GPT-OSS uses `/v1` while Gemma 4 uses `/openai/v1`, which `text_client.py` configures separately by default). Treat dynamic runs as exploratory, not as regression gates. Keep traces with caller information local.

Run checkpoint evaluations (loads `.env` by default, or set `INTAKE_BOT_ENV_FILE` to override):

```bash
uv run python scripts/evaluate_all_llm_checkpoints.py \
  --repeats 3 --output logs/intake-checkpoints/results.json
uv run python scripts/summarize_all_llm_run.py logs/intake-checkpoints
```

Checkpoint fixture catalogs in `client/python/`:

- `intake_checkpoints.yml`
- `caller_stop_clarification_checkpoints.yml` — ambiguous stop requests with fixed yes/no replies in the sequential text runner, in English and Spanish. On a phone call, where prompt playout and speech onset cannot be verified, the bot instead asks the caller to say “Please hang up” / “Cuelgue, por favor” to end the call, or “No” to continue.
- `off_topic_answer_checkpoints.yml` — DOB and phone-type recovery after a caller answers a different question. Check that the active step and saved state do not change, that a brief acknowledgment precedes one relevant re-ask, and that the subsequent on-topic answer saves and advances intake.
- `income_refusal_checkpoints.yml`
- `income_edge_checkpoints.yml`
- `income_followup_checkpoints.yml`
- `income_correction_checkpoints.yml` — household additions during income review and source-specific amount refusals in Spanish.
- `household_income_checkpoints.yml`
- [`intake_variance_checkpoints.yml`](client/python/intake_variance_checkpoints.yml) — alternate phrasing, simulated transcription errors, and clarification. See [how to run and write these fixtures](client/python/README.md#fixed-text-regression-checkpoints).

### Bedrock Mantle tier benchmark (`default`, `priority`, and `flex`)

Compare streamed `google.gemma-4-26b-a4b` latency, TTFT, pass rate, and token usage across Bedrock Mantle `default`, `priority`, and `flex` service tiers using matched synthetic EN/ES intake cases. The report includes paired latency comparisons of `priority` and `flex` against `default`.

```bash
# Dry-run plan preview (no credentials or network)
uv run python -m scripts.benchmark_mantle_gemma --region us-east-2 --smoke --dry-run

# Smoke check (12 requests)
uv run python -m scripts.benchmark_mantle_gemma --region us-east-2 \
  --smoke --output logs/mantle_gemma_smoke.json

# Full evaluation (234 requests across 3 tiers x 26 cases x 3 runs)
uv run python -m scripts.benchmark_mantle_gemma --region us-east-2 \
  --runs 3 --output logs/mantle_gemma_eval.json

# Flex only (78 requests)
uv run python -m scripts.benchmark_mantle_gemma --region us-east-2 \
  --tier flex --runs 3 --output logs/mantle_gemma_flex.json
```

## Classifier-wait staging pilot

`USER_WAITING_TIMEOUT_SECS` defaults to `0` (no spoken reassurance). After staging the Pipecat upgrade, set it to a positive delay to try one fixed English or Spanish reassurance per background-work episode. This is separate from caller-idle reminders and does not add a model turn. Keep it off in production until synthetic English and Spanish audio calls validate the timing and confirm there are no duplicate prompts or extra idle disconnects.

## Debugging & Observability

- **Pipecat Tail (local development):** Set `ENABLE_TAIL_RUNNER=true` to add Tail 1.0's `TailWorker` to the bot's runner. The dashboard opens in the bot terminal; without a terminal, Tail serves it at `ws://localhost:9292`. For a separate dashboard terminal, set only `ENABLE_TAIL_OBSERVER=true` and run `uv run pipecat tail` while a call is active. Use one mode at a time (runner mode takes precedence). Tail can show call transcripts and LLM context; use test calls only.
- **Pipecat Whisker:** Set `ENABLE_WHISKER=true` and connect via [https://whisker.pipecat.ai/](https://whisker.pipecat.ai/) (through ngrok on port `9090`) or a local Whisker UI.
- **Reference Docs:**
  - [Bedrock Mantle notes](docs/research/pipecat-bedrock-mantle.md)
  - [LegalServer uncoded intake](docs/research/legalserver-uncoded-intake.md)
  - [Pipecat tool-stream workaround checklist](docs/pipecat-tool-stream-workaround.md)
