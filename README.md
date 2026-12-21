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
- **Speech privacy:** Daily and Pipecat Cloud opt out of Deepgram’s Model Improvement Program for both STT and TTS. The local WebSocket server (`server.py`), Python audio client and Flux transcription probe always opt in for both services. **Use only synthetic data with these development tools.**
- **Speech-to-text (STT):** Deepgram Flux (`DeepgramFluxSTTService`) starting on `flux-general-multi` with `[EN, ES]` hints. After language selection:
  - English switches to `flux-general-en` (controlled by `DEEPGRAM_STT_SWITCH_TO_ENGLISH_ONLY`, default `true`) or narrows hints to `[EN]` when disabled.
  - Spanish stays on `flux-general-multi` with narrowed `[ES]` hints.
  - Flux owns turn boundaries via external start/stop strategies.
- **Text-to-speech (TTS):** One Deepgram Flux TTS service uses `DEEPGRAM_TTS_VOICE` (English, default `flux-alexis-en`) and `DEEPGRAM_TTS_VOICE_ES` (Spanish, default `flux-carmen-es`). It speaks each opening question in its own voice and then uses the caller's selected voice for the rest of the call.
- **Persistence & referrals:** LegalServer Core API v2 (`services/legalserver.py`) and Dialpad SMS (`services/dialpad.py`). Incomplete-call review notes require a creatable matter with a verified first and last name. Without one, unverified replies are retained in session state only, not sent to LegalServer. At the SSN step, an unconfirmed answer is not submitted in a structured field, note, or raw reply; the `ssn` field is populated only after a caller-owned SSN last-four readback is explicitly confirmed (matching DOB, phone, and name readback confirmation). Other intake steps are not screened for voluntarily disclosed identifiers.

## Intake-bot control flow diagram

This diagram shows the production intake paths. Routine validation and readback retries are omitted.

```mermaid
flowchart TD
    start[Start Intake Screening] --> language[Select Language]
    language --> phone[Confirm Callback Number]
    phone --> phone_type[Get Phone Type]
    phone_type --> name[Confirm Legal Name]
    name --> location{Resolve Incident Location}

    location -->|Covered| case_type{Classify Legal Issue}
    location -->|Known unserved locality| unserved[Explain Incident Location Is Not Served]
    location -->|Suggested locality or out-of-state location| location_confirm{Confirm Incident Location}
    location_confirm -->|Confirmed covered| case_type
    location_confirm -->|Confirmed not served| unserved
    location_confirm -->|Corrected location| location
    location_confirm -->|Rejected without a replacement| location_retry{Second Unresolved Attempt?}
    location -->|Ambiguous| location_pick[Ask for City or County by Name]
    location_pick -->|Location supplied| location
    location -->|Unresolved| location_retry
    location_retry -->|No| location
    location_retry -->|Yes| unresolved[Offer Resources Without Denying Coverage]

    case_type -->|In-scope match| adverse_parties[Get Adverse Parties]
    case_type -->|Unclear or no legal issue detected| case_clarify[Ask One Clarifying or Reconfirming Question per Issue]
    case_clarify -->|Classify with answer| case_type
    case_type -->|Potential exclusion, still unresolved, or classifier unavailable| case_review[Flag for Review Without a Case Code]
    case_review --> adverse_parties

    adverse_parties --> dv{Experiencing Domestic Violence?}
    dv -->|Yes| dv_exclusion[Offer to Exclude the Person Causing Harm From Financial Questions]
    dv -->|No| household[Get Financial Household Composition]
    dv_exclusion --> household
    household --> household_confirm{Confirm Household Counts}
    household_confirm -->|Correct counts| household
    household_confirm -->|Confirmed and roster complete| income[Collect and Confirm Household Income]
    household_confirm -->|Confirmed but roster incomplete| household_members[Complete and Confirm Household Roster]
    household_members --> income
    income -->|Caller corrects household| household_review[Confirm Corrected Household and Reconcile Income]
    household_review --> income
    income --> income_check{Income Check}
    income_check -->|Within limit or income needs review| benefits{Qualifying Benefits?}
    income_check -->|Over limit| income_choice{Continue Anyway?}
    income_choice -->|Yes| benefits
    income_choice -->|No| delivery{Offer Spoken or Texted Referral}

    benefits -->|Medicaid, SSI, or TANF, including SSI or TANF already recorded| citizenship[Ask About Citizenship]
    benefits -->|No| assets_cash[Cash Accounts]
    assets_cash --> assets_invest[Investments]
    assets_invest --> assets_other[Other Countable Property]
    assets_other --> assets_list{Confirm Asset Summary}
    assets_list -->|Correction| assets_correct[Correct Asset Summary]
    assets_correct --> assets_list
    assets_list -->|Confirmed| assets_check{Asset Check}
    assets_check -->|Within limit| citizenship
    assets_check -->|Over limit| assets_choice{Continue Anyway?}
    assets_choice -->|Yes| citizenship
    assets_choice -->|No| delivery

    citizenship --> ssn[Confirm SSN Last Four or Skip if Declined or Unknown]
    ssn --> dob[Confirm Date of Birth or Skip if Declined or Unknown]
    dob --> addl_names[Ask About Additional Names]
    addl_names --> address[Confirm Mailing Address or Skip if Declined or None]
    address --> safe_call{Safe to Call the Confirmed Number?}
    safe_call -->|Yes or limited times| safe_times[Ask When Calls Are Safe]
    safe_times -->|Any or specific times| voicemail[Ask if Voicemail Is Safe]
    safe_times -->|None or unsure| texts
    voicemail --> identify[Ask if Staff Can Identify as Legal Aid]
    identify --> texts
    safe_call -->|No or unsure| texts[Ask Separately if Texts Are Safe]
    safe_call & safe_times & voicemail & identify -->|No contact at all| closing
    texts --> closing[Speak Standard or Review Closing]
    closing --> end_call[End Conversation]

    unserved --> delivery
    unresolved --> delivery
    delivery -->|Text| sms_attempt{Dialpad Accepts SMS?}
    sms_attempt -->|Accepted| sms_closing[Speak Text Referral Closing]
    sms_closing --> end_call
    sms_attempt -->|Skipped or failed| spoken_referral[Read Referral Aloud]
    delivery -->|Spoken| spoken_referral
    spoken_referral --> end_call

    early_end[Early Exit: Caller Stop, Disconnect, Timeout, or Technical Failure]
    end_call --> pipeline_finished
    early_end --> pipeline_finished

    subgraph finalization[Pipeline Finalization]
        pipeline_finished[Pipeline Finished]
        pipeline_finished --> local_save[Save Local Session State if Enabled]
        local_save --> persist[Attempt LegalServer Persistence]
        persist --> log_result["Log Result: Complete, Degraded, Skipped, or Failed"]
    end
```

Contact safety is separate from eligibility and does not enqueue a callback or send a text. A request for no contact ends the safety questions immediately. LegalServer receives the selected phone’s safety flag and note. Only an unrestricted call window with explicit permission sets the flag to true. Restricted hours go in the note for staff review; incomplete safety interviews default to no contact.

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

   Tests run with four workers by default. Use `uv run pytest -q -n 0` to run serially.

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

7. Manage production secrets manually in the Pipecat Cloud UI, then deploy:

   ```bash
   mise run deploy
   ```

### Recording synthetic calls in Pipecat Cloud

For test calls only, set `ENABLE_AUDIO_RECORDING=true` in the agent secret set and redeploy. Daily PSTN supplies the API key; WebRTC sandbox sessions need `DAILY_API_KEY` for the room's Daily domain. The bot requests [Daily cloud audio-only recording](https://docs.daily.co/docs/guides/features/recording/index#cloud-audio-only) on first participant join and stops it before leaving. Daily recording is billable and requires an eligible account. Recording failures do not stop intake.

After a test call, check **Sessions → session → Daily recordings** for playback. A start request is not confirmation; check session logs for `Daily recording started` or errors. For conversation text in logs, set `ENABLE_TRANSCRIPTS=true`, `LOG_LEVEL=DEBUG`, and `PIPECAT_LOG_LEVEL=DEBUG`. [Cloud logs](https://docs.pipecat.ai/pipecat-cloud/fundamentals/logging) expire after 30 days by default; this does not delete Daily recordings. Disable both flags, restore normal log levels, and redeploy before real calls.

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

### Intake readback ordering

A readback commit requires both a matching pending value and the model's quote
from the next caller turn after the complete app-issued prompt. Repeating the
same words as model speech does not issue a new readback. If the reply is unclear,
the bot repeats the pending value; if corrected, it reads back the updated value.

On audio calls, this is measured at Pipecat's synchronous frame boundaries: the
readback's TTS context must drain through the output with its audio accepted and
Pipecat must close the full, uninterrupted assistant turn before emitting the
next user-turn start. Output acceptance does not mean the handset played the
audio, and a delayed STT start notification cannot identify an earlier physical
barge-in. Sequential text checkpoints test interpretation and saved state;
provider-free audio replays test the Pipecat frame ordering separately.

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
- [`contact_safety_checkpoints.yml`](client/python/contact_safety_checkpoints.yml) — English and Spanish callback permissions with and without a domestic violence disclosure, restricted hours, uncertainty, text-only contact and revocation. Run with `--fixtures client/python/contact_safety_checkpoints.yml`. The offline suite also checks the diagram against the actual safety transitions.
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
