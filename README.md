# VLAS Intake Bot

This project has two local entrypoints:

- `bot.py` for Daily and Pipecat Cloud runtime flows
- `server.py` for local websocket testing

The production telephony path uses Daily PSTN dial-in. Local websocket testing does not use Twilio.

## Intake-bot control flow diagram

```mermaid
flowchart TD
    start[Start Intake Screening]
    get_language[Select Language]
    get_phone[Get Phone Number]
    get_phone_type[Get Phone Type]
    get_name[Get Name]
    location{Service Area}
    case_type{Case Type}
    case_desc_clarify[Clarify Case Description]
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
    thankyou[Thank You / End]
    referral_ineligible[Ineligible Referral]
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
    location_confirm -- Yes --> case_type
    location_confirm -- No --> location
    location -- Ambiguous --> location_pick{Pick from ≤2}
    location_pick -- Selected --> case_type
    location_pick -- Neither --> location
    location -- Unserved/out-of-state --> referral_ineligible
    location -- Unknown --> location_retry{≤2 retries}
    location_retry -- Retry --> location
    location_retry -- Exhausted --> referral_general

    case_type -- Eligible --> adverse_parties
    case_type -- Needs clarification --> case_desc_clarify
    case_desc_clarify -.-> case_type
    case_type -- Ineligible --> referral_ineligible

    adverse_parties --> dv
    dv --> household
    household --> household_confirm
    household_confirm -- Yes --> household_members
    household_confirm -- Re-enter counts --> household
    household_members --> income

    income -- Eligible --> receives_benefits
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

    referral_ineligible --> decide_delivery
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

The Federal Poverty Scale data is static and will need to be manually updated each year. The included json file `federal_poverty_scale.json` comes from the [docassemble-PovertyScale](https://github.com/SuffolkLITLab/docassemble-PovertyScale?tab=readme-ov-file) project and the [file itself is here](https://github.com/SuffolkLITLab/docassemble-PovertyScale/blob/main/docassemble/PovertyScale/data/sources/federal_poverty_scale.json).

## Development

1. Set up:

    ```bash
    uv sync --group dev
    ```

1. Activate the Python `.venv` (depends on your system)

1. Copy and rename the `.env.dist` file to `.env` and fill it out.

1. Run the local websocket server for browser or automated client testing:

    ```bash
    uv run uvicorn server:app --host 127.0.0.1 --port 8765 --reload
    ```

1. Run the restored browser websocket client:

    ```bash
    npm run --prefix ./client/typescript dev -- --port 5174
    ```

1. Run the Python websocket test client:

    ```bash
    python ./client/python/client.py
    ```

1. Run the in-process text pipeline tests:

    ```bash
    uv run pytest -q tests/test_text_pipeline.py
    ```

    These tests use Pipecat frames directly and do not require audio,
    Deepgram, TTS, WebSocket, or external network access. `TextSession`
    exercises the same FlowManager, node functions, state transitions, and
    assistant context aggregation as the audio pipeline.

For custom deterministic scenarios, inject a `NodeDependencies` instance and
use `ScriptedLLMService` so Pipecat still dispatches the node function:

```python
async with TextSession(llm=llm, node_dependencies=deps) as session:
    await session.start()
    result = await session.send_user_turn("Amelia County")
```

1. Production on Pipecat Cloud:

    - Deploy this bot to Pipecat Cloud using the `pcc-deploy.toml`.

    Pipecat Cloud handles inbound dial-in webhook lifecycle and room creation for PSTN calls.

Local oMLX / PhoneLLM notes:

- The main conversational LLM uses the local OpenAI-compatible oMLX server and the `phonellm-alpha-1-mlx-6Bit` model by default. Set `CONVERSATIONAL_LLM_PROVIDER=azure` to use the Azure conversational path instead.
- Guided conversational intake is behind `GUIDED_INTAKE_ENABLED` (default `false`). When enabled, household, income, and asset steps use the guided interview path; when disabled, the existing broad-extraction path is used. Local websocket callers can override it per call by sending `{"guided_intake": true}` in the metadata handshake.
- Start oMLX before running the bot. Set `OMLX_BASE_URL`, `OMLX_API_KEY`, and `OMLX_MODEL` in `.env` to override the defaults. Set `OMLX_MODEL` to an Ornith model to benchmark another local model through the same adapter.
- The PhoneLLM profile uses temperature 0, a 1,024-token output limit, and thinking disabled. Its tokenizer's `qwen3_coder` parser handles XML tool calls at the oMLX boundary.
- The bot STT uses Deepgram Flux multilingual via `DEEPGRAM_API_KEY` and defaults to `DEEPGRAM_STT_MODEL=flux-general-multi`. The same Flux STT connection handles English and Spanish, with both languages hinted initially and Spanish selected after the caller chooses it.
- The bot TTS uses Pipecat's `ServiceSwitcher`: English is synthesized by `DeepgramFluxTTSService` with token streaming, while Spanish is synthesized by Aura 2 through `DeepgramTTSService`.
- `DEEPGRAM_TTS_VOICE_EN` defaults to `flux-alexis-en`; `DEEPGRAM_TTS_VOICE_ES` defaults to `aura-2-olivia-es`.
- Flux STT owns turn boundaries in both the bot and the scripted websocket client. The pipeline uses explicit external start/stop strategies instead of Pipecat-managed SmartTurn defaults.
- Silero VAD is still enabled as an optional local signal path for tuning and observability, but it does not decide turn completion for Flux.
- After the caller chooses Spanish, the bot narrows Flux STT language hints to Spanish and switches TTS to Aura 2 for the remainder of the call.
- The classifier remains on Azure and defaults to `AZURE_LLM_MODEL` unless you set model-specific deployment overrides.

### All-LLM intake and local text evaluation

`CONVERSATIONAL_LLM_MODE=all_llm` selects model-owned conversation instead of
PhoneLLM's deterministic question/extraction gate. With
`CONVERSATIONAL_LLM_PROVIDER=openai-compatible` and `GUIDED_INTAKE_ENABLED=false`,
it uses compact prompts and incremental, typed income, household, party, and asset
recording tools. The model interprets answers and chooses questions and tools;
handlers retain ordinary validation, persistence, and eligibility calculations.
The initial bilingual language-selection announcement remains fixed infrastructure.

A household member whose name is unknown or declined keeps a stable identity and
remains in household counts and the income interview; no personal name is invented.
Unresolved identity is flagged for review. Unknown/declined finances are not zero
income: the recorded total is known income only, income eligibility remains
undetermined, and the unresolved information is included in an `Intake Review`
LegalServer note. The final message distinguishes this from completed intake.
See [the household identity decision](docs/adr/0001-unnamed-household-members.md).

Recording a whole member's explicitly unknown/declined finances also completes
that member's coverage, without a separate model finish call. An unavailable
amount for one source does not complete the source list. Withholding a name does
not imply withholding finances. Gemma still interprets the caller and selects
the recording operation; no caller-text extraction or forced question is used.

Unavailable-information reasons replace the prior reason for the same member and
source scope. Marking a source amount unavailable removes its superseded amount,
not other sources. If a caller explicitly replaces whole-member unavailable
finances with complete information, the model records the sources and uses
`finish_income_member(finances_now_complete=true, no_income=false)` to resolve
that status. One supplied amount alone does not clear a refusal, and unresolved
source amounts cannot be cleared by this flag. The updated summary still requires
confirmation.

Separate jobs in the same income category use optional caller-provided
`source_label` values on the existing income operations. Updates, retries,
unavailable amounts, and removal target that source, not every job in its category.
An operation without a label is rejected when several sources could match.
The confirmed downstream listing combines same-period amounts by category;
mixed periods use exact annual amounts before the existing monthly conversion.
Gemma still identifies the sources; no caller-text extraction is added.

During an active income interview, a caller's household correction can use
`review_household(correction=...)`. The model edits an isolated household draft
using the existing household tools and asks for the corrected roster/counts to be
confirmed. Only successful household confirmation publishes those changes.
Income is then reconciled by stable person ID: removed members' facts are dropped,
unchanged members' facts are retained, and new members still need financial
coverage. Any stale income assessment is invalidated, and the updated income
summary requires a separate confirmation. Volunteered income facts are retained
for Gemma to reuse; unknown names/finances and exclusions keep their existing rules.

Income amount corrections replace the source atomically and require confirmation;
a vague amount correction cannot remove the source. All-LLM responses are held
until stream completion so empty, truncated, or malformed output is not spoken as
a valid answer. Structural/transient failures get one additional inference attempt
without changing caller facts or repairing semantic arguments. Exhaustion produces
a language-correct technical response and an explicit text-turn error. Withheld
partial model text is retained separately as `uncommitted_assistant_text`, not as
caller-heard transcript. Buffering trades early-token TTS latency for validated
output; production voice latency has not been evaluated by these text tests.

#### Development Gemma 4 case classifier

`INTAKE_CASE_CLASSIFIER=gemma4-dev` opts into the app-owned label-only case-type
interview in either conversational mode. The default (`legacy`) is unchanged.
Use synthetic callers only. The classifier uses the effective OpenAI-compatible
Gemma 4 model, endpoint, and credentials (including `--bot-model` in the text
client), but a separate nonstreaming client and clean context. For Bedrock
Mantle, configure the regional `/openai/v1` endpoint. `--stub-case-type` still
bypasses classification for text scenarios that do not score it.

Only a deferral can trigger a question. The app speaks it verbatim and makes at
most one follow-up classification per issue. Unresolved issues, provider failures,
and potential scope exclusions stay uncoded and marked for review. No Gemma
case-type outcome triggers an automatic denial. Development mode blocks **all**
LegalServer submission; an offline `Incomplete Intake` payload is not a staffed
review queue. No production configuration should opt in. Activation still
requires a verified tenant review workflow, independent validation, voice and
load testing (including interruption/privacy checks), and explicit approval.

Run the offline classifier and scripted bilingual dispatch checks with:

```sh
uv run pytest -q tests/test_gemma_classifier.py tests/test_gemma_case_type_flow.py
```

#### Caller policy for Gemma 4 intake tests

Use **fixed, question-checked caller replies** for debugging Gemma 4 as the intake
bot and for pass/fail regression tests. Answer only an expected question, allow
harmless rewording and explicit optional follow-ups, and fail on an unexpected
question rather than advancing the script or inventing an answer. Check the saved
intake state, not just whether the conversation ended. For full-call tests that
exclude the legal-category decision, stub it and omit it from scoring.

Use **`openai.gpt-oss-20b` as the only automated caller model** for exploratory
or dynamic tests. Keep the caller separate from the Gemma bot and select the
caller model explicitly (`--caller-model openai.gpt-oss-20b`); don't rely on a
provider default or substitute another caller model. On Mantle, use `/v1` for
GPT-OSS and `/openai/v1` for Gemma; the text client's `local` caller normally
shares the bot's endpoint, so use a separate caller client for this setup. Treat
these runs as exploratory, not as regression gates. Keep traces with caller
information local.

For fixed-reply checkpoints, keep credentials in an external env file, not in
commands or reports. Set `OPENAI_COMPATIBLE_BASE_URL`,
`OPENAI_COMPATIBLE_MODEL`, and the API key alongside the mode/provider flags.
Set `OPENAI_COMPATIBLE_DISABLE_THINKING=false` for Mantle so the runner omits the
oMLX-specific thinking hint. These checkpoints make no classifier or caller-model
requests:

```sh
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --repeats 3 --output logs/intake-checkpoints/results.json
uv run python scripts/summarize_all_llm_run.py logs/intake-eval
```

The summary writes `analysis-summary.json`, preserving the original results.
Checkpoint definitions are in `client/python/intake_checkpoints.yml`. Focused
refusal/privacy cases and controls are in `client/python/income_refusal_checkpoints.yml`;
run the same evaluator with `--fixtures client/python/income_refusal_checkpoints.yml`.
Financial-information changes, partial-disclosure controls, and bilingual edge
cases are in `client/python/income_edge_checkpoints.yml`:

```sh
INTAKE_BOT_ENV_FILE=<external-local-env> uv run python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/income_edge_checkpoints.yml --repeats 2 \
  --output logs/intake-edges/results.json
```

Further multi-job and longer correction/refusal-chain probes are in
`client/python/income_followup_checkpoints.yml`, using the same runner. This
includes the original household-addition/removal regression callers; their
historical failures remain in the
[follow-up report](docs/reports/gemma4-income-followups-2026-11-15.md).
Further household/income corrections, privacy, zero income, and Spanish probes
are in `client/python/household_income_checkpoints.yml`, also using the same runner.
See the [household-correction report](docs/reports/gemma4-household-income-corrections-2026-11-15.md)
for current results, controlled comparisons, and limits.
Offline source-isolation and household-correction regressions are in
`tests/test_all_llm_multiple_jobs.py` and `tests/test_all_llm_household_corrections.py`.

The evaluator recursively compares expected object fields, including objects
inside lists; list lengths and order must still match. This is expected-subset
comparison, not full state equality. It also rejects stop-node arrival with unused
required caller steps; only explicitly optional steps may be skipped.
The same runner serves all catalogs,
while offline HTTP/Flow/text transition regressions live in
`tests/test_all_llm_income_transitions.py`. See the
[income edge-case investigation](docs/reports/gemma4-income-edge-cases-2026-11-15.md)
for failures, controlled follow-ups, and limits.
See the [refusal-recovery investigation](docs/reports/gemma4-refusal-recovery-2026-11-15.md)
for comparisons, validation results, and limits.
An optional fixture clarification can be skipped, but an unexpected question fails rather
than receiving an invented answer. Static all-LLM prompts live in
`src/intake_bot/data/all_llm_prompts.yml`; phase-specific instructions and tool
schemas live in `all_llm_flow.py`, `all_llm_household.py`, and
`all_llm_household_review.py`. Measured results and
remaining limitations are recorded in
[`docs/reports/gemma4-all-llm-flow-improvement-2026-11-14.md`](docs/reports/gemma4-all-llm-flow-improvement-2026-11-14.md);
this opt-in mode is not a production-readiness claim.

### Comparing Gemma 4 on Cloudflare and Bedrock Mantle

From `intake-bot/`, use a short-term Bedrock API key issued for `us-east-1`
(`AWS_BEARER_TOKEN_BEDROCK`) and Workers AI credentials (`CLOUDFLARE_ACCOUNT_ID`
and `CLOUDFLARE_API_TOKEN`). Export them before launching the runner or use the
local `.env`; do not pass credentials on the command line.

```sh
uv run --no-sync python -m scripts.benchmark_mantle_gemma --region us-east-1 \
  --smoke --output logs/mantle_gemma_us_east_1_smoke.json
uv run --no-sync python -m scripts.benchmark_mantle_gemma --region us-east-1 \
  --runs 3 --output logs/mantle_gemma_us_east_1_eval.json
```

If you configured AWS using its OpenAI SDK getting-started instructions, add
`--aws-openai-env` to use `OPENAI_API_KEY`, `OPENAI_PROJECT_ID`, and
`OPENAI_BASE_URL`. Pass the region from that URL explicitly with `--region`.
The runner uses Gemma's `/openai/v1` prefix even if the getting-started URL for
GPT-OSS ends in `/v1`.

The smoke run makes 12 requests; the full run makes 234 across Cloudflare,
Mantle `default`, and Mantle `priority`. Add `--dry-run` to preview the matrix
without credentials or requests. All arms use matched synthetic English and
Spanish intake cases, shuffled within each case/repetition. Reasoning uses each
provider's defaults, which may differ. No production prompts or tools are used.

The JSON report and JSONL journal include TTFT (first text or tool delta),
first text, total time, errors, exact tool-argument accuracy, and raw replies.
Review clarification replies manually; the automatic check only tests abstention
and nonempty text. Use paired latency savings on cases both AWS tiers pass,
per-arm p50/p95 and pass/error rates, and returned tier metadata. Missing tier
metadata does not confirm that Priority was applied. Compare reported token
usage (including cached tokens where available) against current
[Bedrock rates](https://aws.amazon.com/bedrock/pricing/) or actual billed charges
before deciding whether the premium is worth it. The smoke run is a compatibility
check, not a reliable tail-latency estimate.

### Measuring PhoneLLM API latency

Run the streaming benchmark from the repository root (replace `<ACCOUNT_ID>`):

```sh
uv run --env-file .env python scripts/benchmark_phone_llm.py \
  --variant 'cloudflare|https://api.cloudflare.com/client/v4/accounts/<ACCOUNT_ID>/ai/v1|@cf/daily-co/phonellm-mini-alpha-2' \
  --runs 3 --output logs/phone_llm_cloudflare_latency.json
```

This makes 27 real requests using synthetic intake prompts. The API key comes
from `OPENAI_COMPATIBLE_API_KEY`, falling back to `OMLX_API_KEY`; do not put a
real key in CLI arguments. The benchmark sends the thinking-disable hint by
default; `--enable-thinking` omits that provider-specific hint.

- `first_chunk_ms`: time to the first parsed streaming event, possibly only a role.
- `ttft_ms`: time to the first nonempty text or tool function-name/argument delta;
  role-only events and call IDs do not count. No generated output means `null`.
- `total_ms`: time until the response stream finishes.

These are client-observed timings, including network/service queueing, not
server-only inference measurements or end-to-end conversation latency. The
benchmark bypasses the application's deterministic gate; fast interactive
responses may not call the model at all. Tool-call validity checks the expected
function, JSON object arguments, and required fields—not complete semantic
correctness. The JSON report contains individual timings and per-case averages.

The root `server.py` file is only for local websocket testing and is intentionally not copied into the Docker image.

1. Run Pipecat Tail (monitor):

   - ⚡ Option A: Pipeline runner

        Enable Pipecat Tail directly in your server console by setting `ENABLE_TAIL_RUNNER=TRUE` in your `.env`.

   - 🏠 Option B: Standalone app

        You can also start Tail as a standalone application. This lets you connect to a running session, whether local or remote.

        Enable Pipecat Tail connectivity by setting `ENABLE_TAIL_OBSERVER=TRUE` in your `.env`.

        Install the Pipecat-CLI:

        ```bash
        uv tool install pipecat-ai-cli
        ```

        Then start the app:

        ```bash
        pipecat tail [--url URL]
        ```

        By default, it will connect to `ws://localhost:9292`.

1. Run Pipecat Whisker (debugger, separate from Daily dial-in):

   - 🌐 Option A: Use the hosted UI (Recommended)

        1. Expose your local server with ngrok (required for Whisker's
           hosted UI to reach your machine):

            ```bash
            ngrok http 9090
            ```

        1. Copy the ngrok URL (e.g., `your-ngrok-url.ngrok.io`)

        1. Open the hosted Whisker UI: [https://whisker.pipecat.ai/](https://whisker.pipecat.ai/)

        1. Connect to your bot:
            - In the WebSocket URL field, enter: `wss://your-ngrok-url.ngrok.io`
            - Click connect

   - 🏠 Option B: Run the UI locally

        1. Clone the repository:

            ```bash
            git clone https://github.com/pipecat-ai/whisker.git
            ```

        1. Start the UI:

            ```bash
            cd whisker/ui
            npm install
            npm run dev
            ```

        1. Connect to [http://localhost:5173](http://localhost:5173)

            The UI will automatically connect to `ws://localhost:9090` by default.

   Note: Whisker is a Pipecat debugging tool, not related to Daily
   PSTN dial-in. The ngrok usage above is for Whisker connectivity
   only.
