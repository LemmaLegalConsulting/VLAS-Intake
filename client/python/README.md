# Python Test Clients

This directory contains two local test harnesses for `intake-bot`:

1. **`text_client.py`** — In-process text pipeline runner (`TextSession`) for fast interactive testing, regression scripting, and automated caller runs without audio or WebSocket overhead.
2. **`client.py`** — Local WebSocket audio client that connects to `server.py` using Deepgram Flux STT and Flux TTS.

## Text Client (`text_client.py`)

```bash
# Interactive console session against the configured Bedrock Mantle bot
uv run python client/python/text_client.py --interactive

# Run a scripted scenario with an automated caller (openai.gpt-oss-20b on Mantle /v1)
uv run python client/python/text_client.py --script standard_english --caller-model openai.gpt-oss-20b

# Stub case-type classification to test downstream intake steps in isolation
uv run python client/python/text_client.py --script standard_english --stub-case-type
```

Environment variables:

- Bot LLM & classifier: `AWS_BEARER_TOKEN_BEDROCK`, `AWS_REGION`, `BEDROCK_LLM_MODEL`, `BEDROCK_SERVICE_TIER`, `BEDROCK_PROJECT_ID` (and optional `BEDROCK_MANTLE_BASE_URL`).
- Automated caller: `CALLER_LLM_MODEL` (default `openai.gpt-oss-20b`), optional `CALLER_LLM_BASE_URL` (defaults to `https://bedrock-mantle.<AWS_REGION>.api.aws/v1`), and optional `CALLER_LLM_API_KEY` (defaults to `AWS_BEARER_TOKEN_BEDROCK`).

## Fixed text regression checkpoints

Run the [variance catalog](intake_variance_checkpoints.yml) from `intake-bot/` with the configured bot model and no caller model (loads `.env` by default, or set `INTAKE_BOT_ENV_FILE` to override):

```bash
uv run python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/intake_variance_checkpoints.yml \
  --repeats 3 --output logs/intake-variance/results.json
```

For clipped, disfluent, and self-corrected replies use `--fixtures client/python/noisy_input_checkpoints.yml` instead. A step's optional `reject` regex vetoes a matching question before replying (for example, a DOB repair that also asks for a last name). By default `expected` checks a subset of dictionary fields, treating missing optional fields like null. List a path from `expected` in top-level `exact_paths` to require that field to exist and match in full (for example, `income.listing` rejects an extra earner or income category).

Use `--only stt_ssn_clipped_digit` to run just the clipped-digit case. These fixtures simulate the text the bot receives after transcription; they do not test audio or Deepgram accuracy. Repeats keep caller replies fixed so differences in bot behavior are visible.

**Yes, a repeated question can get a different answer.** [`FixtureCaller`](text_client.py) reads `steps` in order. Each `expect` is a case-insensitive regex checked against the bot's turn. A match sends that step's fixed `reply` and advances, so two steps can match the same question. `stt_ssn_clipped_digit` gives three digits first and the corrected four only after a matching re-ask or clarification.

- Keep clarification **required** when information is missing or ambiguous. An unexpected question, or reaching the stop node without consuming a required step, fails the run.
- Set `optional: true` only when both paths are valid. For example, `phone_number_spoken_digits` allows the bot to either record the spoken 10-digit number immediately or confirm it first; both paths must save the normalized number. Optional steps can be skipped, but the runner does not support arbitrary branching or loops.
- Match likely paraphrases without accepting unrelated questions, and use `expected` to check the saved facts, not just whether the bot moved on.
- Use `readback_digits` (a quoted string) alongside `expect` when confirming a digit sequence. It checks all digits in the turn, not just a matching suffix. For a compound readback, capture the entire field in an `expect` group named `readback` to check its digits separately.
- Use `forbid_tools` on a step to reject named tool calls made in response to that step’s reply. Use `expected_after` to check state immediately after the reply, including when a rejected tool call is harmless but a successful write would be wrong. Use `expect_final` and `reject_final` to check wording on the stop-node turn (for example, distinguish unresolved coverage from a denial).

### Confirmation and clarification coverage

| Flow | Fixed checkpoint examples |
| --- | --- |
| SSN last four | `ssn_readback_confirmed_english`, `stt_ssn_clipped_digit`, `ssn_readback_correction_spanish` |
| Callback number | `clipped_callback`, `callback_number_correction` |
| Date of birth | `dob_repeat_request`, `stt_dob_clipped_year_spanish`, `dob_readback_correction` |
| Legal and alternate names | `legal_name_yes_with_spelling_correction`, `alternate_name_type_followup` |
| Mailing address | `mailing_address_clarify_and_correct` |
| Incident locality | `service_area_city_county_disambiguation`, `service_area_confirm_out_of_state` |
| Adverse parties and household | `organization_optional_details`, `household_names_and_exclusion` |
| Income and assets | `ambiguous_weekly_wage`, `income_correction`, `assets_summary_confirmed` |

`stop_on_end: true` can replace `stop_node` when the last tool ends the intake. Use `expect_final` to verify the closing message, not just that the session stopped.

### Live Gemma SSN regression

Once valid Bedrock credentials are configured, run the SSN-only cases with `BEDROCK_LLM_MODEL` set to `google.gemma-4-26b-a4b` in the environment file:

```bash
uv run python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/intake_variance_checkpoints.yml \
  --only ssn_readback_confirmed_english stt_ssn_clipped_digit ssn_readback_correction_spanish \
  --repeats 3 --output logs/intake-ssn/results.json
```

Gemma answers live on the `flex` tier (enforced by the checkpoint runner); the caller uses fixed, question-checked synthetic replies. The cases check English readback with leading zeros, recovery from a clipped answer, and Spanish readback after a correction. Each forbids saving before confirmation and checks the exact digits saved afterward. This is a text regression, not an audio test.

## Fixed synthetic audio transcription probe

To find out what the phone guard actually receives, without involving Gemma or a caller model, run:

```bash
uv run python scripts/probe_flux_transcription.py es 'Ochocientos cuatro quinientos cinco cero uno cuarenta y siete.'
```

This opt-in probe sends the supplied text to billable Deepgram Flux TTS, streams the resulting 8 kHz PCM through the bot’s post-language-selection `IntakeFluxSTTService` with WebSocket test-call settings, and prints finalized turns as JSON. Use only synthetic utterances. Replay the **finalized turns**, not the TTS input, in deterministic guard tests. This isolates transcription; it does not simulate an entire conversation, a human speaker, or phone-network noise.

[`flux_phone_checkpoints.yml`](flux_phone_checkpoints.yml) preserves three finalized turns for fixed-caller replay with `scripts/evaluate_all_llm_checkpoints.py --fixtures client/python/flux_phone_checkpoints.yml`. In a one-run comparison with Gemma 4, `d01e047` saved both Spanish numbers correctly; the experimental grounding branch (`fd67758`) instead requested clarification on both. **Known failing case:** both versions read back a six-digit phone fragment plus the caller's stated birth year as a ten-digit number, and supplied January 1 for a DOB given only as a year. The fixture never confirms that readback. A prompt-only trial did not reliably fix it. Treat this catalog as diagnostic, not an all-green release gate.

## WebSocket Audio Client (`client.py`)

Start the local server first:

```bash
uv run uvicorn server:app --host 127.0.0.1 --port 8765 --reload
```

Then run a test script:

```bash
uv run python client/python/client.py --script standard_english
```

Requires `DEEPGRAM_API_KEY` and `AWS_BEARER_TOKEN_BEDROCK` (or `CALLER_LLM_API_KEY`). Uses Deepgram Flux STT and Flux TTS for both English and Spanish scripts.

The client connects to `/ws` and sends a first-frame JSON metadata handshake (`call_id`, `caller_phone_number`, optional `auth_token` / `idle_timeout_secs`) before streaming audio frames. Calls with a `ws-test` prefix default to a 45-second server user idle timeout unless overridden.
