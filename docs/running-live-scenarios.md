# Running Live Intake Scenarios

This guide covers how to run live Gemma 4 intake scenarios locally:

1. **WebSocket audio scenarios** (`client/python/client.py` against `server.py`) — end-to-end voice calls through Deepgram Flux STT/TTS and optional LegalServer persistence.
2. **Fixed-reply regression checkpoints** (`scripts/evaluate_all_llm_checkpoints.py`) — deterministic pass/fail regression gate against live Gemma 4 without a caller LLM.
3. **Exploratory text-client scenarios** (`client/python/text_client.py`) — full text calls driven by an automated caller LLM (`openai.gpt-oss-20b`), with no audio or LegalServer writes.

Before adding or running Gemma 4 intake tests, review the caller policy in `README.md#caller-policy-for-gemma-4-intake-tests`. Keep all run logs, transcripts, and state snapshots under `logs/` (gitignored).

---

## 1. Live WebSocket Audio Scenarios (optional LegalServer write)

### Start the local server

In terminal 1, from the repository root:

```bash
# Writes to LegalServer when LEGALSERVER_TESTING_DISABLE_CONNECTION is unset/false
# and your LegalServer credentials are configured in .env.
# ENABLE_DEV_STATE_PERSISTENCE=true enables logs/flow_manager_state.json for --validate.
ENABLE_DEV_STATE_PERSISTENCE=true .venv/bin/uvicorn server:app --host 127.0.0.1 --port 8765
```

For a **dry run**, use a dedicated dotenv file. The app loads dotenv with overrides enabled, so inline flags or unsetting credentials in your shell do not override `.env`. The file below keeps the model and audio credentials but explicitly disables LegalServer and blanks both Dialpad SMS credentials, even if they are exported in your shell.

```bash
(
  mkdir -p logs && dry_env=$(mktemp "$PWD/logs/websocket-dry-run.XXXXXX") || exit 1
  trap 'rm -f "$dry_env"' EXIT
  { cat .env && printf '\n%s\n' \
    'LEGALSERVER_TESTING_DISABLE_CONNECTION=true' \
    'DIALPAD_API_KEY=' \
    'DIALPAD_SMS_NUMBER=' \
    'ENABLE_DEV_STATE_PERSISTENCE=true' \
    "INTAKE_BOT_ENV_FILE=$dry_env"; } > "$dry_env" || exit 1
  PYTHON_DOTENV_DISABLED=false INTAKE_BOT_ENV_FILE="$dry_env" \
    .venv/bin/uvicorn server:app --host 127.0.0.1 --port 8765
)
```

Use only the local WebSocket client and synthetic data for this dry run; do not place a real phone call. This is still a live audio/model run, not an offline test.

### Run a scenario client

In terminal 2, pick any scenario from `client/python/scripts.yml` (for example: `denise`, `celeste`, `marcus`, `victoria`, `vicky_guided`):

```bash
CALLER_LLM_MODEL=openai.gpt-oss-20b \
  .venv/bin/python client/python/client.py \
  --script denise \
  --url http://127.0.0.1:8765 \
  --validate
```

By default the client sends no caller ID, so the simulated caller gives the callback number from the scenario. Add `--phone` only to test caller-ID behavior explicitly.

### Where to inspect results

- **Server & transcript logs:** `logs/<call_id>_server.log` and `logs/<call_id>_transcript.log`.
- **LegalServer record:** look near the end of the server log for `LegalServer save complete:` (or `LegalServer save degraded:` / `LegalServer save skipped:`) and the created `matter_uuid`.
- **Saved flow state:** `logs/flow_manager_state.json` keyed by `<call_id>` (when `ENABLE_DEV_STATE_PERSISTENCE=true`).

---

## 2. Fixed-Reply Regression Checkpoints (recommended pass/fail gate)

These run the real Gemma 4 intake flow in text mode using fixed, question-checked caller replies. No caller LLM, LegalServer write, or Dialpad SMS is invoked, and `scripts/evaluate_all_llm_checkpoints.py` automatically sets `BEDROCK_SERVICE_TIER=flex`.

### End-to-end full-call regressions (EN + ES + multi-party/review)

```bash
.venv/bin/python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/full_call_checkpoints.yml \
  --output logs/full_call_checkpoints.json \
  --timeout 120
```

### Targeted single-case run

```bash
.venv/bin/python scripts/evaluate_all_llm_checkpoints.py \
  --fixtures client/python/intake_variance_checkpoints.yml \
  --only adverse_party_multi_org_and_contact \
  --output logs/variance_one.json \
  --timeout 90
```

### Run the pass/fail checkpoint catalogs

```bash
(
  mkdir -p logs && gate_dir=$(mktemp -d "$PWD/logs/checkpoint-gate.XXXXXX") || exit 1
  echo "Checkpoint gate results: $gate_dir"
  failed_catalogs=()
  for catalog in client/python/*_checkpoints.yml; do
    # Known-failing transcription probe: diagnostic only, not a release gate.
    [[ "$catalog" == client/python/flux_phone_checkpoints.yml ]] && continue
    name="$(basename "$catalog" .yml)"
    repeats=1
    [[ "$name" == intake_resilience_checkpoints ]] && repeats=3
    if ! .venv/bin/python scripts/evaluate_all_llm_checkpoints.py \
      --fixtures "$catalog" --repeats "$repeats" \
      --output "$gate_dir/${name}.json" \
      --timeout 120; then
      failed_catalogs+=("$catalog")
    fi
  done
  if (( ${#failed_catalogs[@]} )); then
    printf 'Failed checkpoint catalog: %s\n' "${failed_catalogs[@]}" >&2
    exit 1
  fi
)
```

The gate fails on any `FAIL` or `ERROR`; report all failed catalogs and cases, using the per-catalog JSON to distinguish saved-state or wording mismatches from runtime errors. For diagnosis, rerun a specific case with `--only` and a **different** output file. Run `client/python/flux_phone_checkpoints.yml` separately when investigating transcription (see the [probe notes](../client/python/README.md#fixed-synthetic-audio-transcription-probe)). Exploratory calls and diagnostic reruns are not gate results and do not replace the original failures.

---

## 3. Exploratory Text-Client Scenarios (no audio, no LegalServer write)

Uses `openai.gpt-oss-20b` as the simulated caller against the local text pipeline (`RecordingSMS` stub, no LegalServer calls). As with the audio client, caller ID is omitted unless you pass `--phone`:

```bash
# Single scenario
.venv/bin/python client/python/text_client.py \
  --script denise \
  --caller-model openai.gpt-oss-20b

# All scenarios in client/python/scripts.yml
.venv/bin/python client/python/text_client.py \
  --all \
  --caller-model openai.gpt-oss-20b \
  --continue-on-failure
```
