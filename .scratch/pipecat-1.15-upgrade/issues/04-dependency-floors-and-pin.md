# Align dependency floors and cap the Pipecat range

Status: resolved

## Context

`uv.lock` was re-locked for `pipecat-ai>=1.15.0` and resolves
`pipecat-ai==1.15.0` with a large transitive bump:

| package | before | after |
| --- | --- | --- |
| pipecat-ai | 1.11.0 | 1.15.0 |
| aiohttp | 3.14.3 | 3.14.5 |
| av | 17.1.0 | 19.0.2 |
| daily-python | 0.32.0 | 0.37.0 |
| deepgram-sdk | 7.9.0 | 7.17.0 |
| fastapi / starlette | 0.141.1 / 1.6.0 | 0.162.0 / 1.10.0 |
| onnxruntime | 1.24.4 | 1.31.1 |
| openai | 3.15.0 | 3.46.0 |
| pipecat-ai-prebuilt | 1.2.1 | 1.3.0 |
| pipecatcloud | 1.2.0 | 1.5.0 |
| pydantic | 2.13.5 | 2.14.3 |
| pillow | 12.3.0 | 13.0.0 |
| uvicorn | 0.53.0 | 0.54.0 |

Dropped from the lockfile: `nltk`, `joblib`, `regex`, `sympy`, `mpmath`,
`cloudpickle`, `defusedxml`, `tqdm`. Added: `sentencex` (sentence aggregation),
`opentelemetry-*` (pipecat tracing).

Two problems remain in `pyproject.toml`.

1. **`aiohttp>=3.14.3` understates the real floor.** `pipecat-ai` 1.15 requires
   `aiohttp<4,>=3.14.4`, the release that carries several security fixes
   ([PR #6325](https://github.com/pipecat-ai/pipecat/pull/6325)). A direct
   dependency should not advertise a range it cannot actually be installed with.
2. **`pipecat-ai[azure,daily,deepgram,runner,silero,webrtc]>=1.15.0` has no
   upper bound.** Every deprecation this upgrade touches — adapter modules,
   `aggregated_by`/`text_type`, `trigger_user_turn_stopped`, `deferred()`,
   `ExternalUserTurnCompletionStopStrategy`, `filter_incomplete_user_turns` — is
   scheduled for removal in 2.0.0. 2.0.0 will remove all of them at once, so an
   open range turns the next `uv lock --upgrade` into a silent breaking change.

The `dev` group's `pipecat-ai[websocket]>=1.11.0` also lags the main floor; it
should track the same range so the extras cannot resolve to different versions.

## Required work

1. Raise the direct `aiohttp` floor to `>=3.14.4`.
2. Cap the main dependency: `pipecat-ai[azure,daily,deepgram,runner,silero,webrtc]>=1.15.0,<2`.
   Do the same in the `dev` group: `pipecat-ai[websocket]>=1.15.0,<2`.
3. Leave `pipecatcloud` and the `pipecat-ai-*` tooling floors alone unless
   `uv lock` disagrees; the lock already resolves them.
4. `uv lock` and confirm the only lockfile changes are the range metadata, not
   new resolutions.
5. Note that `Dockerfile` already builds with `uv sync --locked`, so the cap is
   honoured in deployment; nothing to change there.
6. Do not re-pin transitive packages (`onnxruntime`, `av`, `openai`, …). The
   lockfile covers them, and ticket 05 is where behavioural regressions from
   those bumps get caught.

## Acceptance

- `uv lock --check` passes.
- `uv sync --locked --no-dev` succeeds from a clean cache (this is what the
  Docker build does).
- `uv tree --depth 1 | grep pipecat` shows every `pipecat-ai` entry resolving to
  a single 1.15.x version.
- `uv run pytest -q` still green.

## Results

- Main and dev Pipecat requirements now both use `>=1.15.0,<2`; direct aiohttp
  floor is `>=3.14.4`. Tooling/provider floors and Dockerfile are unchanged.
- `uv lock` and `uv lock --check` — **passed**, 137 packages. A TOML comparison
  of `(name, version, source)` against the preceding commit confirms all package
  resolutions unchanged; the lock diff contains only the three range metadata
  edits. The large 1.11-to-1.15 prerequisite lock update was included in 01/02.
- Clean-cache production dependency install — **passed** on macOS/arm64,
  Python 3.12: `UV_PROJECT_ENVIRONMENT="$CLEAN_INSTALL_ROOT/venv" uv sync
  --locked --no-dev --cache-dir "$CLEAN_INSTALL_ROOT/cache"`, with both paths
  initially absent beneath a new `mktemp -d` directory. Installed metadata:
  **pipecat-ai=1.15.0, aiohttp=3.14.5**. Isolated environment/cache removed
  afterward; development environment was not pruned. This is not a Docker or
  Linux image-build validation.
- `uv tree --depth 1 | grep pipecat` — both main and dev entries **v1.15.0**.
- `uv run pyrefly check` — **0 errors**.
- `uv run pytest -q tests/test_flux_settings.py tests/test_turn_strategies.py
  tests/test_text_pipeline.py tests/test_text_client.py` — **88 passed**,
  3 upstream warnings.
- `tombi lint`, `tombi format --check`, focused Ruff — passed.
