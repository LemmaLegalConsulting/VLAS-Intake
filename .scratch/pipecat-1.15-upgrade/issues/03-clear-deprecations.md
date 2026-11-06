# Clear the project-owned Pipecat deprecations

Status: resolved

## Context

Since 1.13.0 pipecat raises its deprecations under
`warnings.simplefilter("always")`
([PR #6080](https://github.com/pipecat-ai/pipecat/pull/6080)), so
`[tool.pytest.ini_options].filterwarnings = ["ignore::DeprecationWarning:pipecat"]`
in `pyproject.toml` no longer hides them. Every remaining project-owned
deprecation must be fixed at the source, not filtered.

Current warnings, from `uv run pytest -q` (6 total, 3 ours):

| Warning | Origin |
| --- | --- |
| `pipecat.adapters.schemas.function_schema` deprecated (since 1.14.0) | `tests/test_text_pipeline.py:8` |
| `pipecat.adapters.schemas.tools_schema` deprecated (since 1.14.0) | `tests/test_text_pipeline.py:9` |
| `AggregatedTextFrame.aggregated_by` deprecated (since 1.13.0) | `src/intake_bot/testing/text_pipeline.py:216` — fixed in ticket 01 |
| `AudioContextTTSService` deprecated (since 0.0.105) | upstream, inside `DeepgramFluxTTSService` |
| `websockets.legacy` deprecated | upstream dependency |
| `` `async def handler(action)` `` deprecated (since 1.5.0) | upstream, pipecat's built-in `end_conversation` action |

## Required work

1. **Adapter imports** — in `tests/test_text_pipeline.py` replace

   ```python
   from pipecat.adapters.schemas.function_schema import FunctionSchema
   from pipecat.adapters.schemas.tools_schema import ToolsSchema
   ```

   with `pipecat.adapters.llm.schemas.function_schema` and
   `pipecat.adapters.llm.schemas.tools_schema`. `src/` does not import these
   paths anywhere; if it starts to, use the `llm` path.

2. **Deprecated `LLMSettings` fields** — in
   `src/intake_bot/testing/text_pipeline.py:90-96`, drop
   `filter_incomplete_user_turns=None` and
   `user_turn_completion_config=None`. Both fields are deprecated since 1.7.0
   in favour of `LLMUserAggregatorParams`; `None` is not the same as the
   `NOT_GIVEN` default the settings object uses, so passing them actively opts
   in to the deprecated field. `ScriptedLLMService` does not need turn-completion
   filtering (the aggregator in `build_context_aggregator()` owns turn strategy
   configuration).

3. **Warning policy** — pick one and write it down in the new
   `docs/pipecat-1.15.0-review.md` (ticket 06):
   - Either drop the `filterwarnings` entry entirely and let pipecat's
     deprecations surface (they cannot be suppressed anyway, and a new one is a
     useful signal in CI), or
   - keep it only if it still suppresses something concrete. Verify with
     `uv run pytest -q -W default` before keeping it; do not add broader ignores
     to silence upstream warnings.

   Do not add ignores for the three upstream warnings above; they are not
   actionable here.

## Acceptance

- `uv run pytest -q` reports no `DeprecationWarning` whose file is under `src/`
  or `tests/`.
- `grep -rn "adapters.schemas\|filter_incomplete_user_turns\|user_turn_completion_config" src tests`
  returns nothing.
- The remaining warnings are only the three upstream ones listed above.

## Results

- Migrated adapter imports and left the deprecated LLM settings unset.
- Chosen warning policy: removed the blanket Pipecat `filterwarnings` ignore;
  no new ignores. Retain upstream diagnostics as upgrade signals.
- `uv run pytest -q -W default tests/test_text_pipeline.py tests/test_text_client.py
  tests/test_server.py` — **116 passed**, 3 warnings: upstream `audioop`,
  `AudioContextTTSService`, and the built-in one-argument end action. No warning
  originates in project source/tests. `websockets.legacy` remains an accepted
  upstream diagnostic but was not exercised in this subset.
- **Evidence differs from the original three-category expectation:** removing
  the blanket ignore also reveals `audioop` at `pipecat/audio/utils.py:14` on
  Python 3.12. This is upstream, not silenced or changed locally. pytest-asyncio
  emits its pre-existing unset-loop-scope advisory before the summary as well.
- `uv run pyrefly check` — **0 errors**; `tombi lint` and focused Ruff passed.
- Source-only grep for old adapter paths/deprecated settings: no matches.
- Full-suite warning inventory remains a parent integration gate.
