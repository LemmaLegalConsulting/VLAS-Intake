# Pipecat upstream: sparse streamed tool-call indices

Checked **2026-11-12 (UTC)** using live GitHub REST requests via `gh api`, including open/closed issues and PRs, issue comments/timelines, PR diffs/tests, and upstream source. Scope: the failure described in [our compatibility plan](../phonellm-tool-stream-compatibility-plan.md), not implementation work.

## Conclusion

**Yes: upstream already knows about nonzero starting indices, and two open PRs propose keyed assembly fixes.** The closest issue is **#4987**, whose title suggests an ID problem but whose investigation identifies a first call at **index 1**. **#5342** directly targets that assumption; **#6306** covers it alongside multiple-call loss. Neither PR is merged. Current `main` still has the faulty assembler.

This is an **exact root-cause match**, not an exact reproduction of our Cloudflare **index-2, name-only then arguments-only, silently skipped dispatch** fixture. The reviewed upstream reports/tests demonstrate index 1 (usually a phantom empty call), not that precise index-2 fixture. No exact index-2 report was identified within the bounded searches below.

## Direct matches and linked proposals

Dates below are UTC calendar dates; “updated” is GitHub's API `updated_at`.

| Primary source (exact title) | State and dates | Relevance |
|---|---|---|
| [#4987 — OpenAILLMService: streaming tool call gets empty tool_call_id when id and name arrive in separate deltas](https://github.com/pipecat-ai/pipecat/issues/4987) | **Closed**; opened 2026-07-08; closed/updated 2026-10-13 | Exact counter/index-assumption match in the investigation, although the original report emphasizes empty IDs/context corruption rather than our silent loss. Closed for inactivity, **not evidence of a fix**. |
| [#5342 — fix(openai): accumulate streamed tool calls by index](https://github.com/pipecat-ai/pipecat/pull/5342) | **Open, unmerged**; opened/updated 2026-08-16 | Says “Fixes #4987”; replaces `func_idx` with per-index buffers, processes every tool entry, captures ID independently, skips empty ID/name calls. Regression splits name and arguments across two **index-1** chunks. Direct proposed fix for the sparse-start root cause. |
| [#6306 — fix(openai): keep every streamed tool call, not just delta.tool_calls[0]](https://github.com/pipecat-ai/pipecat/pull/6306) | **Open, unmerged**; opened/updated 2026-10-21 | Broader overlapping fix: every entry, keyed fragments, first index 1, and reused indices with different IDs. No issue-closing reference in its body. Tests include first index 1, but that fixture is a single complete chunk, not our fragmented index 2. |
| [#5023 — Fix empty tool_call_id when id and name arrive in separate streaming deltas](https://github.com/pipecat-ai/pipecat/pull/5023) | **Closed, not merged**; opened 2026-07-13; closed/updated 2026-08-01 | Says “Fixes #4987”; only decouples ID capture from name capture. Related to sticky ID preservation, **not a sparse-index fix**. Closed after investigation showed it left the phantom-call failure unchanged. |

The decisive [2026-08-01 comment on #4987](https://github.com/pipecat-ai/pipecat/issues/4987#issuecomment-5151529067) reports live gpt-5.1 Responses output passed through LiteLLM 1.94.1: reasoning occupies `output_index=0`, and LiteLLM passes the function's `output_index=1` through as `tool_call.index=1`. The ID and name arrive **together**. Pipecat's counter flushes a phantom empty call. This explains that reproduction only; it does **not** establish why Cloudflare emitted index 2.

The [#5023 closure explanation](https://github.com/pipecat-ai/pipecat/pull/5023#issuecomment-5151529134) explicitly recommends per-index accumulation instead. The [2026-10-13 closure comment on #4987](https://github.com/pipecat-ai/pipecat/issues/4987#issuecomment-6148193231) cites lack of follow-up, not successful repair. PR status was checked through `/pulls/{number}` (`merged=false`, `merged_at=null`), not inferred from issue closure or a non-null `merge_commit_sha`.

## Related, not the same failure

- [#3887 — Fix LLM response duplication on interleaved tool calling](https://github.com/pipecat-ai/pipecat/pull/3887): **closed, unmerged**; opened 2026-03-01, closed/updated 2026-10-21. “Interleaved” here means **text → tool → text** context-buffer duplication, not interleaved argument fragments at sparse indices. Do not treat its title as evidence of an assembler fix.
- [#4059 — Tool calls with empty/null arguments silently dropped (affects vLLM, Ollama, and other OpenAI-compatible providers)](https://github.com/pipecat-ai/pipecat/issues/4059): **closed**; opened 2026-03-17, closed 2026-03-27, updated 2026-03-27. Linked [#4060 — fix(openai): handle tool calls with empty/null arguments](https://github.com/pipecat-ai/pipecat/pull/4060): **merged/closed 2026-03-27**; opened 2026-03-17, updated 2026-06-25. Defaults missing arguments to `{}` and removes the arguments-truthiness dispatch gate. Similar silence, **different cause**; does not repair the index counter or empty-name gate.

Both open keyed proposals retain IDs independently of name fragments by inspection. Neither reviewed test suite explicitly covers our fragmented-name/ID-retention fixture or genuinely alternating call fragments (`A → B → A`); #6306's “parallel” distinct-index test is sequential. These are candidate fixes, not verified substitutes for our acceptance suite. #6306 also accepts missing indices using a last-call fallback and handles conflicting IDs differently from our plan's reject-ambiguity contract.

## Current source check

Fetched `main` at [`f27dd8c102cdd648dea0ada48b609662560ef724`](https://github.com/pipecat-ai/pipecat/commit/f27dd8c102cdd648dea0ada48b609662560ef724) (commit timestamp 2026-11-12T21:27:48Z). Its complete `base_llm.py` was byte-identical to the live [`v1.16.0` file](https://github.com/pipecat-ai/pipecat/blob/v1.16.0/src/pipecat/services/openai/base_llm.py).

The [pinned assembler](https://github.com/pipecat-ai/pipecat/blob/f27dd8c102cdd648dea0ada48b609662560ef724/src/pipecat/services/openai/base_llm.py#L550-L686) still starts `func_idx=0`, reads only `tool_calls[0]`, increments on mismatch rather than adopting the incoming index, assigns ID inside the name branch, and gates all dispatch on the final `function_name`. For our two-fragment index-2 shape, the second mismatch clears the saved name; the final gate skips dispatch. This is source inspection corroborating the local plan, **not a newly executed provider replay**.

Inspected proposal diffs/tests at [#5342 head `d9e03df`](https://github.com/pipecat-ai/pipecat/blob/d9e03dfbecf4b630639142eda82677cc302d8df6/tests/test_openai_llm_timeout.py) and [#6306 head `4be4b4f`](https://github.com/pipecat-ai/pipecat/blob/4be4b4f0b74b12e6d6018a84a63570a2e04bfc5a/tests/test_openai_stream_tool_calls.py). Their reported test successes are authors' claims; upstream tests were not run during this research.

## Bounded search / reproducibility

Used `gh api -X GET search/issues -f 'q=repo:pipecat-ai/pipecat …' -f per_page=100`. GitHub's issue search includes PRs and both states unless qualified. Explicit `"tool" "index"` partitions returned **4 open issues, 21 closed issues, 3 open PRs, 21 closed PRs**. All results in those partitions were retrieved; `incomplete_results=false`.

Additional repository-scoped queries: `sparse`, `nonzero`, `"non-zero"`, `"func_idx"`, `"tool" "indices"`, `"tool" "interleaved"`, `"tool" "interleaving"`, `"tool" "parallel"`, `"tool_call_id"`, `"multiple tool"`, `"tool" "Cloudflare"`, `"tool" "index=2"`, `"tool" "index 2"`, `"tool" "silent"`, `"tool" "out of order"`, `"tool" "fragment"`, and `"tool" "preserve" "id"`. Retrieved both pages of the 179-result `silent` query; all others fit one 100-result page. Search tokenization is not literal code matching, especially for `index=2`.

Followed relevant hits with `gh api repos/pipecat-ai/pipecat/{issues,pulls}/{number}`, issue `/comments` and `/timeline`, PR `/files`, and `/contents/…?ref=…`. This is a bounded public GitHub search, **not a comprehensive negative** across every discussion, fork, commit, or unindexed report.

**Next step:** follow the existing PRs before filing a duplicate; contribute the synthetic fragmented index-2 regression and sticky-ID/interleaving cases to that discussion. Do not assume an upgrade fixes production until a merged release passes our local regression. No issue/comment was filed, and no code, plan, or dependency was changed.
