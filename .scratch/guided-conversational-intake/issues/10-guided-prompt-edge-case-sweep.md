# Guided prompt and edge-case sweep (next batch)

Status: needs-info

## Context

Commit `224ce48` hardened the deterministic gate and prompts for: group
receivers ("everyone", "the kids", "my husband", "both of us"), no-income
source answers ("she doesn't work"), spoken amounts ("twelve hundred"),
"that's all" / "nothing else", correction cues ("yes, but ..."),
"none" / "a couple" / "my husband and me" household counts, and short repeat
phrases. The phrasings below still rely on the model or are unverified.

## Next batch to cover

For each: add a deterministic-gate case and/or a prompt instruction, plus a
scripted test. Any newly discovered semantic ambiguity should become its own
ticket.

### Who receives income

- "half of us", "just the adults", "the two of us"
- "my roommate", "my mother", "my daughter's father"
- "nobody gets anything except me"
- "I'm not sure", "I don't know", "can you ask me later"

### Income source, amount, period

- "it varies", "sometimes $X sometimes $Y", "it depends on the month"
- "I get tips", "under the table", "seasonal work"
- "she stopped working in June", "he was laid off"
- "about", "around", "roughly", "a little over", "less than",
  "between X and Y"
- "eight fifty", "fifteen fifty" (see ticket 04)

### Corrections

- "it's $950 not $1,200" without naming a category
- "remove my job income"
- "Michael doesn't get child support anymore"
- "the child support is for Sophie"

### Summary confirmation

- "everything is right except the child support"
- "that's not what I said"
- "go back to the amount"
- "yes" followed by a long pause then "wait"

### Household composition

- "my mom and my two kids" (see ticket 04)
- "a few adults", "several kids"
- "three of us total"
- "my roommate and her daughter"

### Interaction control

- repeat and stop at every guided node, including right after a tool call
- correction requested immediately after a recorded answer
- caller answers a different question than the one asked

## Acceptance criteria

- Each phrasing is either handled deterministically with a test, or
  explicitly delegated to the model with a prompt instruction and a scripted
  test proving that path.
- A live PhoneLLM spot-check of the batch is recorded in the ticket comments.
- Any new semantic ambiguity becomes its own ticket rather than being decided
  implicitly.

## References

- `src/intake_bot/bot.py` (deterministic gate)
- `src/intake_bot/data/node_prompts.yml` (guided prompts)
- `tests/test_text_pipeline.py`, `tests/test_guided_income_flow.py`

## Comments

### 2026-11-06 — Offline sweep implemented; live/interaction gates remain open

Implemented on `agent/guided-sweep-20261106` from
`58c387dee452422c6a472ddd4e1abdb23f573362`. No real calls, inference service
requests, deployment, or secrets were used. Status remains `needs-info`, not
resolved: the required live PhoneLLM spot-check is **pending**, and the two
checkpoint-control cases below are partial/deferred to human-only ticket 05.
Scripted inference is not evidence of real model accuracy or audio timing.

#### Phrase coverage

All tests below are in `tests/test_guided_prompt_edge_cases.py`. They exercise
`TextSession`, the real PhoneLLM gate, FlowManager transitions, and guided
handlers. Only the external OpenAI-compatible streaming API is scripted.
Delegation tests assert that the real request contains the explicit prompt
instruction, the scripted clarification/tool response reaches the caller or
handler, and data is preserved or bound to the intended person. They do not
assert that an untested live model will follow those instructions.

| Batch phrases | Offline coverage / disposition |
| --- | --- |
| "half of us", "the two of us", "my roommate", "my mother", "my daughter's father" | `test_guided_receivers_relationships_and_subsets_require_identified_people`: delegated clarification, followed by deterministic named-member answer. Compound relationships cannot select the child. `test_guided_receiver_mother_does_not_select_both_parents` also guards the two-parent case. |
| "just the adults", "nobody gets anything except me" | `test_guided_receivers_unambiguous_groups_are_deterministic`: exact draft recipient IDs, no inference. |
| "I'm not sure", "I don't know", "can you ask me later" | `test_guided_receivers_unknown_is_not_zero_or_caller_income`: explicit model clarification, no empty/zero-income draft and no later-step promise. |
| "it varies", "sometimes $X sometimes $Y", "it depends on the month" | `test_guided_income_unclear_amounts_or_current_sources_are_not_invented`: delegated request for a caller-supplied single amount/source/period, then deterministic complete packet. No averaging or endpoint choice. Decision tracked in new ticket 13. |
| "I get tips", "under the table", "seasonal work", "she stopped working in June", "he was laid off" | Same parametrized source test: clarify current source/amount/period; past employment does not imply zero current income. |
| "about", "around", "roughly", "a little over", "less than", "between X and Y" | Same source test, plus `test_guided_income_qualified_correction_does_not_pick_an_exact_value` and `test_guided_income_social_security_clarification_does_not_erase_amount_qualifier`. No inferred exact amount; ticket 13 tracks normalization policy. |
| "eight fifty", "fifteen fifty" | Bare forms delegate clarification in the source test; `test_guided_income_short_money_with_period_is_deterministic` verifies 850/1550 with explicit monthly context, per ticket 04. |
| "it's $950 not $1,200" without a category; "the child support is for Sophie" | `test_guided_income_ambiguous_corrections_do_not_change_draft`: explicit clarification of person/source/actual payment recipient. No old-amount matching or beneficiary-to-recipient inference. Atomic reassignment decision tracked in new ticket 14. |
| "remove my job income", "Michael doesn't get child support anymore" | `test_guided_income_named_removals_preserve_other_entries`: deterministic targeted removal and reconfirmation; unrelated entry preserved. |
| "everything is right except the child support", "that's not what I said", "go back to the amount", same-turn "yes ... wait" | `test_guided_income_summary_correction_cues_do_not_commit`: deterministic rejection to existing correction node; no commit. |
| "yes", then separate late "wait" | `test_guided_separate_wait_after_confirmation_does_not_reopen_committed_income`: separate finalized text turns, delegated assets-step response, confirmed income unchanged. **Partial/deferred to 05**: no post-commit reopen contract, no audio pause-timing claim. |
| "my mom and my two kids" | `test_guided_household_named_mom_and_two_kids_have_explicit_counts`: deterministic 1 other adult / 2 children before confirmation, per 04. |
| "a few adults", "several kids", "three of us total" | `test_guided_household_vague_or_total_counts_need_split`: explicit model request for exact other-adult/under-18 split, then deterministic clarified counts. No vague-count inference. |
| "my roommate and her daughter" | `test_guided_household_roommates_daughter_needs_child_count`: deterministic targeted under-18 count question, then combines clarified count. No age guess. |
| Repeat and stop at every guided node | `test_guided_nodes_repeat_and_stop_preserve_financial_state`: 20 boundaries (DV/exclusion, household collection/confirm/roster, all seven income interview nodes, income over-limit, assets presence/benefits/three categories/list/over-limit). Controls require no inference and preserve financial data. Legacy `record_income` is not a guided interview node. |
| Repeat/stop right after a tool call | `test_guided_repeat_and_stop_immediately_after_source_tool`: actual receiver/source transitions, repeats the newly active question and stops without stale-answer capture. |
| Correction immediately after recorded answer | `test_guided_correction_immediately_after_answer_preserves_draft_until_summary`: delegated acknowledgement, no claim the correction was applied, draft unchanged, current more-income question re-asked. **Partial/deferred to 05**: corrections are offered at existing summary checkpoint, not implemented as arbitrary rewind. |
| Caller answers a different question | `test_guided_income_answer_for_another_member_is_delegated_and_bound_correctly`: real model-tool dispatch with explicit `recipient_name` binds SSI to Sophie, not current caller. `test_guided_income_zero_for_different_person_is_not_assigned_to_current_person` preserves draft instead of marking the wrong person zero. |

#### Validation and remaining gates

- Red → green slices at the approved text-replay/guided-handler seams, including
  receiver unknown/relationship turns, variable amounts, summary/correction
  cues, household ambiguity, named-recipient delegation, and control deferral.
- 70 new scripted replay cases. `uv run pytest tests/test_guided_prompt_edge_cases.py
  tests/test_guided_income_flow.py tests/test_text_pipeline.py -q`: **149 passed**.
  Final `uv run pytest -q`: **1007 passed**, two upstream deprecation warnings.
- `uv sync` used this worktree's own environment; no dependency files changed.
- `uvx pyrefly check`: zero errors. Scoped `uv run ruff check` and
  `uv run ruff format --check` passed for both changed Python files.
  `tombi lint` / `tombi format --check`: five files clean.
  Repository-wide Ruff lint has existing `EXE001` findings for non-executable
  shebang scripts `scripts/benchmark_phone_llm.py` and `scripts/send_dialpad_sms.py`;
  neither script is modified here.
- Commit-hook attempt (`mise run pre-commit`) also stopped at these two existing
  `EXE001` errors. Mise used Ruff 0.17.4; this worktree's uv Ruff is 0.16.8.
  The hook's `--fix` also removed two unrelated noqa comments; those changes
  were restored immediately and are not in this diff. With supervisor approval,
  the scoped commit uses one-command `git -c core.hooksPath=/dev/null commit`
  after the passing checks above; no persistent hook/config change is made.
- Live PhoneLLM spot-check: **PENDING**. Scripted streaming validates delegation
  plumbing, not real inference quality, latency, STT/TTS, pause segmentation,
  or rollout safety. Do not treat this ticket as fully accepted or resolved.
- Remaining decisions: ticket 05 checkpoint controls; new ticket 13 qualified/
  variable amounts; new ticket 14 child-support recipient moves. Independent
  review is required before acceptance/cherry-pick.

### 2026-11-06 — Independent-review P1/P2 corrections

Fixed the accepted review findings on `refactor-cleanup-pc1100` from `0770cad`.
Status remains `needs-info`: no live PhoneLLM check, call, deployment, or external
inference request was performed. The ticket's live and interaction gates above
remain open; scripted inference proves plumbing, not model accuracy.

- P1 reproduction: the public `TextSession`/real `PhoneLLMService` replay for
  "I have no job but get about $800 a month from SSI." dispatched zero income
  because packet rejection fell through to the `no job` fallback. Shared
  amount/current-source clarification exclusions now precede **all** source
  fallbacks, including prior Social Security amount reuse and unknown-income
  recording. The adjacent recipient zero fallback and correction parser use
  the same exclusions rather than silently zeroing or inventing an amount.
- Approved adjacent data-loss prevention: a contrasted answer without a usable
  numeric packet ("I have no job but get SSI", "no income except SSI") delegates
  before zero/unknown fallbacks. Exact positive numeric packets still take
  precedence; simple no-income answers and receiver identification such as
  "nobody gets anything except me" remain deterministic. This adds no amount
  normalization or eligibility policy.
- Added 23 public replay cases in `tests/test_guided_prompt_edge_cases.py`:
  source/recipient zero-fallback bypasses, variable benefits/tips/seasonal work,
  qualified corrections, simple no-income preservation, and exact SSI packets.
  Delegation checks assert the actual scripted inference request, clarification
  delivered to the caller, unchanged interview draft, and no committed income.
- P2: stack-extension guidance in `docs/phonellm-hardening-plan.md` now points
  to shared tag detection in `src/intake_bot/tool_markup.py` and
  `PhoneLLMService._parse_streamed_tool_call`, not removed `_MARKUP_MARKERS`.

Validation (offline only):

- Initial red: `uv run pytest tests/test_guided_prompt_edge_cases.py -q -k
  'clarification_precedes or simple_no_income or qualified_correction'`:
  **12 failed, 7 passed, 68 deselected** before the fix; the identical green
  slice then **19 passed, 68 deselected**.
- Added contrasted-answer red: `uv run pytest tests/test_guided_prompt_edge_cases.py
  -q -k 'clarification_precedes or simple_no_income or qualified_correction or
  exact_benefit_packet or unambiguous_groups'`: **5 failed, 22 passed,
  66 deselected**; identical final slice **27 passed, 66 deselected**.
- `uv run pytest tests/test_guided_prompt_edge_cases.py
  tests/test_guided_income_flow.py tests/test_text_pipeline.py -q`:
  **257 passed**, three upstream warnings.
- Scoped `uv run ruff check` and `uv run ruff format --check` passed after
  formatting one new test call. `mise run check:pyrefly`: **0 errors**.
- Final `mise run check`: tombi lint/format clean (five files), Ruff lint and
  format clean (105 files), pyrefly **0 errors**; **1130 passed, 1 xfailed,
  17 warnings** in 42.40 seconds. The existing upstream-drain xfail remains.
- Logs: `/tmp/vlas-review-20261106/p1-red.txt`, `p1-green.txt`,
  `p1-contrast-red.txt`, `p1-contrast-green.txt`, `p1-focused.txt`, and
  `p1-mise-check.txt`.
- The unrelated pre-existing noqa removals in `src/intake_bot/nodes/validator.py`
  and `tests/test_deployment_layout.py` were preserved unchanged and excluded
  from the scoped commit.
- Independent re-review of `fee740d` verified both accepted findings fixed,
  found no introduced data-loss/fallthrough regression, and approved the
  corrections. The live and human-decision gates remain unchanged; this
  ticket is not fully resolved.
