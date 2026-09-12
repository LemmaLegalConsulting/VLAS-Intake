# Should intake-bot adopt Pipecat's declarative YAML Flows?

## Recommendation

**Yes, as a staged maintainability improvement alongside the move to LLM-generated node openings—not as a latency optimization or a prerequisite for changing models.** Keep Python responsible for validation, eligibility, state updates, and external effects; let the official YAML describe prompts, available tools, and transitions. Pilot a small section before converting the whole intake.

This assumes “remove nearly all TTS” means **remove explicit scripted speech** (`tts_say`, `TTSSpeakFrame`, and the node-opening speech builders), while continuing to synthesize the conversational LLM's text. A faster text LLM does not replace the TTS service. If the intention is native speech-to-speech, that is a separate pipeline/provider-compatibility investigation; the recommendation here does not establish compatibility with a particular realtime model.

Research baseline: Pipecat **v1.10.0**, inspected September 12, 2026. Small release correction: declarative `FlowConfig`/`Flow` was introduced in **v1.9.0** and is present in v1.10.0, rather than being new in the v1.10.0 release notes. [S1, S2]

## What is actually changing?

This repository **already uses Pipecat Flows**. The choice is not between a custom conversation engine and Pipecat's engine:

- `NodePrompts` loads YAML fragments, supplies message roles and node names, formats `{placeholder}` fields, and adds acknowledgment instructions.
- `nodes.py` combines those fragments with Python function references, context-reset settings, scripted speech actions, and runtime values.
- Tool handlers validate input, update state, and return `(result, NodeConfig | None)` to select the next step or stay put.
- `StateContextFlowManager` subclasses Pipecat's manager to inject filtered collected state when resetting context.

The official format replaces the **configuration/graph assembly layer**, not those domain services or the runtime manager. `Flow` compiles its configuration into ordinary `NodeConfig` dictionaries for the same `FlowManager`. [L1–L4, S3, S4]

| Concern | Current implementation | Official declarative format |
|---|---|---|
| Prompts | YAML fragments plus Python formatting | YAML messages; optional `!include` files |
| Available tools | Lists of callables in Python builders | Named functions resolved against Python handlers |
| Transitions | Handlers return node dictionaries | YAML target or branch table over a result field |
| Runtime prompt values | `.format(**kwargs)` and builders | `{{ key }}` / `{{ nested.key }}` from manager state |
| Validation of configuration | Primarily loader/runtime/tests | Pydantic structure/graph checks, handler binding checks, published JSON Schema |
| Business validation and effects | Python | Still Python |
| LLM and TTS execution | Pipecat pipeline and FlowManager | Same pipeline and FlowManager |
| State continuity after reset | Custom filtered state injection | Keep it initially; not automatically replaced by interpolation |

Official guidance says to default to YAML unless the flow requires runtime-generated structure, explicit JSON Schema control, or externally driven orchestration. Much of this intake's apparent dynamism is **dynamic prompt data and fixed business branches**, not a genuinely runtime-generated graph. Removing scripted openings reduces the remaining configuration plumbing further. [S3–S6, L2]

## What makes it worthwhile here?

### 1. One place to understand the interview

Today, understanding a step means following a YAML fragment, its node builder, and the handler that constructs its successor. Declarative YAML can put the prompt, available tools, and successor mapping together. Straight-line collection steps should need little more than a prompt and a success branch. Python remains necessary but becomes focused on processing caller data. This is a maintainability judgment based on the current assembly code and the upstream API, not a measured reduction in development time. [L1, L2, S3, S4]

### 2. Removing scripted openings removes much of the reason for custom builders

`_build_step_node` attaches `_speak_dynamic_prompt` and sets `respond_immediately=False` when a text builder exists. Phone number, phone type, and name also have dedicated versions of that pattern. Other steps—adverse parties, household members, and income—already ask their opening questions through the LLM. Moving more steps to that existing conversational pattern makes a plain YAML node a natural representation. [L2]

It also avoids maintaining parallel instructions such as “the opening prompt has already been spoken” alongside separate English/Spanish spoken text. Those instructions must be rewritten, not just left behind after deleting the action. [L1]

### 3. Better structural checks, without inventing a local schema

`FlowConfig` checks initial-node and target existence, duplicate function names, required message structure, and action shape. `Flow` resolves tools/action handlers and reports binding problems together. This is useful protection as the graph grows. It does **not** validate legal-aid policy, prove every node is reachable, ensure every outcome is handled, or guarantee a required state key exists on every path. Missing interpolation keys fail at node entry. [S3, S4, S5]

### 4. Pure navigation need not accept an arbitrary next-step string

The current `continue_intake(next_step)` resolves a function by name and can construct a node dynamically. Where the intended transition is fixed, a narrowly described `transition_only` tool can name the destination in YAML instead. Keep side-effecting or validating functions in Python; do not replace them with navigation-only tools. [L2, S3, S4]

## Migration costs and traps

### Existing handlers are not drop-in compatible

Configured-flow handlers must return `(result, TRANSITION_IN_YAML)`, or `(result, NO_RESPONSE)` to remain silent on the current node. Returning a `NodeConfig` **or `None` in the next-node slot is rejected**. Most current handlers therefore require changes, including error paths and global end/referral tools. [S4, L2]

The result/state decorator can retain its transaction-like behavior, but preserve its ordering: it currently serializes successful results into state and restores the prior state key on unsuccessful results or exceptions. A new routing discriminator should not accidentally become persistent caller data. Put flow-facing outcome construction outside domain persistence or explicitly exclude that metadata. Update return annotations and tests too. [L3]

### Validation errors must not advance, or reset away correction context

For a simple collector, use success-only routing:

```yaml
functions:
  - name: record_phone_number
    transition_to:
      field: status
      cases:
        success: record_phone_type
```

An `error` result has no matching case and no default, so it stays on the current node. An unconditional target advances even when the tool reports an error. An explicit error target pointing back to the same reset-configured node **re-enters** it, potentially discarding the conversation needed to resolve a correction. Staying in place and self-transitioning are not equivalent. `NO_RESPONSE` is also not the normal validation-error mechanism: callers usually need to hear the correction question. [S4, S5]

For compound outcomes—income validation error versus eligible versus over-limit, or service-area suggestion versus rejection versus referral—return an explicit, always-present outcome field and branch on it. The official branch mechanism reads one top-level result field; it is not an arbitrary conditional-expression language. A missing branch field raises an error, and a Pydantic object must be serialized to a mapping before branching. Some current handlers return `None` results on successful transitions, so those need flow-facing outcomes too. [S3, S4, L2, L3]

### State templates are deliberately simple

`{{ key }}` is not Jinja: it walks mappings and applies `str()`. It does not provide conditional sections, filters, JSON serialization, or language-aware number formatting. Missing keys raise on entry. Current phone formatting, household confirmation totals, asset summaries, and referral text need either explicit prepared state values or revised LLM instructions using structured state. [S3, S5, L2]

Importantly, rendering occurs **before pre-actions execute**. A pre-action cannot populate a missing value for a placeholder in that same node. Prepare it in the previous handler or before initial entry. Test isolated starts (`TEST_INITIAL_NODE`) with the necessary seed state. [S5, L2]

### Retain filtered state injection initially

Native interpolation does not replace `_build_state_context_message`: that code filters private/internal keys and injects structured continuity on reset. Keep `StateContextFlowManager` and use the configured flow's node dictionaries with it. Removing this subclass would be a separate refactor requiring explicit per-node data selection and serialization. Its private-method override remains an upstream-coupling risk, but YAML neither fixes nor increases that inherently. [L4, S4, S5]

### Preserve bilingual startup and side effects

The real default entry is `node_record_language(include_initial_greeting=True)`, not the YAML fragment called `initial`. The opening action drains each utterance before switching English/Spanish TTS services and checks for caller interruption. Keeping scripted speech for this **whole opening language-selection node** is more valuable than retaining only the welcome sentence. YAML supports a named Python `function` action, so the special startup behavior does not require keeping the whole graph in Python. [L2, S3]

Retain explicit language acceptance and STT/TTS switching in `record_language`. Likewise preserve SMS failure fallback to spoken referrals, canonical referral content, and end-of-call delivery ordering. LLM-generated closings are supported by the upstream patient-intake example, but this repository's telephony behavior still needs audio testing. [L2, S7]

## Faster LLM and latency implications

**Changing YAML dialect should not meaningfully improve response latency:** both forms use the same runtime. The significant change is who generates the next spoken question. [S4, S5]

A typical successful transition today is approximately:

```text
end-of-turn/STT → LLM tool call → validation/service work → scripted text → TTS/audio
```

With an LLM-generated opening:

```text
end-of-turn/STT → LLM tool call → validation/service work → next-node LLM response → TTS/audio
```

The latter generally adds a serial generation before the next question. A faster model may make that acceptable, particularly in exchange for context-aware wording, but removing scripted speech is **not intrinsically faster**. Streaming starts playback before the full response completes; what matters is tool-call completion plus the next response's first usable text/audio, not just advertised token throughput. Compare the alternatives using the same faster model. [L2, S5; latency implications are architectural inference, not benchmark results]

The case classifier has its own provider requests, voting, and timeout handling. Replacing the conversational LLM does not automatically speed that work up. Turn detection, TTS buffering, and transport playback are also separate stages. Avoid attributing all pauses to graph configuration. [L5, L4]

For converted nodes:

1. Remove scripted opening actions and allow `respond_immediately=True` (the default). Otherwise the newly entered node can wait silently for an answer to a question it never asked.
2. Replace “already spoken / do not repeat” text with instructions to ask one appropriate opening question.
3. Use one acknowledgment policy; do not retain both forced scripted acknowledgments and competing LLM acknowledgment instructions.
4. Retain explicit readback/confirmation requirements. Faster generation does not establish better tool calling, spelling accuracy, Spanish behavior, or resistance to giving legal advice.
5. Do not remove idle/empty-turn recovery announcements solely because ordinary node openings become generated. These are separate operational safeguards, and deterministic recovery can still be valuable.

These changes can all be made with the current Python-built nodes first. Official YAML adoption is independent of the model/speech decision. [L1, L2, L4]

## Suggested rollout and decision gate

1. **Establish the faster-model baseline with the existing graph.** Measure scripted versus generated openings on a representative slice. Keep the default bilingual entry deterministic. This isolates speech/model changes from routing changes.
2. **Pilot official YAML on that slice behind a selectable flow entry.** Good coverage: phone validation and type collection for ordinary success/error behavior, plus household-count correction/confirmation for stateful retry behavior. Retain Python validators and `StateContextFlowManager`. Don't attempt to feed unchanged legacy handlers to `Flow`; convert the pilot contract explicitly.
3. **If the pilot is simpler and behaviorally equivalent, migrate the graph.** Extract handlers from graph builders, centralize outcome-to-node mappings in YAML, use includes for long/shared prompts, and remove obsolete spoken-prompt builders only after checking their remaining operational uses.

Acceptance tests should cover:

- Corrected phone numbers and names: wait for explicit confirmation, preserve spelling and prior valid state.
- Explicit English/Spanish selection, unclear responses, interrupted bilingual startup.
- Service-area suggestions, corrections, unresolved retry budget, and referral routing.
- Adverse-party optional-detail follow-ups; household correction requires a later confirmation turn.
- Income/asset eligibility, benefit-based asset exemption, and exclusions involving domestic violence.
- SMS acceptance/failure fallback, faithful spoken referral content, and goodbye playback before disconnect.
- No missing-state template failures, no duplicate openings, no unwanted self-reset on errors.

Use existing deterministic text-pipeline tests for dispatch and state invariants, actual-model text evaluations for conversational behavior, and live audio tests for interruption and timing. Track p50/p95 caller-end-to-first-audio **and first substantive next question**, tool completion, retry rate, task completion, and confirmation compliance in both languages. Set acceptable latency/regression thresholds before evaluating. [L6; proposed evaluation plan]

**Proceed if** the official configuration eliminates builders without requiring a new mini-framework to recreate them, while preserving the above behavior. **Defer if** lower latency is the only objective or the pilot requires extensive adapters merely to retain runtime-generated nodes. Upstream continues to support Python-built flows explicitly, so keeping the current form is legitimate. [S6]

## Verification performed

- Read official release metadata, tagged v1.10.0 source, examples, and relevant upstream test coverage. Installed `config.py` and `flow.py` match the tagged source byte-for-byte.
- Ran a local, network-free API probe against installed Pipecat 1.10.0: success branch transitions; unmatched error stays; legacy `(result, None)` is rejected as documented. All checks passed.
- Ran `pytest tests/test_nodes_nodes.py tests/test_nodes_utils.py tests/test_text_pipeline.py -q`: **188 passed**, one deprecation warning.
- No live model or audio latency measurements were made. No application code was changed; conclusions about migration effort and performance are qualitative.

## Sources

### Upstream primary sources (version pinned)

- **S1:** [v1.10.0 release](https://github.com/pipecat-ai/pipecat/releases/tag/v1.10.0).
- **S2:** [v1.10.0 CHANGELOG, v1.9.0 declarative Flows addition](https://github.com/pipecat-ai/pipecat/blob/v1.10.0/CHANGELOG.md#190---2026-09-10), [originating PR #5628](https://github.com/pipecat-ai/pipecat/pull/5628).
- **S3:** [`FlowConfig` implementation](https://github.com/pipecat-ai/pipecat/blob/v1.10.0/src/pipecat/flows/config.py), [published schema](https://github.com/pipecat-ai/pipecat/blob/v1.10.0/src/pipecat/flows/flow_config.schema.json).
- **S4:** [`Flow` implementation: binding, routing, return contract](https://github.com/pipecat-ai/pipecat/blob/v1.10.0/src/pipecat/flows/flow.py).
- **S5:** [`FlowManager`: `_render_node`, `_set_node`, context handling](https://github.com/pipecat-ai/pipecat/blob/v1.10.0/src/pipecat/flows/manager.py).
- **S6:** [Official examples: YAML versus Python guidance](https://github.com/pipecat-ai/pipecat/blob/v1.10.0/examples/flows/README.md).
- **S7:** [Patient-intake YAML](https://github.com/pipecat-ai/pipecat/blob/v1.10.0/examples/flows/yaml/patient_intake/flow.yaml), [handlers](https://github.com/pipecat-ai/pipecat/blob/v1.10.0/examples/flows/yaml/patient_intake/handlers.py).
- **S8:** [Upstream flow tests](https://github.com/pipecat-ai/pipecat/blob/v1.10.0/tests/test_flows_flow.py), [configuration tests](https://github.com/pipecat-ai/pipecat/blob/v1.10.0/tests/test_flows_config.py).

### Repository evidence

- **L1:** [`NodePrompts`](../../src/intake_bot/utils/node_prompts.py), [`node_prompts.yml`](../../src/intake_bot/data/node_prompts.yml).
- **L2:** [`nodes.py`](../../src/intake_bot/nodes/nodes.py): node assembly, scripted openings, language handling, validation routes, referrals, and termination.
- **L3:** [`convert_and_log_result`](../../src/intake_bot/nodes/utils.py), [result models](../../src/intake_bot/models/intake_flow_result.py).
- **L4:** [`bot.py`](../../src/intake_bot/bot.py): `StateContextFlowManager`, pipeline, LLM/TTS setup, recovery behavior.
- **L5:** [Classifier](../../src/intake_bot/services/classifier.py), [intake validator](../../src/intake_bot/nodes/validator.py).
- **L6:** [Text test harness](../../src/intake_bot/testing/text_pipeline.py), [node tests](../../tests/test_nodes_nodes.py), [text-pipeline tests](../../tests/test_text_pipeline.py).
