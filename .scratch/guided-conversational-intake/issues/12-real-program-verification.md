# Real-program verification of tickets 01-03 against PhoneLLM

Status: resolved

## Context

Tickets 01-03 were covered by unit and in-process TextSession tests, but those
had missed two bugs that only appear when the real pipeline serializes
function-call results and runs batched calls. This ticket records the
end-to-end verification and the fixes it produced.

## How it was verified

The audio websocket caller-simulation client is currently broken independent
of these changes: every scenario fails with
`AttributeError ('WebsocketClientInputTransport' object has no attribute '_audio_in_queue')`
and the server's Deepgram Flux STT connection is rejected with HTTP 400.
Confirmed with the existing `sarah` scenario.

Instead, used `client/python/text_client.py`, which runs the real
`PhoneLLMService`, the real FlowManager and node functions, and an Azure LLM
caller in-process, then validates the saved state.

- New `vicky_guided` scenario in `client/python/scripts.yml`.
- Run with `GUIDED_INTAKE_ENABLED=true`.
- Result: `PASS vicky_guided (28 turns)`.

## What it verified

- **Ticket 02 (nickname)**: the name step captured "Vicky" as a nickname; the
  final state has a `Nickname` entry in `names` and the registry alias
  `["Vicky", "Vicky Rodriguez"]`; income was attributed to
  `Victoria Lynn Rodriguez`.
- **Ticket 01 (unknown amount)**: the final income listing contains
  `Income Not Provided: {amount: 0, period: Monthly}` after the caller said
  "I don't know" for child support.
- **Ticket 03 (multiple sources)**: one caller answer produced both
  `Employment: {1200, Monthly}` and the incomplete child-support packet; the
  repair asked for the missing amount, and the committed listing has both
  entries.

## Bugs found and fixed (commit `dec318b`)

- Undecorated guided handlers returned raw `IntakeFlowResult` models on
  validation errors, which crashed the assistant aggregator with
  "Object of type IntakeFlowResult is not JSON serializable". Added
  `serialize_flow_result` and applied it to the guided handlers.
- PhoneLLM function calls ran in parallel by default. Multiple income packets
  from one answer mutate the same draft and set transitions, so ordering was
  racy. `PhoneLLMService` now defaults `run_in_parallel=False`, and
  `record_income_source` cancels a batched earlier transition when it needs to
  repair a missing detail.

## Acceptance criteria

- [x] A real-PhoneLLM scenario exercises tickets 01, 02, and 03.
- [x] The scenario passes state validation.
- [x] Bugs found are fixed with regression tests.
- [x] The audio-client breakage is recorded for ticket 08.

## References

- `client/python/scripts.yml` (`vicky_guided`)
- `client/python/text_client.py`
- `src/intake_bot/nodes/utils.py` (`serialize_flow_result`)
- `src/intake_bot/bot.py` (`PhoneLLMService.__init__`)
- Commit `dec318b`
