# Decide the TTS refusal/fallback policy before claiming failover

Status: ready-for-human

Discovered during: [05 behaviour verification](05-verify-behaviour-changes.md)

## Finding

The upgrade spec and ticket 05 originally assumed that an English Flux TTS
connection refusal would automatically fail over to Spanish Deepgram TTS. That
is not the configured behaviour, and making it so would change caller language
as an error-recovery side effect.

Evidence against the locked Pipecat **1.15.0** source:

- `src/intake_bot/bot.py:run_bot` constructs
  `ServiceSwitcher(services=[english_tts, spanish_tts])` without `strategy_type`.
- `pipecat/pipeline/service_switcher.py:ServiceSwitcher.__init__` defaults to
  `ServiceSwitcherStrategyManual`. Its inherited `handle_error()` returns
  `None`, even when the active provider is unusable.
- Automatic switching on an unusable provider requires the explicit
  `ServiceSwitcherStrategyFailover`, whose `handle_error()` selects another
  usable service. This is not the bot's configuration.
- `src/intake_bot/nodes/nodes.py:_select_tts_language` sends a targeted settings
  update and `ManuallySwitchServiceFrame`; these are language selections, not
  automatic error failover.
- `tests/test_service_switcher.py` verifies routing to the explicitly selected
  provider, no automatic switch on a simulated unusable-provider error, and
  external metadata reaching inactive providers exactly once downstream.

## Decision required

Choose the failure policy for English Flux and Spanish Deepgram TTS. In
particular, determine whether any automatic fallback must preserve language,
and whether a provider refusal should end the call or use an approved backup.
Then specify the provider-refusal and recovery acceptance scenarios.

The supervisor explicitly directed the upgrade implementation to **retain the
manual/language-select policy**, file this finding, and not introduce
cross-language fallback as a mechanical upgrade side effect.

## Acceptance

- An approved language-preserving (or explicitly cross-language) error policy
  and corresponding provider configuration are documented.
- Offline refusal/recovery regressions cover the approved policy.
- An authorized live refusal/recovery test confirms the chosen behaviour.

No provider connection was attempted during this upgrade verification.
Automatic-failover acceptance in ticket 05 remains pending this decision.
