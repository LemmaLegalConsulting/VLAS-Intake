# Spanish in the guided flow

Status: needs-info

## Context

The guided branch is English-only by decision for this branch (commit
`51bf22f`) because PhoneLLM does not support Spanish. Base language selection,
STT hints, and TTS switching still exist. The spec's user story 10 wants the
guided flow to remain in Spanish after language selection.

## Decision needed

- Which provider or stack would serve Spanish guided calls (Azure, or a
  multilingual local model)?
- If the model can translate, re-enable the localized guided questions (the
  deterministic localization plumbing was removed) or rely on the model-side
  translation instruction that remains in the prompts.

## Acceptance criteria

- A Spanish guided conversation test (scripted or live) for the chosen
  provider, covering language selection through income, assets, and
  citizenship.
- If Spanish remains out of scope, record the decision and the fallback
  behavior for Spanish callers in the guided branch.

## References

- Spec user story 10
- Commit `51bf22f` (Spanish localization removed from the guided branch)
- `src/intake_bot/nodes/nodes.py` (`record_language`,
  `_select_tts_language`)
