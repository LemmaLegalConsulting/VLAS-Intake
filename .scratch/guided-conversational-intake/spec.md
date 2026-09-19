# Guided Conversational Intake Migration

Status: ready-for-agent

## Problem Statement

Callers currently experience the intake bot as slow and repetitive when it tries to behave like a human conversation partner. PhoneLLM performs well on bounded extraction and structured questions, but it is less dependable on nuanced, multi-intent turns. The local scenario sweep still finds semantic misses, and the benchmark showed that a boolean response could be spoken correctly while failing to produce the expected tool call.

This mismatch is especially visible in household, people, income, and asset questions. The bot may need the same person to be identified for an adverse-party question, a household-member question, and an income question. Income combines people, sources, amounts, periods, and benefits. Assets combine categories, exemptions, values, and eligibility. Making these sections sound more human does not remove the need for precise data, and the added model latency makes mistakes more frustrating.

The caller needs a fast, clear, and trustworthy guided intake—not an imitation of an unrestricted human interviewer. The application must collect legally relevant facts without silently guessing, repeatedly asking for confirmed information, or allowing an LLM to control eligibility and flow decisions.

## Solution

Migrate the voice experience to a guided conversational intake model, sometimes described as a smart IVR:

- The application state machine owns the intake sequence, eligibility rules, validation, retries, and transitions.
- Static or templated voice prompts ask one bounded question at a time.
- PhoneLLM extracts the caller's latest answer only when natural-language interpretation adds value.
- Deterministic code handles finite choices, normalization, validation, confirmation, and persistence.
- Unconfirmed data remains a draft until the caller confirms it.
- A canonical people registry prevents the same person from being reintroduced in every section.
- Household, income, and assets use progressive disclosure: start broad, then ask only the targeted follow-up required by the answer.
- The current LegalServer-compatible output remains available through an adapter, so this is an interaction and state-management migration rather than a persistence rewrite.

The migration is incremental and feature-flagged. Existing Azure/classifier behavior and the current intake path remain available for comparison and fallback until the guided flow meets its acceptance criteria.

## User Stories

1. As a caller, I want the assistant to explain that it will ask short, guided questions, so that I know what to expect from an automated intake.
2. As a caller, I want the assistant to respond promptly after I finish speaking, so that the call does not feel like it is waiting for a human-like conversation to form.
3. As a caller, I want to answer a bounded question in my own words, so that I do not have to memorize exact commands.
4. As a caller, I want the assistant to tell me what kind of answer it needs, so that I can provide useful information on the first attempt.
5. As a caller, I want the assistant to accept ordinary synonyms for finite choices, so that “cell,” “cellular,” and “mobile” are treated consistently.
6. As a caller, I want to say “repeat,” “correct that,” “I do not know,” “agent,” or “stop,” so that I can control the interaction without being trapped in a scripted loop.
7. As a caller, I want a clear fallback after repeated misunderstandings, so that I am not asked the same question indefinitely.
8. As a caller, I want the assistant to distinguish “no,” “I do not know,” and “I refuse to answer,” so that my information is not silently misrepresented.
9. As an English-speaking caller, I want the English prompts to remain concise and natural, so that the guided experience does not sound unnecessarily formal.
10. As a Spanish-speaking caller, I want the guided flow to remain in Spanish after language selection, so that language switching does not create additional confusion.
11. As a caller, I want yes/no and other finite choices to be recognized reliably, so that a spoken answer is not rejected merely because the model failed to emit a tool call.
12. As a caller, I want phone numbers, dates, addresses, and names read back in an understandable format, so that I can correct transcription errors before they are saved.
13. As a caller, I want a correction to change only the incorrect part when possible, so that I do not have to repeat an entire name, address, or date.
14. As a caller, I want the assistant to retain information I already supplied during the current step, so that volunteering extra details does not cause them to be discarded.
15. As a caller, I want the assistant to avoid using an earlier answer as an answer to a newly opened step, so that step transitions do not create accidental data capture.
16. As a caller, I want to identify the person or organization on the other side of my legal issue once, so that adverse-party questions do not feel like a repeated form.
17. As a caller, I want to provide optional adverse-party details in one concise opportunity, so that I can say I do not know a phone number or date of birth without navigating several separate questions.
18. As a caller, I want to identify household members using names and relationships only when required, so that the assistant does not collect unnecessary personal information.
19. As a caller, I want the assistant to use household names and relationships that I already provided, so that I am not asked to reintroduce my family before every financial question.
20. As a caller, I want to volunteer household names while giving household counts, so that the assistant can ask only for missing information.
21. As a caller, I want the assistant to confirm my household roster once in a compact summary, so that I can catch a mistaken person or relationship without hearing the same list repeatedly.
22. As a caller, I want the assistant to distinguish an adverse party from a household member unless I explicitly confirm they are the same person, so that sensitive relationships are not inferred incorrectly.
23. As a caller, I want domestic-violence exclusions to be handled consistently, so that a person excluded from the household calculation is not accidentally included in income or assets questions.
24. As a caller, I want to answer one household-level question about who receives income or benefits, so that I do not have to answer an identical income question for every person who has none.
25. As a caller, I want to give an income source, amount, and frequency together, so that straightforward income does not require several unnecessary turns.
26. As a caller, I want the assistant to ask only for a missing income detail, so that it does not repeat information I already provided.
27. As a caller, I want “Social Security” to be clarified as retirement, disability, or SSI, so that the recorded category is accurate rather than guessed.
28. As a caller, I want child support to be attached to the person who receives it, so that income is attributed correctly when it is intended for a child.
29. As a caller, I want the assistant to confirm a concise income summary before calculating eligibility, so that I can correct amounts, sources, or frequencies.
30. As a caller, I want the assistant to record explicit zero income for household members who have none, so that “no income” is not confused with missing information.
31. As a caller, I want the assistant to ask how essential expenses are paid when the entire household reports no income, so that the required follow-up is not skipped.
32. As a caller, I want an early asset question that lets me say I have no countable assets, so that I do not have to answer three category questions unnecessarily.
33. As a caller, I want the assistant to distinguish countable assets from my home, primary transportation, and retirement accounts, so that exempt property is not automatically treated as countable.
34. As a caller, I want to list assets and approximate values in one response when the answer is straightforward, so that asset collection remains efficient.
35. As a caller, I want the assistant to ask for only the missing value or category detail, so that I do not have to repeat the entire asset list.
36. As a caller, I want a single asset summary before eligibility is calculated, so that I can correct a value or remove an item.
37. As a caller, I want an over-income or over-asset result to lead to a clear continuation or referral choice, so that I understand what will happen next.
38. As a caller, I want referral information offered by phone or text, so that an ineligible or unresolved intake still results in a useful next step.
39. As a caller, I want the assistant to avoid giving legal advice, so that the boundary between intake and legal help remains clear.
40. As an intake supervisor, I want every accepted value to have a clear validation or confirmation path, so that the collected intake can be trusted.
41. As an intake supervisor, I want the assistant to stop retrying after a bounded number of failures, so that callers are routed to a safe fallback instead of looping.
42. As an intake supervisor, I want the final intake state to preserve the current LegalServer-compatible fields, so that the interaction migration does not disrupt downstream work.
43. As an intake supervisor, I want confirmed people to be referenced consistently across household, adverse-party, and income sections, so that duplicate or contradictory records are visible.
44. As an operator, I want guided mode to be enabled or disabled per deployment or call, so that the migration can be tested without removing the current path.
45. As an operator, I want to compare guided mode with the existing Azure and PhoneLLM paths, so that production configuration is chosen from measured correctness and latency.
46. As an operator, I want telemetry for latency, reprompts, corrections, fallbacks, and completion, so that interaction quality can be evaluated beyond test pass counts.
47. As a developer, I want the dialogue policy to remain outside PhoneLLM, so that model variability cannot reorder intake steps or change eligibility behavior.
48. As a developer, I want PhoneLLM to receive only the current step's tools and instructions, so that extraction errors are constrained to the current domain question.
49. As a developer, I want financial drafts to be accumulated and normalized before final submission, so that a malformed nested model response cannot corrupt the intake.
50. As a developer, I want end-to-end scripted conversations to exercise the same FlowManager and node transitions as the voice pipeline, so that guided behavior can be tested without telephony or external services.

## Implementation Decisions

- Treat guided conversational intake as a migration of interaction policy and state handling, not a replacement of the entire intake flow. Preserve the current high-level screening order and existing business rules unless explicitly changed by a separate decision.
- Add a guided-mode configuration or feature flag. Retain the existing provider paths for comparison and fallback until guided mode meets the rollout criteria.
- Use the application state machine as the only owner of step ordering, current-node state, eligibility decisions, referral routing, retry limits, and final persistence.
- Define each guided step with an opening prompt, expected answer shape, extraction operation, deterministic validator, confirmation policy, repair prompts, and terminal/fallback behavior.
- Use static or templated spoken prompts for normal openings, confirmations, repairs, referrals, and endings. A model-generated acknowledgement may be used only when it does not add a second required inference turn and remains within the current step.
- Allow at most one short acknowledgement before a question. Do not use conversational filler to disguise ordinary latency. Emit a processing-status prompt only when an operation exceeds the configured delay threshold.
- Add a deterministic finite-choice layer before PhoneLLM for language, yes/no, phone type, confirmation, continue/refer, and similar bounded decisions. A spoken finite answer must not depend on a successful model tool call.
- Keep PhoneLLM focused on the latest caller turn and the current step. It may normalize natural language, extract names, locations, amounts, periods, or asset entries, but it may not choose the next node, calculate eligibility, or infer missing facts.
- Permit opportunistic capture only where the current step explicitly supports it, such as household names volunteered with household counts. Facts from a future step must not silently bypass that step's validation or confirmation.
- Represent collected facts as draft versus confirmed state. Validators may reject or request clarification without replacing the last confirmed value. Only confirmed values are eligible for final persistence.
- Add a global interaction-control layer for repeat, correction, explicit refusal, unknown/unavailable, agent/fallback, and stop. Support moving back only through known checkpoints; do not implement arbitrary history mutation in the first migration.
- Bound repair attempts. After the configured retry limit, provide a clear fallback, referral, or transfer path rather than looping.
- Introduce a canonical people registry inside the intake state. Each individual or organization receives a stable internal identity, with confirmed display details and role relationships such as caller, household member, or adverse party.
- Keep individual and organization adverse parties distinct. Do not populate individual name fields for organizations, and do not ask organizations for individual-only details such as date of birth.
- Link an adverse party and household member only after explicit caller confirmation. Matching names, case context, or a presumed relationship are insufficient.
- Preserve the current required household-member names and relationships for compatibility with household and income records. Do not add optional household-member phone numbers or dates of birth as part of this migration.
- For household composition, collect other-adult and child counts, retain any names and relationships volunteered in that answer, confirm counts once, ask only for missing roster fields, and confirm the completed household roster once.
- For adverse parties, collect the required party identity first, offer optional phone/date-of-birth/suffix details through a single progressive follow-up, ask whether another party exists, and defer the full-list readback until the list is complete.
- Keep domestic-violence handling explicit. A person excluded because they perpetrated domestic violence must not be silently reintroduced into household, income, or asset calculations.
- Replace the single broad income extraction interaction with a guided financial interview. First identify which household members receive income or benefits; then collect a compact source/amount/period packet for each relevant person; then ask only for missing or ambiguous details.
- Group explicit no-income confirmation for remaining household members when safe to do so. Do not infer no income from silence, omission, or an unrelated answer.
- Retain special income rules: distinguish Social Security categories, attribute child support to the recipient, preserve the difference between no income and income not provided, and collect essential-expense information when the entire household reports no income.
- Accumulate income entries by canonical person identity during the interview. Adapt the confirmed result into the existing name-keyed household-income structure only at the compatibility boundary.
- Keep income normalization, monthly conversion, poverty-scale calculation, household-size calculation, and over-limit routing deterministic and outside PhoneLLM.
- Shorten asset collection with an early countable-assets gate. If the caller clearly has none, confirm an empty list and proceed without asking every category.
- If assets may exist, retain category boundaries for cash/checking/savings, non-retirement investments, and other countable property. Ask category follow-ups only when relevant.
- For a positive asset category, accept item/value pairs in one natural answer when extraction is unambiguous. Ask a targeted value or category clarification when necessary rather than restarting the category.
- Keep exemption rules, numeric validation, asset accumulation, total calculation, and over-limit routing deterministic. The model must not silently decide whether a home, primary vehicle, retirement account, or other item is countable.
- Confirm the complete income summary and asset list once before committing each section. Corrections should update the affected item or person while preserving unaffected confirmed entries.
- Preserve existing service-area validation, case-type classification, referral content, language handling, telephony integration, and LegalServer persistence contracts unless a separate specification changes them.
- Keep legal-advice restrictions unchanged. The guided assistant collects facts and provides referral information; it does not advise the caller about legal rights, filings, deadlines, defenses, or case strategy.
- Add structured telemetry for current step, model/provider, turn latency, extraction outcome, validation outcome, repair count, correction count, fallback reason, and completion. Sensitive transcript and state logging must follow the repository's existing privacy controls and must not introduce unnecessary PII.
- Define rollout gates from observed behavior rather than model assumptions. The existing full test suite remains a regression floor; live or replay evaluation must compare completion, latency, reprompts, false confirmations, and fallbacks across configurations.

## Testing Decisions

- Test externally observable intake behavior at the highest available seam: end-to-end scripted conversations through `TextSession`. These tests should assert spoken prompts, current-node transitions, confirmed intake state, referral/end behavior, and absence of redundant questions.
- Use the existing scripted LLM and dependency-injection support so tests exercise the real FlowManager, node functions, state transitions, and assistant context aggregation without audio, telephony, external inference, or network access.
- Keep assertions focused on caller-visible behavior and domain results. Do not assert private prompt-building helpers, internal model call ordering, or incidental dictionary ordering unless those are part of an external contract.
- Preserve focused PhoneLLM extraction tests for tool eligibility, argument normalization, household counts, known members, income packets, and asset entries. These tests protect the adapter contract but do not replace end-to-end guided-flow tests.
- Preserve validator and persistence contract tests for income, assets, adverse parties, household members, and LegalServer payload compatibility. Add only the smallest adapter tests needed to prove that canonical people identities produce the existing downstream shapes.
- Expand scenario tests for the complete guided path, including English and Spanish, interruptions at step boundaries, explicit corrections, unknown/refused answers, repeat requests, fallback after retries, and referral delivery choices.
- Add household scenarios for caller-only households, multiple adults and children, names volunteered with counts, missing names or relationships, duplicate names, adverse-party/household overlap, and domestic-violence exclusions.
- Add income scenarios for no household income, one person with one source, one person with multiple sources, multiple people with income, children with benefits, child support, ambiguous Social Security, non-monthly periods, unknown/refused amounts, corrections, and grouped no-income confirmation.
- Add asset scenarios for no assets, benefits-based routing, cash accounts, investments, other property, exempt property, multiple assets, vague values, duplicate entries, corrections, and over-limit referral.
- Add negative tests proving that invalid or unconfirmed income and asset drafts do not replace previously confirmed state or reach final persistence.
- Add tests proving that finite choices do not require PhoneLLM tool calls and that malformed or absent model extraction produces a bounded repair rather than a transition or silent default.
- Use the existing PhoneLLM benchmark/replay capability to measure tool-call validity, extraction accuracy, time to first output, total model latency, prompt size, and repeatability for representative guided cases. Include complex household, income, and asset cases rather than only language and phone type.
- Define acceptance around no silent invention, no unbounded loops, no missing required household members, no incorrect person-to-income binding, and preservation of LegalServer-compatible output. Set latency and completion thresholds from the baseline before production rollout.

## Out of Scope

- Replacing PhoneLLM, Azure, Deepgram STT, TTS, Daily, or the telephony transport.
- Replacing the existing legal case classifier or changing case-type eligibility policy.
- Changing service-area coverage, poverty-scale data, asset exemption policy, referral content, or LegalServer business rules.
- Building an unrestricted conversational agent that can freely change topics, provide legal advice, or determine its own intake sequence.
- Adding DTMF menus or a separate touch-tone IVR experience.
- Removing all confirmations for sensitive or eligibility-relevant data.
- Collecting new optional household-member phone numbers, dates of birth, or other personal details.
- Redesigning the LegalServer schema or eliminating the compatibility adapter.
- Making arbitrary multi-step rewind and editing of previously finalized intake sections.
- Treating model fluency, human-like acknowledgements, or natural-sounding filler as success criteria independent of latency and data correctness.
- Removing the existing Azure/classifier path before guided mode has passed replay and controlled-call evaluation.

## Further Notes

This is intentionally a state-and-interaction migration rather than a prompt-only change. The main reduction in repetition should come from stable person identities, draft accumulation, progressive disclosure, and one-time summaries—not from asking PhoneLLM to remember more conversation.

The recommended implementation order is:

1. Guided interaction contract, deterministic finite-choice handling, telemetry, and feature flag.
2. Low-risk steps such as language, phone, confirmations, service area, referrals, and endings.
3. Canonical people registry and household/adverse-party flow.
4. Guided income interview and compatibility adapter.
5. Early-exit and conditional asset flow.
6. Replay evaluation, controlled calls, and gradual rollout.

The current passing suite and existing TextSession infrastructure provide a strong regression foundation. Financial sections should not be considered migrated merely because a model can produce a valid-looking nested object; they are complete only when the correct person, source, amount, period, asset category, and confirmation state are preserved through the final intake result.
