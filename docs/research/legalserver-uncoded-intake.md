# LegalServer: creating an intake without a legal problem code

**The Core API contract permits creating an `Incomplete Intake` without `legal_problem_code`. VLAS tenant behavior has not been verified with a write.** This is a way to create an intake record, not an instruction to open or accept a case.

## API contract

The [official Core API v2 reference](https://www.apidocs.legalserver.org/docs/ls-apis/ky42lgd4au6t0-legal-server-core-api-v2) serves an interactive page; the operation and schema details below are from the matching local OpenAPI export, not a newly downloaded spec.

- The [LegalServer Core v2 OpenAPI export, “Create a Matter”](../../../legalserver_api_schemas/CoreAPI_v2_Complete_Bundled_Reference.yaml#L1713) documents `POST /api/v2/matters`, a `201` response, and the `API Post Matter` permission. It says validation depends on `case_disposition`. `Incomplete Intake` sets `intake_date` and leaves open, close and rejection dates null by default.
- The [request schema](../../../legalserver_api_schemas/v2_core_matter_post#L7) does not require `legal_problem_code`; [the field definition](../../../legalserver_api_schemas/v2_core_matter_post#L288) also marks it nullable. The operation prose describes client identification by first and last name for an individual, or organization identification for a group. Omit the code key entirely rather than sending `null`, an empty string, or a placeholder.
## Planned VLAS demo test

**Blocked on demo access.** Read-only requests to `vlas-demo` returned `401 Unauthorized` with the configured credentials. A demo reset was suspected but not verified. No record was created.

Once access is restored, verify an existing synthetic client, then create a small set of clearly labeled test matters linked to that client. Use `case_disposition: "Incomplete Intake"`, a unique test `external_id` per matter, and omit `legal_problem_code` entirely. Include an issue that remains ambiguous after one targeted follow-up and a separate classification-service failure. Use synthetic descriptions and distinct review reasons. Include a normally coded intake as a control if needed to distinguish a payload issue from an API or permissions failure.

For each uncoded test, verify `201` and read the matter back: it belongs to the intended test client, the code is unset, and the disposition is still `Incomplete Intake`, not `Rejected`. Verify the description and review reason are available to staff and that staff can find the intake in the intended review workflow. API creation alone does not establish that staff have been queued to review it.

## Intake-bot behavior

- The bot already [POSTs to `/matters`](../../src/intake_bot/services/legalserver.py#L267) on its `/api/v2` base URL; its [payload model](../../src/intake_bot/models/legalserver.py#L361) defaults to `Incomplete Intake`. The [payload builder](../../src/intake_bot/services/legalserver.py#L1434) forwards only nonempty non-`00` code strings and serializes with `exclude_none=True`.
- Offline checks of `_build_matter_payload` with synthetic name/address state produced `Incomplete Intake` with no code key when case type was absent or `is_eligible` was omitted. But setting case-type `is_eligible=None` produced `Rejected` with `Not LSC-Permissible` because the [case-type rejection guard](../../src/intake_bot/services/legalserver.py#L1511) tests falsiness. Change that guard to `is False` before sending unresolved classifications. Preserve the caller's original description and review reason separately; leave independent screening rules unchanged.

## Required intake behavior

- If Gemma still cannot select a code after one targeted follow-up, record **case-type review required** and continue normal intake data collection. Unresolved case type is neither an intake error nor an eligibility denial. If the classifier is unavailable, record a distinct technical review reason and continue without asking the caller to fix the outage. Apply the same rules in every supported intake flow.
- Carry the original description and any caller answer forward for staff review. Do not guess a code, retain a stale code, or use `00` as a placeholder. Keep case-type eligibility unknown; only an explicit `False` may trigger a case-type rejection. Independent screening rules remain in force.
- Test that the intake reaches its next step and completion without a code, serializes without `legal_problem_code`, and does not use error or rejection wording solely because classification is unresolved. Do not imply case acceptance. Keep actual submission failures distinct: if LegalServer refuses the uncoded record, report a submission failure and preserve the intake for retry or review; do not tell the caller it was submitted.

No API write or application behavior change was made for this investigation.
