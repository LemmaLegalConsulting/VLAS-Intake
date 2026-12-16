# LegalServer matter assets and expenses — issue #44

**2026-12-12 · [Issue #44](https://github.com/LemmaLegalConsulting/VLAS-Intake/issues/44).** LegalServer shipped the endpoints. The VLAS demo token cannot use them yet, and the bot does not yet write either collection. No matter data was created or changed during this check.

## What shipped

The [LegalServer changelog](https://www.apidocs.legalserver.org/docs/ls-apis/f1a95bb9397ba-changelog) dates asset and expense writes to March 26, 2026 on demo and April 3 on live. April 10 added inclusion in matter **reads**. April 24 added expense recalculation and read-only totals. The old local export predates these releases.

[Core API v2](https://www.apidocs.legalserver.org/docs/ls-apis/ky42lgd4au6t0-legal-server-core-api-v2) (v2.0.10) provides the following operations under `/api/v2/matters/{case_uuid}/`:

| Resource | GET (Included) | POST (Premium) | PATCH by child UUID (Premium) |
| --- | --- | --- | --- |
| `assets` | [API Matter Asset: Search](https://www.apidocs.legalserver.org/docs/ls-apis/346rs636vp83l-search-matter-assets) | [API Matter Asset: Create](https://www.apidocs.legalserver.org/docs/ls-apis/24v9lrhbku9bb-create-a-matter-asset-record) | [API Matter Asset: Update](https://www.apidocs.legalserver.org/docs/ls-apis/aplrelswvmjg2-update-matter-asset) |
| `expenses` | [API Matter Expense: Search](https://www.apidocs.legalserver.org/docs/ls-apis/4ih7dm5ous7fb-search-matter-expense) | [API Matter Expense: Create](https://www.apidocs.legalserver.org/docs/ls-apis/yvfucau1eby4w-create-a-matter-expense-record) | [API Matter Expense: Update](https://www.apidocs.legalserver.org/docs/ls-apis/7b8ftw4gsl2xf-update-matter-expenses) |

- [Assets](https://www.apidocs.legalserver.org/docs/ls-apis/krr1gr0m3fzkb-v2-core-matter-assets-post) require lookup `type` and a currency string `amount`. `liquid` defaults to true; explicitly map non-liquid property.
- [Expenses](https://www.apidocs.legalserver.org/docs/ls-apis/p3lqto9vm4qzp-v2-core-matter-expense-post) require lookup `type`, `amount` and `period`. The operation describes integer periods while the schema lists strings including `"12"` and `"Monthly"`. Verify the accepted format on demo. **Do not assume a $1 placeholder is harmless**: expense changes recalculate monthly/annual totals and adjusted poverty percentage. Confirm the >125% trigger, categories, amounts, periods and exclusions with VLAS before implementing it.
- [Create Matter v2](https://www.apidocs.legalserver.org/docs/ls-apis/3dc21c8c4932f-create-a-matter) does not list `assets` or `expenses` arrays in its request schema. [Create Matter v3](https://www.apidocs.legalserver.org/docs/ls-apis/be2688d2b9891-create-a-matter) does support atomic creation with `incomes`, `assets`, `expenses` and other child arrays, but documents a configuration flag and Change Order requirement. V3 is not needed for separate writes.

## Demo checks and remaining work

Using the configured `vlas-demo` credentials, the exact matter search for the issue's example returned HTTP 200 with zero rows. No existing matter was used for writes. For a random, nonexistent parent UUID, both GET requests and both empty-body POST requests returned HTTP 403 naming the corresponding Search and Create permissions above. This confirms the routes and permission checks, **not** successful creation or Premium entitlement. No PATCH or DELETE was attempted.

The [general lookup API](https://www.apidocs.legalserver.org/docs/ls-apis/c829022494710-search-lookup-general) returned 200 for `expense`, `liquid_asset` and `non_liquid_asset`, but 403 for `assets` (cannot be processed for this site). Do not infer the correct type mapping from lookup names alone.

The [bot persistence code](../../src/intake_bot/services/legalserver.py) writes `asset_eligible` and an Assets note. The [income interview](../../src/intake_bot/all_llm_flow.py) asks how essentials are paid when income is zero, not for itemized expenses over 125% of poverty. Neither is a structured child write.

Next: grant demo Search/Create permissions above, plus Update if using [upserts](https://help.legalserver.org/article/3197-core-apis). On an approved synthetic matter, verify category mappings, POST and read back each child, check the calculated totals, and repeat the save to verify no duplicates. Keep the [current runtime role](legalserver-intake-bot-permissions.md) separate from these proposed grants until the integration is ready.
