# Week 4 grounding evaluation

- Dataset version: 291c93e732d0
- Cases: 38
- Passed: 38/38 (100.0%)
- Failed: 0

This report is produced by the deterministic grounding checker. No LLM judge, database query, or network request is used.

## Claim status counts

| Status | Claims |
|---|---:|
| supported | 79 |
| contradicted | 15 |
| unsupported | 15 |
| **Total claims** | 109 |

## Case outcome counts

| Metric | Value |
|---|---:|
| Expected grounded cases | 15 |
| Expected ungrounded cases | 23 |
| Actual grounded cases | 15 |
| Passed cases | 38 |
| Failed cases | 0 |
| Grounded-status mismatches | 0 |
| Violation-signature mismatches | 0 |

## Category coverage

| Category | Cases | Passed | Failed | supported | contradicted | unsupported |
|---|---:|---:|---:|---:|---:|---:|
| address | 1 | 1 | 0 | 2 | 1 | 0 |
| ambiguous_property_reference | 1 | 1 | 0 | 0 | 0 | 2 |
| correct_claims | 6 | 6 | 0 | 33 | 0 | 0 |
| current_turn_only | 2 | 2 | 0 | 0 | 0 | 6 |
| description | 2 | 2 | 0 | 6 | 0 | 1 |
| false_positive_control | 2 | 2 | 0 | 3 | 0 | 0 |
| incorrect_area | 1 | 1 | 0 | 1 | 1 | 0 |
| incorrect_count | 2 | 2 | 0 | 2 | 2 | 0 |
| incorrect_furnished | 1 | 1 | 0 | 1 | 1 | 0 |
| incorrect_price | 1 | 1 | 0 | 2 | 1 | 0 |
| incorrect_price_period | 1 | 1 | 0 | 2 | 1 | 0 |
| incorrect_size | 1 | 1 | 0 | 1 | 1 | 0 |
| incorrect_status | 1 | 1 | 0 | 1 | 1 | 0 |
| invented_amenity | 1 | 1 | 0 | 1 | 1 | 0 |
| missing_information | 3 | 3 | 0 | 5 | 0 | 2 |
| null_vs_empty | 3 | 3 | 0 | 4 | 1 | 1 |
| price_formatting | 5 | 5 | 0 | 12 | 1 | 0 |
| unsupported_field | 1 | 1 | 0 | 1 | 0 | 1 |
| wrong_property_attribution | 3 | 3 | 0 | 2 | 3 | 2 |

## Failures

- None.

## Metric definitions

- **Passed case:** the actual `is_grounded` value matches the label and the sorted violation signature `(field, status, property_id)` matches exactly.
- **Claim status counts:** counts of every claim emitted by the checker across all cases, including supported claims and violations.
- **Category coverage:** number of cases and outcomes for every `category` value in the dataset.

## Reproducibility

Run from the repository root:

```bash
uv run python -m app.grounding.evaluation --output eval/reports/grounding.md
```

This report was generated for dataset version `291c93e732d0`.
