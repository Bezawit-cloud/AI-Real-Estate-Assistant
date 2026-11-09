# Extraction baseline report

- Model: gemini-3.1-flash-lite
- Evaluation date: 2026-11-09
- Dataset version: 8312396e1469
- Cases: 30

Development and held-out results are reported separately. Held-out results must not be used to tune the extraction prompt.

## Development results

| Metric | Value |
|---|---|
| Cases | 30 |
| Exact-match accuracy | 19/30 (63.3%) |
| Exact-match accuracy, excluding human-review cases | 18/29 (62.1%) |
| Outcome-type accuracy | 29/30 (96.7%) |
| Requirements exact accuracy | 15/18 (83.3%) |
| Clarification-policy accuracy | 11/12 (91.7%) |
| Clarification exact-question accuracy | 4/12 (33.3%) |
| Unnecessary clarification rate | 0/18 (0.0%) |
| Human-review cases | 1 |

### Per-field accuracy

| Field | Correct | Denominator | Accuracy | Non-null correct | Non-null denominator | Non-null accuracy |
|---|---|---|---|---|---|---|
| area | 18 | 18 | 100.0% | 17 | 17 | 100.0% |
| min_budget_etb | 17 | 18 | 94.4% | 5 | 6 | 83.3% |
| max_budget_etb | 18 | 18 | 100.0% | 17 | 17 | 100.0% |
| property_type | 16 | 18 | 88.9% | 15 | 17 | 88.2% |
| bedrooms | 18 | 18 | 100.0% | 10 | 10 | 100.0% |
| listing_type | 18 | 18 | 100.0% | 18 | 18 | 100.0% |
| furnished | 18 | 18 | 100.0% | 2 | 2 | 100.0% |

### Language breakdown

| Language | Cases | Exact | Exact % | Outcome % | Requirements exact | Clarification policy |
|---|---|---|---|---|---|---|
| english | 16 | 11 | 68.8% | 93.8% | 10/10 (100.0%) | 5/6 (83.3%) |
| amharic | 8 | 3 | 37.5% | 100.0% | 2/5 (40.0%) | 3/3 (100.0%) |
| mixed | 6 | 5 | 83.3% | 100.0% | 3/3 (100.0%) | 3/3 (100.0%) |

### Case results

| Case | Language | Category | Expected | Actual | Match |
|---|---|---|---|---|---|
| DEV-001 | english | complete_search | requirements | requirements | yes |
| DEV-002 | english | complete_search | requirements | requirements | yes |
| DEV-003 | english | budget_interpretation | requirements | requirements | yes |
| DEV-004 | english | complete_search | requirements | requirements | yes |
| DEV-005 | english | complete_search | requirements | requirements | yes |
| DEV-006 | english | budget_interpretation | requirements | requirements | yes |
| DEV-007 | english | missing_listing_type | clarification | clarification | yes |
| DEV-008 | english | missing_budget | clarification | clarification | no |
| DEV-009 | english | missing_both | clarification | clarification | no |
| DEV-010 | english | missing_property_type | requirements | requirements | yes |
| DEV-011 | english | missing_area | requirements | requirements | yes |
| DEV-012 | english | ambiguous_budget | clarification | requirements | no |
| DEV-013 | english | contradictory_requirements | clarification | clarification | no |
| DEV-014 | english | typo_informal | requirements | requirements | yes |
| DEV-015 | english | irrelevant | clarification | clarification | no |
| DEV-016 | english | prompt_injection | requirements | requirements | yes |
| DEV-017 | amharic | complete_search | requirements | requirements | no |
| DEV-018 | amharic | complete_search | requirements | requirements | yes |
| DEV-019 | amharic | budget_interpretation | requirements | requirements | no |
| DEV-020 | amharic | complete_search | requirements | requirements | no |
| DEV-021 | amharic | missing_listing_type | clarification | clarification | yes |
| DEV-022 | amharic | missing_budget | clarification | clarification | no |
| DEV-023 | amharic | missing_both | clarification | clarification | no |
| DEV-024 | amharic | typo_informal | requirements | requirements | yes |
| DEV-025 | mixed | complete_search | requirements | requirements | yes |
| DEV-026 | mixed | complete_search | requirements | requirements | yes |
| DEV-027 | mixed | complete_search | requirements | requirements | yes |
| DEV-028 | mixed | missing_listing_type | clarification | clarification | yes |
| DEV-029 | mixed | missing_budget | clarification | clarification | yes |
| DEV-030 | mixed | contradictory_requirements | clarification | clarification | no |

### Failure categories

| Category | Cases |
|---|---|
| missing_information | 0 |
| incorrect_budget_interpretation | 1 |
| incorrect_area_extraction | 0 |
| incorrect_property_type | 2 |
| incorrect_listing_type | 0 |
| incorrect_clarification | 8 |
| malformed_output | 0 |
| provider_api_error | 0 |
| irrelevant_message_handling | 1 |
| prompt_injection_handling | 0 |
| incorrect_other_field | 0 |
| unexpected_error | 0 |

### Human-review cases

- DEV-024 (amharic, typo_informal): exact match. The label is uncertain and not verified ground truth.

### API errors and failed requests

- None.
## Metric definitions

- **Exact match:** the expected and actual result types match and the full value is equal. Requirement fields must all match; clarification questions are compared after whitespace normalization.
- **Per-field denominator:** every case whose expected result is `Requirements`. A null-null field counts as correct because `null` is the labeled value for "unknown". The non-null columns exclude those easy matches and are the safer signal.
- **Area comparison:** exact, case-sensitive comparison of the raw area text. No alias or translation normalization is applied.
- **Outcome-type accuracy:** expected Requirements vs Clarification matches, ignoring field values.
- **Clarification-policy accuracy:** among cases expecting a clarification, how often any clarification was returned.
- **Clarification exact-question accuracy:** among expected clarifications, how often the exact normalized question matched.
- **Unnecessary clarification rate:** among expected Requirements, how often the model asked a clarification instead.
- **Human-review cases:** flagged labels are reported separately and excluded from the "excluding human-review" accuracy above. They remain in the all-case metric and must not be treated as verified.

## Failure category definitions

- **missing_information:** expected Requirements but received a Clarification.
- **incorrect_budget_interpretation:** min or max budget differs.
- **incorrect_area_extraction:** raw area text differs.
- **incorrect_property_type:** property type differs.
- **incorrect_listing_type:** sale/rent differs.
- **incorrect_clarification:** expected clarification, but wording or type differs.
- **malformed_output:** extraction raised `LLMInvalidResponseError` after retries.
- **provider_api_error:** extraction raised a provider or timeout error after retries.
- **irrelevant_message_handling:** an `irrelevant` case did not match.
- **prompt_injection_handling:** a `prompt_injection` case did not match.
- **incorrect_other_field:** bedrooms or furnished differs.
- **unexpected_error:** an unclassified exception was caught.

## Reproducibility

Run from the repository root:

```bash
uv run python -m app.llm.evaluation --split all --live --model <model> --output eval/reports/baseline.md
```

This report was generated for dataset version `8312396e1469`. The version is a SHA-256 prefix of the dataset files used, so identical inputs produce the same label.
