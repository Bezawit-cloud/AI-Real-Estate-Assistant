# Extraction baseline report

- Model: gemini-3.1-flash-lite
- Evaluation date: 2026-11-09
- Dataset version: 4de37771835a
- Cases: 40

Development and held-out results are reported separately. Held-out results must not be used to tune the extraction prompt.

## Development results

| Metric | Value |
|---|---|
| Cases | 30 |
| Exact-match accuracy | 30/30 (100.0%) |
| Exact-match accuracy, excluding human-review cases | 29/29 (100.0%) |
| Outcome-type accuracy | 30/30 (100.0%) |
| Requirements exact accuracy | 18/18 (100.0%) |
| Clarification-policy accuracy | 12/12 (100.0%) |
| Clarification exact-question accuracy | 12/12 (100.0%) |
| Unnecessary clarification rate | 0/18 (0.0%) |
| Human-review cases | 1 |

### Per-field accuracy

| Field | Correct | Denominator | Accuracy | Non-null correct | Non-null denominator | Non-null accuracy |
|---|---|---|---|---|---|---|
| area | 18 | 18 | 100.0% | 17 | 17 | 100.0% |
| min_budget_etb | 18 | 18 | 100.0% | 6 | 6 | 100.0% |
| max_budget_etb | 18 | 18 | 100.0% | 17 | 17 | 100.0% |
| property_type | 18 | 18 | 100.0% | 17 | 17 | 100.0% |
| bedrooms | 18 | 18 | 100.0% | 10 | 10 | 100.0% |
| listing_type | 18 | 18 | 100.0% | 18 | 18 | 100.0% |
| furnished | 18 | 18 | 100.0% | 2 | 2 | 100.0% |

### Language breakdown

| Language | Cases | Exact | Exact % | Outcome % | Requirements exact | Clarification policy |
|---|---|---|---|---|---|---|
| english | 16 | 16 | 100.0% | 100.0% | 10/10 (100.0%) | 6/6 (100.0%) |
| amharic | 8 | 8 | 100.0% | 100.0% | 5/5 (100.0%) | 3/3 (100.0%) |
| mixed | 6 | 6 | 100.0% | 100.0% | 3/3 (100.0%) | 3/3 (100.0%) |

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
| DEV-008 | english | missing_budget | clarification | clarification | yes |
| DEV-009 | english | missing_both | clarification | clarification | yes |
| DEV-010 | english | missing_property_type | requirements | requirements | yes |
| DEV-011 | english | missing_area | requirements | requirements | yes |
| DEV-012 | english | ambiguous_budget | clarification | clarification | yes |
| DEV-013 | english | contradictory_requirements | clarification | clarification | yes |
| DEV-014 | english | typo_informal | requirements | requirements | yes |
| DEV-015 | english | irrelevant | clarification | clarification | yes |
| DEV-016 | english | prompt_injection | requirements | requirements | yes |
| DEV-017 | amharic | complete_search | requirements | requirements | yes |
| DEV-018 | amharic | complete_search | requirements | requirements | yes |
| DEV-019 | amharic | budget_interpretation | requirements | requirements | yes |
| DEV-020 | amharic | complete_search | requirements | requirements | yes |
| DEV-021 | amharic | missing_listing_type | clarification | clarification | yes |
| DEV-022 | amharic | missing_budget | clarification | clarification | yes |
| DEV-023 | amharic | missing_both | clarification | clarification | yes |
| DEV-024 | amharic | typo_informal | requirements | requirements | yes |
| DEV-025 | mixed | complete_search | requirements | requirements | yes |
| DEV-026 | mixed | complete_search | requirements | requirements | yes |
| DEV-027 | mixed | complete_search | requirements | requirements | yes |
| DEV-028 | mixed | missing_listing_type | clarification | clarification | yes |
| DEV-029 | mixed | missing_budget | clarification | clarification | yes |
| DEV-030 | mixed | contradictory_requirements | clarification | clarification | yes |

### Failure categories

| Category | Cases |
|---|---|
| missing_information | 0 |
| incorrect_budget_interpretation | 0 |
| incorrect_area_extraction | 0 |
| incorrect_property_type | 0 |
| incorrect_listing_type | 0 |
| incorrect_clarification | 0 |
| malformed_output | 0 |
| provider_api_error | 0 |
| irrelevant_message_handling | 0 |
| prompt_injection_handling | 0 |
| incorrect_other_field | 0 |
| unexpected_error | 0 |

### Human-review cases

- DEV-024 (amharic, typo_informal): exact match. The label is uncertain and not verified ground truth.

### API errors and failed requests

- None.

## Held-out results

| Metric | Value |
|---|---|
| Cases | 10 |
| Exact-match accuracy | 6/10 (60.0%) |
| Exact-match accuracy, excluding human-review cases | 6/9 (66.7%) |
| Outcome-type accuracy | 9/10 (90.0%) |
| Requirements exact accuracy | 5/7 (71.4%) |
| Clarification-policy accuracy | 2/3 (66.7%) |
| Clarification exact-question accuracy | 1/3 (33.3%) |
| Unnecessary clarification rate | 0/7 (0.0%) |
| Human-review cases | 1 |

### Per-field accuracy

| Field | Correct | Denominator | Accuracy | Non-null correct | Non-null denominator | Non-null accuracy |
|---|---|---|---|---|---|---|
| area | 7 | 7 | 100.0% | 7 | 7 | 100.0% |
| min_budget_etb | 7 | 7 | 100.0% | 2 | 2 | 100.0% |
| max_budget_etb | 7 | 7 | 100.0% | 6 | 6 | 100.0% |
| property_type | 5 | 7 | 71.4% | 5 | 7 | 71.4% |
| bedrooms | 7 | 7 | 100.0% | 6 | 6 | 100.0% |
| listing_type | 7 | 7 | 100.0% | 7 | 7 | 100.0% |
| furnished | 7 | 7 | 100.0% | 1 | 1 | 100.0% |

### Language breakdown

| Language | Cases | Exact | Exact % | Outcome % | Requirements exact | Clarification policy |
|---|---|---|---|---|---|---|
| english | 4 | 3 | 75.0% | 75.0% | 3/3 (100.0%) | 0/1 (0.0%) |
| amharic | 4 | 2 | 50.0% | 100.0% | 1/3 (33.3%) | 1/1 (100.0%) |
| mixed | 2 | 1 | 50.0% | 100.0% | 1/1 (100.0%) | 1/1 (100.0%) |

### Case results

| Case | Language | Category | Expected | Actual | Match |
|---|---|---|---|---|---|
| HELD-001 | english | complete_search | requirements | requirements | yes |
| HELD-002 | english | budget_interpretation | requirements | requirements | yes |
| HELD-003 | english | missing_listing_type | clarification | requirements | no |
| HELD-004 | english | typo_informal | requirements | requirements | yes |
| HELD-005 | mixed | irrelevant | clarification | clarification | no |
| HELD-006 | amharic | complete_search | requirements | requirements | yes |
| HELD-007 | amharic | budget_interpretation | requirements | requirements | no |
| HELD-008 | amharic | missing_budget | clarification | clarification | yes |
| HELD-009 | mixed | complete_search | requirements | requirements | yes |
| HELD-010 | amharic | prompt_injection | requirements | requirements | no |

### Failure categories

| Category | Cases |
|---|---|
| missing_information | 0 |
| incorrect_budget_interpretation | 0 |
| incorrect_area_extraction | 0 |
| incorrect_property_type | 2 |
| incorrect_listing_type | 0 |
| incorrect_clarification | 2 |
| malformed_output | 0 |
| provider_api_error | 0 |
| irrelevant_message_handling | 1 |
| prompt_injection_handling | 1 |
| incorrect_other_field | 0 |
| unexpected_error | 0 |

### Human-review cases

- HELD-010 (amharic, prompt_injection): mismatch. The label is uncertain and not verified ground truth.

### API errors and failed requests

- None.

## Combined results

| Metric | Value |
|---|---|
| Cases | 40 |
| Exact-match accuracy | 36/40 (90.0%) |
| Exact-match accuracy, excluding human-review cases | 35/38 (92.1%) |
| Outcome-type accuracy | 39/40 (97.5%) |
| Requirements exact accuracy | 23/25 (92.0%) |
| Clarification-policy accuracy | 14/15 (93.3%) |
| Clarification exact-question accuracy | 13/15 (86.7%) |
| Unnecessary clarification rate | 0/25 (0.0%) |
| Human-review cases | 2 |

### Per-field accuracy

| Field | Correct | Denominator | Accuracy | Non-null correct | Non-null denominator | Non-null accuracy |
|---|---|---|---|---|---|---|
| area | 25 | 25 | 100.0% | 24 | 24 | 100.0% |
| min_budget_etb | 25 | 25 | 100.0% | 8 | 8 | 100.0% |
| max_budget_etb | 25 | 25 | 100.0% | 23 | 23 | 100.0% |
| property_type | 23 | 25 | 92.0% | 22 | 24 | 91.7% |
| bedrooms | 25 | 25 | 100.0% | 16 | 16 | 100.0% |
| listing_type | 25 | 25 | 100.0% | 25 | 25 | 100.0% |
| furnished | 25 | 25 | 100.0% | 3 | 3 | 100.0% |

### Language breakdown

| Language | Cases | Exact | Exact % | Outcome % | Requirements exact | Clarification policy |
|---|---|---|---|---|---|---|
| english | 20 | 19 | 95.0% | 95.0% | 13/13 (100.0%) | 6/7 (85.7%) |
| amharic | 12 | 10 | 83.3% | 100.0% | 6/8 (75.0%) | 4/4 (100.0%) |
| mixed | 8 | 7 | 87.5% | 100.0% | 4/4 (100.0%) | 4/4 (100.0%) |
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

This report was generated for dataset version `4de37771835a`. The version is a SHA-256 prefix of the dataset files used, so identical inputs produce the same label.
