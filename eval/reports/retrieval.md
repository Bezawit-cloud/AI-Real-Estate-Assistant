# Week 4 retrieval evaluation: SQL vs semantic embeddings

- Evaluation date: 2026-12-24
- Dataset version: 8a37414e290a
- Cases: 42 (dev 24, held_out 18)
- Positive-label queries: 30
- No-relevant-match queries: 7
- Insufficient-evidence queries: 5
- Corpus properties: 50
- Ranking cutoff: k = 5
- Embedding provider: gemini:gemini-embedding-001:768
- Embedding dimension: 768
- Calibrated semantic threshold: 0.337073
- Calibrated hybrid threshold: 0.337073
- PostgreSQL pgvector extension: not installed / not available

This report compares the production SQL search path, semantic retrieval over property text, and a hybrid that applies strict SQL constraints before semantic ranking. All methods enforce exact structured constraints. Semantic and hybrid candidates also require corpus evidence for descriptive terms and must clear a score threshold calibrated on development cases only. The semantic index is in memory; no database migrations or writes were made.

## Overall retrieval quality (after no-match handling)

Positive-label averages use 30 queries. Genuine no-match (7) and insufficient-evidence (5) cases are reported through abstention and decision accuracy.

| Method | Precision@5 | Recall@5 | MRR | nDCG@5 | Hit rate@5 | No-match abstention | False-match rate | Abstention accuracy | Status accuracy | Median latency (ms) | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SQL | 0.107 | 0.300 | 0.300 | 0.300 | 0.300 | 1.000 | 0.000 | 1.000 | 0.500 | 6.15 | 7.14 |
| Semantic | 0.420 | 0.994 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 371.43 | 416.42 |
| Hybrid | 0.420 | 0.994 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 377.62 | 423.03 |

## Before vs after no-match handling

Both phases use the same extended dataset. **Before** is the ungated top-k baseline (no evidence gate, no threshold, no explicit outcome status). **After** enforces exact constraints, evidence gating, calibrated thresholds, and explicit `no_match`/`insufficient_evidence` outcomes. Before abstention accuracy is the binary abstain/return decision; after abstention accuracy requires the exact non-match outcome (`no_match` vs `insufficient_evidence`). SQL deliberately abstains with `insufficient_evidence` when a query contains a descriptive requirement that exact SQL filters cannot verify.

| Method | Phase | Precision@5 | Recall@5 | nDCG@5 | False-match rate | Abstention accuracy | Median latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| SQL | before | 0.313 | 0.810 | 0.773 | 0.417 | 0.583 | 6.15 |
| SQL | after | 0.107 | 0.300 | 0.300 | 0.000 | 1.000 | 6.15 |
| Semantic | before | 0.400 | 0.972 | 0.955 | 1.000 | 0.000 | 371.43 |
| Semantic | after | 0.420 | 0.994 | 1.000 | 0.000 | 1.000 | 371.43 |
| Hybrid | before | 0.413 | 0.989 | 0.995 | 0.417 | 0.583 | 377.59 |
| Hybrid | after | 0.420 | 0.994 | 1.000 | 0.000 | 1.000 | 377.62 |

## Threshold calibration (dev split only)

Thresholds are swept on development cases only and then frozen for the held-out split. The evidence gate requires every descriptive query term to exist in the corpus and in the candidate listing text; the score threshold then filters evidence-passing candidates. Selection prioritizes zero dev false matches, exact decision accuracy, recall, precision, and margin to the nearest observed score.

| Method | Selected threshold | Dev cases | Candidate scores | Dev status accuracy | Dev false-match rate | Dev abstention accuracy | Dev precision@5 | Dev recall@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Semantic | 0.337073 | 24 | 19 | 1.000 | 0.000 | 1.000 | 0.378 | 1.000 |
| Hybrid | 0.337073 | 24 | 19 | 1.000 | 0.000 | 1.000 | 0.378 | 1.000 |

### Development candidate-score sweep (grouped ranges)

| Method | Threshold range | Dev status accuracy | Dev false-match rate | Dev abstention accuracy | Dev precision@5 | Dev recall@5 |
|---|---|---:|---:|---:|---:|---:|
| Semantic | 0.3371 | 1.000 | 0.000 | 1.000 | 0.378 | 1.000 |
| Semantic | 0.6797 | 1.000 | 0.000 | 1.000 | 0.367 | 0.989 |
| Semantic | 0.6857 | 1.000 | 0.000 | 1.000 | 0.356 | 0.978 |
| Semantic | 0.6868 | 1.000 | 0.000 | 1.000 | 0.344 | 0.967 |
| Semantic | 0.6887 | 1.000 | 0.000 | 1.000 | 0.333 | 0.948 |
| Semantic | 0.6926 | 1.000 | 0.000 | 1.000 | 0.322 | 0.930 |
| Semantic | 0.6994 | 1.000 | 0.000 | 1.000 | 0.311 | 0.911 |
| Semantic | 0.7040 | 1.000 | 0.000 | 1.000 | 0.300 | 0.893 |
| Semantic | 0.7075 | 0.958 | 0.000 | 1.000 | 0.289 | 0.874 |
| Semantic | 0.7108 | 0.958 | 0.000 | 1.000 | 0.278 | 0.846 |
| Semantic | 0.7122 | 0.917 | 0.000 | 1.000 | 0.267 | 0.791 |
| Semantic | 0.7138 | 0.917 | 0.000 | 1.000 | 0.256 | 0.780 |
| Semantic | 0.7227 | 0.875 | 0.000 | 1.000 | 0.244 | 0.769 |
| Semantic | 0.7331 | 0.833 | 0.000 | 1.000 | 0.233 | 0.750 |
| Semantic | 0.7387 | 0.792 | 0.000 | 1.000 | 0.222 | 0.694 |
| Semantic | 0.7465 | 0.750 | 0.000 | 1.000 | 0.211 | 0.667 |
| Semantic | 0.7533 | 0.708 | 0.000 | 1.000 | 0.200 | 0.611 |
| Semantic | 0.7821 | 0.667 | 0.000 | 1.000 | 0.189 | 0.556 |
| Semantic | 0.8099 | 0.625 | 0.000 | 1.000 | 0.178 | 0.500 |
| Semantic | 0.8217 | 0.583 | 0.000 | 1.000 | 0.167 | 0.444 |
| Hybrid | 0.3371 | 1.000 | 0.000 | 1.000 | 0.378 | 1.000 |
| Hybrid | 0.6797 | 1.000 | 0.000 | 1.000 | 0.367 | 0.989 |
| Hybrid | 0.6857 | 1.000 | 0.000 | 1.000 | 0.356 | 0.978 |
| Hybrid | 0.6868 | 1.000 | 0.000 | 1.000 | 0.344 | 0.967 |
| Hybrid | 0.6887 | 1.000 | 0.000 | 1.000 | 0.333 | 0.948 |
| Hybrid | 0.6926 | 1.000 | 0.000 | 1.000 | 0.322 | 0.930 |
| Hybrid | 0.6994 | 1.000 | 0.000 | 1.000 | 0.311 | 0.911 |
| Hybrid | 0.7040 | 1.000 | 0.000 | 1.000 | 0.300 | 0.893 |
| Hybrid | 0.7075 | 0.958 | 0.000 | 1.000 | 0.289 | 0.874 |
| Hybrid | 0.7108 | 0.958 | 0.000 | 1.000 | 0.278 | 0.846 |
| Hybrid | 0.7122 | 0.917 | 0.000 | 1.000 | 0.267 | 0.791 |
| Hybrid | 0.7138 | 0.917 | 0.000 | 1.000 | 0.256 | 0.780 |
| Hybrid | 0.7227 | 0.875 | 0.000 | 1.000 | 0.244 | 0.769 |
| Hybrid | 0.7331 | 0.833 | 0.000 | 1.000 | 0.233 | 0.750 |
| Hybrid | 0.7387 | 0.792 | 0.000 | 1.000 | 0.222 | 0.694 |
| Hybrid | 0.7465 | 0.750 | 0.000 | 1.000 | 0.211 | 0.667 |
| Hybrid | 0.7533 | 0.708 | 0.000 | 1.000 | 0.200 | 0.611 |
| Hybrid | 0.7821 | 0.667 | 0.000 | 1.000 | 0.189 | 0.556 |
| Hybrid | 0.8099 | 0.625 | 0.000 | 1.000 | 0.178 | 0.500 |
| Hybrid | 0.8217 | 0.583 | 0.000 | 1.000 | 0.167 | 0.444 |

## Split results

| Split | Method | Positive | Precision@5 | Recall@5 | MRR | nDCG@5 | No-match abstention | False-match rate | Abstention accuracy | Status accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | SQL | 18 | 0.167 | 0.444 | 0.444 | 0.444 | 1.000 | 0.000 | 1.000 | 0.583 |
| dev | Semantic | 18 | 0.378 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| dev | Hybrid | 18 | 0.378 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| held_out | SQL | 12 | 0.017 | 0.083 | 0.083 | 0.083 | 1.000 | 0.000 | 1.000 | 0.389 |
| held_out | Semantic | 12 | 0.483 | 0.986 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| held_out | Hybrid | 12 | 0.483 | 0.986 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |

## Category results

| Category | Cases | Method | Precision@5 | Recall@5 | MRR | nDCG@5 | Status accuracy |
|---|---:|---|---:|---:|---:|---:|---:|
| descriptive_amenity | 7 | SQL | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| descriptive_amenity | 7 | Semantic | 0.771 | 0.976 | 1.000 | 1.000 | 1.000 |
| descriptive_amenity | 7 | Hybrid | 0.771 | 0.976 | 1.000 | 1.000 | 1.000 |
| descriptive_description | 6 | SQL | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| descriptive_description | 6 | Semantic | 0.233 | 1.000 | 1.000 | 1.000 | 1.000 |
| descriptive_description | 6 | Hybrid | 0.233 | 1.000 | 1.000 | 1.000 | 1.000 |
| insufficient_evidence | 4 | SQL | n/a | n/a | n/a | n/a | 1.000 |
| insufficient_evidence | 4 | Semantic | n/a | n/a | n/a | n/a | 1.000 |
| insufficient_evidence | 4 | Hybrid | n/a | n/a | n/a | n/a | 1.000 |
| mixed_filter_description | 8 | SQL | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| mixed_filter_description | 8 | Semantic | 0.325 | 1.000 | 1.000 | 1.000 | 1.000 |
| mixed_filter_description | 8 | Hybrid | 0.325 | 1.000 | 1.000 | 1.000 | 1.000 |
| near_match | 4 | SQL | n/a | n/a | n/a | n/a | 1.000 |
| near_match | 4 | Semantic | n/a | n/a | n/a | n/a | 1.000 |
| near_match | 4 | Hybrid | n/a | n/a | n/a | n/a | 1.000 |
| no_relevant_match | 4 | SQL | n/a | n/a | n/a | n/a | 1.000 |
| no_relevant_match | 4 | Semantic | n/a | n/a | n/a | n/a | 1.000 |
| no_relevant_match | 4 | Hybrid | n/a | n/a | n/a | n/a | 1.000 |
| structured_filter | 9 | SQL | 0.356 | 1.000 | 1.000 | 1.000 | 1.000 |
| structured_filter | 9 | Semantic | 0.356 | 1.000 | 1.000 | 1.000 | 1.000 |
| structured_filter | 9 | Hybrid | 0.356 | 1.000 | 1.000 | 1.000 | 1.000 |

## Per-query comparison

| Case | Split | Category | Query | Relevant | SQL result | Semantic result | Hybrid result | Better | Why |
|---|---|---|---|---|---|---|---|---|---|
| RET-001 | dev | structured_filter | Find rental apartments in Bole under 60,000 ETB per month. | 346 | match: 346 | match: 346 | match: 346 | Tie | Only property 346 is a rental apartment in Bole within the monthly budget. |
| RET-002 | dev | structured_filter | Find apartments for sale in Bole under 20,000,000 ETB. | 347 | match: 347 | match: 347 | match: 347 | Tie | Property 347 is the only apartment for sale in Bole within the budget. |
| RET-003 | dev | structured_filter | Find available four-bedroom houses for sale. | 364, 371, 387 | match: 364, 371, 387 | match: 364, 387, 371 | match: 364, 387, 371 | Tie | Three available sale houses have exactly four bedrooms; properties 348 and 380 are reserved. |
| RET-004 | dev | structured_filter | Find rental apartments between 30,000 and 45,000 ETB per month. | 351, 356, 369, 372 | match: 351, 356, 369, 372 | match: 372, 369, 356, 351 | match: 372, 369, 356, 351 | Tie | Four rental apartments fall in the inclusive monthly price range. |
| RET-005 | dev | structured_filter | Find available houses for rent in Gulele. | 361 | match: 361 | match: 361 | match: 361 | Tie | Property 361 is the only available rental house in Gulele. |
| RET-006 | dev | structured_filter | Find land for sale in Yeka under 25,000,000 ETB. | 368 | match: 368 | match: 368 | match: 368 | Tie | Property 368 is the only sale land plot in Yeka within the budget. |
| RET-007 | held_out | structured_filter | Find commercial space for rent in Arada under 80,000 ETB per month. | 357 | match: 357 | match: 357 | match: 357 | Tie | Property 357 is the only rental commercial space in Arada within the budget. |
| RET-008 | dev | structured_filter | Find available two-bedroom apartments for sale under 12,000,000 ETB. | 358, 378, 390 | match: 358, 378, 390 | match: 358, 378, 390 | match: 358, 378, 390 | Tie | Three available sale apartments have two bedrooms and cost at most 12M ETB; property 375 is sold and 393 is reserved. |
| RET-009 | dev | descriptive_amenity | Apartment with a gym in the building. | 346, 369 | insufficient_evidence: none | match: 369, 346 | match: 369, 346 | Tie | Only properties 346 and 369 are apartments that mention a gym or shared gym. |
| RET-010 | dev | descriptive_amenity | Property with a solar water heater. | 348, 367, 380 | insufficient_evidence: none | match: 380, 367, 348 | match: 380, 367, 348 | Tie | Properties 348, 367, and 380 are the only listings that mention a solar water heater. |
| RET-011 | held_out | descriptive_amenity | House with a private garden and a staff room. | 348, 354, 364, 367, 380, 387 | insufficient_evidence: none | match: 354, 348, 367, 387, 364 | match: 354, 348, 367, 387, 364 | Tie | These six houses list both a garden and a staff room in title, amenities, or description. |
| RET-012 | dev | descriptive_amenity | Commercial unit with a backup generator. | 349, 357, 370, 389, 394 | insufficient_evidence: none | match: 394, 389, 370, 357, 349 | match: 394, 389, 370, 357, 349 | Tie | These five commercial listings mention a backup generator; no residential listing is relevant. |
| RET-013 | held_out | descriptive_amenity | Apartment with a balcony and backup water. | 346, 362, 372, 388, 390 | insufficient_evidence: none | match: 388, 346, 372, 390, 362 | match: 388, 346, 372, 390, 362 | Tie | These apartments mention both a balcony and a water tank or backup water; property 347 has a balcony but no water storage. |
| RET-014 | dev | descriptive_amenity | Furnished rental apartment with an elevator and parking. | 346, 351, 369 | insufficient_evidence: none | match: 369, 346, 351 | match: 369, 346, 351 | Tie | Only these three rental apartments are furnished and list both an elevator and parking. |
| RET-015 | held_out | descriptive_amenity | Land plot with road access and a water line. | 350, 363, 373, 377 | insufficient_evidence: none | match: 377, 363, 373, 350 | match: 377, 363, 373, 350 | Tie | These four land plots list both road access and a water line. |
| RET-016 | dev | descriptive_description | Bright apartment with a small balcony and shared gym. | 346 | insufficient_evidence: none | match: 346 | match: 346 | Tie | Property 346 is the only apartment described as bright with a small balcony and shared gym. |
| RET-017 | held_out | descriptive_description | Small commercial showroom with customer parking. | 349, 353 | insufficient_evidence: none | match: 353, 349 | match: 353, 349 | Tie | Property 353 is a small showroom with customer parking; property 349 is a street-front space suitable for a small showroom with secure parking. |
| RET-018 | dev | descriptive_description | Office suite with a meeting room and storage space. | 374 | insufficient_evidence: none | match: 374 | match: 374 | Tie | Property 374 is the only office suite described with a meeting room and storage space. |
| RET-019 | held_out | descriptive_description | Warehouse-style commercial unit with a loading area. | 383 | insufficient_evidence: none | match: 383 | match: 383 | Tie | Property 383 is the only warehouse-style commercial unit with a loading area. |
| RET-020 | dev | descriptive_description | Workshop and storage space with a small office area. | 365 | insufficient_evidence: none | match: 365 | match: 365 | Tie | Property 365 is the only workshop and storage commercial unit with a small office area. |
| RET-021 | held_out | descriptive_description | Residential land plot with a compact rectangular shape. | 355 | insufficient_evidence: none | match: 355 | match: 355 | Tie | Property 355 is the only residential land plot described as compact and rectangular. |
| RET-022 | dev | mixed_filter_description | Available furnished house for sale with a solar water heater and a staff room. | 367 | insufficient_evidence: none | match: 367 | match: 367 | Tie | Only property 367 is available for sale with both a solar water heater and staff room; 348 and 380 are reserved. |
| RET-023 | held_out | mixed_filter_description | Available two-bedroom rental apartments with a balcony. | 346, 362, 372, 388 | insufficient_evidence: none | match: 346, 362, 372, 388 | match: 346, 362, 372, 388 | Tie | These four rental apartments are available, have two bedrooms, and mention a balcony; property 369 matches the filters but has no balcony. |
| RET-024 | held_out | mixed_filter_description | Land plot for sale with a corner shape, road access, and electricity nearby. | 350, 368, 385 | insufficient_evidence: none | match: 385, 368, 350 | match: 385, 368, 350 | Tie | These three land plots mention a corner shape, road access, and electricity nearby. |
| RET-025 | held_out | insufficient_evidence | Quiet home near a school. | none | insufficient_evidence: none | insufficient_evidence: none | insufficient_evidence: none | Tie | No property field, title, description, or amenity mentions quiet or a school, so there is no grounded match. |
| RET-026 | dev | structured_filter | Find an available commercial unit for rent in Kolfe Keranio under 60,000 ETB per month. | 379 | match: 379 | match: 379 | match: 379 | Tie | Property 379 is the only available rental commercial unit in Kolfe Keranio within the monthly budget. |
| RET-027 | dev | no_relevant_match | Find a rental apartment in Bole under 30,000 ETB per month. | none | no_match: none | no_match: none | no_match: none | Tie | The cheapest rental apartment in Bole is property 346 at 55,000 ETB per month, so the strict budget has no match. |
| RET-028 | dev | no_relevant_match | Find an available five-bedroom house for sale in Bole. | none | no_match: none | no_match: none | no_match: none | Tie | The only house in Bole is property 348, which has four bedrooms and is reserved; no available five-bedroom Bole house exists. |
| RET-029 | dev | near_match | Furnished rental apartment in Bole under 50,000 ETB per month. | none | no_match: none | no_match: none | no_match: none | Tie | The only Bole rental apartment costs 55,000 ETB per month, so the 50,000 budget is a strict near match. |
| RET-030 | dev | near_match | Bole apartment for sale with four bedrooms. | none | no_match: none | no_match: none | no_match: none | Tie | Bole has a three-bedroom sale apartment (347) but no four-bedroom sale apartment. |
| RET-031 | dev | insufficient_evidence | Apartment with a swimming pool. | none | insufficient_evidence: none | insufficient_evidence: none | insufficient_evidence: none | Tie | No seeded listing mentions a swimming pool, so the available evidence cannot verify the requirement. |
| RET-032 | dev | near_match | House with an elevator and a private garden. | none | insufficient_evidence: none | insufficient_evidence: none | insufficient_evidence: none | Tie | Elevators exist only in non-house listings and no house listing records an elevator, so the evidence cannot verify this combination. |
| RET-033 | dev | mixed_filter_description | Available rental house in Kolfe Keranio with a fenced yard and water tank. | 376 | insufficient_evidence: none | match: 376 | match: 376 | Tie | Property 376 is the available rental house in Kolfe Keranio with a fenced yard and water tank. |
| RET-034 | dev | mixed_filter_description | Available retail commercial unit with street frontage in Kolfe Keranio. | 379 | insufficient_evidence: none | match: 379 | match: 379 | Tie | Property 379 is the available rental retail unit in Kolfe Keranio with street frontage. |
| RET-035 | held_out | mixed_filter_description | Available two-bedroom apartment for sale in Kolfe Keranio with an elevator. | 378 | insufficient_evidence: none | match: 378 | match: 378 | Tie | Property 378 is the only available two-bedroom sale apartment in Kolfe Keranio and lists an elevator. |
| RET-036 | held_out | no_relevant_match | Available rental house in Arada. | none | no_match: none | no_match: none | no_match: none | Tie | Arada has a sale house (359) but no rental house. |
| RET-037 | held_out | no_relevant_match | Find rental apartments in Atlantis under 50,000 ETB per month. | none | no_match: none | no_match: none | no_match: none | Tie | Atlantis is not a known area, so the exact location constraint cannot be satisfied. |
| RET-038 | held_out | near_match | Available three-bedroom house for rent in Bole under 30,000 ETB per month. | none | no_match: none | no_match: none | no_match: none | Tie | There is no rental house in Bole near this budget, and all exact constraints are enforced. |
| RET-039 | held_out | insufficient_evidence | Apartment with a sauna and a gym. | none | insufficient_evidence: none | insufficient_evidence: none | insufficient_evidence: none | Tie | No seeded listing mentions a sauna, so the available listing evidence cannot verify the requirement even though some apartments have a gym. |
| RET-040 | held_out | insufficient_evidence | Property with a roof terrace. | none | insufficient_evidence: none | insufficient_evidence: none | insufficient_evidence: none | Tie | No seeded listing mentions a roof terrace and no structured criteria were supplied, so the requirement cannot be verified. |
| RET-041 | held_out | mixed_filter_description | Available three-bedroom rental house in Gulele with a garden and parking. | 361 | insufficient_evidence: none | match: 361 | match: 361 | Tie | Property 361 is the available three-bedroom rental house in Gulele with a garden and parking. |
| RET-042 | held_out | mixed_filter_description | Land plot for sale in Yeka with a corner shape and electricity nearby. | 368 | insufficient_evidence: none | match: 368 | match: 368 | Tie | Property 368 is the sale land plot in Yeka with a corner plot and electricity nearby. |

## Performance and setup

| Metric | Value |
|---|---:|
| Documents embedded | 50 |
| Embedding dimension | 768 |
| Document embedding setup | 4186.1 ms total (83.7 ms/document) |
| Raw vector payload estimate | 150.0 KB (50 x 768 x 4 bytes) |
| Query embedding median | 370.86 |
| Semantic vector scoring median | 0.44 |
| SQL retrieval median | 6.15 |

Latency is a single-pass wall-clock measurement on the seeded local corpus. It includes the SQL query for SQL and hybrid candidate selection, query embedding, cosine scoring, and evidence/threshold gating where applicable. Document embeddings are computed once before the query loop.

## pgvector feasibility

| Check | Result |
|---|---|
| `pg_extension` contains `vector` | no |
| Installed extension version | n/a |
| `pg_available_extensions` lists `vector` | no |
| Available extension version | n/a |
| Python `pgvector` package installed | no |
| Actual pgvector candidate benchmarked | no |

The current PostgreSQL server does not have pgvector installed, so the semantic numbers above use in-memory cosine similarity and are **not** a pgvector benchmark. Testing pgvector would require installing the extension and creating a migration; neither was done because this task forbids database migrations and schema changes.

## Metric definitions

- **Precision@5:** relevant retrieved IDs in the top 5, divided by 5. Empty result sets are not padded and therefore receive lower precision.
- **Recall@5:** relevant retrieved IDs in the top 5, divided by the number of labeled relevant IDs for that query.
- **MRR:** mean reciprocal rank of the first relevant result; zero when no relevant ID appears in the top k.
- **nDCG@5:** binary-relevance discounted cumulative gain divided by ideal DCG at k.
- **Hit rate@k:** fraction of positive-label queries with at least one relevant ID in the top k.
- **No-match abstention:** fraction of genuine no-match queries that return the exact `no_match` outcome and zero IDs.
- **False-match rate:** fraction of all non-match cases (`no_relevant_match` and `insufficient_evidence`) for which a method presents one or more properties as matches.
- **Abstention accuracy:** fraction of non-match cases where the method returns the exact expected non-match status (`no_match` vs `insufficient_evidence`).
- **Status accuracy:** fraction of all cases whose outcome status exactly matches the labeled expected status.
- **Insufficient evidence:** a descriptive requirement cannot be verified from the available listing evidence or candidates; this is reported separately from a genuine `no_match`.
- **Positive-label averages:** queries with an empty `relevant_ids` list are excluded from relevance averages and reported separately through abstention and decision accuracy.
- **SQL:** enforces exact structured filters. It returns `no_match` when exact filters match no rows and `insufficient_evidence` when no structured criteria exist or a descriptive requirement cannot be verified by SQL filters.
- **Semantic/hybrid:** enforce the same strict SQL constraints as mandatory gates, require corpus evidence for descriptive terms, and apply the calibrated cosine threshold. Hybrid is experimental and not enabled by default in the agent runtime.
- **Before vs after:** the before phase reuses the ungated top-k behavior on the same dataset; the after phase applies the new outcome contract, evidence gate, and thresholds.

## Reproducibility

Offline local embeddings:

```bash
uv run python -m app.retrieval.evaluation --embeddings local --output eval/reports/retrieval-local.md
```

Live Gemini embeddings:

```bash
uv run python -m app.retrieval.evaluation --embeddings gemini --live --output eval/reports/retrieval.md
```

This report was generated for dataset version `8a37414e290a`.
