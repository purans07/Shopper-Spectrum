# Product recommendation system — Phase 7

## Objective and project boundaries
Implement the official item-based collaborative filtering, CustomerID–Description purchase view, cosine similarity, product-name input, top five related products and similarity heatmap. The approved transaction loader, `.venv`, cleaning policy, previous notebook sections and segmentation model are preserved. No Streamlit, backend, website, deployment, external dataset or publishing is implemented.

Four core modules separate catalog/search, sparse engine/persistence, cached inference and chronological evaluation. `recommendation_workflow.py` coordinates reproducible reports/checkpoints; `recommendation_visualization.py` imports the established style. `segmentation_snapshot.py` is a read-only compatibility helper: one prior Phase 6 notebook call now loads verified approved artifacts instead of retraining and changing timestamps. All other prior cell sources are preserved.

## Data and product identity
Approved input: 397,884 positive-purchase rows, 4,338 customers, 18,532 invoices, 3,665 string codes, no missing descriptions; Gross Purchase Value 8,911,407.904. Verify original DOCX/raw CSV and cleaned hashes against prior reports before fitting. Source transactions/RFM/segmentation remain unchanged.

Use StockCode internally and a canonical description for display. Canonical name = most frequent valid original description, with normalized-name then original-name lexical tie-breaks. All observed names remain searchable aliases. Unicode NFKC, casefold and whitespace normalization affect lookup only. Codes are never converted to integers or merged by equal descriptions.

Actual identity statistics:

| Metric | Value |
| --- | --- |
| OriginalProducts | 3665 |
| MultipleOriginalDescriptions | 210 |
| MultipleNormalizedDescriptions | 205 |
| NormalizedNamesWithMultipleCodes | 28 |
| SingleCustomerProductsBeforeFiltering | 179 |

Normalization reduces description counts for codes 21243, 22383, 22932, 23020, 23086, 23240. Six codes change; five cease to have multiple names, while one still has multiple normalized names, explaining 210 → 205. The complete aliases and normalization-change audit retain original wording.

| Description | Distinct StockCodes |
| --- | --- |
| BATHROOM METAL SIGN | 21171, 82580 |
| COLOURING PENCILS BROWN TUBE | 10133, 10135 |
| HEART T-LIGHT HOLDER | 21814, 85118 |
| SET OF 4 FAIRY CAKE PLACEMATS | 84509B, 84509G |

## Merchandise-only recommendation view
Reuse explicit Phase 3 exclusions: POST/Postage, DOT/DOTCOM postage, M/Manual, C2/Carriage, BANK CHARGES/Bank charges. Configured D, AMAZONFEE and CRUK are absent here. No additional code is inferred from broad description matching. PADS and ordinary alphanumeric codes remain merchandise. Historical eligibility does not imply an item is stocked or available today; the dataset has no inventory feed.

| StockCode | CanonicalDescription | Rows | GrossPurchaseValue |
| --- | --- | --- | --- |
| BANK CHARGES | Bank Charges | 12 | 165.001000 |
| C2 | CARRIAGE | 133 | 6686.000000 |
| DOT | DOTCOM POSTAGE | 16 | 11906.360000 |
| M | Manual | 284 | 53779.930000 |
| POST | POSTAGE | 1099 | 77803.960000 |

| OriginalProducts | ExcludedProducts | ExcludedRows | EligibleProducts | Customers | RemainingRows | RemainingDistinctInvoices | RemainingUniqueCustomerProductInteractions | ExcludedGrossPurchaseValue |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3665 | 5 | 1544 | 3660 | 4334 | 396340 | 18402 | 266224 | 150341.251000 |

Four identifiable customers have service-only histories and leave this recommendation view, while remaining in the approved segmentation dataset. Gross purchase totals reported here are not reconciled net revenue; currency is unspecified.

## Interaction representations, alignment and memory
Group transactions by CustomerID/StockCode and count **distinct InvoiceNo**. Repeated lines within an invoice count once. Binary is 1 for at least one historical purchase. Experimental raw invoice counts and log1p(invoice count) are also built. Quantities and Monetary never serve as ratings. Binary indicators are unaffected by duplicate invoice lines or extreme order quantities, although very broad wholesale baskets can still influence overlap.

Rows and columns follow sorted string identifiers; the deployment product index stores both code→column and column→code. Customer row mapping remains in memory only. A description-labelled notebook view uses Description [StockCode] for the exact same columns and masks customer labels. Only tiny samples are densified.

| Weighting | Customers | Products | NonzeroInteractions | Rows | Columns | Dtype | Density | Sparsity | DenseMemoryBytesSameDtype | DenseFloat64Bytes | SparseMemoryBytes | MemorySavingsPct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | 4334 | 3660 | 266224 | 4334 | 3660 | int32 | 0.016783 | 0.983217 | 63449760 | 126899520 | 2147132 | 96.616012 |
| invoice_frequency | 4334 | 3660 | 266224 | 4334 | 3660 | float64 | 0.016783 | 0.983217 | 126899520 | 126899520 | 3212028 | 97.468841 |
| log_frequency | 4334 | 3660 | 266224 | 4334 | 3660 | float64 | 0.016783 | 0.983217 | 126899520 | 126899520 | 3212028 | 97.468841 |

Density=0.01678329; sparsity=0.98321671. Binary CSR payload=2,147,132 bytes (2.048 MiB); dense int32=63,449,760 bytes; dense float64=126,899,520 bytes. Savings versus same-dtype dense storage=96.616%. Counts include CSR arrays, not the entire process. Comparison matrices are created for analysis and not saved for inference.

## Mathematics and exact ranking
Transpose customer/item CSR into item/customer vectors. Cosine(A,B) = dot(A,B)/(norm(A)×norm(B)). For binary purchase vectors this becomes shared customers / sqrt(purchasers(A)×purchasers(B)). Cosine distance = 1−cosine. Raw cosine is symmetric and lies in [0,1] within floating tolerance. Nonzero self-similarity is approximately one; zero vectors produce zero. int64 sparse support multiplication avoids int8/uint8 overflow.

Batched normalized dot products operate on 128 query rows at a time. All eligible positive-overlap candidates are scored before final top-neighbor selection; there is no preliminary raw-cosine top-K truncation that could lose supported winners. Sparse intermediates and small 128×product-count dense batches avoid retaining a full dense product-square matrix. A complete sparse product square can also be nearly dense, so it is not retained either.

| StockCodeA | ProductA | StockCodeB | ProductB | CustomersA | CustomersB | SharedCustomers | ManualCosine | ProgrammaticCosine |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 85123A | WHITE HANGING HEART T-LIGHT HOLDER | 21733 | RED HANGING HEART T-LIGHT HOLDER | 856 | 385 | 312 | 0.543485 | 0.543485 |
| 17028J | INCENSE BAZAAR PEACH | 84795C | OCEAN STRIPE HAMMOCK | 1 | 1 | 1 | 1.000000 | 1.000000 |

The perfect-cosine rare pair illustrates minimal support, not strong commercial relevance. Candidate A uses raw binary cosine; B requires minimum support {2,3,5}; C uses cosine×shared/(shared+alpha), alpha {2,5,10}; D uses cosine on log1p distinct-invoice frequencies. This modest grid is specified before validation. Raw cosine is always retained separately from the adjusted ranking score; neither is a purchase probability.

Primary ordering is score descending, support descending, raw cosine descending, StockCode ascending. Prefer distinct normalized display names; duplicate-name codes (including the query's name on another code) are deferred until distinct names are exhausted. This explicit display-diversity rule can move a duplicate name below a lower-scoring distinct item. Identities are never merged. The queried code, excluded charges and zero-overlap items cannot be collaborative recommendations. Exactly ranked top-20 neighbors are saved, supporting top_n 1–20 without retraining; requesting more is a validation error.

## Chronological offline evaluation
Calendar observation interval: 2022-12-01 inclusive through 2023-12-10 exclusive. Training ends before 2023-09-26; validation runs through 2023-11-01; test starts 2023-11-02. This is approximately 80/10/10 of calendar days, not an equal split of rows. Invoices use their latest timestamp, keeping complete invoices together and preventing training lines after the cutoff. Zero invoices span either cutoff in the actual data.

| Period | rows | invoices | customers | products | first_line | last_line |
| --- | --- | --- | --- | --- | --- | --- |
| train | 257793 | 12775 | 3550 | 3497 | 2022-12-01 08:26:00 | 2023-09-25 16:06:00 |
| validation | 59978 | 2398 | 1626 | 2691 | 2023-09-26 07:35:00 | 2023-11-01 17:20:00 |
| test | 80113 | 3359 | 1883 | 2762 | 2023-11-02 08:44:00 | 2023-12-09 12:50:00 |

For each returning merchandise customer, select the **lexically first StockCode on their latest historical merchandise invoice**, breaking invoice time ties lexically by InvoiceNo. This deterministic seed never consults future targets. Targets are the distinct merchandise items on that customer's **first held-out merchandise invoice**, excluding the seed. Other previously purchased items remain relevant; this evaluates next-basket relevance including repeats, not exclusively novel discovery. Unseen target codes stay in recall denominators as misses. New customers and empty post-seed target sets are excluded and counted; the evaluator does not scan later invoices to find easier targets.

Validation catalogs, aliases, purchasing counts, matrices and popularity come from training only. Choose collaborative policy by macro validation NDCG@5; tie-break by Recall@5, five-supported rate and name. After selection, refit catalog/matrices/popularity on train+validation and evaluate the selected policy and baseline once against the untouched test period. Full-data artifacts are built only after evaluation and do not feed offline metrics. A maintenance rerun replaced deprecated date arithmetic with equivalent calendar DateOffset and reproduced the evaluation; no test outcome informed policy tuning.

| Period | held_out_merchandise_customers | evaluated_customers | evaluated_queries | relevant_held_out_products | excluded_evaluation_cases | exclusion_reasons | unseen_customer_rate | unseen_distinct_product_rate | unseen_product_interaction_rate | unseen_relevant_product_count | repeat_target_policy | service_only_held_out_customers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | 1622 | 1177 | 1177 | 30401 | 445 | {'new_customer': 434, 'empty_target_after_seed_removal': 11, 'seed_not_in_historical_catalog': 0} | 0.267571 | 0.043559 | 0.039300 | 1038 | Retain previously purchased targets; exclude only the seed. | 4 |
| Test | 1880 | 1513 | 1513 | 36067 | 367 | {'new_customer': 353, 'empty_target_after_seed_removal': 14, 'seed_not_in_historical_catalog': 0} | 0.187766 | 0.018498 | 0.011049 | 298 | Retain previously purchased targets; exclude only the seed. | 3 |

Precision@5 divides distinct hits by a fixed five, including short lists. Recall divides by the full held-out target set. Hit Rate checks any hit. Binary NDCG uses log2 rank discounts, divided by the ideal discount sum up to min(5, target count). All are macro means across the same eligible queries. Catalog coverage = distinct exposed historical items / historical catalog size. Query coverage = fraction with any returned result; collaborative-only query coverage means any supported match. FiveSupportedRate and AverageSupportedRecommendations count collaborative evidence only. AverageSharedCustomerSupport is the mean over returned collaborative edges. Popularity has no shared-edge evidence, so that metric is zero/not applicable for it.

## Validation comparison

| Method | Mode | Precision@5 | Recall@5 | HitRate@5 | NDCG@5 | CatalogCoverage | QueryCoverage | FiveSupportedRate | AverageSupportedRecommendations | AverageReturnedRecommendations | FallbackUsageRate | AverageSharedCustomerSupport | EvaluatedQueries | RelevantHeldOutProducts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_binary | collaborative_only | 0.084622 | 0.033279 | 0.264231 | 0.093839 | 0.345647 | 1.000000 | 1.000000 | 5.000000 | 5.000000 | 0.000000 | 65.346814 | 1177 | 30401 |
| B_min2 | collaborative_only | 0.084962 | 0.033354 | 0.265930 | 0.094132 | 0.351375 | 1.000000 | 1.000000 | 5.000000 | 5.000000 | 0.000000 | 65.407986 | 1177 | 30401 |
| B_min3 | collaborative_only | 0.087001 | 0.033651 | 0.271028 | 0.095990 | 0.344788 | 0.999150 | 0.996602 | 4.988105 | 4.988105 | 0.000000 | 65.827968 | 1177 | 30401 |
| B_min5 | collaborative_only | 0.086491 | 0.034056 | 0.271028 | 0.095775 | 0.311569 | 0.986406 | 0.977910 | 4.911640 | 4.911640 | 0.000000 | 67.015741 | 1177 | 30401 |
| C_alpha2 | collaborative_only | 0.088360 | 0.035020 | 0.276975 | 0.098009 | 0.334765 | 1.000000 | 1.000000 | 5.000000 | 5.000000 | 0.000000 | 66.409856 | 1177 | 30401 |
| C_alpha5 | collaborative_only | 0.091419 | 0.035826 | 0.283772 | 0.100281 | 0.317010 | 1.000000 | 1.000000 | 5.000000 | 5.000000 | 0.000000 | 67.346474 | 1177 | 30401 |
| C_alpha10 | collaborative_only | 0.096347 | 0.037306 | 0.295667 | 0.104718 | 0.301546 | 1.000000 | 1.000000 | 5.000000 | 5.000000 | 0.000000 | 68.454545 | 1177 | 30401 |
| D_log_frequency | collaborative_only | 0.082753 | 0.033567 | 0.248938 | 0.091945 | 0.327033 | 1.000000 | 1.000000 | 5.000000 | 5.000000 | 0.000000 | 63.718437 | 1177 | 30401 |
| Popularity | popularity | 0.066610 | 0.014849 | 0.271028 | 0.070240 | 0.001718 | 1.000000 | 0.000000 | 0.000000 | 5.000000 | 0.000000 | 0.000000 | 1177 | 30401 |

## Independent test comparison

| Method | Mode | Precision@5 | Recall@5 | HitRate@5 | NDCG@5 | CatalogCoverage | QueryCoverage | FiveSupportedRate | AverageSupportedRecommendations | AverageReturnedRecommendations | FallbackUsageRate | AverageSharedCustomerSupport | EvaluatedQueries | RelevantHeldOutProducts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C_alpha10 | collaborative_only | 0.080899 | 0.032852 | 0.268341 | 0.089510 | 0.331948 | 1.000000 | 1.000000 | 5.000000 | 5.000000 | 0.000000 | 75.765631 | 1513 | 36067 |
| Popularity | popularity | 0.067944 | 0.019143 | 0.269002 | 0.070884 | 0.001663 | 1.000000 | 0.000000 | 0.000000 | 5.000000 | 0.000000 | 0.000000 | 1513 | 36067 |
| C_alpha10 | fallback_assisted | 0.080899 | 0.032852 | 0.268341 | 0.089510 | 0.331948 | 1.000000 | 1.000000 | 5.000000 | 5.000000 | 0.000000 | 75.765631 | 1513 | 36067 |

C/alpha10 improves test precision, recall and NDCG over popularity; popularity has a slightly higher hit rate. Do not summarize this as universally better or as generic accuracy. No fallback was necessary on eligible validation/test queries for the selected method, so collaborative-only and fallback-assisted selected metrics coincide. Popularity uses historical distinct customer count, then invoice count, then StockCode, with the same query exclusion/name-diversity rules. No confidence interval or significance claim is made.

## Search, cold start and API
Exact codes, canonical names and aliases are case/whitespace insensitive. Unique partial-name matches include a verify-selection warning. Ambiguous names return choices with codes, never arbitrary selection. Spelling suggestions use difflib only for search; unknown names do not silently become suggested products. Empty/nonstring inputs and noninteger/bool/out-of-range top_n are invalid. Known service items return excluded_product. Missing or inconsistent artifacts yield model_unavailable; the low-level loader raises RecommendationArtifactError.

Rare products keep supported recommendations and receive a warning. Fewer than five neighbors returns partial_results (no neighbors: insufficient_data). Optional popularity additions use historical distinct-customer and invoice counts, exclude query/existing recommendations and return a separate fallback_recommendations list. Their cosine/support/ranking scores are null, never fabricated. Status describes collaborative sufficiency even if fallback fills the display. Unknown/ambiguous queries receive clarification without either recommendation list.

| Query | Status | Supported | Fallback |
| --- | --- | --- | --- |
| 16020C | success | 5 | 0 |
| WRAP, CAROUSEL | success | 5 | 0 |
| HEART T-LIGHT HOLDER | ambiguous_product | 0 | 0 |
| white hanging heart t-light holder | success | 5 | 0 |
| 85099B | success | 5 | 0 |
| WHITE HANGNG HEART T-LIGHT HOLDER | product_not_found | 0 | 0 |
| ZZZZZ NONEXISTENT PRODUCT 123456789 | product_not_found | 0 | 0 |
|  | invalid_input | 0 | 0 |
| POSTAGE | excluded_product | 0 | 0 |
| 21655 | partial_results | 3 | 2 |

```python
from src.recommendation_predictor import (
    recommend_products, recommend_products_by_stock_code,
    search_product_names, get_product_details,
)
result = recommend_products("WHITE HANGING HEART T-LIGHT HOLDER", top_n=5)
print(result["status"], result["recommendations"])
print(search_product_names("JUMBO BAG", limit=6))
print(recommend_products_by_stock_code("85099B"))
```

## Actual full-data examples
These examples are not held-out evaluation. Full names, codes, raw cosines, support, scores and sources are preserved in recommendation_examples.csv and the notebook.

### WHITE HANGING HEART T-LIGHT HOLDER [85123A]

| rank | stock_code | product_name | cosine_similarity | shared_customers | ranking_score | source |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 21733 | RED HANGING HEART T-LIGHT HOLDER | 0.543485 | 312 | 0.526606 | collaborative_filtering |
| 2 | 22804 | CANDLEHOLDER PINK HANGING HEART | 0.493058 | 229 | 0.472428 | collaborative_filtering |
| 3 | 22470 | HEART OF WICKER LARGE | 0.411281 | 265 | 0.396325 | collaborative_filtering |
| 4 | 22469 | HEART OF WICKER SMALL | 0.379811 | 266 | 0.366050 | collaborative_filtering |
| 5 | 82482 | WOODEN PICTURE FRAME WHITE FINISH | 0.362919 | 215 | 0.346789 | collaborative_filtering |

### JUMBO BAG RED RETROSPOT [85099B]

| rank | stock_code | product_name | cosine_similarity | shared_customers | ranking_score | source |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 22386 | JUMBO BAG PINK POLKADOT | 0.586390 | 285 | 0.566512 | collaborative_filtering |
| 2 | 85099F | JUMBO BAG STRAWBERRY | 0.550038 | 246 | 0.528552 | collaborative_filtering |
| 3 | 23203 | JUMBO BAG VINTAGE DOILY | 0.543899 | 308 | 0.526795 | collaborative_filtering |
| 4 | 23199 | JUMBO BAG APPLES | 0.534902 | 250 | 0.514328 | collaborative_filtering |
| 5 | 85099C | JUMBO  BAG BAROQUE BLACK WHITE | 0.510429 | 225 | 0.488708 | collaborative_filtering |

### REGENCY CAKESTAND 3 TIER [22423]

| rank | stock_code | product_name | cosine_similarity | shared_customers | ranking_score | source |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 22699 | ROSES REGENCY TEACUP AND SAUCER | 0.525832 | 321 | 0.509946 | collaborative_filtering |
| 2 | 22697 | GREEN REGENCY TEACUP AND SAUCER | 0.508643 | 297 | 0.492075 | collaborative_filtering |
| 3 | 22698 | PINK REGENCY TEACUP AND SAUCER | 0.488558 | 259 | 0.470396 | collaborative_filtering |
| 4 | 23245 | SET OF 3 REGENCY CAKE TINS | 0.466775 | 301 | 0.451766 | collaborative_filtering |
| 5 | 23173 | REGENCY TEAPOT ROSES | 0.453547 | 212 | 0.433117 | collaborative_filtering |

### WORLD WAR 2 GLIDERS ASSTD DESIGNS [84077]

| rank | stock_code | product_name | cosine_similarity | shared_customers | ranking_score | source |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 21790 | VINTAGE SNAP CARDS | 0.298972 | 111 | 0.274264 | collaborative_filtering |
| 2 | 21915 | RED  HARMONICA IN BOX | 0.296340 | 97 | 0.268644 | collaborative_filtering |
| 3 | 21889 | WOODEN BOX OF DOMINOES | 0.273996 | 88 | 0.246037 | collaborative_filtering |
| 4 | 21914 | BLUE HARMONICA IN BOX | 0.274062 | 84 | 0.244907 | collaborative_filtering |
| 5 | 22489 | PACK OF 12 TRADITIONAL CRAYONS | 0.258545 | 69 | 0.225818 | collaborative_filtering |

### POPCORN HOLDER [22197]

| rank | stock_code | product_name | cosine_similarity | shared_customers | ranking_score | source |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 22198 | LARGE POPCORN HOLDER | 0.313590 | 41 | 0.252102 | collaborative_filtering |
| 2 | 21080 | SET/20 RED RETROSPOT PAPER NAPKINS | 0.268662 | 112 | 0.246641 | collaborative_filtering |
| 3 | 21212 | PACK OF 72 RETROSPOT CAKE CASES | 0.259651 | 132 | 0.241366 | collaborative_filtering |
| 4 | 22086 | PAPER CHAIN KIT 50'S CHRISTMAS | 0.256261 | 128 | 0.237691 | collaborative_filtering |
| 5 | 22629 | SPACEBOY LUNCH BOX | 0.259659 | 94 | 0.234691 | collaborative_filtering |

## Artifacts, caching, privacy and reproduction
Six files under models/recommendation/: product_catalog.csv (all catalog rows with eligibility), product_aliases.json, product_index.json (eligible codes only), product_neighbors.npz, recommendation_config.json and recommendation_metadata.json. Deployment artifacts contain no customer identifiers or interaction matrix. The neighbor arrays store indices, raw cosine, support and ranking scores for up to 20 distinct code identities per item. Padding is index −1 with zero evidence. No pickle is required.

Loading verifies file checksums, versions, forward/reverse indexes, catalog/alias alignment, shapes, bounds, self/duplicate exclusion, support/score consistency and binary cosine count alignment. Cached loads key on resolved path plus each file's inode, size, nanosecond mtime and ctime. Warm queries stat six files without rereading contents. Replacement or content changes refresh the cache even when mtime is preserved. Checksums protect consistency, not authentication against replacement of all artifacts. Treat returned internal bundles as read-only.

Evaluation checkpoints include source/implementation hashes, dependency versions and a result checksum. The completed report cache additionally verifies artifact metadata and all eleven product-level CSV report checksums. Changed source/parameters/versions invalidate the appropriate stage. No customer query traces or matrices are persisted. Product-level CSV reports are allowed by Git; source/customer CSVs and model binary arrays stay ignored. Publishing is not performed.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m src.recommendation_workflow
python -m pytest -q
python -m pip check
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=shopper-spectrum \
  --ExecutePreprocessor.timeout=1200 notebooks/01_shopper_spectrum.ipynb
```

Default training validates/reuses completed results and regenerates visualizations. `--force` explicitly reruns the full chronological experiment and full-data artifact preparation; it is not needed for inference. Run from the existing project root; do not recreate .venv. Notebook Run All now uses the read-only Phase 6 helper, preserving the approved segmentation timestamp/model/mapping and validating every customer assignment.

## Actual performance and deployment size
Timings below measure one local x86_64 Python 3.12 run on the available M1 environment; they are descriptive, not hardware-independent benchmarks. Matrix time includes interaction aggregation and all three weighting representations. Neighbor preparation includes exact ranking for every catalog query. Load time includes checksum/structural validation. Warm time averages 100 calls across the five requested products.

| Operation | Seconds |
| --- | --- |
| catalog_construction | 3.069603 |
| interaction_matrix_construction_all_three | 1.533079 |
| offline_evaluation | 129.150694 |
| recommendation_preparation | 6.750477 |
| initial_artifact_loading | 0.237257 |
| average_warm_query_100_calls | 0.004447 |

| Artifact | Bytes |
| --- | --- |
| product_catalog.csv | 660539 |
| product_index.json | 117823 |
| recommendation_config.json | 501 |
| product_neighbors.npz | 997202 |
| recommendation_metadata.json | 13535 |
| product_aliases.json | 201116 |

## Full-catalog evidence coverage

| CatalogProducts | QueryCoverage | FiveSupportedRate | AverageSupportedAt5 | NoSupportedNeighbors | FewerThanFiveSupported |
| --- | --- | --- | --- | --- | --- |
| 3660 | 1.000000 | 0.998634 | 4.997268 | 0 | 5 |

Five of 3,660 products have fewer than five supported neighbors; every product has at least one. This is deployment-catalog evidence coverage, distinct from temporal test exposure/quality.

## Visualizations and inspection
Ten 300-DPI figures in reports/figures/recommendation/: purchasing-customer distribution; popularity; readable masked customer/Description matrix; 20-product cosine heatmap; sampled positive cosine distribution; support versus similarity; actual five recommendations; validation comparison; coverage; and held-out comparison.

The similarity heatmap uses the top eight jumbo bags and the first three example products with leading neighbors, deduplicated and filled deterministically to 20. Both axes are the same StockCode-identified products; colors remain [0,1]. The matrix sample selects 12 products and customers spread across positive purchase-activity ranks so zeros/ones are visible, masking identifiers. Similarity distribution/support scatter use 128 uniformly sampled query rows against all products (seed 42), then up to 10,000 positive nonself directed edges. This is a documented display sample, not a claim of uniformly sampling all possible unordered pairs. Static review sheets cover all charts; no browser or external service is required.

## Evidence-based business insights

### 1. Product identity

**Evidence:** 210 codes have multiple original names; 28 normalized names map to multiple codes. **Proposed action:** Use code-disambiguated search to reduce catalog confusion. **Limit:** Different codes are not proven interchangeable.

### 2. Service filtering

**Evidence:** 1544 service rows across 5 codes are excluded. **Proposed action:** Keep charges out of product discovery. **Limit:** Original gross-purchase/segmentation histories stay unchanged.

### 3. Sparse purchase history

**Evidence:** Matrix sparsity is 98.32%; 266,224 customer/product histories are observed. **Proposed action:** Use sparse storage and evidence-aware results. **Limit:** An unobserved item is not a disliked item.

### 4. Rare items

**Evidence:** 178 merchandise products have one purchasing customer. **Proposed action:** Flag weak histories and keep fallback labels explicit. **Limit:** Perfect cosine can rest on one customer.

### 5. Ranking selection

**Evidence:** Validation selected C_alpha10 from eight prespecified collaborative candidates. **Proposed action:** Favor supported overlap when proposing cross-sell pilots. **Limit:** The tested alpha grid is modest, not exhaustive.

### 6. Ranking quality

**Evidence:** Test NDCG@5 is 0.0895 versus popularity 0.0709. **Proposed action:** Pilot the ranked list and measure prospective outcomes. **Limit:** Offline next-invoice relevance is not causal uplift.

### 7. Relevant items per display

**Evidence:** Test Precision@5 is 8.09% versus popularity 6.79%. **Proposed action:** Measure usefulness of the five product positions. **Limit:** No calibrated purchase probabilities are produced.

### 8. Hit-rate trade-off

**Evidence:** Test Hit Rate@5 is 26.83%; popularity is 26.90%. **Proposed action:** Track several metrics before choosing deployment targets. **Limit:** The method does not improve every metric.

### 9. Catalog discovery

**Evidence:** Held-out catalog coverage is 33.19% versus popularity 0.17%. **Proposed action:** Consider broader product exposure in discovery experiments. **Limit:** Coverage does not establish sales or fairness.

### 10. New-customer exposure

**Evidence:** 18.78% of held-out merchandise customers lack historical purchases. **Proposed action:** Provide product-search/popularity entry points for new shoppers. **Limit:** Returning-customer evaluation excludes these cases.

### 11. Inventory hypotheses

**Evidence:** JUMBO BAG RED RETROSPOT has five supported product-to-product neighbors. **Proposed action:** Review co-purchased product availability and possible bundles. **Limit:** No stock status, substitution or bundle uplift is known.

### 12. Evidence coverage

**Evidence:** 99.86% of the full merchandise catalog receives five supported neighbors. **Proposed action:** Expose partial-result and fallback states clearly. **Limit:** Historical merchandise eligibility is not current inventory availability.

## Limits and future phase
Purchase overlap is not causal cross-sell benefit, semantic similarity, substitute compatibility, product quality or calibrated purchase likelihood. Popularity bias, gifting, seasonal assortment and wholesale baskets can influence relationships. New-customer cases are outside the returning-customer offline task. The single temporal split and lexical seed policy may not generalize; target baskets much larger than five help explain low recall. There is no current availability feed, return reconciliation, prospective experiment or native arm64 verification. Existing x86_64 dependencies are retained. See phase7_verification.md for actual completed checks and phase7_learning_notes.md for twenty interview answers.

Phase 8 can integrate the saved recommendation API and approved segmentation predictor into Streamlit after explicit approval. It is not implemented here.
