# RFM feature engineering — Phase 4

## Methodology and feature contract

RFM converts purchase line items into one row per identifiable customer. The pipeline copies no unnecessary transaction frames, aggregates with pandas groupby, and never mutates its input. It validates the existing eight-column cleaned contract, rejects empty or invalid input, and requires each invoice to belong to one customer. Thirty invoices previously had multiple timestamps; Recency deliberately uses the latest customer line timestamp, normalized to a calendar date, rather than EDA's earliest invoice-time attribution.

- **Reference date:** latest InvoiceDate in the selected dataset, normalized to midnight. Actual date: **2023-12-09**. It is neither today's date nor latest date plus one. Fixed dataset dates make reruns reproducible.
- **Recency:** `(reference.normalize() − customer_latest_purchase.normalize()).days`. The previous evening to the next midday is one calendar day, even when less than 24 hours elapsed. Zero is valid. Lower raw Recency means more recent activity; a hypothetical high desirability score would have the opposite direction. No scores are calculated. The official brief's high-R high-value wording must not be interpreted as high raw elapsed days being recent.
- **Frequency:** distinct InvoiceNo per customer, not rows, units, products or purchase dates. Several invoices on the same day count separately; many lines within one invoice count once.
- **Monetary:** sum of `Quantity × UnitPrice` for every approved retained line. Preserve decimals without per-line rounding. It includes duplicates, positive extremes and valid service/manual entries. It measures gross positive purchases, not net revenue or profit; currency remains unspecified.

Output columns are exactly CustomerID (nullable string), Recency (int64), Frequency (int64), Monetary (float64). Customer IDs remain strings, including any leading zeros. Rows sort lexically by CustomerID; this is a deterministic identifier order, not a business ranking. Future numerical model feature order is **Recency, Frequency, Monetary**. CustomerID must be excluded from distance calculations.

The main functions validate input, create raw features, calculate descriptive statistics and groups, flag IQR outliers, compare sensitivity scenarios and save/reload with explicit dtypes and round-trip floats. Dataset-specific validation against earlier reports is separate from the generic feature calculations. Unit/integration tests contain the independently supplied benchmark constants; feature functions do not hardcode results.

SD and variance use sample denominators (ddof=1). Skewness describes asymmetric tails; excess kurtosis describes tail extremity relative to a normal distribution's zero benchmark. Percentiles locate ordered values, and IQR = Q3−Q1 describes the middle half. Pearson measures linear association, while Spearman measures monotonic rank association. Correlation does not establish causality or justify dropping a feature automatically.

IQR bounds are Q1−1.5×IQR and Q3+1.5×IQR. Flags identify unusual customers, not erroneous purchases or customer segments. The union count avoids counting one customer repeatedly across features. Representative examples are exported for every flagged feature. No customers are capped or removed.

Sensitivity uses a **fixed primary reference date** for A (approved data), B (exclude only invoices 581483 and 541431), and C (remove exact eight-field duplicates). Customers without any retained purchase are absent/ineligible, not filled with artificial zeros. Changed/lost customers and before/after features are exported; these alternatives are not corrected net revenue. Scenario A alone is the saved feature dataset.

Manual verification uses independent Python calendar-date subtraction, a set of original invoice IDs and `math.fsum` over actual cleaned source lines for six customers. It does not reuse the feature groupby output as its expected answer. Source-line counts and expected/actual values are in the trace table. For 12346 and 16446, gross amounts include purchases with possible corresponding cancellations identified in earlier phases; this is not proof of realized spend.

## First ten actual customers

| index | CustomerID | Recency | Frequency | Monetary |
| --- | --- | --- | --- | --- |
| 0 | 12346 | 325 | 1 | 77,183.600000 |
| 1 | 12347 | 2 | 7 | 4,310.000000 |
| 2 | 12348 | 75 | 4 | 1,797.240000 |
| 3 | 12349 | 18 | 1 | 1,757.550000 |
| 4 | 12350 | 310 | 1 | 334.400000 |
| 5 | 12352 | 36 | 8 | 2,506.040000 |
| 6 | 12353 | 204 | 1 | 89.000000 |
| 7 | 12354 | 232 | 1 | 1,079.400000 |
| 8 | 12355 | 214 | 1 | 459.400000 |
| 9 | 12356 | 22 | 3 | 2,811.430000 |

## Complete descriptive statistics

| index | Recency | Frequency | Monetary |
| --- | --- | --- | --- |
| count | 4,338.000000 | 4,338.000000 | 4,338.000000 |
| mean | 92.059474 | 4.272015 | 2,054.266460 |
| std | 100.012264 | 7.697998 | 8,989.230441 |
| min | 0.000000 | 1.000000 | 3.750000 |
| 1% | 1.000000 | 1.000000 | 52.200000 |
| 5% | 2.000000 | 1.000000 | 112.309500 |
| 25% | 17.000000 | 1.000000 | 307.415000 |
| 50% | 50.000000 | 2.000000 | 674.485000 |
| 75% | 141.750000 | 5.000000 | 1,661.740000 |
| 90% | 262.300000 | 9.000000 | 3,646.531000 |
| 95% | 311.000000 | 13.000000 | 5,841.843000 |
| 99% | 368.630000 | 30.000000 | 19,880.995700 |
| max | 373.000000 | 209.000000 | 280,206.020000 |
| variance | 10,002.452999 | 59.259171 | 80,806,263.927490 |
| median | 50.000000 | 2.000000 | 674.485000 |
| IQR | 124.750000 | 4.000000 | 1,354.325000 |
| skewness | 1.245826 | 12.067031 | 19.324953 |
| excess_kurtosis | 0.430432 | 249.058123 | 478.048121 |
| sum | 399,354.000000 | 18,532.000000 | 8,911,407.904000 |

## Independent manual checks

| index | CustomerID | Example | LatestPurchaseDate | ReferenceDate | SourceLines | DistinctInvoices | ExpectedRecency | ExpectedFrequency | ExpectedMonetary | ActualRecency | ActualFrequency | ActualMonetary | Verified |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 12346 | one purchase; cancellation-context case | 2023-01-18 | 2023-12-09 | 1 | 1 | 325 | 1 | 77,183.600000 | 325.000000 | 1.000000 | 77,183.600000 | True |
| 1 | 12748 | many purchases | 2023-12-09 | 2023-12-09 | 4595 | 209 | 0 | 209 | 33,719.730000 | 0.000000 | 209.000000 | 33,719.730000 | True |
| 2 | 12423 | zero recency | 2023-12-09 | 2023-12-09 | 125 | 8 | 0 | 8 | 1,859.310000 | 0.000000 | 8.000000 | 1,859.310000 | True |
| 3 | 14646 | high monetary | 2023-12-08 | 2023-12-09 | 2076 | 73 | 1 | 73 | 280,206.020000 | 1.000000 | 73.000000 | 280,206.020000 | True |
| 4 | 12791 | long inactivity | 2022-12-01 | 2023-12-09 | 2 | 1 | 373 | 1 | 192.600000 | 373.000000 | 1.000000 | 192.600000 | True |
| 5 | 16446 | ; cancellation-context case | 2023-12-09 | 2023-12-09 | 3 | 2 | 0 | 2 | 168,472.500000 | 0.000000 | 2.000000 | 168,472.500000 | True |

## Frequency groups

| DistinctInvoices | Customers | Percentage |
| --- | --- | --- |
| 1 | 1493 | 34.416782 |
| 2 | 835 | 19.248502 |
| 3–5 | 1138 | 26.233287 |
| 6–10 | 535 | 12.332872 |
| >10 | 337 | 7.768557 |

## Recency intervals

| RecencyDays | Customers | Percentage |
| --- | --- | --- |
| 0–30 | 1667 | 38.427847 |
| 31–60 | 743 | 17.127709 |
| 61–90 | 479 | 11.041955 |
| 91–180 | 591 | 13.623790 |
| 181–365 | 794 | 18.303366 |
| >365 | 64 | 1.475334 |

## Pearson correlations

| index | Recency | Frequency | Monetary |
| --- | --- | --- | --- |
| Recency | 1.000000 | -0.260783 | -0.122241 |
| Frequency | -0.260783 | 1.000000 | 0.553650 |
| Monetary | -0.122241 | 0.553650 | 1.000000 |

## Spearman correlations

| index | Recency | Frequency | Monetary |
| --- | --- | --- | --- |
| Recency | 1.000000 | -0.563001 | -0.482979 |
| Frequency | -0.563001 | 1.000000 | 0.807484 |
| Monetary | -0.482979 | 0.807484 | 1.000000 |

## IQR bounds and counts

| index | Q1 | Q3 | IQR | LowerBound | UpperBound | FlaggedCustomers | FlaggedPercentage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Recency | 17.000000 | 141.750000 | 124.750000 | -170.125000 | 328.875000 | 155.000000 | 3.573075 |
| Frequency | 1.000000 | 5.000000 | 4.000000 | -5.000000 | 11.000000 | 285.000000 | 6.569848 |
| Monetary | 307.415000 | 1,661.740000 | 1,354.325000 | -1,724.072500 | 3,693.227500 | 427.000000 | 9.843246 |

## Sensitivity summary

| index | Customers | DistinctInvoices | TotalMonetary | MeanRecency | MedianRecency | MeanFrequency | MedianFrequency | MeanMonetary | MedianMonetary | MaxMonetary | AffectedCustomers | LostHistoryCustomers | ReferenceDate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A Primary | 4338 | 18532 | 8,911,407.904000 | 92.059474 | 50.000000 | 4.272015 | 2.000000 | 2,054.266460 | 674.485000 | 280,206.020000 | 0 | 0 | 2023-12-09 |
| B Exclude extreme invoices | 4337 | 18530 | 8,665,754.704000 | 92.053032 | 50.000000 | 4.272539 | 2.000000 | 1,998.098848 | 673.260000 | 280,206.020000 | 2 | 1 | 2023-12-09 |
| C Exact deduplication | 4338 | 18532 | 8,887,208.894000 | 92.059474 | 50.000000 | 4.272015 | 2.000000 | 2,048.688081 | 668.570000 | 280,206.020000 | 951 | 0 | 2023-12-09 |

## Interpretation and business observations

1. All 4,338 customers have valid raw RFM features; Monetary reconciles to 8,911,407.904 Gross Purchase Value and Frequency to 18,532 invoices.

2. Median Recency is 50 days, versus mean 92.06; the longer-inactive tail raises the mean, not proof of churn.

3. 35 customers purchased on the reference day; these zeros must be preserved rather than replaced.

4. 1,493 customers (34.42%) have one invoice; this motivates later retention investigation but assigns no segments.

5. 337 customers have more than ten invoices. The maximum is 209; lines must not be mistaken for purchases.

6. 1,667 customers (38.43%) purchased in the last 30 calendar days; the window is relative to the dataset endpoint.

7. 64 customers exceed 365 days of Recency; coverage is a finite observation window, not a complete customer lifetime.

8. Monetary mean 2,054.27 exceeds median 674.485; gross spending is highly right-skewed and should not be represented by the mean alone.

9. Frequency–Monetary correlation is Pearson 0.554, Spearman 0.807; the stronger rank association warrants comparing transformations later, not a causal claim.

10. 628 unique customers (14.48%) are IQR-flagged in at least one feature; legitimate wholesale or high-spend activity is possible and none is removed.

11. Removing the two extreme invoices changes two customers and makes 12346 ineligible. Customer 16446 changes from (R=0,F=2,M=168472.50) to (R=205,F=1,M=2.90). The approved primary features remain unchanged.

12. Exact deduplication changes Monetary for 951 customers, with no change in their Recency/Frequency and no lost customers. Duplicate uncertainty matters to spending even when invoice counts remain stable.

## Machine learning readiness

The dataset passes schema, uniqueness, positivity, finite-value, date, Monetary and Frequency checks. No feature is constant: unique counts are 304 for Recency, 59 for Frequency and 4253 for Monetary. Frequency's mode is 1, covering 34.42% of customers; it is discrete and repeated but not near-constant in this dataset. There are 35 valid zero Recency values.

This is ready for **evaluation of preprocessing**, not a claim that raw Euclidean distances are ready for clustering. Monetary ranges to 280,206.02 with SD about 8,989, compared with Recency SD about 100 and Frequency SD about 7.70. Raw Monetary can dominate squared Euclidean distances by numerical scale. Frequency and Monetary also have long tails, and their rank relationship is stronger than their linear relationship.

In Phase 5, compare untransformed versus appropriately transformed features, then compare StandardScaler (mean/SD) with RobustScaler (median/IQR). Robust scaling does not remove outliers; standard scaling alone does not remove skewness. Consider log1p especially for Frequency/Monetary and assess Recency empirically; log1p(x)=log(1+x) accommodates Recency=0. Compare all three features without silently deleting correlated features. Track outlier and cancellation-policy sensitivity before choosing a pipeline. **No transformation, scaler fitting, PCA, scoring or model training is performed here.**

## Saved artifacts and reproduction

The primary four-column CSV is `data/processed/rfm_features.csv`, UTF-8 without an index. `load_rfm_features()` restores exact identifier/int64/float64 types. The saver reloads and compares every value with exact equality. `reports/rfm_metadata.json` records the reference date, definitions, feature order/dtypes, policies, customer count, input/output paths and SHA-256 hashes. There is no fitted preprocessing artifact yet.

```bash
source .venv/bin/activate
python -m src.rfm
python -m pytest -q
python -m pip check
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=shopper-spectrum --ExecutePreprocessor.timeout=600 notebooks/01_shopper_spectrum.ipynb
```

```python
from src.rfm import load_rfm_features
rfm = load_rfm_features()
```

Seven required statistical CSV reports plus three diagnostic tables and ten 300-DPI charts are exported under `reports/tables/rfm/` and `reports/figures/rfm/`. Customer-level features, traces and change tables remain local through Git exclusions. Aggregate statistical tables may be reviewed in Git.

## Chart interpretation
01 shows raw Recency mean/median; 02 shows every discrete Frequency with an explicitly labelled 1–10 zoom; 03 retains the complete Monetary range in linear and logarithmic views; 04 uses separate-unit box plots including fliers; 05 compares Pearson/Spearman heatmaps at fixed −1 to +1 scales; 06–08 show all customer scatter points with transparency and no cluster colors; 09–10 show descriptive intervals, not segments.

## Limitations and phase boundary
Spending includes unreconciled returns/cancellations, duplicates, outliers and service/manual entries. It is gross positive purchase value, not net revenue, profit or an assumed currency. Customer histories are limited by missing-ID exclusions and the observation window. IQR flags and correlation do not establish errors, causality or optimal segments. Only the alternative scenario's eligibility changes; the approved policy is preserved. Native arm64 execution is unverified; the existing working environment is reused. Phase 5 requires explicit approval.


## Relationship interpretation

Recency–Frequency Pearson −0.261 is a modest negative linear association, while Spearman −0.563 is more negative: more frequent customers tend to have more recent purchases in rank terms. Recency–Monetary Pearson −0.122 is weak, compared with Spearman −0.483; long tails and nonlinearity mean a linear summary alone is incomplete. Frequency–Monetary Pearson +0.554 and Spearman +0.807 indicate positive association, stronger in ranks. These are observational relationships, not causal effects or reasons to delete features automatically. Extreme observations affect Pearson's covariance/SD calculations; the sensitivity audits expose changes without claiming every difference is solely caused by statistical outliers.


## Concrete source-line checks for the cancellation-context cases

Customer 12346: invoice 541431 on 2023-01-18 contains 74,215 × 1.04 = 77,183.60. The calendar difference to 2023-12-09 is 325 days; there is one distinct retained invoice.

Customer 16446: invoice 553573 on 2023-05-18 contains 1 × 1.65 + 1 × 1.25 = 2.90; invoice 581483 on 2023-12-09 contains 80,995 × 2.08 = 168,469.60. Total = 168,472.50 over two distinct invoices, with Recency 0. Excluding 581483 in Scenario B leaves only 2.90 on 2023-05-18, giving Recency 205. Both large invoices have cancellation-context candidates previously documented; the approved primary does not net them.
