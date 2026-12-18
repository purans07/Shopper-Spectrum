# Data cleaning and preprocessing — Phase 2

## Objective and scope
Preprocessing prepares consistent, validated data for future analysis. This phase implements the official document's customer-ID, cancellation, quantity and price filters. It adds auditable type standardization, duplicate/description/outlier investigation, tests and a reloadable CSV. It does not implement EDA, RFM, scaling, clustering, recommendations or an application. The existing environment, loader, Phase 1 notebook sections and original files are preserved.

The selected dataset is **gross positive purchase line items with exact duplicates retained**, not net revenue. Positive service, postage and manual lines are still included; they have not been assumed to be merchandise.

## Reusable functions and error policy
`src/data_preprocessing.py` accepts a DataFrame and returns `(cleaned_frame, audit_dictionary)`. It copies the input once for standardization and filters in a fixed order; it does not retain a full DataFrame at every stage. The returned rows keep original relative order and have a fresh RangeIndex. Counts are deterministic for the same input and policy.

Unexpected missing/blank invoice or product IDs, missing required columns, extra/duplicate columns, malformed dates, fractional/out-of-range quantities, missing/non-numeric/non-finite numeric values and boolean numeric inputs raise `DataValidationError`. Its `issues` attribute reports counts and examples where applicable. Validation happens before filtering, so a malformed value on a later-excluded row cannot disappear silently. No such conversion errors occurred in the actual supplied dataset. Extra fields are rejected rather than silently discarded. Expected missing/blank customers are handled by the first removal rule.

Helper filters expect standardized input. The main pipeline validates first; use `clean_retail_data()` for a complete workflow. `validate_cleaned_data()` checks the final contract. `analyze_duplicates()`, `investigate_descriptions()` and `analyze_outliers()` provide read-only audit results; `save_cleaned_data()` and `load_cleaned_data()` implement the output contract.

## Type decisions and measured changes

| Column | Before | After |
| --- | --- | --- |
| InvoiceNo | string | string |
| StockCode | string | string |
| Description | object | string |
| Quantity | int64 | int64 |
| InvoiceDate | object | datetime64[ns] |
| UnitPrice | float64 | float64 |
| CustomerID | string | string |
| Country | object | string |

- InvoiceNo and StockCode remain strings. Leading zeros, letters and cancellation prefixes are preserved; surrounding whitespace is stripped, not internal text or case.
- CustomerID uses pandas nullable strings: integral suffixes like `17850.0` become `17850`; `001.00` becomes `001`. Alphanumeric/nonintegral identifiers are not numerically coerced. Real nulls and blanks stay missing, never invented strings such as `nan`. Literal nonblank strings are preserved.
- Description and Country become nullable strings with surrounding whitespace stripped. Internal wording, capitalization and punctuation remain intact. On the raw file, **113,452 descriptions** had surrounding whitespace removed, and **406,829 customer IDs** were normalized. No InvoiceNo, StockCode or Country whitespace changes were needed.
- Quantities must be finite integral values within signed int64 range. Textual quantities are checked using Decimal so float rounding cannot conceal a fractional string before integer conversion.
- UnitPrice is finite float64; nonpositive values are converted without being hidden and are removed only at their specified filter.
- InvoiceDate is timezone-naive datetime64[ns], parsed with `%Y-%m-%d %H:%M:%S`. All **541,909** raw dates parsed successfully. Standardization removed **0** rows. Dtype changes affect the full column, not a row-removal count.

## Sequential mandatory cleaning

| Operation | Before | Removed | Remaining | % of step input | Cumulative removed |
| --- | ---: | ---: | ---: | ---: | ---: |
| remove_missing_customer_ids | 541,909 | 135,080 | 406,829 | 24.926694% | 135,080 |
| remove_cancelled_invoices | 406,829 | 8,905 | 397,924 | 2.188880% | 143,985 |
| remove_invalid_quantities | 397,924 | 0 | 397,924 | 0.000000% | 143,985 |
| remove_invalid_prices | 397,924 | 40 | 397,884 | 0.010052% | 144,025 |

Each percentage divides removals by rows entering that step. Flags can overlap, but removals cannot: a row is counted only when first removed. Missing customer IDs prevent a reliable customer history; cancellation rows are not positive purchases; quantities/prices must be positive under the official rules.

The zero quantity-filter removals are expected: the raw file's negative quantities were already excluded with missing-customer/cancelled rows. The final price step removes **40** rows. All independently supplied validation references match; the pipeline does not hardcode any of these values.

**541,909 = 144,025 mandatory removals + 0 selected optional removals + 397,884 selected rows.**

## Before and after comparison

| Metric | Raw | Selected cleaned |
| --- | ---: | ---: |
| Rows | 541,909 | 397,884 |
| Columns | 8 | 8 |
| Known customers | 4,372 | 4,338 |
| Distinct invoices | 25,900 | 18,532 |
| StockCodes | 4,070 | 3,665 |
| Countries | 38 | 37 |
| Missing descriptions | 1,454 | 0 |
| Blank descriptions after trimming | 0 | 0 |
| Exact duplicates beyond first | 5,268 | 5,192 |

Raw invoice totals include cancellations; cleaned invoice totals reflect the selected positive-purchase rules. Customer counts exclude actual missing IDs. Original and standardized raw exact duplicate counts are both **5,268**, so standardization did not change that baseline in this dataset.

## Duplicate investigation and decision
All eight standardized original columns define an exact duplicate. After mandatory cleaning:

- **5,192** duplicate rows occur beyond first occurrences.
- **10,001** rows belong to exact duplicate groups when all members are counted.
- **9,114** invoice/product groups repeat; **4,677** have differing quantities or prices. These are not equivalent to exact duplicates.
- Representative exact duplicate and differing-line examples appear in the executed notebook and JSON audit.

| Outcome | Rows | Positive purchase value | Customers | Invoices |
| --- | ---: | ---: | ---: | ---: |
| Retain exact duplicates (selected) | 397,884 | 8,911,407.904 | 4,338 | 18,532 |
| Remove exact duplicates (optional) | 392,692 | 8,887,208.894 | 4,338 | 18,532 |
| Reduction | 5,192 | 24,199.010 | 0 | 0 |

No currency is asserted because the supplied project document does not specify one. Values retain three decimal places because the source includes three-decimal prices.

**Decision: retain exact duplicates by default.** Repeated lines could represent legitimate purchases; no line-level identifier or external reconciliation proves accidental duplication. The official project does not mandate their removal. Never drop records based only on InvoiceNo + StockCode. Optional exact removal is supported by `clean_retail_data(raw, remove_exact_duplicates=True)` and is tested against the real CSV; it does not become the official dataset automatically.

## Missing descriptions
Mandatory cleaning leaves **0 missing and 0 blank descriptions**. No additional description-based rows are removed, and no names are imputed. **210 StockCodes** still map to multiple descriptions after trimming. Future recommendation preparation must review product identity and service/adjustment names; no mapping decision is imposed here. For other inputs, missing-description purchases are preserved and the audit counts whether a StockCode has zero, one or multiple candidate names.

## Outlier investigation and decision

The audit calculates mean, standard deviation and 1%, 5%, 25%, 50%, 75%, 95%, 99%, 99.9% percentiles. Selected percentiles:

| Metric | Min | Median | 95% | 99% | 99.9% | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quantity | 1.000 | 6.000 | 36.000 | 120.000 | 504.0000 | 80,995.000 |
| UnitPrice | 0.001 | 1.950 | 8.500 | 14.950 | 41.8904 | 8,142.750 |
| LineValue | 0.001 | 11.800 | 67.500 | 202.500 | 876.0000 | 168,469.600 |

| IQR diagnostic | Lower fence | Upper fence | Flagged rows |
| --- | ---: | ---: | ---: |
| Quantity | -13.00 | 27.00 | 25,647 |
| UnitPrice | -2.50 | 7.50 | 34,356 |
| LineValue | -18.00 | 42.48 | 31,241 |

IQR flags overlap across metrics. They are review indicators, not removal totals. Largest records are displayed in the notebook. **No values are capped, replaced or removed due to outliers.** Large purchases may be legitimate wholesale orders.

Original-data return investigation finds:

- Invoice **581483**: 80,995 units at 2.08; candidate **C581484** has −80,995 units for the same customer/item/price, twelve minutes later.
- Invoice **541431**: 74,215 units at 1.04; candidate **C541433** has −74,215 units for the same customer/item/price, sixteen minutes later.
- Invoice **556444**: 60 units × 649.50 = 38,970.00. It has no exact item/quantity candidate, but customer 15098 has a Manual-code cancellation **C556445** for −38,970.00 three minutes later. Equal opposite value is useful context, not a proven link.

Candidate searches cover the largest five rows per metric (12 distinct purchase rows here). A same-customer/item/price/opposite-quantity match at a later or equal timestamp is not a guaranteed unique link. Different codes, partial returns, multiple identical purchases, changed prices and unmatched records require fuller reconciliation. No netting is done.

## Validation and idempotency
The selected data has all eight fields; nonblank string identifiers; no C-prefixed invoices; finite positive integral quantities; finite positive prices; and valid datetime values. It has no missing customers or descriptions. Idempotency is verified by running the same pipeline on the cleaned DataFrame and comparing all values/types: **zero further rows are removed**. The optional duplicate policy is checked separately. Raw DataFrame fingerprints and both original file hashes remain unchanged.

## Saved dataset and reload contract
Selected output: `data/processed/online_retail_cleaned.csv` (**397,884 rows × 8 columns**), UTF-8, no index, timestamp format `%Y-%m-%d %H:%M:%S`. The existing `.gitignore` excludes processed data and CSV files. No alternate cleaned CSV is created.

```python
from src.data_preprocessing import load_cleaned_data
cleaned = load_cleaned_data()
```

The reload helper explicitly restores identifier/string columns, int64 Quantity, float64 UnitPrice and datetime64[ns] InvoiceDate, using round-trip float parsing. It disables default NA text-token inference so valid literal strings such as `NA` survive. Empty Description/Country fields reload as missing (CSV cannot distinguish the two here); the supplied selected dataset has neither empty descriptions nor empty countries, so the verified saved DataFrame is exactly equal in every field and dtype. Subsecond timestamps are rejected before saving rather than truncated to seconds. Protected source paths cannot be output targets.

The saver reloads and checks all **397,884 rows**, not just their count. The audit records the saved CSV hash and formatting contract.

## Reproduce on macOS using the existing environment
Run from this project directory; do not recreate `.venv` or replace its interpreter.

```bash
source .venv/bin/activate
python -m src.data_preprocessing
python -m pytest -q
python -m pip check
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=shopper-spectrum \
  --ExecutePreprocessor.timeout=180 \
  notebooks/01_shopper_spectrum.ipynb
```

For an optional policy audit only:

```bash
python -m src.data_preprocessing --remove-exact-duplicates
```

The optional CLI run writes `reports/cleaning_summary_optional_deduplicated.json` only; it does not overwrite the official selected CSV or the default audit. The default command regenerates the selected CSV and `reports/cleaning_summary.json`. Re-running uses the raw input each time, not an already modified source file.

## Limitations and next phase boundary
Positive purchases are gross, not net revenue or return-adjusted spend. Exact duplicates, outliers and positive service/manual records remain intentionally. Multiple product descriptions need later product-identity decisions. Binary floating point is used for analysis; currency is unspecified and no accounting-grade monetary rounding policy is imposed. Missing customers are excluded, so conclusions will apply to identifiable customers, not all original activity. Native arm64 execution remains unverified, but the existing Python 3.12 x86_64 environment is reused successfully.

Phase 3 will begin EDA only after explicit approval. This phase has no country rankings, product rankings, time-trend charts, customer RFM features, model training, recommendation matrices or Streamlit implementation.
