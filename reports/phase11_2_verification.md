# Phase 11.2 verification

The seven requested runtime reports were compared byte-for-byte with the private project outputs and reviewed before publication:

- `reports/eda_summary.json`
- `reports/tables/eda/monthly_trends.csv`
- `reports/tables/eda/country_analysis.csv`
- `reports/tables/eda/product_performance.csv`
- `reports/tables/segmentation/segment_distribution.csv`
- `reports/tables/segmentation/segment_purchase_value.csv`
- `reports/tables/app/hours.csv`

Each file is aggregate-level only. The reports contain no customer IDs, invoice numbers, customer-level RFM rows, transaction-level rows, private personal information, credentials or academic documents. The product-performance table has one row per product code and aggregate measures; it is not a transaction export.

All seven files were already present in the public-safe repository at the reviewed private-project hashes. Phase 11.2 therefore adds no duplicate or regenerated data. It adds a Python 3.12 deployment hint and strengthens the missing-report fallback message to: “This aggregate chart is unavailable in the public deployment.”

The isolated public-file AppTest covered startup, all six navigation pages, segmentation, recommendation, dashboard metrics, analytics charts, downloads and invalid-input handling. No original or cleaned CSV was copied.
