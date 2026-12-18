# Phase 11.1 verification

## Root cause

The deployed public commit contained the Streamlit source but not the runtime reports and model artifacts referenced by `ui.data_service`, `segmentation_predictor`, and `recommendation_predictor`. This caused missing-file failures on dashboard, insights, segmentation, and recommendation pages.

## Repair

Added only reviewed public-safe runtime artifacts: the verified segmentation bundle, six-file recommendation bundle, aggregate report summaries, aggregate EDA/segment tables, and precomputed chart tables. Updated public runtime requirements to remove notebook, plotting-authoring, and test-only dependencies. Updated analytics and model-insights views to explain privacy-disabled customer-level visuals instead of loading unpublished customer rows.

## Excluded

The original and cleaned transaction datasets, `rfm_features.csv`, `customer_segments.csv`, every customer-ID audit table, private reports/documents, notebooks with embedded outputs, and private archives remain excluded. No source ZIP, report, presentation, or private deliverable was changed.

## Tests

- Streamlit `AppTest` startup: passed, 0 exceptions.
- All six page navigation states: passed, 0 exceptions.
- Segmentation inference using the reviewed joblib bundle: passed (`Regular` for the existing preset).
- Recommendation inference using the reviewed six-file bundle: passed (`85123A`, five recommendations).
- Repository-relative artifact paths: passed.
- Live Streamlit Cloud status: pending rebuild verification after the authorized GitHub update.
