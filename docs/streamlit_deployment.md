# Streamlit deployment

The public app is read-only at inference time. It loads the reviewed segmentation bundle, recommendation bundle, aggregate report tables, and static assets from repository-relative paths. It never fits a model or writes artifacts during a page request.

`requirements.txt` is production-only: pandas, NumPy, Plotly, scikit-learn, SciPy, joblib, threadpoolctl, and Streamlit. Notebook, plotting-authoring, and test-only packages remain outside the cloud runtime.

Included artifacts are model parameters, product-level catalog/recommendation statistics, aggregate EDA tables, aggregate segment profiles, and precomputed chart tables. The original transaction CSV, cleaned transaction CSV, customer-level RFM/segment exports, customer-ID audit tables, notebooks with embedded outputs, reports, academic documents, and private archives are excluded.

Because customer-level rows are not published, the customer-level 3D model-insights plot and individual-spend distribution are intentionally unavailable in the public deployment. The app displays an explanatory privacy notice and continues to provide aggregate segment profiles and invoice-value analytics.

Run from this directory with `python -m streamlit run app.py`. Phase 11.1 verification covered Streamlit AppTest startup and all six pages, direct segmentation inference, direct recommendation inference, and repository-relative artifact loading. Deployment must be verified again after Streamlit Cloud finishes rebuilding the pushed commit.
