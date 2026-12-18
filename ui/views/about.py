import streamlit as st
from ui.components import heading,panel
from ui.data_service import report


def render():
    heading("About Project","Shopper Spectrum · Customer Intelligence & Product Recommendations")
    k=report("eda")["kpis"]
    panel("Retail decisions","Which customers have become inactive? Which products share buyers? This internship project uses purchase history to guide retention and cross-selling experiments.")
    for title,body in [
        ("Dataset and preparation",f"{k['DateStart']} to {k['DateEnd']} · {k['Countries']} countries. Each row records an invoice line. Missing customer IDs, cancellations and nonpositive quantities or prices are excluded. Positive duplicates remain. Gross spending includes purchases that may later have been returned."),
        ("Customer profiles","Days since last purchase, distinct invoices and total gross spend form RFM. Pipeline E standardizes these features after logging frequency and spend. K-Means groups four historical profiles. Inactivity alone cannot confirm churn."),
        ("Product discovery","StockCodes keep products distinct even when names overlap. Binary purchase vectors and support-adjusted cosine rank merchandise. Charges are excluded. Shared buyers cannot establish compatibility or current stock."),
        ("Architecture and reproduction","Python and pandas prepare aggregate reports. Scikit-learn and SciPy supply the saved pipeline and sparse recommendation results. Streamlit calls local prediction modules and Plotly renders charts. With the original artifacts and locked packages available, run python -m streamlit run app.py from the project root. See docs/streamlit_application.md for details.")]:
        with st.expander(title):
            st.write(body)
