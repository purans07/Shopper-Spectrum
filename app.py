"""Local Shopper Spectrum entry point."""
import base64
import logging
from importlib import import_module
import streamlit as st
from ui.data_service import ROOT, load
from ui.components import navigate

assets = ROOT / "assets"
icon = lambda name: "data:image/svg+xml;base64," + base64.b64encode((assets/name).read_bytes()).decode()
st.set_page_config(page_title="Shopper Spectrum", page_icon=icon("favicon.svg"), layout="wide")
st.html(assets/"styles.css")
pages = [
    ("Dashboard","dashboard","dashboard"),
    ("Customer Segmentation","group","customer"),
    ("Product Recommendations","shopping_bag","products"),
    ("Business Analytics","monitoring","analytics"),
    ("Model Insights","hub","insights"),
    ("About Project","info","about"),
]
state = st.session_state
state.setdefault("page",0)
for key in ("days","orders","spend","query","choice","area","limit","market","term","months","model"):
    if key in state:
        state[key] = state[key]
with st.sidebar:
    st.html(f'<div class="brand"><img alt="" src="{icon("logo.svg")}">Shopper Spectrum</div>')
    st.caption("Customer Intelligence & Product Recommendations")
    st.divider()
    for i,(name,symbol,view) in enumerate(pages):
        st.button(name,icon=f":material/{symbol}:",width="stretch",key=f"nav{i}",
                  type="primary" if state.page==i else "tertiary",on_click=navigate,args=(i,))
    st.divider()
    try:
        meta=load("models/segmentation_metadata.json")
        st.caption(f"Segmentation v{meta['model_version']}  ·  RFM reference  {meta['rfm_reference_date']}")
    except Exception:
        st.caption("Local retail analysis")
try:
    import_module("ui.views."+pages[state.page][2]).render()
except Exception:
    logging.exception("Page rendering failed")
    st.error("This view could not load. Check the local reports and model files, then refresh.")
