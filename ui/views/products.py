import logging
import streamlit as st
from ui.components import heading,panel
from ui.data_service import report
from src.recommendation_predictor import (load_recommendation_artifacts, recommend_products,
    recommend_products_by_stock_code,search_product_names,get_product_details)


def change(query="",explore=False):
    invalidate()
    st.session_state.update(query=query,choice=None,show_products=explore)


def invalidate():
    st.session_state.pop("suggestions",None)
    st.session_state.pop("suggestion_key",None)
    st.session_state.choice=None
    st.session_state.show_products=False


def render():
    heading("Product Recommendations","Discover related products using historical customer purchasing patterns.")
    s=st.session_state
    try:
        bundle=load_recommendation_artifacts()
    except Exception:
        logging.exception("Recommendation bundle unavailable")
        st.error("Restore all six matching files in models/recommendation, then refresh.")
        return
    if "query" not in s:
        change()
    with st.container(border=True):
        q=st.text_input("Product name or StockCode",placeholder="Try a product name or 85099B",key="query",on_change=invalidate)
        options=[]
        if len(q) > 256:
            st.warning("Use a shorter product name or enter a StockCode (maximum 256 characters).")
            st.button("Clear Search",on_click=change)
            return
        with st.container(horizontal=True):
            if st.button("Get Recommendations",type="primary",icon=":material/search:"):
                s.show_products=True
            st.button("Clear Search",on_click=change)
        if q.strip() and not s.show_products:
            # Only cache the current suggestions in this browser session.
            signature=(q,bundle["metadata"]["artifact_sha256"]["product_catalog.csv"])
            if s.get("suggestion_key") != signature:
                s.suggestions=search_product_names(q)
                s.suggestion_key=signature
            options=s.suggestions
        if options:
            st.caption("Select a suggestion or search the text as entered.")
            for opt in options[:5]:
                st.button(opt["display_label"],key="s"+opt["stock_code"],on_click=change,args=(opt["stock_code"],True))
    if not s.show_products:
        st.markdown("**Try a popular product**")
        try:
            examples=report("recommendation")["examples"]
        except (OSError,ValueError,KeyError,TypeError):
            st.caption("Examples unavailable. Search the saved catalog above.")
            return
        for e in examples:
            st.button(e["query"],on_click=change,args=(e["query"],),icon=":material/shopping_bag:")
        return
    with st.spinner("Looking up purchase history…"):
        r=recommend_products(q)
    if r["status"] in ("ambiguous_product","product_not_found"):
        st.info(r["warnings"][0])
        labels={v["stock_code"]:v["display_label"] for v in r["suggestions"]}
        if not labels:
            return
        choice=st.selectbox("Select a product",list(labels),index=None,format_func=labels.get,key="choice")
        if not choice:
            return
        r=recommend_products_by_stock_code(choice)
    if r["status"]=="model_unavailable":
        st.error("Recommendation files changed. Refresh after restoring a matching set.")
        return
    for warning in r["warnings"]:
        st.warning(warning)
    if r["status"] not in ("success","partial_results","insufficient_data"):
        return
    code=r["matched_product"]["stock_code"]
    d=get_product_details(code)
    panel(d["product_name"],f"{code}  ·  {d['purchasing_customers']:,} customers  ·  {d['purchase_invoices']:,} invoices")
    for group,title in [("recommendations","Shared purchase history"),("fallback_recommendations","Popularity fallback · limited shared purchases")]:
        if r[group]:
            st.subheader(title)
        for row in r[group]:
            with st.container(border=True):
                st.write(f"**{row['rank']}  ·  {row['product_name']}**")
                if group=="recommendations":
                    st.caption(f"{row['stock_code']}  ·  Collaborative filtering  ·  Cosine {row['cosine_similarity']:.4f}  ·  {row['shared_customers']} shared customers")
                else:
                    st.caption(f"{row['stock_code']}  ·  Popularity fallback  ·  {row['purchasing_customers']} customers")
                st.button("Explore "+row["stock_code"],on_click=change,args=(row["stock_code"],True))
    with st.expander("Why these products are recommended"):
        alpha=bundle["config"]["ranking_policy"]["alpha"]
        st.write(f"Cosine measures buyer overlap. Ranking multiplies cosine by shared customers divided by (shared customers + {alpha:g}). This reduces the influence of small samples. Scores do not predict purchase probability.")
        for item in r["recommendations"]:
            st.text(f"{item['stock_code']}  ·  ranking score {item['ranking_score']:.5f}")
