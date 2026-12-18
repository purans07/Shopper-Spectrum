import logging
import streamlit as st
from ui.components import heading,panel,COLORS
from ui.data_service import table
from src.segmentation_predictor import load_segmentation_bundle,predict_customer_segment

PRESETS=dict(zip(COLORS,[(5,20,12000.),(30,5,1800.),(60,1,350.),(280,1,250.)]))


def preset(values):
    st.session_state.update(days=values[0],orders=values[1],spend=values[2],prediction=None)


def render():
    heading("Customer Segmentation","Analyze customer purchase behaviour using RFM and K-Means clustering.")
    s=st.session_state
    try:
        bundle=load_segmentation_bundle()
    except Exception:
        logging.exception("Segmentation unavailable")
        st.error("Restore the segmentation pipeline, mapping and metadata in models, then refresh.")
        return
    if "days" not in s:
        preset((30,5,1800.))
    with st.container(border=True):
        st.markdown("**Try a customer profile**")
        with st.container(horizontal=True):
            for label,values in PRESETS.items():
                st.button(label,on_click=preset,args=(values,))
        a,b,c=st.columns(3)
        days=a.number_input("Recency (Days)",0,key="days",help="Number of days since the customer's last purchase.")
        orders=b.number_input("Frequency (Purchases)",1,key="orders",help="Number of distinct purchase invoices.")
        spend=c.number_input("Monetary (Total Spend)",min_value=0.001,step=1.,format="%.3f",key="spend",
                             help="Total gross purchase value during the observed period.")
        signature=(days,orders,spend,bundle["metadata"]["model_sha256"],bundle["metadata"]["mapping_sha256"])
        if s.get("prediction")!=signature:
            s.prediction=None
        with st.container(horizontal=True):
            if st.button("Predict Cluster",type="primary"):
                s.prediction=signature
            st.button("Reset",on_click=preset,args=((30,5,1800.),))
    if s.prediction:
        try:
            result=predict_customer_segment(days,orders,spend)
        except (ValueError,TypeError,OverflowError):
            st.error("Use whole days, at least one invoice and positive finite spending.")
            return
        name=result["segment"]
        try:
            row=table("segmentation/cluster_profiles").set_index("Segment").loc[name]
        except (OSError,ValueError,KeyError):
            panel(name,result["description"],COLORS[name])
            st.warning("Segment comparisons are unavailable.")
            for warning in result["input_warnings"]:
                st.warning(warning)
            return
        st.subheader(name,anchor=False,help="Customer segment based on the submitted profile")
        st.badge(name,icon=":material/person:",color={"Regular":"blue","High-Value":"green","Occasional":"orange","At-Risk":"red"}[name])
        panel(f"Cluster {result['cluster_id']}  ·  {row.CustomerSharePct:.2f}% of customers",result["description"],COLORS[name])
        for msg in result["input_warnings"]:
            st.warning(msg)
        st.caption("Submitted values compared with typical segment medians")
        for col,k,v in zip(st.columns(3),["Recency","Frequency","Monetary"],signature[:3]):
            col.metric(k,f"{v:,}",border=True,help=f"Segment median {row[k+'_median']:,.2f}")
            col.caption(f"Median {row[k+'_median']:,.2f}")
        st.markdown("**Marketing ideas to test**")
        for item in result["business_recommendations"]:
            st.write("• "+item)
    else:
        st.info("Choose a preset or enter raw purchase values, then select Predict Cluster.",icon=":material/person_search:")
    with st.expander("How this prediction works"):
        st.write("Pipeline E applies log1p to frequency and spending, standardizes all three inputs and finds the closest K-Means center. Lower recency means a more recent order. At-Risk indicates inactivity, without confirming churn.")
