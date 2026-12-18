import streamlit as st
import plotly.express as px
from ui.data_service import report,table
from ui.components import heading,tiles,chart,trend,bars,hours,optional,navigate,COLORS,panel


def render():
    heading("Business Overview","December 2022 – 9 December 2023  ·  December 2023 is partial")
    def metrics():
        k=report("eda")["kpis"]
        try:
            count=f"{report('recommendation')['filtering']['EligibleProducts']:,}"
        except Exception:
            count="Unavailable"
        tiles([("Total Customers",f"{k['Customers']:,}"),("Total Transactions",f"{k['Transactions']:,}"),
               ("Eligible Merchandise Products",count),("Gross Purchase Value",f"{k['GrossPurchaseValue']/1e6:.2f}M")])
        st.caption(f"Gross purchases {k['GrossPurchaseValue']:,.3f}  ·  Average order {k['AverageOrderValue']:,.2f}  ·  {k['Countries']} countries  ·  Currency unspecified")
    optional(metrics)
    with st.container(horizontal=True):
        st.button("Predict Customer Segment",icon=":material/group:",type="primary",on_click=navigate,args=(1,))
        st.button("Find Similar Products",icon=":material/search:",on_click=navigate,args=(2,))
    a,b=st.columns([1.55,1])
    with a:
        optional(lambda:chart("Monthly gross purchase value",trend(table("eda/monthly_trends"),"GrossPurchaseValue")))
    with b:
        optional(lambda:chart("Customer mix",px.pie(table("segmentation/segment_distribution"),names="Segment",values="Customers",
            color="Segment",color_discrete_map=COLORS,hole=.65).update_traces(textposition="inside",textinfo="percent")))
    def contribution():
        d=table("segmentation/segment_purchase_value")
        chart("Gross value by segment",px.bar(d,x="TotalMonetary",y="Segment",color="Segment",color_discrete_map=COLORS,
            orientation="h",labels={"TotalMonetary":"Gross purchase value","Segment":""}).update_layout(showlegend=False))
        r=d.nlargest(1,"TotalMonetary").iloc[0]
        panel("Customer concentration",f"{r.Segment} customers account for {r.GrossValueSharePct:.1f}% of gross purchase value. Review retention for this group.")
    a,b=st.columns(2)
    with a:
        optional(contribution)
        optional(lambda:chart("Leading markets by gross value",bars(table("eda/country_analysis"),"GrossPurchaseValue","Country")))
    with b:
        optional(lambda:chart("Top merchandise by units · hover for names",bars(table("eda/product_performance").query("Merchandise"),"Units","StockCode"),395))
        optional(hours)
