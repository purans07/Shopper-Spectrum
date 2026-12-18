import numpy as np
import streamlit as st
import plotly.express as px
from ui.data_service import load,table,download
from ui.components import heading,chart,bars,hours,trend


def export(data,name):
    st.download_button("Download "+name+" CSV",download(data),name+".csv","text/csv")


def render():
    heading("Business Analytics","Explore recorded purchases · distinct transactions count invoices, including multi-line orders only once.")
    area=st.selectbox("Analysis",["Geographic Analysis","Product Performance","Purchase Trends","Customer Behaviour"],key="area")
    if area=="Geographic Analysis":
        d=table("eda/country_analysis")
        country=st.selectbox("Market",["All markets","Outside UK",*sorted(d.Country)],key="market")
        if country=="Outside UK":
            d=d[d.Country!="United Kingdom"]
        elif country!="All markets":
            d=d[d.Country==country]
        st.caption(f"{len(d)} market(s) · {d.Transactions.sum():,} transactions · {d.GrossPurchaseValue.sum():,.3f} gross purchase value")
        for k,title in zip(["Transactions","GrossPurchaseValue","AverageOrderValue"],["Transactions","Gross purchase value","Average order value"]):
            chart(title+" · leading markets",bars(d,k,"Country"))
        export(d,"markets")
    elif area=="Product Performance":
        d=table("eda/product_performance").query("Merchandise")
        term=st.text_input("Filter by name or code",key="term").strip()
        n=st.slider("Top products per measure",3,10,7,key="limit")
        d=d[(d.Description+" "+d.StockCode).str.contains(term,case=False,regex=False)]
        if d.empty:
            st.info("No matching merchandise. Try a shorter name or clear the filter.")
            return
        st.caption(f"{len(d):,} merchandise codes · hover for product names")
        for k,title in zip(["Units","GrossPurchaseValue","Transactions"],["Units purchased","Gross purchase value","Distinct invoices containing the item"]):
            chart(title,bars(d.nlargest(n,k),k,"StockCode"))
        export(d[["StockCode","Description","Units","GrossPurchaseValue","Transactions"]],"matching products")
    elif area=="Purchase Trends":
        d=table("eda/monthly_trends")
        start,end=st.select_slider("Month range",d.YearMonth.tolist(),value=(d.YearMonth.iloc[0],d.YearMonth.iloc[-1]),key="months")
        d=d[d.YearMonth.between(start,end)]
        st.caption("December 2023 covers only the first nine days. Unique customer counts apply to each month separately.")
        for k,title in zip(["GrossPurchaseValue","Transactions","Customers","AverageOrderValue"],["Gross purchase value","Invoices","Unique customers","Average order value"]):
            chart(title,trend(d,k))
        export(d.drop(columns=[c for c in d if "MoM" in c]),"monthly activity")
    else:
        spend=load("data/processed/rfm_features.csv").Monetary.sort_values(ascending=False)
        chart("Customer spending · log scale",px.histogram(x=np.log10(spend),labels={"x":"log₁₀ gross spending"}))
        d=table("app/basket")
        chart("Invoice values · geometric intervals",px.bar(d,x=np.log10(d.lower),y="invoices",hover_data=["lower","upper"],labels={"x":"log₁₀ invoice value · lower bound"}))
        chart("Share of spending held by the highest spenders",px.line(x=100*np.arange(1,len(spend)+1)/len(spend),y=100*spend.cumsum()/spend.sum(),labels={"x":"Customers (%)","y":"Gross value (%)"}))
        hours()
        export(d,"invoice distribution")
