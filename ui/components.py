"""Shared view elements and bounded chart rendering."""
from html import escape
import logging
import streamlit as st
import plotly.graph_objects as go
from ui.data_service import table

COLORS={"High-Value":"#059669","Regular":"#2563EB","Occasional":"#D97706","At-Risk":"#DC2626"}


def navigate(index):
    st.session_state.page=index


def heading(title,subtitle):
    st.title(title)
    st.caption(subtitle)


def tiles(items):
    paths=["M4 20v-2a5 5 0 0110 0v2M9 4a4 4 0 100 8 4 4 0 100-8M16 5q6 3 0 7m1 2q4 1 4 6",
           "M5 3h14v18l-4-2-3 2-3-2-4 2zM8 8h8M8 12h6",
           "M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5M12 12v10",
           "M3 20h18M6 16v-4m6 4V8m6 8V4"]
    html=""
    for i,(name,value) in enumerate(items):
        html+=f'<div class="tile"><b><svg width="21" height="21" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="1.8"><path d="{paths[i%4]}"/></svg></b><small>{escape(name)}</small><strong>{escape(str(value))}</strong></div>'
    st.html('<div class="tiles">'+html+'</div>')


def panel(title,body,color="#2563EB"):
    st.html(f'<div class="panel" style="--accent:{color}"><strong>{escape(title)}</strong><br><small>{escape(body)}</small></div>')


def chart(title,fig,height=290):
    with st.container(border=True):
        st.markdown("**"+title+"**")
        fig.update_layout(height=height,margin=dict(t=12,b=12,l=8,r=8),template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",font=dict(color="#475569",size=12),
            colorway=["#2563EB","#4F46E5","#059669"],legend=dict(orientation="h",y=-.16))
        fig.update_xaxes(automargin=True)
        fig.update_yaxes(automargin=True,gridcolor="#edf2f7")
        st.plotly_chart(fig,theme=None,config={"displaylogo":False,"responsive":True},key=title)


def trend(d,key):
    fig=go.Figure(go.Scatter(x=d.YearMonth,y=d[key],mode="lines+markers",fill="tozeroy",
        line=dict(color="#2563EB",width=3),fillcolor="rgba(37,99,235,.09)",
        marker_color=["#D97706" if not x else "#2563EB" for x in d.CompleteCalendarBoundary],
        hovertemplate="%{x|%b %Y} · %{y:,.2f}<extra></extra>"))
    fig.update_xaxes(type="date",tickformat="%b %y",nticks=6)
    return fig


def bars(d,key,label):
    sub=d.nlargest(10,key).iloc[::-1]
    return go.Figure(go.Bar(x=sub[key],y=sub[label],orientation="h",marker_color="#4F46E5",
        customdata=sub.Description if label=="StockCode" else sub[label],
        hovertemplate="%{customdata}<br>%{x:,.2f}<extra></extra>")).update_yaxes(type="category")


def hours():
    d=table("app/hours").set_index("date").reindex("Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),fill_value=0)
    chart("Distinct invoices by weekday and hour",go.Figure(go.Heatmap(z=d.values,x=d.columns,y=d.index.str[:3],
        colorscale="Blues",showscale=False,hovertemplate="%{y} · %{x}:00<br>%{z:,} invoices<extra></extra>")))


def optional(fn):
    try:
        fn()
    except Exception:
        logging.exception("Optional report unavailable")
        st.warning("This report is unavailable. Restore the corresponding local analysis file.")
