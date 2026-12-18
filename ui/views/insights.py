import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from ui.components import heading,chart,tiles,COLORS
from ui.data_service import report,table,load


def render():
    heading("Model Insights","Explore how the models work and where their predictions have limits.")
    a,b=st.tabs(["Customer Segmentation Model","Product Recommendation Model"])
    with a:
        m=load("models/segmentation_metadata.json")
        s=report("segmentation")
        st.write(f"K-Means v{m['model_version']} · {m['n_clusters']} clusters · {m['training_customers']:,} customers · reference {m['rfm_reference_date']}")
        st.caption("Pipeline E · "+", ".join(m["feature_order"])+". Apply log1p to frequency and monetary value, then StandardScaler to all three.")
        tiles([(k,f"{s['metrics'][k]:,.4f}") for k in ["Silhouette","DaviesBouldin","CalinskiHarabasz","Inertia"]])
        st.caption("Silhouette measures separation and cohesion. There are no ground-truth labels for classification accuracy.")
        st.write("Mean adjusted Rand index (ARI) across initializations and subsamples")
        st.write(f"Initialization {s['phase5_stability']['InitializationMeanARI']:.4f}  ·  Subsampling {s['phase5_stability']['SubsamplingMeanARI']:.4f}")
        try:
            d=load("data/processed/customer_segments.csv").drop(columns="CustomerID")
        except (OSError,ValueError,KeyError):
            d=None
            st.info("The interactive customer-level 3D plot is disabled in the public deployment because customer-level exports are not published. Aggregate segment profiles remain available below.")
        if d is not None:
            d["Log spend"]=np.log1p(d.Monetary)
            chart("Customer segments · drag to rotate, scroll to zoom",px.scatter_3d(d,x="Recency",y="Frequency",z="Log spend",
                  hover_data=["Monetary"],color="Segment",color_discrete_map=COLORS).update_traces(marker_size=3),500)
            st.caption("Log spend uses ln(1 + Monetary). Click a segment in the legend to toggle it.")
        ex=table("cluster_selection/kmeans_experiments").query("Pipeline=='E'")
        chart("Elbow method · Pipeline E",px.line(ex,x="K",y="Inertia",markers=True))
        chart("Silhouette by cluster count",px.line(ex.dropna(subset=["Silhouette"]),x="K",y="Silhouette",markers=True))
        st.markdown("**Aggregate profile by segment**")
        profiles=table("segmentation/cluster_profiles")
        st.dataframe(profiles[["Segment"]+[f+"_median" for f in m["feature_order"]]+["Customers","CustomerSharePct"]].set_index("Segment"))
    with b:
        r=report("recommendation")
        v=r["matrix_statistics"]
        tiles([("Products",f"{v['Products']:,}"),("Buyers",f"{v['Customers']:,}"),("Interactions",f"{v['NonzeroInteractions']:,}"),("Sparsity",f"{v['Sparsity']:.2%}")])
        st.write(f"Item-based collaborative filtering compares binary buyer vectors with cosine similarity. Support shrinkage (α = {r['evaluation']['selected_policy']['alpha']:g}) reduces the influence of rare pairs.")
        results=pd.DataFrame(r["evaluation"]["test_results"][:2]).set_index("Method")
        st.dataframe(results[["Precision@5","Recall@5","HitRate@5","NDCG@5","CatalogCoverage","QueryCoverage"]].T.style.format("{:.5f}"))
        st.caption("On returning customers’ next invoices, popularity had a slightly higher hit rate. Collaborative filtering improved precision, recall, NDCG and catalog coverage. Future sales impact is unknown.")
        mat=table("app/cosine").set_index("StockCode")
        chart("Binary cosine · example products and neighbors",go.Figure(go.Heatmap(z=mat.values,x=mat.columns,y=mat.index,zmin=0,zmax=1,colorscale="Blues",
              hovertemplate="%{x} × %{y}<br>Cosine %{z:.4f}<extra></extra>")).update_xaxes(type="category").update_yaxes(type="category"),480)
        st.caption("Both axes show StockCodes. Each pair was computed directly from the approved purchase history.")
