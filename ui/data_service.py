"""Read only reports and compact, anonymous chart data."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


@st.cache_data(show_spinner=False)
def read(path, stamp):
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return pd.read_csv(path, dtype={"StockCode":"string"})


def load(name):
    path = ROOT / name
    stat = path.stat()
    return read(path, (stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_ctime_ns))


def report(name):
    return load(f"reports/{name}_summary.json")


def table(name):
    return load(f"reports/tables/{name}.csv")


def download(frame):
    safe = frame.drop(columns=["CustomerID","InvoiceNo"], errors="ignore")
    return safe.to_csv(index=False).encode("utf-8-sig")


def prepare():
    """Offline chart preparation only. No fitting or model writes."""
    from src.data_preprocessing import load_cleaned_data
    from src.recommendation_engine import calculate_product_similarity
    from scipy.sparse import csr_matrix
    d = load_cleaned_data()
    out = ROOT / "reports/tables/app"
    out.mkdir(exist_ok=True)
    invoices = d.assign(Value=d.Quantity*d.UnitPrice).groupby("InvoiceNo").agg(
        date=("InvoiceDate","min"),value=("Value","sum"))
    pd.crosstab(invoices.date.dt.day_name(), invoices.date.dt.hour).to_csv(out/"hours.csv")
    import numpy as np
    counts, edges = np.histogram(invoices.value, bins=np.geomspace(invoices.value.min(),invoices.value.max(),31))
    pd.DataFrame(dict(lower=edges[:-1],upper=edges[1:],invoices=counts)).to_csv(out/"basket.csv",index=False)
    examples = table("recommendation/recommendation_examples")
    codes = list(dict.fromkeys(examples.QueryStockCode.astype(str).tolist() + examples.stock_code.astype(str).tolist()))[:15]
    sub = d[d.StockCode.isin(codes)]
    mat = pd.crosstab(sub.StockCode,sub.CustomerID).loc[codes].gt(0)
    arr = calculate_product_similarity(csr_matrix(mat.to_numpy(dtype=float))).toarray()
    pd.DataFrame(arr,index=codes,columns=codes).to_csv(out/"cosine.csv",index_label="StockCode")


if __name__ == "__main__":
    prepare()
