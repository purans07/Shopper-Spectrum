from ui.data_service import download,table,report
import pandas as pd
import numpy as np


def test_kpis():
    d=report("eda")["kpis"]
    assert [d[k] for k in ["Customers","Transactions","GrossPurchaseValue"]]==[4338,18532,8911407.904]
    assert report("recommendation")["filtering"]["EligibleProducts"]==3660


def test_exports_and_hours():
    assert table("app/hours").iloc[:,1:].sum().sum()==18532
    out=download(pd.DataFrame(dict(CustomerID=["secret"],InvoiceNo=["secret"],Count=[5])))
    assert b"secret" not in out and b"Count" in out


def test_cosine():
    mat=table("app/cosine").set_index("StockCode")
    assert np.allclose(mat,mat.T) and np.allclose(np.diag(mat),1)
    assert np.isclose(mat.loc["85123A","21733"],312/np.sqrt(856*385))
