"""Controlled EDA fixtures and real-data reconciliation, without changing input."""
import numpy as np
import pandas as pd
import pytest
from src.data_preprocessing import clean_retail_data, load_cleaned_data
from src.eda import (
    prepare_eda_data, calculate_business_metrics, analyze_countries,
    analyze_products, analyze_monthly_trends, analyze_time_patterns,
    analyze_basket_sizes, analyze_customer_spending,
    analyze_customer_concentration, run_analysis, invoice_consistency,
)
from src.visualization import create_eda_figures, FILENAMES


@pytest.fixture
def cleaned():
    rows = [
        ['01','001A','Beta',2,'2022-12-01 10:00:00',5,'01','UK'],
        ['01','001A','Alpha',3,'2022-12-01 10:00:00',5,'01','UK'],
        ['02','002','Thing',1,'2023-01-01 12:00:00',10,'02','France'],
        ['03','001A','Alpha',4,'2023-12-09 13:00:00',5,'01','UK'],
    ]
    columns=['InvoiceNo','StockCode','Description','Quantity','InvoiceDate','UnitPrice','CustomerID','Country']
    return clean_retail_data(pd.DataFrame(rows,columns=columns))[0]


def test_features_preserve_input(cleaned):
    before=cleaned.copy(deep=True)
    d=prepare_eda_data(cleaned)
    assert d.LineTotal.tolist()==[10,15,10,20]
    assert d.YearMonth.tolist()==['2022-12','2022-12','2023-01','2023-12']
    pd.testing.assert_frame_equal(cleaned,before)


def test_kpis_and_invoices(cleaned):
    d=prepare_eda_data(cleaned); k=calculate_business_metrics(d)
    assert k['GrossPurchaseValue']==55
    assert k['Transactions']==3 and k['Customers']==2
    assert k['AverageOrderValue']==pytest.approx(55/3)
    b=analyze_basket_sizes(d)
    assert b.loc['01','GrossPurchaseValue']==25
    assert b.loc['01','Lines']==2 and b.loc['01','DistinctProducts']==1
    assert b.loc['01','Units']==5
    assert analyze_customer_spending(d).loc['01']==45


def test_countries_products_and_labels(cleaned):
    d=prepare_eda_data(cleaned)
    assert analyze_countries(d).loc['UK','Transactions']==2
    p,v=analyze_products(d)
    assert p.loc['001A','Units']==9
    assert p.loc['001A','Description']=='Alpha'
    assert p.loc['001A','Merchandise']
    assert len(v)==2
    tied=d.iloc[:2].copy()
    assert analyze_products(tied)[0].loc['001A','Description']=='Alpha'


def test_service_exclusion_does_not_exclude_alphanumeric(cleaned):
    data=cleaned.copy(); data.loc[0,'StockCode']='POST';data.loc[0,'Description']='POSTAGE'
    p,_=analyze_products(prepare_eda_data(data))
    assert not p.loc['POST','Merchandise']
    assert p.loc['001A','Merchandise']
    assert p.GrossPurchaseValue.sum()==55


def test_month_order_and_partial_periods(cleaned):
    t=analyze_monthly_trends(prepare_eda_data(cleaned))
    assert t.index[0]=='2022-12' and t.index[-1]=='2023-12'
    assert len(t)==13
    assert t.loc['2022-12','GrossPurchaseValue']==25
    assert t.loc['2023-12','GrossPurchaseValue']==20
    assert t.loc['2022-12','CompleteCalendarBoundary']
    assert not t.loc['2023-12','CompleteCalendarBoundary']
    assert pd.isna(t.loc['2023-12','GrossPurchaseValueMoMPct'])
    assert pd.isna(t.iloc[0].GrossPurchaseValueMoMPct)


def test_first_month_partial(cleaned):
    data=cleaned.copy(); data.loc[:1,'InvoiceDate']=pd.Timestamp('2022-12-02 10:00:00')
    assert not analyze_monthly_trends(prepare_eda_data(data)).iloc[0].CompleteCalendarBoundary


def test_time_counts_not_lines(cleaned):
    w,h,heat=analyze_time_patterns(prepare_eda_data(cleaned))
    assert w.index.tolist()==['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    assert h.index.tolist()==list(range(24))
    assert h.loc[10,'Transactions']==1
    assert w.Transactions.sum()==h.Transactions.sum()==heat.to_numpy().sum()==3


def test_pareto_counts_and_rounding():
    curve,s=analyze_customer_concentration(pd.Series([80.,10.,10.],index=['A','B','C']))
    assert curve.iloc[-1].GrossValuePct==pytest.approx(100)
    assert s['CustomersFor80Pct']==1
    assert s['Top20Pct']['customers']==1
    assert s['Top20Pct']['GrossValueSharePct']==80
    with pytest.raises(ValueError): analyze_customer_concentration(pd.Series(dtype=float))


def test_duplicates_extremes_preserved(cleaned):
    data=pd.concat([cleaned,cleaned.iloc[[0]]],ignore_index=True)
    data.loc[2,'Quantity']=80995
    d=prepare_eda_data(data)
    assert len(d)==5 and d.Quantity.max()==80995


def test_schema_and_empty(cleaned):
    with pytest.raises(ValueError): prepare_eda_data(cleaned.drop(columns='Quantity'))
    with pytest.raises(ValueError,match='at least one'): prepare_eda_data(cleaned.iloc[:0])


def test_timestamp_conflicts_and_canonical_attribution(cleaned):
    data=cleaned.copy(); data.loc[1,'InvoiceDate']=pd.Timestamp('2022-12-01 11:00:00')
    d=prepare_eda_data(data)
    assert len(invoice_consistency(d))==1
    assert analyze_time_patterns(d)[1].loc[10,'Transactions']==1
    data.loc[1,'CustomerID']='02'
    with pytest.raises(ValueError,match='customers/countries'):
        analyze_basket_sizes(prepare_eda_data(data))


def test_real_reconciliation_and_baseline():
    data=load_cleaned_data(); r=run_analysis(data); s=r['summary']
    assert s['baseline']=={'Rows':397884,'Columns':8,'MissingDescriptions':0,
                           'ExactDuplicates':5192,'MaxQuantity':80995,
                           'MaxUnitPrice':8142.75,'MaxLineValue':168469.6}
    k=s['kpis']
    assert [k[x] for x in ['Customers','Transactions','Products','Countries']]==[4338,18532,3665,37]
    assert np.isclose(k['GrossPurchaseValue'],8911407.904,rtol=1e-12,atol=1e-6)
    assert all(np.isclose(v,k['GrossPurchaseValue']) for v in s['reconciled_totals'].values())
    assert r['curve'].iloc[-1].GrossValuePct==pytest.approx(100)
    assert s['product_identity']['multiple_description_codes']==210


def test_all_figure_exports(cleaned,tmp_path):
    from PIL import Image
    paths=create_eda_figures(run_analysis(cleaned),tmp_path)
    assert {p.name for p in paths}==set(FILENAMES)
    for path in paths:
        with Image.open(path) as image:
            assert image.width>=3000 and image.height>=1900
            assert image.info['dpi'][0]==pytest.approx(300,abs=.1)


def test_identical_saved_data_is_not_rewritten(cleaned,tmp_path):
    from src.data_preprocessing import save_cleaned_data
    path=tmp_path/'selected.csv'
    save_cleaned_data(cleaned,path)
    before=path.stat().st_mtime_ns
    save_cleaned_data(cleaned,path)
    assert path.stat().st_mtime_ns==before
