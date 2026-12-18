"""Raw RFM contract, controlled examples, file round trips and real benchmarks."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_loader import PROJECT_ROOT
from src.data_preprocessing import clean_retail_data, load_cleaned_data
from src.rfm import (
    RFM_COLUMNS, FEATURE_ORDER, calculate_reference_date, create_rfm_features,
    validate_rfm_features, frequency_groups, recency_intervals,
    analyze_rfm_sensitivity, analyze_rfm_outliers,
    load_rfm_features, save_rfm_features, run_rfm_analysis,
)
from src.visualization import create_rfm_figures, RFM_FILENAMES


@pytest.fixture
def purchases():
    rows = [
        ['001', '001A', 'Mug', 2, '2023-12-08 18:30:00', 1.123, '001', 'UK'],
        ['001', '002B', 'Plate', 1, '2023-12-08 18:30:00', .1, '001', 'UK'],
        ['002', '001A', 'Mug', 1, '2023-12-08 19:00:00', .2, '001', 'UK'],
        ['003', '001A', 'Mug', 1, '2023-12-09 12:50:00', 10, '002', 'UK'],
    ]
    cols = ['InvoiceNo', 'StockCode', 'Description', 'Quantity', 'InvoiceDate',
            'UnitPrice', 'CustomerID', 'Country']
    return clean_retail_data(pd.DataFrame(rows, columns=cols))[0]


def test_reference_calendar_days_and_zero(purchases):
    assert calculate_reference_date(purchases) == pd.Timestamp('2023-12-09')
    r = create_rfm_features(purchases).set_index('CustomerID')
    assert r.loc['001', 'Recency'] == 1  # Less than 24h, but previous calendar day.
    assert r.loc['002', 'Recency'] == 0
    assert r.loc['001', 'Frequency'] == 2  # Three rows, two same-day invoices.
    assert r.loc['001', 'Monetary'] == pytest.approx(2*1.123+.1+.2)


def test_same_day_and_reference_independent_of_today(purchases):
    source = purchases.copy()
    source['InvoiceDate'] = pd.to_datetime(['2001-01-01 01:00:00']*3 + ['2001-01-01 23:59:00'])
    assert create_rfm_features(source).Recency.eq(0).all()
    assert calculate_reference_date(source) == pd.Timestamp('2001-01-01')


def test_negative_recency_reference_rejected(purchases):
    with pytest.raises(ValueError, match='precede'):
        create_rfm_features(purchases, '2023-12-08')
    for reference in [pd.NaT, pd.Timestamp('2023-12-09', tz='UTC')]:
        with pytest.raises(ValueError): create_rfm_features(purchases, reference)


def test_shape_types_order_determinism_and_preservation(purchases):
    before = purchases.copy(deep=True)
    first = create_rfm_features(purchases)
    pd.testing.assert_frame_equal(first, create_rfm_features(purchases.sample(frac=1, random_state=7)))
    pd.testing.assert_frame_equal(purchases, before)
    assert list(first.columns) == RFM_COLUMNS
    assert list(first.columns[1:]) == FEATURE_ORDER
    assert first.CustomerID.tolist() == ['001', '002']
    assert [str(d) for d in first.dtypes] == ['string', 'int64', 'int64', 'float64']
    assert not first.CustomerID.duplicated().any()


def test_duplicates_and_extremes_preserved(purchases):
    data = pd.concat([purchases, purchases.iloc[[0]]], ignore_index=True)
    data.loc[3, 'Quantity'] = 80995
    r = create_rfm_features(data).set_index('CustomerID')
    assert r.loc['001', 'Frequency'] == 2
    assert r.loc['001', 'Monetary'] == pytest.approx(4*1.123+.1+.2)
    assert r.loc['002', 'Monetary'] == 809950


@pytest.mark.parametrize('field,value', [
    ('CustomerID', pd.NA), ('CustomerID', ' '),
    ('InvoiceDate', pd.NaT), ('InvoiceDate', 'invalid'),
    ('UnitPrice', np.nan), ('UnitPrice', np.inf), ('UnitPrice', -1.),
    ('Quantity', 0), ('Quantity', 'bad'), ('Quantity', 1.5),
])
def test_invalid_inputs(purchases, field, value):
    data = purchases.copy()
    # Object conversion lets malformed data reach the contract check explicitly.
    if isinstance(value, str) or value is pd.NaT or (field == 'Quantity' and value == 1.5):
        data[field] = data[field].astype(object)
    data.loc[0, field] = value
    with pytest.raises(ValueError): create_rfm_features(data)


def test_missing_columns_empty_and_invoice_ownership(purchases):
    with pytest.raises(ValueError): create_rfm_features(purchases.drop(columns='Quantity'))
    with pytest.raises(ValueError, match='at least one'): create_rfm_features(purchases.iloc[:0])
    data = purchases.copy(); data.loc[1, 'CustomerID'] = '002'
    with pytest.raises(ValueError, match='exactly one customer'): create_rfm_features(data)


def test_output_validation(purchases):
    r = create_rfm_features(purchases)
    for column, value in [('Recency', -1), ('Frequency', 0), ('Monetary', np.inf)]:
        bad = r.copy(); bad.loc[0, column] = value
        with pytest.raises(ValueError): validate_rfm_features(bad)
    with pytest.raises(ValueError): validate_rfm_features(pd.concat([r, r]))
    with pytest.raises(ValueError): validate_rfm_features(r[RFM_COLUMNS[::-1]])


def test_frequency_group_boundaries():
    values = pd.DataFrame({'Frequency': [1, 2, 3, 5, 6, 10, 11]})
    assert frequency_groups(values).Customers.tolist() == [1, 1, 2, 2, 1]
    assert frequency_groups(values).Percentage.sum() == pytest.approx(100)


def test_recency_group_boundaries():
    values = pd.DataFrame({'Recency': [0, 30, 31, 60, 61, 90, 91, 180, 181, 365, 366]})
    assert recency_intervals(values).Customers.tolist() == [2, 2, 2, 2, 2, 1]


def test_sensitivity_lost_history_not_zero_filled(purchases):
    data = purchases.copy()
    data.loc[data.CustomerID.eq('002'), 'InvoiceNo'] = '581483'
    changes = analyze_rfm_sensitivity(data)
    b = changes['summary'].loc['B Exclude extreme invoices']
    assert b.LostHistoryCustomers == 1 and b.Customers == 1
    assert b.ReferenceDate == '2023-12-09'
    lost = changes['customer_changes'].loc[lambda x: x.CustomerID.eq('002')].iloc[0]
    assert not lost.Eligible and pd.isna(lost.AlternativeMonetary)
    assert pd.isna(lost.AlternativeRecency)


def test_outlier_flags_unique_count(purchases):
    r = create_rfm_features(purchases)
    bounds, examples = analyze_rfm_outliers(r)
    assert bounds.index.tolist() == FEATURE_ORDER
    assert not examples.CustomerID.duplicated().any()


def test_csv_roundtrip_and_protected_source(purchases, tmp_path):
    r = create_rfm_features(purchases)
    path = tmp_path / 'rfm.csv'
    save_rfm_features(r, path)
    pd.testing.assert_frame_equal(r, load_rfm_features(path), check_exact=True)
    assert path.read_text().splitlines()[0] == 'CustomerID,Recency,Frequency,Monetary'
    assert load_rfm_features(path).loc[0, 'CustomerID'] == '001'
    with pytest.raises(ValueError):
        save_rfm_features(r, PROJECT_ROOT / 'data/processed/online_retail_cleaned.csv')


def test_real_benchmarks_and_cases():
    data = load_cleaned_data(); result = run_rfm_analysis(data)
    r = result['rfm']; s = result['summary']
    assert r.shape == (4338, 4) and s['reference_date'] == '2023-12-09'
    assert [r.Recency.min(), r.Recency.median(), r.Recency.max(), r.Recency.sum()] == [0, 50, 373, 399354]
    assert r.Recency.eq(0).sum() == 35
    assert [r.Frequency.min(), r.Frequency.median(), r.Frequency.max(), r.Frequency.sum()] == [1, 2, 209, 18532]
    assert r.Frequency.eq(1).sum() == 1493
    assert r.Monetary.min() == 3.75
    assert r.Monetary.median() == pytest.approx(674.485)
    assert r.Monetary.max() == pytest.approx(280206.02)
    assert r.Monetary.sum() == pytest.approx(8911407.904, abs=1e-6)
    assert r.Frequency.sum() == data.InvoiceNo.nunique()
    assert r.Monetary.sum() == pytest.approx((data.Quantity * data.UnitPrice).sum())
    indexed = r.set_index('CustomerID')
    assert indexed.loc['12346', FEATURE_ORDER].tolist() == pytest.approx([325, 1, 77183.6])
    assert indexed.loc['16446', FEATURE_ORDER].tolist() == pytest.approx([0, 2, 168472.5])
    assert len(result['tables']['rfm_manual_verification']) >= 5
    assert result['tables']['rfm_manual_verification'].Verified.all()
    change = result['tables']['rfm_sensitivity_customer_changes']
    b = change.loc[change.Scenario.eq('B Exclude extreme invoices')].set_index('CustomerID')
    assert not b.loc['12346', 'Eligible']
    assert b.loc['16446', 'AlternativeMonetary'] == pytest.approx(2.9)
    assert b.loc['16446', 'AlternativeRecency'] > 0
    manifest = json.loads((PROJECT_ROOT / 'reports/source_sha256.json').read_text())
    for file, digest in manifest.items():
        assert hashlib.sha256((PROJECT_ROOT / file).read_bytes()).hexdigest() == digest


def test_figures_export(purchases, tmp_path):
    from PIL import Image
    result = run_rfm_analysis(purchases)
    files = create_rfm_figures(result, tmp_path)
    assert {p.name for p in files} == set(RFM_FILENAMES)
    for path in files:
        with Image.open(path) as im:
            assert im.width >= 3000 and im.height >= 1900
            assert im.info['dpi'][0] == pytest.approx(300, abs=.1)


def test_real_project_baseline():
    from src.rfm import validate_project_baseline
    assert validate_project_baseline(load_cleaned_data())['LatestPurchaseDate'] == '2023-12-09'
