"""Customer-level raw RFM features and descriptive audits; no model fitting."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT, REQUIRED_COLUMNS
from src.data_preprocessing import load_cleaned_data, validate_cleaned_data
from src.eda import EXTREME_INVOICES

FEATURE_ORDER = ['Recency', 'Frequency', 'Monetary']
RFM_COLUMNS = ['CustomerID', *FEATURE_ORDER]
DEFAULT_RFM_PATH = Path('data/processed/rfm_features.csv')


def validate_rfm_input(data: pd.DataFrame) -> None:
    """Require the approved cleaned schema and unambiguous invoice ownership."""
    validate_cleaned_data(data)
    if data.empty:
        raise ValueError('RFM requires at least one valid purchase row.')
    if data.groupby('InvoiceNo').CustomerID.nunique().gt(1).any():
        raise ValueError('Each invoice must belong to exactly one customer.')


def calculate_reference_date(data: pd.DataFrame) -> pd.Timestamp:
    """Latest dataset purchase calendar date, never today or latest plus one."""
    validate_rfm_input(data)
    return data.InvoiceDate.max().normalize()


def create_rfm_features(
    data: pd.DataFrame, reference_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Return four columns sorted lexically by CustomerID, preserving inputs.

    Recency uses normalized calendar dates, including zero. Frequency counts
    distinct invoices, not lines. Monetary sums every approved quantity*price.
    A fixed reference may be passed for sensitivity; it cannot precede the
    latest purchase day. No values are rounded, scored, capped or scaled.
    """
    validate_rfm_input(data)
    latest = data.InvoiceDate.max().normalize()
    reference = latest if reference_date is None else pd.Timestamp(reference_date)
    if pd.isna(reference) or reference.tzinfo is not None:
        raise ValueError('Reference must be a valid timezone-naive date.')
    reference = reference.normalize()
    if reference < latest:
        raise ValueError('Reference date cannot precede latest purchase day.')
    group = data.groupby('CustomerID', sort=True)
    recency = (reference - group.InvoiceDate.max().dt.normalize()).dt.days
    frequency = group.InvoiceNo.nunique()
    values = (data.Quantity * data.UnitPrice).groupby(data.CustomerID).sum()
    result = pd.DataFrame({
        'Recency': recency.astype('int64'),
        'Frequency': frequency.astype('int64'),
        'Monetary': values.astype('float64'),
    }).reset_index()
    result['CustomerID'] = result.CustomerID.astype('string')
    validate_rfm_features(result)
    if result.Frequency.sum() != data.InvoiceNo.nunique():
        raise ValueError('Frequency does not reconcile with distinct invoices.')
    if not np.isclose(result.Monetary.sum(), (data.Quantity * data.UnitPrice).sum(),
                      rtol=1e-12, atol=1e-6):
        raise ValueError('Monetary does not reconcile with Gross Purchase Value.')
    return result


def validate_rfm_features(rfm: pd.DataFrame) -> None:
    """Enforce exact column order, types, unique IDs and raw feature domains."""
    if list(rfm.columns) != RFM_COLUMNS:
        raise ValueError(f'Expected exactly {RFM_COLUMNS}')
    if rfm.empty:
        raise ValueError('RFM dataset must contain customers.')
    if not isinstance(rfm.CustomerID.dtype, pd.StringDtype):
        raise ValueError('CustomerID must use pandas string dtype.')
    if rfm.isna().any().any() or rfm.CustomerID.str.strip().eq('').any():
        raise ValueError('RFM contains missing or blank values.')
    if rfm.CustomerID.duplicated().any():
        raise ValueError('CustomerID must be unique.')
    for name in ['Recency', 'Frequency']:
        if str(rfm[name].dtype) != 'int64':
            raise ValueError(f'{name} must be int64.')
    if str(rfm.Monetary.dtype) != 'float64':
        raise ValueError('Monetary must be float64.')
    if not np.isfinite(rfm[FEATURE_ORDER].to_numpy()).all():
        raise ValueError('RFM contains non-finite values.')
    if rfm.Recency.lt(0).any() or rfm.Frequency.le(0).any() or rfm.Monetary.le(0).any():
        raise ValueError('RFM feature values violate domain constraints.')


def calculate_rfm_statistics(rfm: pd.DataFrame) -> pd.DataFrame:
    """Sample SD/variance, unbiased skew/excess kurtosis and requested tails."""
    values = rfm[FEATURE_ORDER]
    stats = values.describe(percentiles=[.01, .05, .25, .5, .75, .9, .95, .99])
    stats.loc['variance'] = values.var()
    stats.loc['median'] = values.median()
    stats.loc['IQR'] = values.quantile(.75) - values.quantile(.25)
    stats.loc['skewness'] = values.skew()
    stats.loc['excess_kurtosis'] = values.kurt()
    stats.loc['sum'] = values.sum()
    return stats


def frequency_groups(rfm: pd.DataFrame) -> pd.DataFrame:
    """Descriptive ranges only, not customer segments or RFM scores."""
    groups = pd.cut(rfm.Frequency, [0, 1, 2, 5, 10, np.inf],
                    labels=['1', '2', '3–5', '6–10', '>10'])
    counts = groups.value_counts(sort=False).rename('Customers').to_frame()
    counts['Percentage'] = 100 * counts.Customers / len(rfm)
    counts.index.name = 'DistinctInvoices'
    return counts


def recency_intervals(rfm: pd.DataFrame) -> pd.DataFrame:
    """Integer-day intervals, preserving both zero and days beyond a year."""
    groups = pd.cut(rfm.Recency, [-1, 30, 60, 90, 180, 365, np.inf],
                    labels=['0–30', '31–60', '61–90', '91–180', '181–365', '>365'])
    counts = groups.value_counts(sort=False).rename('Customers').to_frame()
    counts['Percentage'] = 100 * counts.Customers / len(rfm)
    counts.index.name = 'RecencyDays'
    return counts


def analyze_rfm_outliers(rfm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """IQR diagnostic flags and customer examples; never remove customers."""
    flags = pd.DataFrame(index=rfm.index)
    rows = {}
    for name in FEATURE_ORDER:
        q1, q3 = rfm[name].quantile([.25, .75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        flags[name] = rfm[name].lt(low) | rfm[name].gt(high)
        rows[name] = {'Q1': q1, 'Q3': q3, 'IQR': iqr,
                      'LowerBound': low, 'UpperBound': high,
                      'FlaggedCustomers': int(flags[name].sum()),
                      'FlaggedPercentage': 100 * float(flags[name].mean())}
    examples = rfm.loc[flags.any(axis=1)].copy()
    for name in FEATURE_ORDER:
        examples[name + 'Flag'] = flags.loc[examples.index, name]
    return pd.DataFrame(rows).T, examples


def analyze_rfm_sensitivity(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Same reference for A/B/C. Lost history is absent, never zero-imputed."""
    reference = calculate_reference_date(data)
    primary = create_rfm_features(data, reference).set_index('CustomerID')
    frames = {
        'A Primary': data,
        'B Exclude extreme invoices': data.loc[~data.InvoiceNo.isin(EXTREME_INVOICES)],
        'C Exact deduplication': data.drop_duplicates(subset=list(REQUIRED_COLUMNS)),
    }
    rows, changes = {}, []
    for label, frame in frames.items():
        alternative = (create_rfm_features(frame, reference).set_index('CustomerID')
                       if not frame.empty else primary.iloc[:0].copy())
        lost = primary.index.difference(alternative.index)
        aligned = alternative.reindex(primary.index)
        monetary_change = ~np.isclose(primary.Monetary, aligned.Monetary,
                                      rtol=1e-12, atol=1e-6, equal_nan=False)
        affected = (primary.Recency.ne(aligned.Recency)
                    | primary.Frequency.ne(aligned.Frequency) | monetary_change)
        rows[label] = {
            'Customers': len(alternative), 'DistinctInvoices': int(frame.InvoiceNo.nunique()),
            'TotalMonetary': float(alternative.Monetary.sum()),
            'MeanRecency': alternative.Recency.mean(), 'MedianRecency': alternative.Recency.median(),
            'MeanFrequency': alternative.Frequency.mean(), 'MedianFrequency': alternative.Frequency.median(),
            'MeanMonetary': alternative.Monetary.mean(), 'MedianMonetary': alternative.Monetary.median(),
            'MaxMonetary': alternative.Monetary.max(),
            'AffectedCustomers': int(affected.sum()), 'LostHistoryCustomers': len(lost),
            'ReferenceDate': str(reference.date()),
        }
        for customer in primary.index[affected]:
            row = {'Scenario': label, 'CustomerID': customer,
                   'Eligible': customer not in lost}
            for feature in FEATURE_ORDER:
                row['Primary' + feature] = primary.loc[customer, feature]
                row['Alternative' + feature] = aligned.loc[customer, feature]
            changes.append(row)
    return {'summary': pd.DataFrame(rows).T,
            'customer_changes': pd.DataFrame(changes)}


def verify_manual_customers(data: pd.DataFrame, rfm: pd.DataFrame) -> pd.DataFrame:
    """Independent Python date/set/math.fsum trace for five categories + cases.

    Select distinct customers deterministically. Summation uses original cleaned
    rows rather than reusing the groupby results under test. No names invented.
    """
    reference = data.InvoiceDate.max().date()
    indexed = rfm.set_index('CustomerID')
    categories = {
        'one purchase': rfm.loc[rfm.Frequency.eq(1)],
        'many purchases': rfm.sort_values(['Frequency', 'CustomerID'], ascending=[False, True]),
        'zero recency': rfm.loc[rfm.Recency.eq(0)],
        'high monetary': rfm.sort_values(['Monetary', 'CustomerID'], ascending=[False, True]),
        'long inactivity': rfm.sort_values(['Recency', 'CustomerID'], ascending=[False, True]),
    }
    selected: dict[str, str] = {}
    for category, candidates in categories.items():
        available = candidates.loc[~candidates.CustomerID.isin(selected)]
        if not available.empty:
            selected[str(available.iloc[0].CustomerID)] = category
    for special in ['12346', '16446']:
        if special in indexed.index:
            selected[special] = selected.get(special, '') + '; cancellation-context case'
    rows = []
    for customer, category in selected.items():
        trace = data.loc[data.CustomerID.eq(customer)]
        latest = max(stamp.date() for stamp in trace.InvoiceDate)
        invoices = set(trace.InvoiceNo)
        amount = math.fsum(float(q) * float(p) for q, p in zip(trace.Quantity, trace.UnitPrice))
        expected_r = (reference - latest).days
        actual = indexed.loc[customer]
        passed = (actual.Recency == expected_r and actual.Frequency == len(invoices)
                  and np.isclose(actual.Monetary, amount, rtol=1e-12, atol=1e-6))
        rows.append({'CustomerID': customer, 'Example': category,
                     'LatestPurchaseDate': str(latest), 'ReferenceDate': str(reference),
                     'SourceLines': len(trace), 'DistinctInvoices': len(invoices),
                     'GrossSpendingCalculation': 'math.fsum(quantity * unit price over all source lines)',
                     'ExpectedRecency': expected_r, 'ExpectedFrequency': len(invoices),
                     'ExpectedMonetary': amount, 'ActualRecency': actual.Recency,
                     'ActualFrequency': actual.Frequency, 'ActualMonetary': actual.Monetary,
                     'Verified': bool(passed)})
    return pd.DataFrame(rows)


def _path(path: str | Path) -> Path:
    target = Path(path).expanduser()
    return target if target.is_absolute() else PROJECT_ROOT / target


def load_rfm_features(path: str | Path = DEFAULT_RFM_PATH) -> pd.DataFrame:
    """Reload explicit IDs/types with round-trip floats, then validate."""
    result = pd.read_csv(_path(path), encoding='utf-8', keep_default_na=False,
                         dtype={'CustomerID': 'string', 'Recency': 'int64',
                                'Frequency': 'int64', 'Monetary': 'float64'},
                         float_precision='round_trip')
    validate_rfm_features(result)
    return result


def save_rfm_features(rfm: pd.DataFrame, path: str | Path = DEFAULT_RFM_PATH) -> None:
    """Save UTF-8 without index, protect existing source paths, compare reload."""
    validate_rfm_features(rfm)
    target = _path(path).resolve()
    if PROJECT_ROOT in target.parents and target != (PROJECT_ROOT / DEFAULT_RFM_PATH).resolve():
        raise ValueError('Within the project, save only to data/processed/rfm_features.csv')
    target.parent.mkdir(parents=True, exist_ok=True)
    identical = False
    if target.is_file():
        try:
            pd.testing.assert_frame_equal(
                rfm.reset_index(drop=True), load_rfm_features(target), check_exact=True
            )
            identical = True
        except (AssertionError, ValueError):
            pass
    if not identical:
        rfm.to_csv(target, index=False, encoding='utf-8')
    pd.testing.assert_frame_equal(rfm.reset_index(drop=True), load_rfm_features(target), check_exact=True)


def run_rfm_analysis(data: pd.DataFrame) -> dict[str, Any]:
    """Build raw features, auditable descriptive reports and sensitivity cases."""
    reference = calculate_reference_date(data)
    rfm = create_rfm_features(data)
    outliers, examples = analyze_rfm_outliers(rfm)
    sensitivity = analyze_rfm_sensitivity(data)
    tables = {
        'rfm_descriptive_statistics': calculate_rfm_statistics(rfm),
        'rfm_pearson_correlation': rfm[FEATURE_ORDER].corr(method='pearson'),
        'rfm_spearman_correlation': rfm[FEATURE_ORDER].corr(method='spearman'),
        'rfm_outlier_summary': outliers,
        'rfm_frequency_groups': frequency_groups(rfm),
        'rfm_recency_intervals': recency_intervals(rfm),
        'rfm_sensitivity_analysis': sensitivity['summary'],
        'rfm_sensitivity_customer_changes': sensitivity['customer_changes'],
        'rfm_manual_verification': verify_manual_customers(data, rfm),
         'rfm_outlier_examples': pd.concat([
            examples.loc[examples[name + 'Flag']].sort_values(name, ascending=False)
            .head(5).assign(FlaggedFeature=name) for name in FEATURE_ORDER
        ], ignore_index=True),
    }
    summary = {
        'reference_date': str(reference.date()), 'shape': list(rfm.shape),
        'recency_sum': int(rfm.Recency.sum()), 'frequency_sum': int(rfm.Frequency.sum()),
        'monetary_sum': float(rfm.Monetary.sum()),
        'zero_recency_customers': int(rfm.Recency.eq(0).sum()),
        'single_purchase_customers': int(rfm.Frequency.eq(1).sum()),
        'any_iqr_flag_customers': len(examples),
        'any_iqr_flag_percentage': 100 * len(examples) / len(rfm),
        'monetary_reconciled': bool(np.isclose(rfm.Monetary.sum(), (data.Quantity * data.UnitPrice).sum(), rtol=1e-12, atol=1e-6)),
        'frequency_reconciled': bool(rfm.Frequency.sum() == data.InvoiceNo.nunique()),
        'manual_verifications_passed': bool(tables['rfm_manual_verification'].Verified.all()),
        'readiness': {
            name: {'unique_values': int(rfm[name].nunique()),
                   'most_common_value': float(rfm[name].mode().iloc[0]),
                   'most_common_percentage': 100 * float(rfm[name].value_counts().iloc[0]) / len(rfm),
                   'constant': bool(rfm[name].nunique() == 1)}
            for name in FEATURE_ORDER},
    }
    return {'rfm': rfm, 'tables': tables, 'summary': summary}


def export_rfm_analysis(result: dict[str, Any]) -> None:
    """Persist Scenario A only; emit metadata tying features to the selected CSV."""
    folder = PROJECT_ROOT / 'reports/tables/rfm'
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in result['tables'].items():
        table.to_csv(folder / f'{name}.csv', encoding='utf-8', index=True)
    save_rfm_features(result['rfm'])
    source = PROJECT_ROOT / 'data/processed/online_retail_cleaned.csv'
    metadata = {
        'reference_date': result['summary']['reference_date'],
        'feature_names': FEATURE_ORDER, 'feature_order': FEATURE_ORDER,
        'identifier': 'CustomerID; excluded from numerical model features',
        'feature_definitions': {
            'Recency': 'Reference date minus latest customer purchase calendar date, integer days',
            'Frequency': 'Distinct InvoiceNo values per customer',
            'Monetary': 'Sum of Quantity * UnitPrice per customer; Gross Purchase Value'},
        'dtypes': {c: str(t) for c, t in result['rfm'].dtypes.items()},
        'customer_count': len(result['rfm']),
        'input_dataset': str(source.relative_to(PROJECT_ROOT)),
        'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'duplicate_policy': 'retain', 'outlier_policy': 'retain; IQR flags diagnostic only',
        'monetary_interpretation': 'Gross positive purchases including retained service/manual entries; no currency assumed; not net revenue',
        'output_dataset': str(DEFAULT_RFM_PATH),
        'output_sha256': hashlib.sha256((PROJECT_ROOT / DEFAULT_RFM_PATH).read_bytes()).hexdigest(),
        'primary_scenario': 'A', 'transformations_applied': [], 'models_trained': [],
    }
    for name, value in [('rfm_summary', result['summary']), ('rfm_metadata', metadata)]:
        (PROJECT_ROOT / f'reports/{name}.json').write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def validate_project_baseline(data: pd.DataFrame) -> dict[str, Any]:
    """Dataset-specific check against prior reports, separate from RFM math."""
    previous = json.loads((PROJECT_ROOT / 'reports/eda_summary.json').read_text())
    audit = json.loads((PROJECT_ROOT / 'reports/cleaning_summary.json').read_text())
    actual = {
        'Rows': len(data), 'Columns': len(data.columns),
        'Customers': int(data.CustomerID.nunique()),
        'Transactions': int(data.InvoiceNo.nunique()),
        'Products': int(data.StockCode.nunique()),
        'Countries': int(data.Country.nunique()),
        'GrossPurchaseValue': float((data.Quantity * data.UnitPrice).sum()),
        'ExactDuplicates': int(data.duplicated().sum()),
        'LatestPurchaseDate': str(data.InvoiceDate.max().date()),
    }
    expected = {**previous['baseline'], **previous['kpis'],
                'LatestPurchaseDate': str(pd.Timestamp(previous['kpis']['DateEnd']).date())}
    for key, value in actual.items():
        matches = (np.isclose(value, expected[key], rtol=1e-12, atol=1e-6)
                   if key == 'GrossPurchaseValue' else value == expected[key])
        if not matches:
            raise ValueError(f'Phase 3 baseline mismatch: {key}')
    source = PROJECT_ROOT / 'data/processed/online_retail_cleaned.csv'
    if hashlib.sha256(source.read_bytes()).hexdigest() != audit['saved_dataset']['sha256']:
        raise ValueError('Selected CSV hash differs from approved Phase 2 hash.')
    return actual


def main() -> None:
    """Reproduce Phase 4 using the existing selected dataset and environment."""
    from src.visualization import create_rfm_figures
    data = load_cleaned_data()
    validate_project_baseline(data)
    result = run_rfm_analysis(data)
    export_rfm_analysis(result)
    create_rfm_figures(result)
    print(json.dumps(result['summary'], indent=2))
    print(result['tables']['rfm_descriptive_statistics'].to_string())


if __name__ == '__main__':
    main()
