"""Phase 3 descriptive analysis. No cleaning, RFM features or modelling."""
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

# Explicit source-supported service/adjustment codes, not an alphanumeric rule.
NON_MERCHANDISE = {
    'POST': 'Postage', 'DOT': 'DOTCOM postage', 'M': 'Manual entry',
    'BANK CHARGES': 'Bank charges', 'C2': 'Carriage',
    'D': 'Discount', 'AMAZONFEE': 'Amazon fee',
    'CRUK': 'Charity contribution',
}
EXTREME_INVOICES = ('581483', '541431')


def prepare_eda_data(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Validate and independently copy the eight fields; retain every row."""
    validate_cleaned_data(cleaned)
    if cleaned.empty:
        raise ValueError('EDA requires at least one cleaned purchase row.')
    d = cleaned.copy(deep=True)
    d['LineTotal'] = d.Quantity * d.UnitPrice
    if not np.isfinite(d.LineTotal).all():
        raise ValueError('Non-finite LineTotal')
    dates = d.InvoiceDate.dt
    d['InvoiceYear'] = dates.year
    d['InvoiceMonth'] = dates.month
    d['YearMonth'] = dates.to_period('M').astype(str)
    d['MonthName'] = dates.month_name()
    d['DayOfWeek'] = dates.day_name()
    d['DayOfWeekNumber'] = dates.dayofweek
    d['Hour'] = dates.hour
    d['InvoiceDay'] = dates.normalize()
    return d


def invoice_consistency(d: pd.DataFrame) -> pd.DataFrame:
    """Report invoices with multiple customers, countries or timestamps."""
    counts = d.groupby('InvoiceNo')[['CustomerID', 'Country', 'InvoiceDate']].nunique()
    return counts.loc[counts.gt(1).any(axis=1)]


def analyze_basket_sizes(d: pd.DataFrame) -> pd.DataFrame:
    """One full-invoice row; use earliest timestamp for temporal attribution."""
    conflicts = invoice_consistency(d)
    if conflicts[['CustomerID', 'Country']].gt(1).any().any():
        raise ValueError('Invoices span customers/countries; resolve before attribution.')
    return d.groupby('InvoiceNo', sort=True).agg(
        GrossPurchaseValue=('LineTotal', 'sum'), Units=('Quantity', 'sum'),
        DistinctProducts=('StockCode', 'nunique'), Lines=('StockCode', 'size'),
        CustomerID=('CustomerID', 'first'), Country=('Country', 'first'),
        InvoiceDate=('InvoiceDate', 'min'),
    )


def analyze_customer_spending(d: pd.DataFrame) -> pd.Series:
    """Gross spending only, for descriptive distributions; no RFM table."""
    return d.groupby('CustomerID').LineTotal.sum().rename('GrossPurchaseValue')


def calculate_business_metrics(d: pd.DataFrame) -> dict[str, Any]:
    """Distinct invoice/customer denominators and complete invoice values."""
    b = analyze_basket_sizes(d)
    c = analyze_customer_spending(d)
    total = float(d.LineTotal.sum())
    return {
        'GrossPurchaseValue': total, 'Transactions': len(b), 'Customers': len(c),
        'Products': int(d.StockCode.nunique()), 'Countries': int(d.Country.nunique()),
        'Units': int(d.Quantity.sum()), 'AverageOrderValue': total / len(b),
        'MedianOrderValue': float(b.GrossPurchaseValue.median()),
        'AverageCustomerSpend': total / len(c), 'MedianCustomerSpend': float(c.median()),
        'AverageDistinctProductsPerInvoice': float(b.DistinctProducts.mean()),
        'AverageUnitsPerInvoice': float(b.Units.mean()),
        'AverageTransactionsPerCustomer': len(b) / len(c),
        'HighestTransactionValue': float(b.GrossPurchaseValue.max()),
        'HighestCustomerSpend': float(c.max()),
        'DateStart': str(d.InvoiceDate.min()), 'DateEnd': str(d.InvoiceDate.max()),
    }


def analyze_countries(d: pd.DataFrame) -> pd.DataFrame:
    """Keep every valid record in overall country totals."""
    t = d.groupby('Country').agg(
        Transactions=('InvoiceNo', 'nunique'), Customers=('CustomerID', 'nunique'),
        GrossPurchaseValue=('LineTotal', 'sum'), Units=('Quantity', 'sum'))
    t['AverageOrderValue'] = t.GrossPurchaseValue / t.Transactions
    t['GrossValueSharePct'] = 100 * t.GrossPurchaseValue / d.LineTotal.sum()
    t['TransactionSharePct'] = 100 * t.Transactions / d.InvoiceNo.nunique()
    return t.sort_values(['GrossPurchaseValue', 'Transactions'], ascending=False)


def analyze_products(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Modal description, ties resolved lexicographically (case-sensitive)."""
    counts = d.groupby(['StockCode', 'Description'], dropna=False).size().rename('Rows').reset_index()
    counts = counts.sort_values(['StockCode', 'Rows', 'Description'],
                                ascending=[True, False, True], kind='stable')
    names = counts.drop_duplicates('StockCode').set_index('StockCode').Description
    t = d.groupby('StockCode').agg(
        Units=('Quantity', 'sum'), GrossPurchaseValue=('LineTotal', 'sum'),
        Transactions=('InvoiceNo', 'nunique'), Customers=('CustomerID', 'nunique'),
        DescriptionVariants=('Description', 'nunique'),
        LargestLineValue=('LineTotal', 'max'))
    t['Description'] = names
    t['ExclusionReason'] = t.index.to_series().map(NON_MERCHANDISE).fillna('')
    t['Merchandise'] = t.ExclusionReason.eq('')
    t['LargestLineSharePct'] = 100 * t.LargestLineValue / t.GrossPurchaseValue
    return t.sort_index(), counts.loc[counts.StockCode.isin(t.index[t.DescriptionVariants.gt(1)])]


def analyze_monthly_trends(d: pd.DataFrame) -> pd.DataFrame:
    """Year-month groups; MoM only between adjacent boundary-complete months.

    'Complete' means within observed calendar-day boundaries, not proof of
    complete source coverage. First/last timestamps within a day are not enough
    to prove missing business hours.
    """
    b = analyze_basket_sizes(d)
    month = b.InvoiceDate.dt.to_period('M')
    t = b.groupby(month).agg(
        GrossPurchaseValue=('GrossPurchaseValue', 'sum'),
        Transactions=('GrossPurchaseValue', 'size'), Customers=('CustomerID', 'nunique'),
        Units=('Units', 'sum'))
    t = t.reindex(pd.period_range(month.min(), month.max(), freq='M'), fill_value=0)
    first, last = d.InvoiceDate.min().normalize(), d.InvoiceDate.max().normalize()
    t['CompleteCalendarBoundary'] = [(p.start_time.normalize() >= first and
                                      p.end_time.normalize() <= last) for p in t.index]
    t['ObservedActiveDays'] = d.groupby(d.InvoiceDate.dt.to_period('M')).InvoiceDay.nunique().reindex(t.index, fill_value=0)
    t['AverageOrderValue'] = t.GrossPurchaseValue / t.Transactions.replace(0, np.nan)
    comparable = t.CompleteCalendarBoundary & t.CompleteCalendarBoundary.shift(1, fill_value=False)
    for column in ('GrossPurchaseValue', 'Transactions', 'Customers', 'AverageOrderValue'):
        t[column + 'MoMPct'] = t[column].pct_change(fill_method=None).mul(100).where(comparable)
    t.index = t.index.astype(str)
    t.index.name = 'YearMonth'
    return t


def analyze_time_patterns(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Count distinct invoices by earliest recorded invoice timestamp.

    Calendar-day exposure includes days without activity; active-day exposure
    includes recorded purchase dates only. Neither identifies opening hours.
    """
    b = analyze_basket_sizes(d)
    dates = pd.date_range(d.InvoiceDate.min().normalize(), d.InvoiceDate.max().normalize())
    weekday = b.groupby(b.InvoiceDate.dt.dayofweek).size().reindex(range(7), fill_value=0).to_frame('Transactions')
    weekday['CalendarDaysInWindow'] = pd.Series(dates.dayofweek).value_counts().reindex(range(7), fill_value=0)
    weekday['ActiveDays'] = b.groupby(b.InvoiceDate.dt.dayofweek).InvoiceDate.agg(lambda x: x.dt.normalize().nunique()).reindex(range(7), fill_value=0)
    weekday['TransactionsPerCalendarDay'] = weekday.Transactions / weekday.CalendarDaysInWindow
    weekday.index = pd.Index(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'], name='Weekday')
    hourly = b.groupby(b.InvoiceDate.dt.hour).size().reindex(range(24), fill_value=0).to_frame('Transactions')
    hourly.index.name = 'RecordedHour'
    heat = pd.crosstab(b.InvoiceDate.dt.dayofweek, b.InvoiceDate.dt.hour).reindex(index=range(7), columns=range(24), fill_value=0)
    heat.index = weekday.index
    return weekday, hourly, heat


def describe_values(values: pd.Series) -> pd.Series:
    """Distribution statistics including requested tail percentiles/skewness."""
    result = values.describe(percentiles=[.25, .5, .75, .9, .95, .99])
    result['skewness'] = values.skew()
    return result


def analyze_customer_concentration(spending: pd.Series) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Descending gross spend; ceil(N*p) customers, minimum prefix reaching 80%."""
    if spending.empty or spending.le(0).any():
        raise ValueError('Concentration needs positive customer spending.')
    ordered = spending.rename_axis('CustomerID').reset_index(name='GrossPurchaseValue')
    ordered = ordered.sort_values(['GrossPurchaseValue', 'CustomerID'], ascending=[False, True])
    values = ordered.GrossPurchaseValue.reset_index(drop=True)
    n = len(values)
    curve = pd.DataFrame({'CustomerPct': np.arange(1, n + 1) / n * 100,
                          'GrossValuePct': values.cumsum() / values.sum() * 100})
    prefix = int(np.searchsorted(curve.GrossValuePct.to_numpy(), 80, side='left') + 1)
    summary = {'rounding': 'ceil(N * percentage), at least one customer',
               'CustomersFor80Pct': prefix, 'CustomerPctFor80Pct': 100 * prefix / n}
    for p in (1, 5, 10, 20):
        count = math.ceil(n * p / 100)
        summary[f'Top{p}Pct'] = {'customers': count,
                                'GrossValueSharePct': 100 * float(values.iloc[:count].sum()) / float(values.sum())}
    return curve, summary


def analyze_outlier_impact(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Label alternatives; never change selected data or call them net revenue."""
    scenarios = {'Primary': d,
                 'Exclude identified extreme invoices': d.loc[~d.InvoiceNo.isin(EXTREME_INVOICES)],
                 'Remove exact duplicates': d.drop_duplicates(subset=list(REQUIRED_COLUMNS))}
    metrics, months, products, spending = {}, {}, {}, {}
    for name, frame in scenarios.items():
        metrics[name] = calculate_business_metrics(frame)
        months[name] = analyze_monthly_trends(frame).GrossPurchaseValue
        p, _ = analyze_products(frame)
        products[name] = p.loc[p.Merchandise].sort_values(['Units', 'StockCode'], ascending=[False, True]).head(10).reset_index()[['StockCode','Description','Units','GrossPurchaseValue']]
        spending[name] = describe_values(analyze_customer_spending(frame))
    return {'metrics': pd.DataFrame(metrics).T,
            'monthly': pd.DataFrame(months), 'customer_distributions': pd.DataFrame(spending),
            'product_rankings': pd.concat(products, names=['Scenario','Rank']).reset_index()}


def run_analysis(cleaned: pd.DataFrame) -> dict[str, Any]:
    """Single source of analytical calculations shared with the notebook/CLI."""
    d = prepare_eda_data(cleaned)
    b = analyze_basket_sizes(d)
    c = analyze_customer_spending(d)
    products, variants = analyze_products(d)
    weekday, hourly, heat = analyze_time_patterns(d)
    curve, concentration = analyze_customer_concentration(c)
    tables = {
        'country_analysis': analyze_countries(d), 'product_performance': products,
        'monthly_trends': analyze_monthly_trends(d), 'weekday_analysis': weekday,
        'hourly_analysis': hourly,
        'transaction_summary': describe_values(b.GrossPurchaseValue).to_frame('GrossPurchaseValue'),
        'customer_spending_summary': describe_values(c).to_frame('GrossPurchaseValue'),
        'basket_summary': b[['Units','DistinctProducts','Lines','GrossPurchaseValue']].describe(percentiles=[.25,.5,.75,.9,.95,.99]),
    }
    sensitivity = analyze_outlier_impact(d)
    tables['sensitivity_analysis'] = sensitivity['metrics']
    tables['sensitivity_monthly'] = sensitivity['monthly']
    tables['sensitivity_product_rankings'] = sensitivity['product_rankings']
    tables['sensitivity_customer_distributions'] = sensitivity['customer_distributions']
    tables['product_description_variants'] = variants
    tables['non_merchandise_entries'] = products.loc[~products.Merchandise]
    conflicts = invoice_consistency(d)
    tables['invoice_consistency_issues'] = conflicts
    baseline = {'Rows':len(cleaned), 'Columns':len(cleaned.columns),
                'MissingDescriptions':int(cleaned.Description.isna().sum()),
                'ExactDuplicates':int(cleaned.duplicated().sum()),
                'MaxQuantity':int(d.Quantity.max()), 'MaxUnitPrice':float(d.UnitPrice.max()),
                'MaxLineValue':float(d.LineTotal.max())}
    totals = {'invoice': b.GrossPurchaseValue.sum(), 'customer':c.sum(),
              'country':tables['country_analysis'].GrossPurchaseValue.sum(),
              'month':tables['monthly_trends'].GrossPurchaseValue.sum(),
              'product':products.GrossPurchaseValue.sum()}
    if not all(np.isclose(v,d.LineTotal.sum(),rtol=1e-12,atol=1e-6) for v in totals.values()):
        raise ValueError('Analytical totals failed reconciliation')
    summary = {'baseline':baseline, 'kpis':calculate_business_metrics(d),
               'concentration':concentration, 'reconciled_totals':{k:float(v) for k,v in totals.items()},
               'product_identity':{'multiple_description_codes':int(products.DescriptionVariants.gt(1).sum()),
                                   'tie_rule':'Most frequent, then lexicographically smallest description',
                                   'exclusions':NON_MERCHANDISE,
                                   'excluded_gross_value':float(products.loc[~products.Merchandise].GrossPurchaseValue.sum()),
                                   'merchandise_gross_value':float(products.loc[products.Merchandise].GrossPurchaseValue.sum())},
               'invoice_conflict_count':len(conflicts)}
    result = {'data':d, 'baskets':b, 'spending':c, 'heatmap':heat, 'curve':curve,
              'tables':tables, 'summary':summary}
    summary['insights'] = build_business_insights(result)
    return result


def build_business_insights(result: dict[str, Any]) -> list[dict[str, str]]:
    """Evidence, proposed action and uncertainty kept separate in every insight."""
    t = result['tables']; k = result['summary']['kpis']
    country = t['country_analysis']; top = country.iloc[0]
    international = country.drop(index='United Kingdom', errors='ignore').iloc[0]
    international_name = country.drop(index='United Kingdom', errors='ignore').index[0]
    products = t['product_performance'].loc[lambda x: x.Merchandise]
    quantity = products.sort_values('Units', ascending=False).iloc[0]
    reach = products.sort_values('Transactions', ascending=False).iloc[0]
    complete = t['monthly_trends'].loc[lambda x: x.CompleteCalendarBoundary]
    best = complete.GrossPurchaseValue.idxmax()
    w, h = t['weekday_analysis'], t['hourly_analysis']
    concentration = result['summary']['concentration']
    alternative = t['sensitivity_analysis'].loc['Exclude identified extreme invoices']
    loss = k['GrossPurchaseValue'] - alternative.GrossPurchaseValue
    rows = [
        ('Market concentration', f"{country.index[0]} contributes {top.GrossValueSharePct:.2f}% of Gross Purchase Value and {top.TransactionSharePct:.2f}% of transactions.",
         'Activity depends heavily on one recorded market.', 'Review retention and operational resilience in the largest market.', 'Only identified-customer positive purchases are covered.'),
        ('International order sizes', f"{international_name}: {international.GrossPurchaseValue:,.2f} Gross Purchase Value; AOV {international.AverageOrderValue:,.2f} across {int(international.Transactions)} invoices and {int(international.Customers)} customers.",
         'Large international orders may merit account-level review.', 'Validate account mix before a market-expansion pilot.', 'Small customer samples do not establish broad market demand.'),
        ('Product quantity sensitivity', f"{quantity.Description}: {int(quantity.Units):,} units, {int(quantity.Transactions)} invoice(s); largest line contributes {quantity.LargestLineSharePct:.2f}% of its value.",
         'Headline unit rank can depend on a single extreme order.', 'Review return context before inventory commitments.', 'The leading extreme purchase has a cancellation candidate; no netting is done.'),
        ('Broad product reach', f"{reach.Description} appears in {int(reach.Transactions):,} distinct invoices.",
         'Invoice reach complements rankings by units and value.', 'Use reach alongside order sizes when reviewing replenishment.', 'Recorded reach is not proof of future demand or profit.'),
        ('Complete-month peak', f"{best}: {complete.loc[best,'GrossPurchaseValue']:,.2f} Gross Purchase Value and {int(complete.loc[best,'Transactions']):,} invoices.",
         'Observed activity is higher in this complete calendar month.', 'Review staffing and stock capacity for comparable campaigns.', 'About one year cannot prove recurring annual seasonality; final December is partial.'),
        ('Recorded activity timing', f"Peak weekday {w.Transactions.idxmax()}: {int(w.Transactions.max()):,} invoices; peak recorded hour {h.Transactions.idxmax():02d}:00: {int(h.Transactions.max()):,} invoices.",
         'Recorded invoice creation has time-of-week concentration.', 'Compare these peaks with fulfillment workload before staffing changes.', 'Timezone and browsing times are unknown; missing activity does not prove closure.'),
        ('Customer concentration', f"Top 20% (rounded up) contribute {concentration['Top20Pct']['GrossValueSharePct']:.2f}%; {concentration['CustomersFor80Pct']} customers ({concentration['CustomerPctFor80Pct']:.2f}%) reach 80%.",
         'Spending is concentrated, but the literal 80/20 rule does not hold.', 'Review service continuity for major accounts without assigning segments.', 'Gross spending includes unreconciled returns and extreme orders.'),
        ('Mean versus typical order', f"Mean invoice value {k['AverageOrderValue']:,.2f}; median {k['MedianOrderValue']:,.2f}.",
         'Large invoices pull the average above the typical midpoint.', 'Report both statistics in planning dashboards.', 'The arithmetic mean is not the value of every order.'),
        ('Typical shopping basket', f"Median basket has {result['baskets'].DistinctProducts.median():.0f} distinct products; mean {k['AverageDistinctProductsPerInvoice']:.2f}; mean units {k['AverageUnitsPerInvoice']:.2f}.",
         'Distinct products, rows and units measure different fulfillment needs.', 'Consider product variety and unit volume separately in packing plans.', 'Basket size does not establish cross-product affinity.'),
        ('Extreme invoice exposure', f"Excluding only the two identified invoices reduces Gross Purchase Value by {loss:,.2f} ({100*loss/k['GrossPurchaseValue']:.2f}%) and AOV to {alternative.AverageOrderValue:,.2f}.",
         'A small number of purchases affect headline averages and rankings.', 'Carry this sensitivity into future RFM discussions; seek approval before policy changes.', 'This scenario is not corrected net revenue and is not the selected dataset.'),
    ]
    return [dict(zip(['topic','observation','interpretation','proposed_action','limitation'], r)) for r in rows]


def export_analysis(result: dict[str, Any]) -> None:
    """Export aggregate tables; omit individual customer IDs from saved reports."""
    folder = PROJECT_ROOT / 'reports/tables/eda'
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in result['tables'].items():
        table.to_csv(folder / f'{name}.csv', index=True, encoding='utf-8')
    (PROJECT_ROOT / 'reports/eda_summary.json').write_text(
        json.dumps(result['summary'], indent=2, allow_nan=False) + '\n')


def main() -> None:
    """Regenerate EDA reports/figures without writing raw or cleaned data."""
    from src.visualization import create_eda_figures
    cleaned = load_cleaned_data()
    result = run_analysis(cleaned)
    export_analysis(result)
    figures = create_eda_figures(result)
    print(json.dumps(result['summary'],indent=2))
    print('Exported figures:',len(figures))


if __name__ == '__main__':
    main()
