"""Chronological next-invoice evaluation; validation chooses policy, test stays held out."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.product_catalog import build_product_catalog, validate_product_data, identify_non_merchandise
from src.recommendation_engine import (RankingPolicy, prepare_purchase_interactions,
    build_customer_product_matrix, generate_neighbors_for_policies)


def prepare_temporal_evaluation_split(data: pd.DataFrame) -> dict[str, Any]:
    """80/10/10 of calendar days, complete invoices assigned by latest timestamp.

    Using invoice maxima ensures that no training line crosses a cutoff.
    Thirty source invoices have multiple times; dates are not split by line.
    """
    validate_product_data(data)
    start = data.InvoiceDate.min().normalize()
    end = data.InvoiceDate.max().normalize() + pd.DateOffset(days=1)
    days = (end - start).days
    if days < 10:
        raise ValueError('At least ten calendar days are required for three temporal splits.')
    train_end = start + pd.DateOffset(days=int(np.floor(days * .8)))
    validation_end = start + pd.DateOffset(days=int(np.floor(days * .9)))
    times = data.groupby('InvoiceNo').InvoiceDate.agg(['min', 'max'])
    train_codes = times.index[times['max'] < train_end]
    validation_codes = times.index[(times['max'] >= train_end) & (times['max'] < validation_end)]
    test_codes = times.index[times['max'] >= validation_end]
    frames = {'train': data.loc[data.InvoiceNo.isin(train_codes)].copy(),
              'validation': data.loc[data.InvoiceNo.isin(validation_codes)].copy(),
              'test': data.loc[data.InvoiceNo.isin(test_codes)].copy()}
    if any(frame.empty for frame in frames.values()):
        raise ValueError('The chronological split has an empty period.')
    report = {'calendar_start': str(start), 'calendar_end_exclusive': str(end),
              'train_end_exclusive': str(train_end), 'validation_end_exclusive': str(validation_end),
              'invoice_assignment': 'Latest timestamp; complete invoices stay together.',
              'invoices_crossing_cutoff': int(((times['min'] < train_end) & (times['max'] >= train_end) |
                                                (times['min'] < validation_end) & (times['max'] >= validation_end)).sum()),
              'periods': {name: {'rows': len(d), 'invoices': int(d.InvoiceNo.nunique()),
                                    'customers': int(d.CustomerID.nunique()), 'products': int(d.StockCode.nunique()),
                                    'first_line': str(d.InvoiceDate.min()), 'last_line': str(d.InvoiceDate.max())}
                         for name, d in frames.items()}}
    return {**frames, 'report': report}


def prepare_evaluation_cases(history: pd.DataFrame, held_out: pd.DataFrame,
                             historical_catalog: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One case per returning merchandise customer, first held-out invoice target.

    Seed = lexically first StockCode on the latest historical merchandise invoice.
    No future target informs seed choice. Other previously purchased products may
    be relevant (repeat purchases); unseen target codes remain denominator misses.
    Empty target sets after removing seed are excluded, not cherry-picked forward.
    """
    h = history.loc[~identify_non_merchandise(history)]
    f = held_out.loc[~identify_non_merchandise(held_out)]
    catalog_codes = set(historical_catalog.loc[historical_catalog.RecommendationEligible, 'StockCode'])
    hg = h.groupby('InvoiceNo', sort=True).agg(CustomerID=('CustomerID', 'first'), Time=('InvoiceDate', 'max'))
    fg = f.groupby('InvoiceNo', sort=True).agg(CustomerID=('CustomerID', 'first'), Time=('InvoiceDate', 'max'))
    last = hg.reset_index().sort_values(['Time', 'InvoiceNo'], kind='stable').drop_duplicates('CustomerID', keep='last').set_index('CustomerID')
    first = fg.reset_index().sort_values(['Time', 'InvoiceNo'], kind='stable').drop_duplicates('CustomerID', keep='first').set_index('CustomerID')
    hp = h.groupby('InvoiceNo').StockCode.agg(lambda x: sorted(set(x)))
    fp = f.groupby('InvoiceNo').StockCode.agg(lambda x: set(x))
    reasons = {'new_customer': 0, 'empty_target_after_seed_removal': 0, 'seed_not_in_historical_catalog': 0}
    cases = []
    for customer, row in first.iterrows():
        if customer not in last.index:
            reasons['new_customer'] += 1
            continue
        seed = hp.loc[last.loc[customer, 'InvoiceNo']][0]
        if seed not in catalog_codes:
            reasons['seed_not_in_historical_catalog'] += 1
            continue
        targets = fp.loc[row.InvoiceNo] - {seed}
        if not targets:
            reasons['empty_target_after_seed_removal'] += 1
            continue
        cases.append({'customer': str(customer), 'seed': str(seed), 'targets': set(targets),
                      'history_invoice': str(last.loc[customer, 'InvoiceNo']), 'target_invoice': str(row.InvoiceNo)})
    all_future_codes = set(f.StockCode)
    future_product_interactions = f[['CustomerID', 'StockCode']].drop_duplicates()
    report = {'held_out_merchandise_customers': len(first), 'evaluated_customers': len(cases), 'evaluated_queries': len(cases),
              'relevant_held_out_products': sum(len(c['targets']) for c in cases),
              'excluded_evaluation_cases': sum(reasons.values()), 'exclusion_reasons': reasons,
              'unseen_customer_rate': reasons['new_customer'] / len(first) if len(first) else 0.0,
              'unseen_distinct_product_rate': len(all_future_codes - catalog_codes) / len(all_future_codes) if all_future_codes else 0.0,
              'unseen_product_interaction_rate': float((~future_product_interactions.StockCode.isin(catalog_codes)).mean()) if len(future_product_interactions) else 0.0,
              'unseen_relevant_product_count': sum(len(c['targets'] - catalog_codes) for c in cases),
              'repeat_target_policy': 'Retain previously purchased targets; exclude only the seed.',
              'service_only_held_out_customers': int(held_out.CustomerID.nunique() - f.CustomerID.nunique())}
    return cases, report


def calculate_precision_at_k(predictions: Iterable[str], relevant: Iterable[str], k: int = 5) -> float:
    """Correct distinct hits divided by fixed k, even for fewer predictions."""
    return len(set(list(predictions)[:k]) & set(relevant)) / k


def calculate_recall_at_k(predictions: Iterable[str], relevant: Iterable[str], k: int = 5) -> float:
    """Distinct relevant hits divided by all targets, including unseen targets."""
    targets = set(relevant)
    return len(set(list(predictions)[:k]) & targets) / len(targets) if targets else 0.0


def calculate_hit_rate_at_k(predictions: Iterable[str], relevant: Iterable[str], k: int = 5) -> float:
    """One if any target is recommended, else zero."""
    return float(bool(set(list(predictions)[:k]) & set(relevant)))


def calculate_ndcg_at_k(predictions: Iterable[str], relevant: Iterable[str], k: int = 5) -> float:
    """Binary relevance with log2 rank discount and ideal ranking normalization."""
    targets = set(relevant)
    seen = set()
    gains = []
    for rank, code in enumerate(list(predictions)[:k]):
        gains.append(float(code in targets and code not in seen) / np.log2(rank + 2))
        seen.add(code)
    ideal = sum(1 / np.log2(i + 2) for i in range(min(k, len(targets))))
    return float(sum(gains) / ideal) if ideal else 0.0


def calculate_catalog_coverage(recommendations: Iterable[Iterable[str]], catalog_codes: Iterable[str]) -> float:
    """Fraction of historical eligible catalog exposed across evaluated queries."""
    catalog = set(catalog_codes)
    exposed = {c for items in recommendations for c in items} & catalog
    return len(exposed) / len(catalog) if catalog else 0.0


def popularity_ranking(catalog: pd.DataFrame) -> list[str]:
    """Only supplied historical counts; deterministic customer/invoice/code order."""
    return catalog.loc[catalog.RecommendationEligible].sort_values(
        ['PurchasingCustomers', 'PurchaseInvoices', 'StockCode'], ascending=[False, False, True], kind='stable').StockCode.tolist()


def popularity_predictions(seed: str, catalog: pd.DataFrame, top_n: int = 5,
                           excluded: Iterable[str] = ()) -> list[str]:
    """Name-diverse historical popularity; does not inspect held-out purchases."""
    lookup = catalog.set_index('StockCode')
    exclude = set(excluded) | {seed}
    seen = {str(lookup.loc[c, 'NormalizedDescription']) for c in exclude if c in lookup.index}
    unique, duplicates = [], []
    for code in popularity_ranking(catalog):
        if code in exclude:
            continue
        name = str(lookup.loc[code, 'NormalizedDescription'])
        if name in seen:
            duplicates.append(code)
        else:
            unique.append(code)
            seen.add(name)
    return (unique + duplicates)[:top_n]


def evaluate_recommendations(cases: list[dict[str, Any]], codes: list[str], catalog: pd.DataFrame,
                             neighbors: dict[int, dict[str, np.ndarray]] | None,
                             *, name: str, assisted: bool = False) -> dict[str, Any]:
    """Macro metrics on identical cases; fallback-assisted results are separate."""
    if not cases:
        raise ValueError('No eligible evaluation cases.')
    index = {c: i for i, c in enumerate(codes)}
    records, predictions, support_values, supported_counts = [], [], [], []
    fallback_queries = 0
    for case in cases:
        seed = case['seed']
        if neighbors is None:
            predicted = popularity_predictions(seed, catalog)
            supported_counts.append(0)
        else:
            n = neighbors[index[seed]]
            predicted = [codes[int(i)] for i in n['indices'][:5]]
            supported_counts.append(len(predicted))
            support_values.extend(int(v) for v in n['support'][:5])
            if assisted and len(predicted) < 5:
                extra = popularity_predictions(seed, catalog, 5 - len(predicted), excluded=predicted)
                fallback_queries += bool(extra)
                predicted += extra
        predictions.append(predicted)
        targets = case['targets']
        records.append([calculate_precision_at_k(predicted, targets), calculate_recall_at_k(predicted, targets),
                        calculate_hit_rate_at_k(predicted, targets), calculate_ndcg_at_k(predicted, targets)])
    means = np.mean(records, axis=0)
    return {'Method': name, 'Mode': 'fallback_assisted' if assisted else ('popularity' if neighbors is None else 'collaborative_only'),
            'Precision@5': float(means[0]), 'Recall@5': float(means[1]), 'HitRate@5': float(means[2]), 'NDCG@5': float(means[3]),
            'CatalogCoverage': calculate_catalog_coverage(predictions, codes),
            'QueryCoverage': float(np.mean([bool(p) for p in predictions])),
            'FiveSupportedRate': float(np.mean(np.array(supported_counts) == 5)),
            'AverageSupportedRecommendations': float(np.mean(supported_counts)),
            'AverageReturnedRecommendations': float(np.mean([len(p) for p in predictions])),
            'FallbackUsageRate': fallback_queries / len(cases),
            'AverageSharedCustomerSupport': float(np.mean(support_values)) if support_values else 0.0,
            'EvaluatedQueries': len(cases), 'RelevantHeldOutProducts': sum(len(c['targets']) for c in cases)}


def candidate_policies() -> list[RankingPolicy]:
    """A modest prespecified grid; final test never participates in selection."""
    return ([RankingPolicy()] + [RankingPolicy(f'B_min{m}', min_support=m) for m in [2, 3, 5]] +
            [RankingPolicy(f'C_alpha{a}', alpha=float(a)) for a in [2, 5, 10]] +
            [RankingPolicy('D_log_frequency', weighting='log_frequency')])


def build_historical_engine(history: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], Any]:
    """Fit catalog, counts and matrices from history only; no full-data catalog."""
    catalog = build_product_catalog(history)
    interactions = prepare_purchase_interactions(history, catalog)
    binary = build_customer_product_matrix(interactions)
    log = build_customer_product_matrix(interactions, 'log_frequency', binary['codes'])['matrix']
    return catalog, binary, log


def compare_recommendation_methods(data: pd.DataFrame) -> dict[str, Any]:
    """Tune eight policies on validation NDCG@5, then test selected policy once.

    Tie-breaks: Recall@5, five-supported rate, then policy name ascending. Baseline
    is diagnostic, not a switch away from required item collaborative filtering.
    """
    split = prepare_temporal_evaluation_split(data)
    catalog, binary, log = build_historical_engine(split['train'])
    cases, validation_cases = prepare_evaluation_cases(split['train'], split['validation'], catalog)
    code_index = {c: i for i, c in enumerate(binary['codes'])}
    policies = candidate_policies()
    generated = generate_neighbors_for_policies(binary, log, catalog, policies,
        query_indices=[code_index[c['seed']] for c in cases], max_neighbors=5)
    validation = [evaluate_recommendations(cases, binary['codes'], catalog, generated[p.name], name=p.name) for p in policies]
    validation.append(evaluate_recommendations(cases, binary['codes'], catalog, None, name='Popularity'))
    comparison = pd.DataFrame(validation)
    order = comparison.loc[comparison.Method.ne('Popularity')].sort_values(
        ['NDCG@5', 'Recall@5', 'FiveSupportedRate', 'Method'], ascending=[False, False, False, True], kind='stable')
    selected = next(p for p in policies if p.name == order.iloc[0].Method)
    validation_assisted = evaluate_recommendations(cases, binary['codes'], catalog, generated[selected.name], name=selected.name, assisted=True)
    # Selection is fixed before the following code touches held-out test outcomes.
    history = pd.concat([split['train'], split['validation']], ignore_index=True)
    test_catalog, test_binary, test_log = build_historical_engine(history)
    test_cases, test_case_report = prepare_evaluation_cases(history, split['test'], test_catalog)
    test_index = {c: i for i, c in enumerate(test_binary['codes'])}
    test_neighbors = generate_neighbors_for_policies(test_binary, test_log, test_catalog, [selected],
        query_indices=[test_index[c['seed']] for c in test_cases], max_neighbors=5)[selected.name]
    test_results = [evaluate_recommendations(test_cases, test_binary['codes'], test_catalog, test_neighbors, name=selected.name),
                    evaluate_recommendations(test_cases, test_binary['codes'], test_catalog, None, name='Popularity'),
                    evaluate_recommendations(test_cases, test_binary['codes'], test_catalog, test_neighbors, name=selected.name, assisted=True)]
    return {'selected_policy': asdict(selected), 'selection_rule': 'Validation NDCG@5, then Recall@5, five-supported rate, name.',
            'chronological_split': split['report'], 'validation_case_report': validation_cases,
            'test_case_report': test_case_report, 'validation_results': comparison.to_dict('records'),
            'validation_assisted': validation_assisted, 'test_results': test_results,
            'historical_catalog_sizes': {'validation_training': len(binary['codes']), 'test_training': len(test_binary['codes'])}}
