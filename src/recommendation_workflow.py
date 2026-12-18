"""Reproducible Phase 7 orchestration with content-validated evaluation checkpoints."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT
from src.data_preprocessing import load_cleaned_data
from src.product_catalog import build_product_catalog, product_identity_analysis, build_product_aliases, resolve_product_query
from src.recommendation_engine import (RankingPolicy, prepare_purchase_interactions, build_customer_product_matrix,
    generate_product_neighbors, calculate_shared_customer_counts, calculate_product_similarity,
    save_recommendation_artifacts, sha256_file, write_json, MODEL_DIR, MAX_TOP_N)
from src.recommendation_evaluation import compare_recommendation_methods
from src.recommendation_predictor import load_recommendation_artifacts, recommend_products

TABLE_DIR = PROJECT_ROOT / 'reports/tables/recommendation'
SUMMARY_PATH = PROJECT_ROOT / 'reports/recommendation_summary.json'
EVALUATION_PATH = PROJECT_ROOT / 'reports/recommendation_evaluation_checkpoint.json'
EXAMPLE_QUERIES = ['WHITE HANGING HEART T-LIGHT HOLDER', 'JUMBO BAG RED RETROSPOT',
                   'REGENCY CAKESTAND 3 TIER', 'WORLD WAR 2 GLIDERS ASSTD DESIGNS', 'POPCORN HOLDER']


def evaluation_fingerprint() -> dict[str, str]:
    """Inputs and numerical implementation, independent of presentation changes."""
    files = ['src/product_catalog.py', 'src/recommendation_engine.py', 'src/recommendation_evaluation.py',
             'data/processed/online_retail_cleaned.csv']
    return {p: sha256_file(PROJECT_ROOT / p) for p in files}


def implementation_fingerprint() -> dict[str, str]:
    """Full training/export cache includes all implementation and installed versions."""
    files = ['src/recommendation_predictor.py', 'src/recommendation_workflow.py']
    return {**evaluation_fingerprint(), **{p: sha256_file(PROJECT_ROOT / p) for p in files},
            **{n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'scipy', 'scikit-learn']}}


def verify_source_data() -> pd.DataFrame:
    """Verify official hashes/types and actual expected baseline before any fitting."""
    originals = json.loads((PROJECT_ROOT / 'reports/source_sha256.json').read_text())
    for name, digest in originals.items():
        if sha256_file(PROJECT_ROOT / name) != digest:
            raise ValueError(f'Protected source changed: {name}')
    rfm_metadata = json.loads((PROJECT_ROOT / 'reports/rfm_metadata.json').read_text())
    if sha256_file(PROJECT_ROOT / rfm_metadata['input_dataset']) != rfm_metadata['input_sha256']:
        raise ValueError('Approved cleaned data hash differs.')
    data = load_cleaned_data()
    observed = (len(data), data.CustomerID.nunique(), data.InvoiceNo.nunique(), data.StockCode.nunique(), int(data.Description.isna().sum()))
    if observed != (397884, 4338, 18532, 3665, 0) or not np.isclose((data.Quantity * data.UnitPrice).sum(), 8911407.904, rtol=0, atol=1e-7):
        raise ValueError(f'Cleaned baseline differs: {observed}')
    return data


def load_or_evaluate(data: pd.DataFrame, force: bool = False) -> tuple[dict[str, Any], float, bool]:
    """Reuse verified finished evaluation rather than retuning against test repeatedly."""
    expected = evaluation_fingerprint()
    versions = {n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'scipy', 'scikit-learn']}
    if EVALUATION_PATH.exists() and not force:
        try:
            previous = json.loads(EVALUATION_PATH.read_text())
            if previous['fingerprint'] == expected and previous.get('versions') == versions:
                result = previous['results']
                assert previous['results_sha256'] == hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
                assert len(result['validation_results']) == 9 and len(result['test_results']) == 3
                assert result['test_case_report']['evaluated_queries'] > 0
                return result, previous['elapsed_seconds'], True
        except (ValueError, KeyError, AssertionError):
            pass
    started = perf_counter()
    result = compare_recommendation_methods(data)
    elapsed = perf_counter() - started
    write_json(EVALUATION_PATH, {'fingerprint': expected, 'versions': versions, 'results': result, 'results_sha256': hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest(), 'elapsed_seconds': elapsed})
    return result, elapsed, False


def load_recommendation_report() -> dict[str, Any]:
    """Validated saved report; missing/corrupt tables invalidate the export cache."""
    summary = json.loads(SUMMARY_PATH.read_text())
    if summary['implementation_fingerprint'] != implementation_fingerprint():
        raise ValueError('Recommendation implementation changed; regenerate reports.')
    bundle = load_recommendation_artifacts()
    if summary['artifact_metadata_sha256'] != sha256_file(MODEL_DIR / 'recommendation_metadata.json'):
        raise ValueError('Saved recommendation artifacts changed.')
    for name, digest in summary['report_sha256'].items():
        if sha256_file(PROJECT_ROOT / name) != digest:
            raise ValueError(f'Recommendation report changed: {name}')
    return summary


def manual_similarity_examples(binary: dict[str, Any], catalog: pd.DataFrame,
                               neighbors: dict[int, dict[str, np.ndarray]]) -> list[dict[str, Any]]:
    """Two actual pairs, including a one-customer perfect-cosine pair if present."""
    codes = binary['codes']; index = {c: i for i, c in enumerate(codes)}
    q = index['85123A']
    pairs = [(q, int(neighbors[q]['indices'][0]))]
    counts = np.asarray(binary['matrix'].sum(axis=0)).ravel()
    rare = np.flatnonzero(counts == 1)
    rare_support = calculate_shared_customer_counts(binary['matrix'], rare).toarray()
    for pos, item in enumerate(rare):
        partners = [int(v) for v in rare if v != item and rare_support[pos, v] == 1]
        if partners:
            pairs.append((int(item), partners[0]));break
    if len(pairs) < 2:
        pairs.append((index['85099B'], int(neighbors[index['85099B']]['indices'][0])))
    lookup = catalog.set_index('StockCode')
    results = []
    for a, b in pairs:
        av = binary['matrix'][:, a].astype(np.int64)
        bv = binary['matrix'][:, b].astype(np.int64)
        shared = int(av.multiply(bv).sum()); ca = int(av.sum()); cb = int(bv.sum())
        manual = shared / np.sqrt(ca * cb)
        computed = float(calculate_product_similarity(binary['matrix'].T.tocsr(), [a])[0, b])
        if not np.isclose(manual, computed, rtol=1e-12, atol=1e-14):
            raise ValueError('Manual cosine check failed.')
        results.append({'StockCodeA': codes[a], 'ProductA': str(lookup.loc[codes[a], 'CanonicalDescription']),
                        'StockCodeB': codes[b], 'ProductB': str(lookup.loc[codes[b], 'CanonicalDescription']),
                        'CustomersA': ca, 'CustomersB': cb, 'SharedCustomers': shared,
                        'ManualCosine': float(manual), 'ProgrammaticCosine': computed})
    return results


def recommendation_insights(summary: dict[str, Any]) -> list[dict[str, str]]:
    """Evidence-backed observations with proposed business uses and clear limits."""
    stats=summary['matrix_statistics']; evaluation=summary['evaluation']; test=evaluation['test_results']; cf, pop=test[:2]
    identity=summary['product_identity']; coverage=summary['full_catalog_coverage']; examples=summary['examples']
    items=[
        ('Product identity',f"{identity['MultipleOriginalDescriptions']} codes have multiple original names; {identity['NormalizedNamesWithMultipleCodes']} normalized names map to multiple codes.", 'Use code-disambiguated search to reduce catalog confusion.', 'Different codes are not proven interchangeable.'),
        ('Service filtering',f"{summary['filtering']['ExcludedRows']} service rows across {summary['filtering']['ExcludedProducts']} codes are excluded.",'Keep charges out of product discovery.','Original gross-purchase/segmentation histories stay unchanged.'),
        ('Sparse purchase history',f"Matrix sparsity is {stats['Sparsity']:.2%}; {stats['NonzeroInteractions']:,} customer/product histories are observed.",'Use sparse storage and evidence-aware results.','An unobserved item is not a disliked item.'),
        ('Rare items',f"{summary['single_customer_merchandise_products']} merchandise products have one purchasing customer.",'Flag weak histories and keep fallback labels explicit.','Perfect cosine can rest on one customer.'),
        ('Ranking selection',f"Validation selected {evaluation['selected_policy']['name']} from eight prespecified collaborative candidates.",'Favor supported overlap when proposing cross-sell pilots.','The tested alpha grid is modest, not exhaustive.'),
        ('Ranking quality',f"Test NDCG@5 is {cf['NDCG@5']:.4f} versus popularity {pop['NDCG@5']:.4f}.",'Pilot the ranked list and measure prospective outcomes.','Offline next-invoice relevance is not causal uplift.'),
        ('Relevant items per display',f"Test Precision@5 is {cf['Precision@5']:.2%} versus popularity {pop['Precision@5']:.2%}.",'Measure usefulness of the five product positions.','No calibrated purchase probabilities are produced.'),
        ('Hit-rate trade-off',f"Test Hit Rate@5 is {cf['HitRate@5']:.2%}; popularity is {pop['HitRate@5']:.2%}.",'Track several metrics before choosing deployment targets.','The method does not improve every metric.'),
        ('Catalog discovery',f"Held-out catalog coverage is {cf['CatalogCoverage']:.2%} versus popularity {pop['CatalogCoverage']:.2%}.",'Consider broader product exposure in discovery experiments.','Coverage does not establish sales or fairness.'),
        ('New-customer exposure',f"{evaluation['test_case_report']['unseen_customer_rate']:.2%} of held-out merchandise customers lack historical purchases.",'Provide product-search/popularity entry points for new shoppers.','Returning-customer evaluation excludes these cases.'),
        ('Inventory hypotheses',f"{examples[1]['matched_product']['product_name']} has five supported product-to-product neighbors.",'Review co-purchased product availability and possible bundles.','No stock status, substitution or bundle uplift is known.'),
        ('Evidence coverage',f"{coverage['FiveSupportedRate']:.2%} of the full merchandise catalog receives five supported neighbors.",'Expose partial-result and fallback states clearly.','Historical merchandise eligibility is not current inventory availability.'),
    ]
    return [dict(zip(['topic','evidence','proposed_action','limitation'],row)) for row in items]


def run_recommendation_analysis(force: bool = False) -> dict[str, Any]:
    """Finish analysis/evaluation/artifacts; cached default never retrains at inference."""
    if not force and SUMMARY_PATH.exists():
        try:
            summary=load_recommendation_report()
            return summary
        except (OSError, ValueError, KeyError):
            pass
    data = verify_source_data()
    catalog_start=perf_counter()
    catalog = build_product_catalog(data)
    identity = product_identity_analysis(data, catalog)
    catalog_seconds=perf_counter()-catalog_start
    eligible = catalog.loc[catalog.RecommendationEligible]
    excluded = catalog.loc[~catalog.RecommendationEligible]
    started = perf_counter()
    interactions = prepare_purchase_interactions(data, catalog)
    binary = build_customer_product_matrix(interactions)
    frequency = build_customer_product_matrix(interactions, 'invoice_frequency', binary['codes'])
    log = build_customer_product_matrix(interactions, 'log_frequency', binary['codes'])
    matrix_seconds = perf_counter() - started
    evaluation, evaluation_seconds, reused = load_or_evaluate(data, force=force)
    policy = RankingPolicy(**evaluation['selected_policy'])
    started = perf_counter()
    neighbors = generate_product_neighbors(binary, log['matrix'], catalog, policy)
    preparation_seconds = perf_counter() - started
    coverage = {'CatalogProducts': len(binary['codes']), 'QueryCoverage': float(np.mean([bool(len(n['indices'])) for n in neighbors.values()])),
                'FiveSupportedRate': float(np.mean([len(n['indices']) >= 5 for n in neighbors.values()])),
                'AverageSupportedAt5': float(np.mean([min(5, len(n['indices'])) for n in neighbors.values()])),
                'NoSupportedNeighbors': int(sum(len(n['indices']) == 0 for n in neighbors.values())),
                'FewerThanFiveSupported': int(sum(len(n['indices']) < 5 for n in neighbors.values()))}
    metadata = save_recommendation_artifacts(catalog, binary, neighbors, policy, {
        'training_datetime_utc': datetime.now(timezone.utc).isoformat(),
        'training_source_sha256': sha256_file(PROJECT_ROOT / 'data/processed/online_retail_cleaned.csv'),
        'training_date_start': str(data.InvoiceDate.min()), 'training_date_end': str(data.InvoiceDate.max()),
        'evaluation_methodology': 'Complete chronological invoices; most recent historical invoice lexical-first seed -> first held-out merchandise invoice; fixed Precision denominator 5.',
        'evaluation': evaluation, 'customer_identifiers_saved': False,
        'known_limitations': ['Historical purchase overlap, not preferences, causation, substitutes or probabilities.',
            'No current inventory or product availability feed; catalog means historically eligible merchandise.',
            'Rare histories, popularity bias, unknown customers/products and temporal drift.',
            'Gross positive purchases with duplicates/extremes retained; no return reconciliation.',
            'One historical dataset, one temporal test period, no prospective uplift experiment.']})
    started=perf_counter();bundle=load_recommendation_artifacts();load_seconds=perf_counter()-started
    # Verify every saved neighbor array, not just five handpicked queries.
    for q, before in neighbors.items():
        for key in ['indices','cosine','support','scores']:
            np.testing.assert_array_equal(bundle['neighbors'][key][q,:len(before[key])],before[key])
    examples=[recommend_products(q,include_fallback=False) for q in EXAMPLE_QUERIES]
    if any(r['status']!='success' or len(r['recommendations'])!=5 for r in examples):
        raise ValueError('Required actual product example lacks five supported neighbors.')
    aliases=build_product_aliases(catalog)
    rare=eligible.loc[eligible.PurchasingCustomers.eq(1)].sort_values('StockCode').iloc[0]
    alias_product=catalog.loc[catalog.DescriptionCount.gt(1)&catalog.RecommendationEligible].sort_values('StockCode').iloc[0]
    alias_query=next(a for a in json.loads(alias_product.DescriptionAliases) if a!=alias_product.CanonicalDescription)
    search_queries=[str(rare.StockCode),alias_query,'HEART T-LIGHT HOLDER',EXAMPLE_QUERIES[0].lower(),
                    '85099B','WHITE HANGNG HEART T-LIGHT HOLDER','ZZZZZ NONEXISTENT PRODUCT 123456789','','POSTAGE']
    partial_code=next(binary['codes'][q] for q,n in neighbors.items() if len(n['indices'])<5)
    search_queries.append(partial_code)
    edge_examples=[recommend_products(q) for q in search_queries]
    warm_start=perf_counter()
    for n in range(100):recommend_products(EXAMPLE_QUERIES[n%5],include_fallback=False)
    warm_seconds=(perf_counter()-warm_start)/100
    manual=manual_similarity_examples(binary,catalog,neighbors)
    TABLE_DIR.mkdir(parents=True,exist_ok=True)
    tables={
        'product_catalog_summary':catalog,
        'merchandise_exclusions':excluded,
        'product_identity_analysis':pd.DataFrame([{'Metric':k,'Value':v} for k,v in identity.items() if isinstance(v,int)]),
        'interaction_matrix_statistics':pd.DataFrame([{'Weighting':'binary',**binary['statistics']},
            {'Weighting':'invoice_frequency',**frequency['statistics']},{'Weighting':'log_frequency',**log['statistics']}]),
        'recommendation_examples':pd.DataFrame([{'Query':r['query'],'QueryStockCode':r['matched_product']['stock_code'],**row} for r in examples for row in r['recommendations']]),
        'similarity_examples':pd.DataFrame(manual),
        'validation_method_comparison':pd.DataFrame(evaluation['validation_results']),
        'test_evaluation_metrics':pd.DataFrame(evaluation['test_results']),
        'recommendation_coverage':pd.DataFrame([coverage]),
        'shared_product_names':pd.DataFrame([{'NormalizedDescription':k,'StockCodes':json.dumps(v)} for k,v in identity['SharedNames'].items()]),
        'description_normalization_changes':catalog.loc[catalog.StockCode.isin(identity['NormalizationCollapsesCodes'])],
    }
    for name,table in tables.items():table.to_csv(TABLE_DIR/f'{name}.csv',index=False)
    sizes={p.name:p.stat().st_size for p in MODEL_DIR.iterdir() if p.is_file()}
    summary={'model_version':metadata['model_version'],'implementation_fingerprint':implementation_fingerprint(),
        'artifact_metadata_sha256':sha256_file(MODEL_DIR/'recommendation_metadata.json'),
        'report_sha256':{str(p.relative_to(PROJECT_ROOT)):sha256_file(p) for p in TABLE_DIR.glob('*.csv')},
        'product_identity':identity,'filtering':{'OriginalProducts':len(catalog),'ExcludedProducts':len(excluded),
            'ExcludedRows':int(excluded.Rows.sum()),'EligibleProducts':len(eligible),'Customers':len(binary['customers']),
            'RemainingRows':int(eligible.Rows.sum()),'RemainingDistinctInvoices':int(data.loc[data.StockCode.isin(eligible.StockCode)].InvoiceNo.nunique()),
            'RemainingUniqueCustomerProductInteractions':len(interactions),'ExcludedGrossPurchaseValue':float(excluded.GrossPurchaseValue.sum())},
        'matrix_statistics':binary['statistics'],'single_customer_merchandise_products':int(eligible.PurchasingCustomers.eq(1).sum()),
        'evaluation':evaluation,'manual_similarity_examples':manual,'examples':examples,'search_and_cold_start_examples':edge_examples,
        'full_catalog_coverage':coverage,'reload_all_neighbor_values_equal':True,'artifact_sizes_bytes':sizes,
        'performance_seconds':{'catalog_construction':catalog_seconds,'interaction_matrix_construction_all_three':matrix_seconds,
            'offline_evaluation':evaluation_seconds,'recommendation_preparation':preparation_seconds,
            'initial_artifact_loading':load_seconds,'average_warm_query_100_calls':warm_seconds},
        'evaluation_checkpoint_reused':reused,'max_top_n':MAX_TOP_N}
    summary['business_insights']=recommendation_insights(summary)
    write_json(SUMMARY_PATH,summary)
    return summary


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force',action='store_true',help='Explicitly recompute validation/test experiment and full-data neighbors.')
    args=parser.parse_args()
    summary=run_recommendation_analysis(force=args.force)
    from src.recommendation_visualization import create_recommendation_figures
    paths=create_recommendation_figures(summary)
    print(json.dumps({'selected_policy':summary['evaluation']['selected_policy'],'matrix':summary['matrix_statistics'],
        'test':summary['evaluation']['test_results'],'figures':[str(p) for p in paths]},indent=2))
