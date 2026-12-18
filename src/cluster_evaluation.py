"""Experimental clustering diagnostics only; never save fitted estimators/labels."""
from __future__ import annotations
import hashlib
import itertools
import json
import platform
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_samples, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             pairwise_distances)
from sklearn import config_context
from threadpoolctl import threadpool_limits

from src.data_loader import PROJECT_ROOT, REQUIRED_COLUMNS
from src.rfm import (load_rfm_features, create_rfm_features,
                     calculate_reference_date)
from src.data_preprocessing import load_cleaned_data
from src.eda import EXTREME_INVOICES
from src.feature_scaling import (compare_preprocessing, extract_rfm_features,
                                 build_preprocessing_pipelines, transform_rfm_features,
                                 PIPELINE_SPECS)

KMEANS_PARAMS = {'init': 'k-means++', 'random_state': 42, 'n_init': 20,
                'max_iter': 300, 'tol': .0001, 'algorithm': 'lloyd'}
SEEDS = list(range(10))
TABLE_DIR = PROJECT_ROOT / 'reports/tables/cluster_selection'


def fit_experimental_kmeans(X: Any, k: int, seed: int = 42) -> KMeans:
    """Fit in memory with one numerical thread and explicit initialization."""
    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or len(values) < k or k < 1 or not np.isfinite(values).all():
        raise ValueError('Invalid matrix or insufficient samples for requested K.')
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=k, **{**KMEANS_PARAMS, 'random_state': seed}).fit(values)


def evaluate_cluster_metrics(X: Any, model: KMeans, distances: Any = None) -> dict[str, Any]:
    """Full-data metrics in fitting geometry; undefined quantities return None."""
    values = np.asarray(X, dtype=float)
    labels = model.labels_
    sizes = np.bincount(labels, minlength=model.n_clusters)
    actual = len(np.unique(labels))
    result = {'Inertia': float(model.inertia_), 'Iterations': int(model.n_iter_),
              'ActualClusters': actual, 'ClusterSizes': sizes.tolist(),
              'MinSize': int(sizes.min()), 'MaxSize': int(sizes.max()),
              'MinPct': 100*float(sizes.min())/len(values),
              'MaxPct': 100*float(sizes.max())/len(values),
              'SizeRatio': float(sizes.max()/sizes.min()) if sizes.min() else None,
              'TinyClusterFlag': bool((sizes < .01*len(values)).any()),
              'IterationLimitReached': bool(model.n_iter_ >= KMEANS_PARAMS['max_iter']),
              'Silhouette': None, 'DaviesBouldin': None, 'CalinskiHarabasz': None}
    if 2 <= actual < len(values):
        with threadpool_limits(limits=1), config_context(working_memory=192):
            samples = (silhouette_samples(distances, labels, metric='precomputed')
                       if distances is not None else silhouette_samples(values, labels))
            result.update(Silhouette=float(samples.mean()),
                          DaviesBouldin=float(davies_bouldin_score(values, labels)),
                          CalinskiHarabasz=float(calinski_harabasz_score(values, labels)))
    return result


def evaluate_k_range(X: Any, pipeline: str, ks: Any = range(1, 11)) -> pd.DataFrame:
    """One full distance matrix per representation, reused across all K values.

    At 4,338 rows float64 distances occupy ~144 MiB; only one is retained.
    No sampled scores and no parallel nested BLAS/OpenMP workloads.
    """
    values = np.asarray(X, dtype=float)
    with threadpool_limits(limits=1):
        distances = pairwise_distances(values)
    np.fill_diagonal(distances, 0)
    rows = []
    for k in ks:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model = fit_experimental_kmeans(values, int(k))
        for warning in caught:
            warnings.warn(str(warning.message), warning.category)
        result = evaluate_cluster_metrics(values, model, distances)
        rows.append({'Pipeline': pipeline, 'K': int(k), **result,
                     'Warnings': '; '.join(str(w.message) for w in caught)})
    return pd.DataFrame(rows)


def primary_experiments(rfm: pd.DataFrame) -> dict[str, Any]:
    """Run the complete six-by-ten grid, without choosing a winner in advance."""
    prepared = compare_preprocessing(rfm)
    runs = []
    for name, X in prepared['matrices'].items():
        print(f'Evaluating pipeline {name}, K=1..10', flush=True)
        runs.append(evaluate_k_range(X, name))
    grid = pd.concat(runs, ignore_index=True)
    sizes = []
    for row in grid.itertuples():
        for cluster, count in enumerate(row.ClusterSizes):
            sizes.append({'Pipeline': row.Pipeline, 'K': row.K, 'Cluster': cluster,
                          'Customers': count, 'Percentage': 100*count/len(rfm)})
    improvements = grid[['Pipeline', 'K', 'Inertia']].copy()
    improvements['AbsoluteDrop'] = -improvements.groupby('Pipeline').Inertia.diff()
    improvements['PercentageDrop'] = -100*improvements.groupby('Pipeline').Inertia.pct_change()
    return {**prepared, 'grid': grid, 'sizes': pd.DataFrame(sizes),
            'improvements': improvements}


def evaluate_cluster_stability(rfm: pd.DataFrame, name: str, k: int,
                               seeds: list[int] = SEEDS) -> tuple[dict, pd.DataFrame]:
    """Initialization pairwise ARI, plus refitted 80% subsamples vs full fit.

    Preprocessing is refit inside every subsample. All original customers form
    a common evaluation set; ARI is invariant to arbitrary cluster numbering.
    Sorted size ranks compare size variation without pretending IDs align.
    """
    _, X = extract_rfm_features(rfm)
    pipe = build_preprocessing_pipelines()[name]
    Y = transform_rfm_features(pipe, X, fit=True)
    base = fit_experimental_kmeans(Y, k)
    labels = []
    rows = []
    for seed in seeds:
        model = fit_experimental_kmeans(Y, k, seed)
        labels.append(model.labels_)
        rows.append({'Pipeline': name, 'K': k, 'Kind': 'initialization', 'Seed': seed,
                     'ARI': adjusted_rand_score(base.labels_, model.labels_),
                     'SortedClusterSizes': sorted(np.bincount(model.labels_, minlength=k).tolist())})
        rng = np.random.default_rng(seed)
        positions = np.sort(rng.choice(len(X), size=max(k, int(.8*len(X))), replace=False))
        sub_pipe = build_preprocessing_pipelines()[name]
        sub_Y = transform_rfm_features(sub_pipe, X.iloc[positions], fit=True)
        sub_model = fit_experimental_kmeans(sub_Y, k, seed)
        prediction = sub_model.predict(np.asarray(transform_rfm_features(sub_pipe, X)))
        rows.append({'Pipeline': name, 'K': k, 'Kind': 'subsampling', 'Seed': seed,
                     'ARI': adjusted_rand_score(base.labels_, prediction),
                     'SortedClusterSizes': sorted(np.bincount(prediction, minlength=k).tolist())})
    pairwise = np.array([adjusted_rand_score(a, b) for a, b in itertools.combinations(labels, 2)])
    subset = np.array([r['ARI'] for r in rows if r['Kind'] == 'subsampling'])
    summary = {'Pipeline': name, 'K': k}
    for label, scores in [('Initialization', pairwise), ('Subsampling', subset)]:
        summary.update({label+'MeanARI': float(scores.mean()),
                        label+'MedianARI': float(np.median(scores)),
                        label+'MinARI': float(scores.min()),
                        label+'SDARI': float(scores.std(ddof=0))})
    return summary, pd.DataFrame(rows)


def aligned_ari(primary: pd.Series, alternative: pd.Series) -> tuple[float, int]:
    """Compare only shared CustomerID-indexed labels in the same explicit order."""
    if not primary.index.is_unique or not alternative.index.is_unique:
        raise ValueError('Customer IDs must be unique for alignment.')
    shared = primary.index.intersection(alternative.index).sort_values()
    if len(shared) < 2:
        raise ValueError('At least two shared customers are required for ARI.')
    return float(adjusted_rand_score(primary.loc[shared], alternative.loc[shared])), len(shared)


def scenario_features() -> dict[str, pd.DataFrame]:
    """Reuse approved RFM rules and reference date; no missing-history imputation."""
    data = load_cleaned_data()
    reference = calculate_reference_date(data)
    return {'A Primary': load_rfm_features(),
            'B Exclude extreme invoices': create_rfm_features(data.loc[~data.InvoiceNo.isin(EXTREME_INVOICES)], reference),
            'C Exact deduplication': create_rfm_features(data.drop_duplicates(subset=list(REQUIRED_COLUMNS)), reference)}


def diagnose_candidates(rfm: pd.DataFrame, prepared: dict, candidates: list[tuple[str, int]]) -> dict:
    """Transient numerical IDs, raw-member profiles, full sample silhouettes and stability."""
    profiles, samples, specials, stability, repetitions, sensitivities = [], [], [], [], [], []
    scenarios = scenario_features()
    for name, k in candidates:
        print(f'Diagnosing {name}, K={k}: 10 seeds + 10 subsamples + scenarios', flush=True)
        Y = prepared['matrices'][name]
        model = fit_experimental_kmeans(Y, k)
        with threadpool_limits(limits=1), config_context(working_memory=192):
            sample = silhouette_samples(Y, model.labels_)
        # Customer IDs never enter training. Profiles are arithmetic member means/medians.
        raw = rfm.copy(); raw['Cluster'] = model.labels_
        p = raw.groupby('Cluster')[['Recency','Frequency','Monetary']].agg(['mean','median'])
        p.columns = ['_'.join(c) for c in p.columns]
        p['Customers'] = raw.groupby('Cluster').size()
        p['MeanSilhouette'] = pd.Series(sample).groupby(model.labels_).mean()
        p['NegativeSilhouettePct'] = pd.Series(sample < 0).groupby(model.labels_).mean()*100
        p['Pipeline'], p['K'] = name, k
        profiles.append(p.reset_index())
        samples.append(pd.DataFrame({'Pipeline': name, 'K': k, 'Cluster': model.labels_, 'Silhouette': sample}))
        selected = raw.loc[raw.CustomerID.isin(['12346','16446','14646','12748'])].copy()
        selected['Pipeline'], selected['K'] = name, k
        specials.append(selected)
        stats, runs = evaluate_cluster_stability(rfm, name, k)
        stability.append(stats); repetitions.append(runs)
        base_labels = pd.Series(model.labels_, index=rfm.CustomerID)
        for scenario, frame in scenarios.items():
            ids, X = extract_rfm_features(frame)
            pipe = build_preprocessing_pipelines()[name]
            alternate = transform_rfm_features(pipe, X, fit=True)
            fitted = fit_experimental_kmeans(alternate, k)
            metrics = evaluate_cluster_metrics(alternate, fitted)
            ari, shared = aligned_ari(base_labels, pd.Series(fitted.labels_, index=ids))
            sensitivities.append({'Pipeline': name, 'K': k, 'Scenario': scenario,
                                  'Customers': len(frame), 'SharedCustomers': shared,
                                  'LostCustomers': len(rfm)-shared, 'SharedCustomerARI': ari, **metrics})
    return {'profiles': pd.concat(profiles, ignore_index=True),
            'silhouettes': pd.concat(samples, ignore_index=True),
            'specials': pd.concat(specials, ignore_index=True),
            'stability': pd.DataFrame(stability),
            'repetitions': pd.concat(repetitions, ignore_index=True),
            'sensitivity': pd.DataFrame(sensitivities)}


def strict_value(value: Any) -> Any:
    """Map undefined experimental metrics to JSON null, never NaN tokens."""
    if isinstance(value, dict): return {str(k): strict_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)): return [strict_value(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    return value


def save_tables(prepared: dict, diagnostics: dict | None = None) -> None:
    """Aggregate experimental reports; no model serialization or final labels."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    tables = {'feature_transformation_statistics': prepared['statistics'],
              'preprocessing_comparison': prepared['comparison'],
              'kmeans_experiments': prepared['grid'], 'cluster_sizes': prepared['sizes'],
              'inertia_improvements': prepared['improvements']}
    if diagnostics:
        tables.update(candidate_rfm_profiles=diagnostics['profiles'],
                      cluster_stability=diagnostics['stability'],
                      stability_repetitions=diagnostics['repetitions'],
                      sensitivity_analysis=diagnostics['sensitivity'],
                      special_customer_diagnostics=diagnostics['specials'])
    for name, table in tables.items():
        table.to_csv(TABLE_DIR / f'{name}.csv', index=False)




def shortlist_configurations(grid: pd.DataFrame) -> list[tuple[str, int]]:
    """Evidence-driven shortlist: unrestricted winner, broad all-log, selective
    standard/robust winners, and strongest broad K=4. 1% is diagnostic only;
    the unrestricted winner remains included even if it isolates extremes.
    """
    valid = grid.loc[grid.K.gt(1) & grid.Silhouette.notna()]
    broad = valid.loc[~valid.TinyClusterFlag]
    pools = [valid, broad.loc[broad.Pipeline.isin(['C','D'])],
             broad.loc[broad.Pipeline.eq('E')], broad.loc[broad.Pipeline.eq('F')],
             broad.loc[broad.K.eq(4)]]
    chosen = []
    for pool in pools:
        if pool.empty: continue
        row = pool.sort_values(['Silhouette','K','Pipeline'], ascending=[False,True,True]).iloc[0]
        item = (str(row.Pipeline), int(row.K))
        if item not in chosen: chosen.append(item)
    return chosen


def experiment_fingerprint() -> str:
    """Content hashes cover inputs, configuration, versions and implementation."""
    import scipy
    files = ['data/processed/rfm_features.csv', 'data/processed/online_retail_cleaned.csv',
             'src/feature_scaling.py', 'src/cluster_evaluation.py', 'src/rfm.py',
             'src/data_preprocessing.py', 'src/visualization.py']
    payload = {'hashes': {p: hashlib.sha256((PROJECT_ROOT/p).read_bytes()).hexdigest() for p in files},
               'python': platform.python_version(), 'numpy': np.__version__,
               'pandas': pd.__version__, 'sklearn': sklearn.__version__,
               'scipy': scipy.__version__, 'params': KMEANS_PARAMS, 'seeds': SEEDS,
               'pipelines': PIPELINE_SPECS, 'k_values': list(range(1,11)),
               'subsample_fraction': .8, 'silhouette': 'full data; Euclidean',
               'threads': 1, 'tiny_threshold_pct': 1}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def read_reports() -> dict[str, pd.DataFrame]:
    """Reload immutable numeric experiment reports, not fitted objects."""
    return {p.stem: pd.read_csv(p) for p in TABLE_DIR.glob('*.csv')}


def recommend_cluster_configuration(
    grid: pd.DataFrame, stability: pd.DataFrame, sensitivity: pd.DataFrame,
    profiles: pd.DataFrame | None = None,
    improvements: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Separate statistical separation from business granularity, without weights.

    Broad/stable is a diagnostic: no <1% cluster, initialization mean ARI>=.90,
    subsample mean>=.85, and worst alternative shared-ID ARI>=.85. These are
    declared practical guardrails, not universal scientific thresholds. Tiny
    clusters remain in reports for investigation. K=4 must pass independently.
    Business K=4 requires distinct raw-unit member profiles and diminishing
    within-pipeline inertia improvement after four; otherwise retain the
    parsimonious statistical option, or report an unavailable recommendation.
    """
    if grid.empty or stability.empty:
        raise ValueError('No shortlisted candidates available for recommendation.')
    candidates = stability.merge(grid, on=['Pipeline','K'], validate='one_to_one')
    if candidates.empty:
        raise ValueError('No shortlisted candidates match experimental results.')
    alternatives = sensitivity.loc[~sensitivity.Scenario.eq('A Primary')]
    worst = alternatives.groupby(['Pipeline','K']).SharedCustomerARI.min()
    candidates['WorstSensitivityARI'] = [worst.get((r.Pipeline,r.K), np.nan)
                                         for r in candidates.itertuples()]
    candidates['BroadStableDiagnostic'] = (~candidates.TinyClusterFlag
        & candidates.InitializationMeanARI.ge(.90)
        & candidates.SubsamplingMeanARI.ge(.85)
        & candidates.WorstSensitivityARI.ge(.85))
    credible = candidates.loc[candidates.BroadStableDiagnostic]
    if credible.empty:
        raise ValueError('No candidate passes diagnostics; no automatic recommendation.')
    statistical = credible.sort_values(['Silhouette','K'], ascending=[False,True]).iloc[0]
    fours = credible.loc[credible.K.eq(4)]
    four = (fours.sort_values('Silhouette',ascending=False).iloc[0]
            if not fours.empty else None)
    evidence = {'k4_passes_diagnostics': four is not None,
                'distinct_member_profiles': False,
                'diminishing_inertia_improvement_after_four': False}
    member_profiles = []
    if four is not None and profiles is not None and not profiles.empty and improvements is not None and not improvements.empty:
        p = profiles.loc[profiles.Pipeline.eq(four.Pipeline) & profiles.K.eq(4)]
        evidence['distinct_member_profiles'] = bool(len(p)==4
            and p.Recency_mean.nunique()>1 and p.Frequency_median.nunique()>1
            and p.Monetary_median.nunique()>1)
        curve = improvements.loc[improvements.Pipeline.eq(four.Pipeline)].set_index('K')
        if 4 in curve.index and 5 in curve.index:
            evidence['diminishing_inertia_improvement_after_four'] = bool(
                curve.loc[4,'PercentageDrop'] > curve.loc[5,'PercentageDrop'])
        member_profiles = p.to_dict('records')
    use_four = all(evidence.values())
    business = four if use_four else statistical
    alternative_pool = credible.loc[~(credible.Pipeline.eq(business.Pipeline)
                                     & credible.K.eq(business.K))]
    alternative = (alternative_pool.sort_values('Silhouette',ascending=False).iloc[0]
                   if not alternative_pool.empty else None)
    method, scaling = PIPELINE_SPECS[business.Pipeline]
    recommendation = {
        'status': 'Phase 5 recommendation pending Phase 6 confirmation',
        'recommended_pipeline': business.Pipeline, 'recommended_k': int(business.K),
        'transformation': method,
        'columns_to_transform': (['Recency','Frequency','Monetary'] if method=='all'
                                 else ['Frequency','Monetary'] if method=='frequency_monetary' else []),
        'scaling': scaling, 'feature_order': ['Recency','Frequency','Monetary'],
        'kmeans_parameters': KMEANS_PARAMS, 'evaluation': business.to_dict(),
        'best_supported_statistical': statistical.to_dict(),
        'best_supported_k4': four.to_dict() if four is not None else None,
        'k4_assessment': ('passes declared diagnostics' if four is not None
                          else 'no shortlisted K=4 candidate passes diagnostics'),
        'business_evidence': evidence, 'k4_raw_member_profiles': member_profiles,
        'alternative': alternative.to_dict() if alternative is not None else None,
        'rationale': (
            'Statistical separation and business granularity are reported separately. '
            'Choose the independently stable broad K=4 option for the internship '
            'objective only when actual raw-unit profiles distinguish activity/spend '
            'patterns and within-pipeline inertia gains diminish after four. Accept '
            'lower silhouette and somewhat lower stability for richer descriptive '
            'resolution; do not assign business labels. Otherwise prefer the stable '
            'parsimonious statistical option. DB/CH, negative silhouettes, raw profiles '
            'and sensitivity must be reviewed alongside this transparent rule, not '
            'combined into a weighted score.'),
        'guardrails': {'tiny_cluster_pct':1, 'init_mean_ari':.90,
                       'subsample_mean_ari':.85, 'worst_alternative_ari':.85},
        'limitations': ['Internal metrics depend on representation; they are not accuracy.',
                        'No unambiguous unique optimal K; four-way granularity is a business trade-off.',
                        'K=4 has lower silhouette and lower subsampling stability than simpler options.',
                        'ARI stability does not prove future generalization.',
                        'Gross spending includes unresolved cancellation exposure.',
                        'No final model, labels or final assignments exist.'],
    }
    return candidates, strict_value(recommendation)


def validate_cached_reports(summary: dict, root: Path, fingerprint: str) -> bool:
    """Reject stale, incomplete or corrupted report caches before reuse."""
    required = {
        'feature_transformation_statistics', 'preprocessing_comparison',
        'kmeans_experiments', 'inertia_improvements', 'cluster_sizes',
        'candidate_comparison', 'cluster_stability', 'sensitivity_analysis',
        'candidate_rfm_profiles', 'candidate_silhouette_values',
    }
    hashes = summary.get('report_hashes', {})
    if (summary.get('fingerprint') != fingerprint or not hashes
            or summary.get('primary_grid_rows') != 60
            or summary.get('scored_configurations') != 54):
        return False
    paths = {Path(p).stem for p in hashes}
    if not required.issubset(paths) or 'recommended_cluster_config' not in paths:
        return False
    try:
        return all((root/p).is_file() and hashlib.sha256((root/p).read_bytes()).hexdigest()==digest
                   for p,digest in hashes.items())
    except OSError:
        return False


def run_cluster_selection(*, force: bool = False) -> dict[str, Any]:
    """Run or content-validate a report-only cache; never persist a fitted model."""
    folder = PROJECT_ROOT / 'reports'
    summary_path = folder / 'cluster_selection_summary.json'
    fingerprint = experiment_fingerprint()
    if not force and summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text())
        except (ValueError, OSError):
            summary = {}
        if validate_cached_reports(summary, PROJECT_ROOT, fingerprint):
            print('Using content-validated Phase 5 experiment reports', flush=True)
            return {'tables': read_reports(), 'summary': summary,
                    'recommendation': json.loads((folder/'recommended_cluster_config.json').read_text())}
    rfm = load_rfm_features()
    metadata = json.loads((folder/'rfm_metadata.json').read_text())
    if hashlib.sha256((PROJECT_ROOT/'data/processed/rfm_features.csv').read_bytes()).hexdigest()!=metadata['output_sha256']:
        raise ValueError('RFM source hash differs from approved metadata.')
    prepared = primary_experiments(rfm)
    candidates = shortlist_configurations(prepared['grid'])
    diagnostics = diagnose_candidates(rfm, prepared, candidates)
    comparison, recommendation = recommend_cluster_configuration(
        prepared['grid'], diagnostics['stability'], diagnostics['sensitivity'],
        diagnostics['profiles'], prepared['improvements'])
    save_tables(prepared, diagnostics)
    comparison.to_csv(TABLE_DIR/'candidate_comparison.csv', index=False)
    # Sorted silhouette diagnostics intentionally omit IDs and original row order.
    diagnostics['silhouettes'].sort_values(['Pipeline','K','Cluster','Silhouette']).to_csv(
        TABLE_DIR/'candidate_silhouette_values.csv', index=False)
    variability = []
    for (name,k,kind), group in diagnostics['repetitions'].groupby(['Pipeline','K','Kind']):
        sizes = np.array(group.SortedClusterSizes.tolist())
        for rank in range(k):
            variability.append({'Pipeline':name,'K':k,'Kind':kind,'SizeRank':rank+1,
                                'Minimum':int(sizes[:,rank].min()),'Maximum':int(sizes[:,rank].max()),
                                'Mean':float(sizes[:,rank].mean()),'PopulationSD':float(sizes[:,rank].std())})
    pd.DataFrame(variability).to_csv(TABLE_DIR/'size_rank_variability.csv',index=False)
    distance_rows = []
    indexed = rfm.set_index('CustomerID')
    for a,b in [('12346','12347'),('12347','14646')]:
        if a not in indexed.index or b not in indexed.index: continue
        pa,pb = rfm.CustomerID.eq(a).to_numpy().nonzero()[0][0],rfm.CustomerID.eq(b).to_numpy().nonzero()[0][0]
        for label,X in {'Raw':prepared['raw'],**prepared['matrices']}.items():
            squared = np.square(X.iloc[pa].to_numpy()-X.iloc[pb].to_numpy())
            distance_rows.append({'CustomerA':a,'CustomerB':b,'Representation':label,
                                  'EuclideanDistance':float(np.sqrt(squared.sum())),
                                  **{f'{f}SquaredContribution':float(v) for f,v in zip(X.columns,squared)},
                                  'MonetaryDistanceSharePct':100*float(squared[2]/squared.sum())})
    pd.DataFrame(distance_rows).to_csv(TABLE_DIR/'distance_examples.csv',index=False)
    recommendation.update(dataset='data/processed/rfm_features.csv',
                          dataset_sha256=metadata['output_sha256'])
    config_path = folder/'recommended_cluster_config.json'
    config_path.write_text(json.dumps(strict_value(recommendation),indent=2,allow_nan=False)+'\n')
    summary = {'fingerprint':fingerprint,'dataset_sha256':metadata['output_sha256'],
               'customers':len(rfm),'features':['Recency','Frequency','Monetary'],
               'primary_grid_rows':len(prepared['grid']),
               'scored_configurations':int(prepared['grid'].Silhouette.notna().sum()),
               'shortlist':candidates,'kmeans_parameters':KMEANS_PARAMS,'seeds':SEEDS,
               'subsample_repetitions':len(SEEDS),'subsample_fraction':.8,
               'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,
               'silhouette_method':'Full data, Euclidean; primary pairwise distances reused within representation',
               'tiny_threshold_pct':1,'stability':diagnostics['stability'].to_dict('records'),
               'best_per_pipeline':prepared['grid'].loc[prepared['grid'].groupby('Pipeline').Silhouette.idxmax()].to_dict('records'),
               'recommendation':recommendation}
    report_paths = list(TABLE_DIR.glob('*.csv'))+[config_path]
    summary['report_hashes'] = {str(p.relative_to(PROJECT_ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in report_paths}
    summary_path.write_text(json.dumps(strict_value(summary),indent=2,allow_nan=False)+'\n')
    return {'tables': read_reports(),'summary': strict_value(summary),'recommendation':recommendation}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force',action='store_true',help='Invalidate cache and rerun all experiments')
    result = run_cluster_selection(force=parser.parse_args().force)
    from src.visualization import create_cluster_selection_figures
    create_cluster_selection_figures(result)
    print(result['recommendation']['recommended_pipeline'],result['recommendation']['recommended_k'])
