"""Approved Phase 6 training, profile-based labels and authoritative artifacts."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_samples, adjusted_rand_score
from threadpoolctl import threadpool_limits

from src.data_loader import PROJECT_ROOT
from src.rfm import FEATURE_ORDER, load_rfm_features, validate_rfm_features
from src.feature_scaling import build_preprocessing_pipelines, extract_rfm_features
from src.cluster_evaluation import KMEANS_PARAMS, evaluate_cluster_metrics, strict_value

MODEL_VERSION = '1.0.0'
SEGMENT_NAMES = ['High-Value', 'Regular', 'Occasional', 'At-Risk']
MODEL_DIR = PROJECT_ROOT / 'models'
TABLE_DIR = PROJECT_ROOT / 'reports/tables/segmentation'
MODEL_FILE = 'customer_segmentation_pipeline.joblib'


def sha256_file(path: Path) -> str:
    """Hash artifact contents rather than trusting timestamps or filenames."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_segmentation_input(rfm: pd.DataFrame) -> None:
    """Validate customer identity, numeric domains and approved feature order."""
    validate_rfm_features(rfm)
    extract_rfm_features(rfm)
    if not rfm.CustomerID.is_monotonic_increasing:
        raise ValueError('Training rows must retain approved lexical CustomerID order.')


def verify_approved_configuration(rfm: pd.DataFrame) -> dict[str, Any]:
    """Verify source hashes and approved E/K=4 settings; never silently switch."""
    config = json.loads((PROJECT_ROOT / 'reports/recommended_cluster_config.json').read_text())
    metadata = json.loads((PROJECT_ROOT / 'reports/rfm_metadata.json').read_text())
    summary = json.loads((PROJECT_ROOT / 'reports/rfm_summary.json').read_text())
    source = PROJECT_ROOT / 'data/processed/rfm_features.csv'
    if (config['recommended_pipeline'] != 'E' or config['recommended_k'] != 4
            or config['feature_order'] != FEATURE_ORDER
            or config['transformation'] != 'frequency_monetary'
            or config['scaling'] != 'standard'
            or config['kmeans_parameters'] != KMEANS_PARAMS):
        raise ValueError('Saved recommendation differs from the approved E/K=4 configuration.')
    digest = sha256_file(source)
    if digest != config['dataset_sha256'] or digest != metadata['output_sha256']:
        raise ValueError('Approved RFM input hash does not match.')
    validate_segmentation_input(rfm)
    if len(rfm) != metadata['customer_count'] or list(rfm.shape) != summary['shape']:
        raise ValueError('Customer count/schema differs from approved RFM report.')
    if (int(rfm.Recency.sum()) != summary['recency_sum']
            or int(rfm.Frequency.sum()) != summary['frequency_sum']
            or not np.isclose(rfm.Monetary.sum(), summary['monetary_sum'], rtol=1e-12, atol=1e-6)):
        raise ValueError('RFM totals differ from approved benchmarks.')
    return config


def build_segmentation_pipeline() -> Pipeline:
    """Fresh unfitted transform -> scale -> K-Means; raw ordered RFM input."""
    preprocessing = build_preprocessing_pipelines()['E']
    return Pipeline([*preprocessing.steps,
                     ('kmeans', KMeans(n_clusters=4, **KMEANS_PARAMS))])


def train_segmentation_model(rfm: pd.DataFrame) -> Pipeline:
    """Fit the complete approved pipeline, preserving caller rows/values."""
    validate_segmentation_input(rfm)
    _, features = extract_rfm_features(rfm)
    model = build_segmentation_pipeline()
    with threadpool_limits(limits=1):
        model.fit(features)
    model.model_version_ = MODEL_VERSION
    if len(np.unique(model.named_steps['kmeans'].labels_)) != 4:
        raise ValueError('The fitted model did not produce four distinct clusters.')
    return model


def assign_customer_clusters(model: Pipeline, rfm: pd.DataFrame) -> pd.DataFrame:
    """Predict raw features without fitting; keep IDs and unmodified raw RFM."""
    validate_rfm_features(rfm)
    result = rfm.copy(deep=True)
    with threadpool_limits(limits=1):
        result['ClusterID'] = model.predict(rfm[FEATURE_ORDER]).astype('int64')
    return result


def calculate_cluster_profiles(assigned: pd.DataFrame) -> pd.DataFrame:
    """Actual raw member means/medians, not inverse-log centroid interpretations."""
    group = assigned.groupby('ClusterID', sort=True)
    profile = group[FEATURE_ORDER].agg(['mean', 'median', 'min', 'max', 'std'])
    profile.columns = ['_'.join(c) for c in profile.columns]
    for quantile, suffix in [(.25, 'q25'), (.75, 'q75')]:
        q = group[FEATURE_ORDER].quantile(quantile)
        q.columns = [f'{c}_{suffix}' for c in q.columns]
        profile = profile.join(q)
    profile['Customers'] = group.size()
    profile['CustomerSharePct'] = profile.Customers / len(assigned) * 100
    profile['TotalMonetary'] = group.Monetary.sum()
    profile['GrossValueSharePct'] = profile.TotalMonetary / assigned.Monetary.sum() * 100
    profile['TotalFrequency'] = group.Frequency.sum()
    profile['TransactionSharePct'] = profile.TotalFrequency / assigned.Frequency.sum() * 100
    profile['AverageOrderValue'] = profile.TotalMonetary / profile.TotalFrequency
    return profile


def derive_segment_mapping(profiles: pd.DataFrame) -> dict[int, str]:
    """Derive labels from robust relative profiles; stop if interpretations fail.

    At-Risk has the largest median inactivity. High-Value must simultaneously
    lead median Frequency/Monetary and have the lowest median Recency. Of the
    remaining two, Regular leads both median Frequency/Monetary. Occasional
    must be more recent than At-Risk and lower-frequency/spend than Regular.
    IDs are never used as business-label rules; tied/contradictory profiles fail.
    """
    if len(profiles) != 4 or not profiles.index.is_unique:
        raise ValueError('Exactly four unique cluster profiles are required.')
    def unique_extreme(column: str, largest: bool) -> int:
        values = profiles[column]
        extreme = values.max() if largest else values.min()
        matches = values.index[values.eq(extreme)]
        if len(matches) != 1:
            raise ValueError(f'Ambiguous profile ranking: {column}')
        return int(matches[0])
    risk = unique_extreme('Recency_median', True)
    high = unique_extreme('Frequency_median', True)
    if high != unique_extreme('Monetary_median', True) or high != unique_extreme('Recency_median', False):
        raise ValueError('Profiles contradict the proposed High-Value interpretation.')
    if risk == high:
        raise ValueError('Inactivity and high-value interpretations conflict.')
    remaining = profiles.drop(index=[risk, high])
    regular = int(remaining.Frequency_median.idxmax())
    if (remaining.Frequency_median.nunique() != 2
            or remaining.Monetary_median.nunique() != 2
            or regular != int(remaining.Monetary_median.idxmax())):
        raise ValueError('Remaining profiles cannot distinguish Regular/Occasional.')
    occasional = int(remaining.drop(index=regular).index[0])
    if not (profiles.loc[occasional, 'Recency_median'] < profiles.loc[risk, 'Recency_median']
            and profiles.loc[risk, 'Frequency_median'] <= profiles.loc[regular, 'Frequency_median']
            and profiles.loc[risk, 'Monetary_median'] < profiles.loc[regular, 'Monetary_median']):
        raise ValueError('Profiles contradict At-Risk/Occasional interpretations.')
    return {risk: 'At-Risk', high: 'High-Value', regular: 'Regular', occasional: 'Occasional'}


def validate_segment_mapping(mapping: dict[int, str], clusters: Any = range(4)) -> None:
    """Every fitted numerical cluster maps once to exactly four business names."""
    if set(mapping) != {int(c) for c in clusters} or sorted(mapping.values()) != sorted(SEGMENT_NAMES):
        raise ValueError('Mapping must cover all four clusters with four unique labels.')


def create_segmented_dataset(assigned: pd.DataFrame, mapping: dict[int, str]) -> pd.DataFrame:
    """Attach labels without manually changing any numerical assignment."""
    validate_segment_mapping(mapping, assigned.ClusterID.unique())
    result = assigned.copy(deep=True)
    result['Segment'] = result.ClusterID.map(mapping).astype('string')
    if result.Segment.isna().any() or result.CustomerID.duplicated().any():
        raise ValueError('Invalid customer segment assignment.')
    return result[['CustomerID', *FEATURE_ORDER, 'ClusterID', 'Segment']]


def evaluate_segmentation_model(model: Pipeline, rfm: pd.DataFrame) -> dict[str, Any]:
    """Full-data internal diagnostics in the final fitting geometry."""
    with threadpool_limits(limits=1):
        transformed = model[:-1].transform(rfm[FEATURE_ORDER])
        metrics = evaluate_cluster_metrics(transformed, model.named_steps['kmeans'])
        samples = silhouette_samples(transformed, model.named_steps['kmeans'].labels_)
    metrics['NegativeSilhouetteCount'] = int((samples < 0).sum())
    metrics['NegativeSilhouettePct'] = float((samples < 0).mean() * 100)
    centers = pd.DataFrame(model.named_steps['kmeans'].cluster_centers_, columns=FEATURE_ORDER)
    centers.index.name = 'ClusterID'
    inverse = pd.DataFrame(model[:-1].inverse_transform(centers), columns=FEATURE_ORDER)
    inverse.index.name = 'ClusterID'
    distances = pd.DataFrame(cdist(centers, centers), index=centers.index, columns=centers.index)
    return {'metrics': metrics, 'samples': samples, 'centers': centers,
            'inverse_centers': inverse, 'center_distances': distances}


def segment_details(segment: str) -> dict[str, Any]:
    """Business proposals, not measured campaign outcomes or churn facts."""
    descriptions = {
        'High-Value': 'Comparatively recent customers with the highest frequency and gross spending.',
        'Regular': 'Relatively recent repeat purchasers with moderate frequency and gross spending.',
        'Occasional': 'Lower-frequency, lower-spending customers, more recent than the inactive group.',
        'At-Risk': 'Customers with the longest recorded inactivity and relatively low frequency/spending; not confirmed churn.',
    }
    actions = {
        'High-Value': ['Consider VIP loyalty rewards', 'Offer relevant early access', 'Review major-account retention needs'],
        'Regular': ['Consider loyalty points', 'Test relevant cross-selling offers', 'Evaluate repeat-purchase incentives'],
        'Occasional': ['Consider product discovery campaigns', 'Test relevant purchase reminders', 'Evaluate second-purchase incentives'],
        'At-Risk': ['Consider re-engagement outreach', 'Request customer feedback', 'Test relevant win-back offers'],
    }
    if segment not in descriptions:
        raise ValueError('Unknown segment name.')
    return {'segment': segment, 'description': descriptions[segment],
            'business_recommendations': actions[segment],
            'limitations': 'Gross spending is not net revenue, profitability or lifetime value; actions are proposals, not proven effects.'}


def save_segmentation_artifacts(model: Pipeline, segmented: pd.DataFrame,
                                profiles: pd.DataFrame, evaluation: dict,
                                model_dir: Path = MODEL_DIR) -> dict[str, Any]:
    """Save one authoritative model plus mapping/metadata and verify integrity."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    mapping = derive_segment_mapping(profiles)
    validate_segment_mapping(mapping)
    if not segmented.Segment.equals(segmented.ClusterID.map(mapping).astype('string')):
        raise ValueError('Assigned business labels do not match the profile-derived mapping.')
    model_path = model_dir / MODEL_FILE
    joblib.dump(model, model_path)
    mapping_data = {'model_version': MODEL_VERSION, 'clusters': {}}
    for cluster, name in mapping.items():
        typical = profiles.loc[cluster, [f'{f}_median' for f in FEATURE_ORDER]].to_dict()
        mapping_data['clusters'][str(cluster)] = {**segment_details(name), 'cluster_id': cluster,
                                                  'typical_behaviour': typical}
    mapping_path = model_dir / 'segment_mapping.json'
    mapping_path.write_text(json.dumps(strict_value(mapping_data), indent=2, allow_nan=False) + '\n')
    config_path = PROJECT_ROOT / 'reports/recommended_cluster_config.json'
    rfm_meta = json.loads((PROJECT_ROOT / 'reports/rfm_metadata.json').read_text())
    metadata = {
        'model_name': 'Shopper Spectrum Customer Segmentation', 'model_version': MODEL_VERSION,
        'algorithm': 'KMeans', 'training_datetime_utc': datetime.now(timezone.utc).isoformat(),
        'rfm_reference_date': rfm_meta['reference_date'], 'training_customers': len(segmented),
        'n_clusters': 4, 'feature_order': FEATURE_ORDER,
        'transformation': {'Recency': 'identity', 'Frequency': 'log1p', 'Monetary': 'log1p'},
        'scaling': {'method': 'StandardScaler', 'with_mean': True, 'with_std': True,
                    'mean': model.named_steps['scale'].mean_.tolist(),
                    'scale': model.named_steps['scale'].scale_.tolist()},
        'kmeans_parameters': model.named_steps['kmeans'].get_params(),
        'evaluation': evaluation['metrics'], 'segment_counts': segmented.Segment.value_counts().to_dict(),
        'training_ranges': {f: {'min': float(segmented[f].min()), 'max': float(segmented[f].max())} for f in FEATURE_ORDER},
        'training_dataset': 'data/processed/rfm_features.csv',
        'training_dataset_sha256': sha256_file(PROJECT_ROOT / 'data/processed/rfm_features.csv'),
        'approved_phase5_config_sha256': sha256_file(config_path),
        'model_sha256': sha256_file(model_path), 'mapping_sha256': sha256_file(mapping_path),
        'versions': {'python': platform.python_version(), **{n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'scikit-learn', 'joblib']}},
        'known_limitations': ['Gross positive purchases, not net revenue or customer lifetime value.',
                              'At-Risk is not confirmed churn; no ground-truth segment labels.',
                              'Moderate separation and customer boundary overlap.',
                              'Cancellation, duplicate and outlier policies influence individual labels.',
                              'Far-out-of-range inputs may be unreliable; no calibrated probabilities.'],
    }
    (model_dir / 'segmentation_metadata.json').write_text(json.dumps(strict_value(metadata), indent=2, allow_nan=False) + '\n')
    return strict_value(metadata)


def generate_business_insights(profiles: pd.DataFrame, metrics: dict) -> list[dict[str, str]]:
    """Separate actual evidence, interpretation, proposed action and uncertainty."""
    p = profiles.set_index('Segment')
    high, regular, occasional, risk = [p.loc[name] for name in SEGMENT_NAMES]
    largest, smallest = p.Customers.idxmax(), p.Customers.idxmin()
    items = [
        ('Largest segment', f"{largest}: {int(p.loc[largest,'Customers']):,} customers ({p.loc[largest,'CustomerSharePct']:.2f}%).", 'This is the largest identifiable customer group.', 'Review loyalty and repeat-purchase support at this scale.', 'Membership is descriptive, not a causal marketing effect.'),
        ('Smallest segment', f"{smallest}: {int(p.loc[smallest,'Customers']):,} customers ({p.loc[smallest,'CustomerSharePct']:.2f}%).", 'The smallest group can still have substantial value.', 'Compare customer share and gross spending before allocating attention.', 'Customer counts do not measure profitability.'),
        ('Gross value concentration', f"High-Value contributes {high.TotalMonetary:,.2f} ({high.GrossValueSharePct:.2f}%) Gross Purchase Value.", 'Gross purchases are concentrated.', 'Consider service continuity and account-retention review.', 'Returns/cancellations have not been reconciled.'),
        ('Customer versus spending share', f"High-Value holds {high.CustomerSharePct:.2f}% of customers versus {high.GrossValueSharePct:.2f}% of gross value.", 'Contribution differs markedly from population share.', 'Evaluate relevant VIP/loyalty proposals.', 'This is not lifetime value or net revenue.'),
        ('Purchase frequency', f"High-Value mean Frequency {high.Frequency_mean:.2f}; median {high.Frequency_median:.0f}; total invoices {int(high.TotalFrequency):,}.", 'Frequent purchase histories distinguish this group.', 'Consider relevant early-access or repeat-order support.', 'Invoice frequency is not purchase satisfaction.'),
        ('Longest inactivity', f"At-Risk median Recency {risk.Recency_median:.0f} days; mean {risk.Recency_mean:.2f}.", 'Purchases are older relative to the dataset endpoint.', 'Consider feedback and re-engagement pilots.', 'Inactivity is not confirmed churn; seasonality/history coverage may matter.'),
        ('Regular development', f"Regular median Frequency {regular.Frequency_median:.0f}, median Monetary {regular.Monetary_median:,.2f}; gross value share {regular.GrossValueSharePct:.2f}%.", 'Moderate repeat histories provide a development hypothesis.', 'Test loyalty points and relevant cross-selling offers.', 'No campaign uplift has been measured.'),
        ('Occasional conversion', f"Occasional: {int(occasional.Customers):,} customers, median Frequency {occasional.Frequency_median:.0f}, median Recency {occasional.Recency_median:.0f} days.", 'Low invoice frequency is distinct from long inactivity.', 'Consider relevant second-purchase incentives.', 'A single purchase can still be intentional or seasonal.'),
        ('At-risk contribution', f"At-Risk has {risk.CustomerSharePct:.2f}% of customers and {risk.GrossValueSharePct:.2f}% of gross value.", 'Population share alone overstates the current gross contribution of this group.', 'Use measured win-back pilots rather than promised recovery.', 'Future recovery and net value are unknown.'),
        ('Average order value', f"High-Value AOV {high.AverageOrderValue:,.2f}; Regular {regular.AverageOrderValue:,.2f}.", 'Order-size patterns differ alongside frequency.', 'Review fulfillment/account needs as well as marketing.', 'AOV is cluster Monetary divided by cluster Frequency, not profit.'),
        ('Mean versus typical spend', f"High-Value mean Monetary {high.Monetary_mean:,.2f}, median {high.Monetary_median:,.2f}.", 'Large gross purchases pull the mean above the typical midpoint.', 'Inspect extreme histories and report both statistics.', 'Some large retained purchases have cancellation-context limitations.'),
        ('Boundary uncertainty', f"{metrics['NegativeSilhouetteCount']} customers ({metrics['NegativeSilhouettePct']:.2f}%) have negative silhouettes.", 'Some hard assignments are less well separated.', 'Review boundary cases before high-impact decisions.', 'Silhouette is not calibrated confidence or classification accuracy.'),
    ]
    return [dict(zip(['topic','observation','interpretation','proposed_action','limitation'], row)) for row in items]


def train_and_export() -> dict[str, Any]:
    """Reproducible approved final training and report export; Phase 6 only."""
    rfm = load_rfm_features()
    approved = verify_approved_configuration(rfm)
    model = train_segmentation_model(rfm)
    assigned = assign_customer_clusters(model, rfm)
    profiles = calculate_cluster_profiles(assigned)
    mapping = derive_segment_mapping(profiles)
    segmented = create_segmented_dataset(assigned, mapping)
    evaluation = evaluate_segmentation_model(model, rfm)
    for metric in ['Inertia', 'Silhouette', 'DaviesBouldin', 'CalinskiHarabasz']:
        if not np.isclose(evaluation['metrics'][metric], approved['evaluation'][metric], rtol=1e-7, atol=1e-7):
            raise ValueError(f'Final {metric} differs materially from Phase 5.')
    if sorted(evaluation['metrics']['ClusterSizes']) != sorted(approved['evaluation']['ClusterSizes']):
        raise ValueError('Final cluster sizes differ from Phase 5.')
    profiles['Segment'] = profiles.index.map(mapping)
    samples = pd.Series(evaluation['samples'], index=assigned.index)
    profiles['MeanSilhouette'] = samples.groupby(assigned.ClusterID).mean()
    profiles['NegativeSilhouettePct'] = (samples < 0).groupby(assigned.ClusterID).mean() * 100
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    output = PROJECT_ROOT / 'data/processed/customer_segments.csv'
    segmented.to_csv(output, index=False, encoding='utf-8')
    reloaded = pd.read_csv(output, dtype={'CustomerID':'string','Recency':'int64','Frequency':'int64',
                                        'Monetary':'float64','ClusterID':'int64','Segment':'string'}, float_precision='round_trip')
    pd.testing.assert_frame_equal(segmented, reloaded, check_exact=True)
    metadata = save_segmentation_artifacts(model, segmented, profiles, evaluation)
    distribution = profiles[['Segment','Customers','CustomerSharePct']]
    value = profiles[['Segment','TotalMonetary','GrossValueSharePct','TotalFrequency','TransactionSharePct','AverageOrderValue']]
    tables = {'cluster_profiles': profiles, 'segment_distribution': distribution,
              'segment_purchase_value': value, 'segment_rfm_statistics': profiles,
              'model_evaluation': pd.DataFrame([evaluation['metrics']]),
              'transformed_cluster_centers': evaluation['centers'],
              'inverse_transformed_centers': evaluation['inverse_centers'],
              'cluster_center_distances': evaluation['center_distances']}
    # Boundary diagnostics remain local and never change assignments.
    boundary = segmented.copy(); boundary['Silhouette'] = evaluation['samples']
    tables['customer_silhouette_values'] = boundary
    tables['boundary_customers'] = boundary.loc[boundary.Silhouette.lt(0)].sort_values('Silhouette')
    tables['special_customers'] = segmented.loc[segmented.CustomerID.isin(['12346','12347','12748','14646','16446'])]
    for name, table in tables.items():
        table.to_csv(TABLE_DIR / f'{name}.csv', encoding='utf-8', index=True)
    from src.segmentation_predictor import load_segmentation_bundle, predict_customer_segments_batch
    bundle = load_segmentation_bundle()
    after = predict_customer_segments_batch(rfm[FEATURE_ORDER])
    np.testing.assert_array_equal(after.ClusterID, segmented.ClusterID)
    assert after.Segment.tolist() == segmented.Segment.tolist()
    examples = pd.DataFrame([(5,20,12000.), (30,5,1800.), (60,1,350.),
                             (280,1,250.), (0,10,5000.), (365,2,500.)], columns=FEATURE_ORDER)
    predictions = predict_customer_segments_batch(examples)
    tables['prediction_examples'] = predictions
    predictions.to_csv(TABLE_DIR / 'prediction_examples.csv', index=False)
    summary = {'model_version': MODEL_VERSION, 'shape': list(segmented.shape),
               'metrics': evaluation['metrics'], 'mapping': mapping,
               'frequency_sum': int(segmented.Frequency.sum()), 'monetary_sum': float(segmented.Monetary.sum()),
               'reload_predictions_equal': True, 'phase5_comparison_passed': True,
               'phase5_stability': {k:v for k,v in approved['evaluation'].items() if 'ARI' in k},
               'segment_distribution': distribution.reset_index().to_dict('records'),
               'business_insights': generate_business_insights(profiles, evaluation['metrics'])}
    (PROJECT_ROOT / 'reports/segmentation_summary.json').write_text(json.dumps(strict_value(summary), indent=2, allow_nan=False) + '\n')
    return {'model': model, 'segmented': segmented, 'profiles': profiles,
            'tables': tables, 'evaluation': evaluation, 'metadata': metadata, 'summary': summary}


if __name__ == '__main__':
    result = train_and_export()
    from src.segmentation_visualization import create_segmentation_figures
    create_segmentation_figures(result)
    print(json.dumps(strict_value(result['summary']), indent=2))
