"""Validated inference from trusted local artifacts; never fit during prediction."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import io
import json
from numbers import Number
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.rfm import FEATURE_ORDER
from src.customer_segmentation import MODEL_DIR, MODEL_FILE, validate_segment_mapping


@lru_cache(maxsize=4)
def _load_verified_bundle(directory: str, model_bytes: bytes, mapping_bytes: bytes,
                          metadata_bytes: bytes) -> dict[str, Any]:
    """Cache by actual content, so replacement or changed mappings cannot be stale.

    Hashes catch accidental mismatch/corruption, not malicious trusted-artifact
    replacement. Joblib can execute code; load only trusted project artifacts.
    """
    metadata = json.loads(metadata_bytes)
    if hashlib.sha256(model_bytes).hexdigest() != metadata['model_sha256']:
        raise ValueError('Model artifact hash mismatch; regenerate trusted Phase 6 artifacts.')
    if hashlib.sha256(mapping_bytes).hexdigest() != metadata['mapping_sha256']:
        raise ValueError('Segment mapping hash mismatch; artifacts may be from different runs.')
    mapping_data = json.loads(mapping_bytes)
    if mapping_data.get('model_version') != metadata.get('model_version'):
        raise ValueError('Mapping and metadata model versions differ.')
    try:
        model = joblib.load(io.BytesIO(model_bytes))
    except Exception as exc:
        raise ValueError(
            'Trusted model artifact could not be loaded; check dependencies or regenerate Phase 6 artifacts.'
        ) from exc
    if getattr(model, 'model_version_', None) != metadata['model_version']:
        raise ValueError('Pipeline version differs from mapping/metadata.')
    mapping = {int(k): v for k, v in mapping_data['clusters'].items()}
    validate_segment_mapping({k:v['segment'] for k,v in mapping.items()},
                             range(model.named_steps['kmeans'].n_clusters))
    if metadata['feature_order'] != FEATURE_ORDER or list(model.feature_names_in_) != FEATURE_ORDER:
        raise ValueError('Saved model feature order is incompatible.')
    if model.named_steps['kmeans'].n_clusters != metadata['n_clusters']:
        raise ValueError('Model and metadata cluster counts differ.')
    return {'model': model, 'mapping': mapping, 'metadata': metadata}


def load_segmentation_bundle(model_dir: str | Path = MODEL_DIR) -> dict[str, Any]:
    """Verify matching files before deserialization; missing artifacts fail clearly."""
    folder = Path(model_dir).resolve()
    names = [MODEL_FILE, 'segment_mapping.json', 'segmentation_metadata.json']
    missing = [name for name in names if not (folder/name).is_file()]
    if missing:
        raise FileNotFoundError('Missing segmentation artifacts: ' + ', '.join(missing)
                                + '. Run python -m src.customer_segmentation.')
    try:
        return _load_verified_bundle(str(folder), *((folder/name).read_bytes() for name in names))
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError('Segmentation metadata/mapping is malformed; regenerate artifacts.') from exc


def load_segmentation_model(model_dir: str | Path = MODEL_DIR) -> Any:
    """Return the already fitted authoritative raw-input pipeline."""
    return load_segmentation_bundle(model_dir)['model']


def load_segment_mapping(model_dir: str | Path = MODEL_DIR) -> dict[int, dict]:
    """Restore JSON string keys as numerical cluster IDs and verify the bundle."""
    return load_segmentation_bundle(model_dir)['mapping']


def validate_prediction_input(recency: Any, frequency: Any, monetary: Any) -> dict[str, float]:
    """Validate raw numeric domains without capping or rounding fractional counts.

    Boolean and string inputs are rejected. Integral numeric floats are allowed.
    Count/day inputs above 2**53-1 are rejected to prevent integer precision loss;
    normal historical-range exceedances remain valid and receive advisories.
    """
    values = {}
    for name, value in zip(FEATURE_ORDER, [recency, frequency, monetary]):
        if value is None or value is pd.NA:
            raise ValueError(f'{name} is required.')
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Number) or isinstance(value, complex):
            raise ValueError(f'{name} must be a numeric value, not text or a boolean.')
        try:
            numeric = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f'{name} is too large or invalid for reliable numerical prediction.') from exc
        if not np.isfinite(numeric):
            raise ValueError(f'{name} must be finite; NaN and infinity are not allowed.')
        if name in ['Recency', 'Frequency']:
            if not numeric.is_integer():
                raise ValueError(f'{name} must be a whole number.')
            if numeric > 2**53-1:
                raise ValueError(f'{name} exceeds the safe integer prediction range.')
        if numeric < 0 or (name != 'Recency' and numeric == 0):
            raise ValueError(f'{name} must be ' + ('non-negative.' if name=='Recency' else 'positive.'))
        values[name] = numeric
    return values


def predict_customer_segments_batch(features: pd.DataFrame,
                                    model_dir: str | Path = MODEL_DIR) -> pd.DataFrame:
    """Predict ordered raw RFM rows; preserve index and never call fit methods."""
    if not isinstance(features, pd.DataFrame) or set(features.columns) != set(FEATURE_ORDER) or features.columns.has_duplicates:
        raise ValueError('Batch input must contain exactly Recency, Frequency and Monetary.')
    if features.empty:
        raise ValueError('Batch prediction requires at least one customer.')
    # itertuples preserves scalar types, including booleans, better than iterrows.
    rows = [validate_prediction_input(*values) for values in features[FEATURE_ORDER].itertuples(index=False, name=None)]
    raw = pd.DataFrame(rows, index=features.index, columns=FEATURE_ORDER)
    bundle = load_segmentation_bundle(model_dir)
    model, metadata, mapping = bundle['model'], bundle['metadata'], bundle['mapping']
    transformed = model[:-1].transform(raw)
    if not np.isfinite(np.asarray(transformed)).all():
        raise ValueError('Inputs overflow the fitted preprocessing; use representable numeric values.')
    with threadpool_limits(limits=1):
        predictions = model.predict(raw)
    out = raw.copy()
    out['ClusterID'] = predictions.astype('int64')
    out['Segment'] = pd.Series([mapping[int(c)]['segment'] for c in predictions], index=raw.index, dtype='string')
    out['Description'] = [mapping[int(c)]['description'] for c in predictions]
    warnings = []
    for row in rows:
        warnings.append([f"{name} is outside the historical training range [{limits['min']:g}, {limits['max']:g}]; prediction may be unreliable. Input was not capped."
                         for name, limits in metadata['training_ranges'].items()
                         if row[name] < limits['min'] or row[name] > limits['max']])
    out['InputWarnings'] = warnings
    return out


def predict_customer_segment(recency: Any = None, frequency: Any = None,
                             monetary: Any = None,
                             model_dir: str | Path = MODEL_DIR) -> dict[str, Any]:
    """Return one actual segment, explanation/actions and advisories, no probabilities."""
    raw = validate_prediction_input(recency, frequency, monetary)
    row = predict_customer_segments_batch(pd.DataFrame([raw]), model_dir).iloc[0]
    details = load_segment_mapping(model_dir)[int(row.ClusterID)]
    return {'cluster_id': int(row.ClusterID), 'segment': row.Segment,
            'description': row.Description, 'input_features': raw,
            'business_recommendations': details['business_recommendations'],
            'input_warnings': row.InputWarnings}


def get_segment_description(segment: str, model_dir: str | Path = MODEL_DIR) -> str:
    """Explain a supported business segment from the verified saved mapping."""
    for details in load_segment_mapping(model_dir).values():
        if details['segment'] == segment:
            return details['description']
    raise ValueError('Unknown segment name.')


def get_segment_recommendations(segment: str, model_dir: str | Path = MODEL_DIR) -> list[str]:
    """Proposed business actions, not model probabilities or promised outcomes."""
    for details in load_segment_mapping(model_dir).values():
        if details['segment'] == segment:
            return list(details['business_recommendations'])
    raise ValueError('Unknown segment name.')
