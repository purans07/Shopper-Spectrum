"""Six reversible, named RFM preprocessing experiments; no artifact persistence."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, RobustScaler
from src.rfm import FEATURE_ORDER, validate_rfm_features

FEATURE_COLUMNS = FEATURE_ORDER.copy()
PIPELINE_SPECS = {
    'A': ('none', 'standard'), 'B': ('none', 'robust'),
    'C': ('all', 'standard'), 'D': ('all', 'robust'),
    'E': ('frequency_monetary', 'standard'),
    'F': ('frequency_monetary', 'robust'),
}


def validate_feature_matrix(X: pd.DataFrame, *, require_variation: bool = True) -> None:
    """Require exact ordered numeric columns and finite raw feature domains."""
    if not isinstance(X, pd.DataFrame) or list(X.columns) != FEATURE_COLUMNS:
        raise ValueError(f'Expected DataFrame with exactly {FEATURE_COLUMNS}')
    if X.empty or any(not pd.api.types.is_numeric_dtype(t) for t in X.dtypes):
        raise ValueError('Features must contain numeric observations.')
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError('Features contain missing or infinite values.')
    if X.Recency.lt(0).any() or X.Frequency.le(0).any() or X.Monetary.le(0).any():
        raise ValueError('Invalid raw RFM ranges.')
    if require_variation and X.nunique().le(1).any():
        raise ValueError('Constant features are not suitable for this comparison.')


def extract_rfm_features(rfm: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Return independent IDs and ordered features with the original row index."""
    validate_rfm_features(rfm)
    X = rfm[FEATURE_COLUMNS].copy()
    validate_feature_matrix(X)
    return rfm.CustomerID.copy(), X


def log_all(X: Any) -> Any:
    """Named, serializable natural log1p transform, including zero Recency."""
    return np.log1p(X)


def inverse_log_all(X: Any) -> Any:
    """Inverse of log1p, without rounding numerical RFM values."""
    return np.expm1(X)


def log_frequency_monetary(X: Any) -> Any:
    """Preserve column order; transform positions 1/2 only in a new copy."""
    out = X.copy()
    if isinstance(out, pd.DataFrame):
        out[['Frequency', 'Monetary']] = np.log1p(out[['Frequency', 'Monetary']])
    else:
        out = np.asarray(out, dtype=float).copy()
        out[:, 1:] = np.log1p(out[:, 1:])
    return out


def inverse_log_frequency_monetary(X: Any) -> Any:
    """Inverse selective logarithm, leaving Recency untouched."""
    out = X.copy()
    if isinstance(out, pd.DataFrame):
        out[['Frequency', 'Monetary']] = np.expm1(out[['Frequency', 'Monetary']])
    else:
        out = np.asarray(out, dtype=float).copy()
        out[:, 1:] = np.expm1(out[:, 1:])
    return out


def build_preprocessing_pipelines() -> dict[str, Pipeline]:
    """Six fresh unfitted pipelines; pandas output preserves names and indices.

    No ColumnTransformer is needed: selective transforms explicitly preserve
    Recency/Frequency/Monetary order, avoiding grouped-column output reordering.
    RobustScaler uses default centering and quantile_range=(25,75), unit_variance=False.
    """
    pipelines = {}
    for name, (method, scaling) in PIPELINE_SPECS.items():
        functions = {'none': (None, None), 'all': (log_all, inverse_log_all),
                     'frequency_monetary': (log_frequency_monetary, inverse_log_frequency_monetary)}
        forward, inverse = functions[method]
        transformer = FunctionTransformer(forward, inverse_func=inverse,
                                          feature_names_out='one-to-one', check_inverse=True)
        scaler = StandardScaler() if scaling == 'standard' else RobustScaler()
        pipelines[name] = Pipeline([('transform', transformer), ('scale', scaler)]).set_output(transform='pandas')
    return pipelines


def transform_rfm_features(pipeline: Pipeline, X: pd.DataFrame, *, fit: bool = False) -> pd.DataFrame:
    """Fit or reuse a pipeline; single new observations use fit=False."""
    validate_feature_matrix(X, require_variation=fit)
    output = pipeline.fit_transform(X) if fit else pipeline.transform(X)
    if list(output.columns) != FEATURE_COLUMNS or not output.index.equals(X.index):
        raise ValueError('Preprocessing changed feature order or row alignment.')
    if output.shape != X.shape or not np.isfinite(output.to_numpy()).all():
        raise ValueError('Invalid transformed shape or non-finite output.')
    return output


def inverse_transform_features(pipeline: Pipeline, transformed: pd.DataFrame) -> pd.DataFrame:
    """Recover original units to numerical tolerance, never interpret log centers as means."""
    values = pipeline.inverse_transform(transformed)
    return pd.DataFrame(values, index=transformed.index, columns=FEATURE_COLUMNS)


def calculate_feature_statistics(X: pd.DataFrame, pipeline: str, stage: str) -> pd.DataFrame:
    """Population SD matches StandardScaler; skew/kurtosis describe distributions."""
    rows = []
    for feature in FEATURE_COLUMNS:
        v = X[feature]
        rows.append({'Pipeline': pipeline, 'Stage': stage, 'Feature': feature,
                     'Min': v.min(), 'Max': v.max(), 'Mean': v.mean(),
                     'Median': v.median(), 'PopulationSD': v.std(ddof=0),
                     'Skewness': v.skew(), 'ExcessKurtosis': v.kurt(),
                     'IQR': v.quantile(.75)-v.quantile(.25),
                     'Missing': int(v.isna().sum()), 'Infinite': int(np.isinf(v).sum())})
    return pd.DataFrame(rows)


def compare_preprocessing(rfm: pd.DataFrame) -> dict[str, Any]:
    """Fit all six primary pipelines; check inverse and scaler invariants."""
    ids, X = extract_rfm_features(rfm)
    pipelines = build_preprocessing_pipelines()
    matrices, comparisons = {}, []
    stats = [calculate_feature_statistics(X, 'Raw', 'unscaled')]
    for name, pipe in pipelines.items():
        Y = transform_rfm_features(pipe, X, fit=True)
        recovered = inverse_transform_features(pipe, Y)
        np.testing.assert_allclose(recovered.to_numpy(), X.to_numpy(), rtol=1e-10, atol=1e-8)
        stage = pipe.named_steps['transform'].transform(X)
        stats.extend([calculate_feature_statistics(stage, name, 'transformed_unscaled'),
                      calculate_feature_statistics(Y, name, 'scaled')])
        method, scaling = PIPELINE_SPECS[name]
        if scaling == 'standard':
            np.testing.assert_allclose(Y.mean(), 0, atol=1e-12)
            np.testing.assert_allclose(Y.std(ddof=0), 1, atol=1e-12)
        else:
            np.testing.assert_allclose(Y.median(), 0, atol=1e-12)
            np.testing.assert_allclose(Y.quantile(.75)-Y.quantile(.25), 1, atol=1e-12)
        scaler = pipe.named_steps['scale']
        comparisons.append({'Pipeline': name, 'Transformation': method,
                            'Scaling': scaling, 'Rows': len(Y), 'Features': Y.shape[1],
                            'FeatureOrder': ','.join(Y.columns),
                            'Center': getattr(scaler, 'mean_', getattr(scaler, 'center_', None)).tolist(),
                            'Scale': scaler.scale_.tolist(),
                            'MaxInverseError': float(np.max(np.abs(recovered.to_numpy()-X.to_numpy())))})
        matrices[name] = Y
    return {'ids': ids, 'raw': X, 'pipelines': pipelines, 'matrices': matrices,
            'statistics': pd.concat(stats, ignore_index=True),
            'comparison': pd.DataFrame(comparisons)}
