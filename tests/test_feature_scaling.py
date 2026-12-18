"""Preprocessing contracts, mathematics, reversibility and customer alignment."""
import numpy as np
import pandas as pd
import pytest
from src.feature_scaling import (
    FEATURE_COLUMNS, extract_rfm_features, validate_feature_matrix,
    build_preprocessing_pipelines, transform_rfm_features,
    inverse_transform_features, compare_preprocessing, log_all,
    log_frequency_monetary,
)


@pytest.fixture
def rfm():
    return pd.DataFrame({'CustomerID': pd.Series(['001','002','003','004'], dtype='string'),
                         'Recency': np.array([0,1,3,20], dtype='int64'),
                         'Frequency': np.array([1,2,5,20], dtype='int64'),
                         'Monetary': [3.75,20.,100.,1000.]}, index=range(4))


def test_extraction_alignment_no_mutation(rfm):
    before=rfm.copy(deep=True); ids,X=extract_rfm_features(rfm)
    assert ids.tolist()==['001','002','003','004']
    assert list(X)==FEATURE_COLUMNS and X.shape==(4,3)
    assert ids.index.equals(X.index)
    X.iloc[0,0]=99
    pd.testing.assert_frame_equal(before,rfm)


@pytest.mark.parametrize('column,value',[('Recency',-1),('Frequency',0),('Monetary',-1),
                                         ('Monetary',np.nan),('Monetary',np.inf)])
def test_invalid(rfm,column,value):
    X=rfm[FEATURE_COLUMNS].copy();X.loc[0,column]=value
    with pytest.raises(ValueError): validate_feature_matrix(X)


def test_shape_and_constant_rejection(rfm):
    with pytest.raises(ValueError):validate_feature_matrix(rfm)
    with pytest.raises(ValueError):validate_feature_matrix(rfm[FEATURE_COLUMNS].iloc[:0])
    X=rfm[FEATURE_COLUMNS].copy(); X.Recency=0
    with pytest.raises(ValueError):validate_feature_matrix(X)


def test_logarithms(rfm):
    X=rfm[FEATURE_COLUMNS]
    np.testing.assert_allclose(log_all(X),np.log1p(X))
    Y=log_frequency_monetary(X)
    pd.testing.assert_series_equal(Y.Recency,X.Recency)
    np.testing.assert_allclose(Y.iloc[:,1:],np.log1p(X.iloc[:,1:]))
    assert log_all(X).iloc[0,0]==0


@pytest.mark.parametrize('name',list('ABCDEF'))
def test_six_pipelines_invariants_and_single_customer(rfm,name):
    ids,X=extract_rfm_features(rfm);before=X.copy(deep=True)
    pipe=build_preprocessing_pipelines()[name]
    Y=transform_rfm_features(pipe,X,fit=True)
    assert Y.index.equals(ids.index) and list(Y)==FEATURE_COLUMNS
    assert np.isfinite(Y).all().all()
    recovered=inverse_transform_features(pipe,Y)
    np.testing.assert_allclose(recovered,X,rtol=1e-10,atol=1e-8)
    if name in 'ACE':
        np.testing.assert_allclose(Y.mean(),0,atol=1e-12)
        np.testing.assert_allclose(Y.std(ddof=0),1,atol=1e-12)
    else:
        np.testing.assert_allclose(Y.median(),0,atol=1e-12)
        np.testing.assert_allclose(Y.quantile(.75)-Y.quantile(.25),1,atol=1e-12)
    pd.testing.assert_frame_equal(Y.iloc[[0]],transform_rfm_features(pipe,X.iloc[[0]]))
    pd.testing.assert_frame_equal(before,X)


def test_real_preprocessing():
    from src.rfm import load_rfm_features
    r=compare_preprocessing(load_rfm_features())
    assert len(r['comparison'])==6
    assert all(X.shape==(4338,3) for X in r['matrices'].values())


def test_feature_order_rejection(rfm):
    with pytest.raises(ValueError):
        validate_feature_matrix(rfm[['Monetary','Frequency','Recency']])


def test_rfm_csv_not_rewritten(tmp_path,rfm):
    from src.rfm import save_rfm_features
    path=tmp_path/'rfm.csv';save_rfm_features(rfm,path)
    before=path.stat().st_mtime_ns
    save_rfm_features(rfm,path)
    assert path.stat().st_mtime_ns==before
