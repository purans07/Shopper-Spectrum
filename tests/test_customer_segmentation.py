"""Approved training, raw profiles, ID-independent interpretation and persistence."""
import json
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

from src.rfm import load_rfm_features, FEATURE_ORDER
from src.customer_segmentation import (
    build_segmentation_pipeline, train_segmentation_model,
    assign_customer_clusters, calculate_cluster_profiles, derive_segment_mapping,
    validate_segment_mapping, create_segmented_dataset, verify_approved_configuration,
    MODEL_DIR, MODEL_VERSION,
)
from src.segmentation_predictor import load_segmentation_bundle


@pytest.fixture(scope='module')
def trained():
    return load_rfm_features(), load_segmentation_bundle()


def test_approved_pipeline_structure():
    model=build_segmentation_pipeline()
    assert list(model.named_steps)==['transform','scale','kmeans']
    assert isinstance(model.named_steps['scale'],StandardScaler)
    k=model.named_steps['kmeans']
    assert (k.n_clusters,k.random_state,k.n_init,k.max_iter,k.tol)==(4,42,20,300,.0001)


def test_actual_training_reproducibility_alignment_and_input_preservation(trained):
    rfm,bundle=trained;before=rfm.copy(deep=True)
    verify_approved_configuration(rfm)
    fresh=train_segmentation_model(rfm)
    expected=bundle['model'].predict(rfm[FEATURE_ORDER])
    assert adjusted_rand_score(expected,fresh.predict(rfm[FEATURE_ORDER]))==1
    assert len(np.unique(expected))==4
    assigned=assign_customer_clusters(fresh,rfm)
    pd.testing.assert_frame_equal(assigned.iloc[:,:4],rfm)
    pd.testing.assert_frame_equal(rfm,before)
    assert list(fresh.feature_names_in_)==FEATURE_ORDER
    assert list(fresh.named_steps['kmeans'].feature_names_in_)==FEATURE_ORDER


def test_raw_profiles_reconciliation_and_mapping(trained):
    rfm,bundle=trained
    assigned=assign_customer_clusters(bundle['model'],rfm)
    profiles=calculate_cluster_profiles(assigned)
    assert profiles.Customers.sum()==len(rfm)
    assert profiles.TotalFrequency.sum()==18532
    assert profiles.TotalMonetary.sum()==pytest.approx(8911407.904)
    assert profiles.CustomerSharePct.sum()==pytest.approx(100)
    assert profiles.GrossValueSharePct.sum()==pytest.approx(100)
    mapping=derive_segment_mapping(profiles)
    validate_segment_mapping(mapping)
    result=create_segmented_dataset(assigned,mapping)
    assert result.shape==(4338,6) and result.Segment.nunique()==4
    assert not result.isna().any().any()
    for cluster,subset in assigned.groupby('ClusterID'):
        assert profiles.loc[cluster,'Monetary_mean']==pytest.approx(subset.Monetary.mean())
        assert profiles.loc[cluster,'AverageOrderValue']==pytest.approx(subset.Monetary.sum()/subset.Frequency.sum())


def test_mapping_independent_of_numeric_ids(trained):
    rfm,bundle=trained
    p=calculate_cluster_profiles(assign_customer_clusters(bundle['model'],rfm))
    original=derive_segment_mapping(p)
    permutation={0:3,1:0,2:1,3:2}
    renamed=p.rename(index=permutation)
    remapped=derive_segment_mapping(renamed)
    assert all(remapped[permutation[c]]==label for c,label in original.items())
    with pytest.raises(ValueError):derive_segment_mapping(p.iloc[:3])
    ambiguous=p.copy();ambiguous['Recency_median']=1
    with pytest.raises(ValueError):derive_segment_mapping(ambiguous)
    with pytest.raises(ValueError):validate_segment_mapping({0:'Regular'})


def test_saved_customer_csv_and_metadata(trained):
    from src.data_loader import PROJECT_ROOT
    rfm,bundle=trained
    data=pd.read_csv(PROJECT_ROOT/'data/processed/customer_segments.csv',
        dtype={'CustomerID':'string','Recency':'int64','Frequency':'int64','Monetary':'float64',
               'ClusterID':'int64','Segment':'string'},float_precision='round_trip')
    pd.testing.assert_frame_equal(data.iloc[:,:4],rfm,check_exact=True)
    assert np.array_equal(data.ClusterID,bundle['model'].predict(rfm[FEATURE_ORDER]))
    assert bundle['metadata']['model_version']==MODEL_VERSION==bundle['model'].model_version_
    assert all(bundle['mapping'][int(c)]['segment']==s for c,s in zip(data.ClusterID,data.Segment))


def test_visualization_exports_and_interactive_payload(tmp_path,trained):
    from PIL import Image
    from src.segmentation_visualization import create_segmentation_figures,FILENAMES
    rfm,bundle=trained
    assigned=assign_customer_clusters(bundle['model'],rfm)
    p=calculate_cluster_profiles(assigned);mapping=derive_segment_mapping(p)
    p['Segment']=p.index.map(mapping)
    segmented=create_segmented_dataset(assigned,mapping)
    files=create_segmentation_figures({'segmented':segmented,'profiles':p},tmp_path)
    assert {x.name for x in files}==set(FILENAMES)
    for path in files:
        with Image.open(path) as im:
            assert im.width>=3000 and im.height>=1900
            assert im.info['dpi'][0]==pytest.approx(300,abs=.1)
    html=(tmp_path/'interactive_rfm_3d.html').read_text()
    assert 'scatter3d' in html and 'plotly.js' in html
    assert '"CustomerID"' not in html
    assert '<script src=' not in html
