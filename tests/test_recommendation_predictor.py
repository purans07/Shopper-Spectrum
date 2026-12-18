"""Persistence, read-only inference, validation and cache replacement."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import pytest
from src.recommendation_predictor import *


def test_search_query_statuses_and_fallback(recommendation_artifacts):
    folder=recommendation_artifacts
    a=recommend_products(' red   mug ',model_dir=folder)
    assert a['status']=='partial_results'
    assert a['matched_product']['stock_code']=='001A'
    assert a['recommendations'][0]['stock_code']=='B2'
    assert a['recommendations'][0]['source']=='collaborative_filtering'
    assert a['recommendations'][0]['shared_customers']==2
    assert all(r['cosine_similarity'] is None for r in a['fallback_recommendations'])
    assert recommend_products('RED CUP',model_dir=folder)['status']=='ambiguous_product'
    assert recommend_products('POSTAGE',model_dir=folder)['status']=='excluded_product'
    assert recommend_products('BULE MUG',model_dir=folder)['status']=='product_not_found'
    assert recommend_products('zzzzzzzzzz',model_dir=folder)['status']=='product_not_found'
    cold=recommend_products('PADS',model_dir=folder)
    assert cold['status']=='insufficient_data' and cold['fallback_recommendations']
    assert recommend_products('PADS',include_fallback=False,model_dir=folder)['fallback_recommendations']==[]
    assert search_product_names('MUG',model_dir=folder)
    assert get_product_details('001A',folder)['purchasing_customers']==2
    assert get_product_details('invalid',folder) is None


@pytest.mark.parametrize('value',[0,-1,21,True,1.5,'5',None])
def test_invalid_top_n(recommendation_artifacts,value):
    assert recommend_products('001A',top_n=value,model_dir=recommendation_artifacts)['status']=='invalid_input'


@pytest.mark.parametrize('value',['','  ',None,123,[]])
def test_empty_invalid_inputs(recommendation_artifacts,value):
    assert recommend_products(value,model_dir=recommendation_artifacts)['status']=='invalid_input'


def test_exact_code_not_partial(recommendation_artifacts):
    assert recommend_products_by_stock_code('001a',model_dir=recommendation_artifacts)['matched_product']['stock_code']=='001A'
    assert recommend_products_by_stock_code('MUG',model_dir=recommendation_artifacts)['status']=='product_not_found'
    assert recommend_products_by_stock_code('001',model_dir=recommendation_artifacts)['status']=='product_not_found'


def test_no_fit_during_inference_and_warm_cache(recommendation_artifacts,monkeypatch):
    import src.recommendation_engine as engine
    import src.product_catalog as catalog
    def forbidden(*args,**kwargs):raise AssertionError('Training called at inference')
    monkeypatch.setattr(engine,'generate_product_neighbors',forbidden)
    monkeypatch.setattr(engine,'build_customer_product_matrix',forbidden)
    monkeypatch.setattr(catalog,'build_product_catalog',forbidden)
    a=load_recommendation_artifacts(recommendation_artifacts)
    initial=recommend_products('001A',model_dir=recommendation_artifacts)
    monkeypatch.setattr(Path,'read_bytes',forbidden)
    assert load_recommendation_artifacts(recommendation_artifacts) is a
    assert recommend_products('001A',model_dir=recommendation_artifacts)==initial


def test_persistence_fresh_process(recommendation_artifacts):
    before=recommend_products('001A',model_dir=recommendation_artifacts)
    code='from src.recommendation_predictor import recommend_products;from pathlib import Path;import json;print(json.dumps(recommend_products("001A",model_dir=Path('+repr(str(recommendation_artifacts))+'))))'
    result=subprocess.run([sys.executable,'-c',code],check=True,text=True,capture_output=True)
    assert json.loads(result.stdout)==before
    _load=load_recommendation_artifacts(recommendation_artifacts)
    validate_recommendation_output(before)


def test_missing_and_corrupt_artifacts(recommendation_artifacts,tmp_path):
    assert recommend_products('001A',model_dir=tmp_path/'missing')['status']=='model_unavailable'
    with pytest.raises(RecommendationArtifactError):load_recommendation_artifacts(tmp_path/'missing')
    load_recommendation_artifacts(recommendation_artifacts)
    path=recommendation_artifacts/'product_index.json';path.write_text('{}')
    with pytest.raises(RecommendationArtifactError,match='Checksum'):load_recommendation_artifacts(recommendation_artifacts)


def test_cache_invalidation_and_aligned_corruption(recommendation_artifacts):
    folder=recommendation_artifacts
    old=load_recommendation_artifacts(folder)
    path=folder/'recommendation_metadata.json';meta=json.loads(path.read_text())
    meta['note']='changed';path.write_text(json.dumps(meta))
    new=load_recommendation_artifacts(folder)
    assert new is not old and new['metadata']['note']=='changed'
    neighbor=folder/'product_neighbors.npz'
    with np.load(neighbor) as z:arrays={k:z[k].copy() for k in z.files}
    arrays['indices'][0,0]=0
    np.savez_compressed(neighbor,**arrays)
    meta['artifact_sha256']['product_neighbors.npz']=hashlib.sha256(neighbor.read_bytes()).hexdigest()
    path.write_text(json.dumps(meta))
    with pytest.raises(RecommendationArtifactError,match='Self|alignment'):load_recommendation_artifacts(folder)


def test_actual_artifacts_integrity_all_products():
    bundle=load_recommendation_artifacts()
    assert len(bundle['codes'])==3660 and len(bundle['catalog'])==3665
    for q,code in enumerate(bundle['codes']):
        row=bundle['neighbors']['indices'][q]
        assert q not in row and len(set(row[row>=0]))==len(row[row>=0])
    for query in ['WHITE HANGING HEART T-LIGHT HOLDER','JUMBO BAG RED RETROSPOT',
                  'REGENCY CAKESTAND 3 TIER','WORLD WAR 2 GLIDERS ASSTD DESIGNS','POPCORN HOLDER']:
        result=recommend_products(query)
        assert result['status']=='success' and len(result['recommendations'])==5
        validate_recommendation_output(result)


def test_malformed_npz_with_matching_hash_is_friendly(recommendation_artifacts):
    folder=recommendation_artifacts
    p=folder/'product_neighbors.npz';p.write_bytes(b'PK\x03\x04broken archive')
    metadata_path=folder/'recommendation_metadata.json';meta=json.loads(metadata_path.read_text())
    meta['artifact_sha256'][p.name]=hashlib.sha256(p.read_bytes()).hexdigest();metadata_path.write_text(json.dumps(meta))
    with pytest.raises(RecommendationArtifactError,match='Cannot load'):load_recommendation_artifacts(folder)
    assert recommend_products('001A',model_dir=folder)['status']=='model_unavailable'


def test_approved_segmentation_read_only_helper(monkeypatch):
    from src.segmentation_snapshot import load_existing_segmentation_result
    from sklearn.pipeline import Pipeline
    from src.data_loader import PROJECT_ROOT
    expected=json.loads((PROJECT_ROOT/'reports/phase7_protected_hashes.json').read_text())['hashes']
    def forbidden(*args,**kwargs):raise AssertionError('Approved segmentation must not fit/write')
    monkeypatch.setattr(Pipeline,'fit',forbidden)
    monkeypatch.setattr(Path,'write_bytes',forbidden)
    monkeypatch.setattr(Path,'write_text',forbidden)
    result=load_existing_segmentation_result()
    assert result['segmented'].shape==(4338,6)
    for name,digest in expected.items():assert hashlib.sha256((PROJECT_ROOT/name).read_bytes()).hexdigest()==digest


def test_deployment_artifacts_do_not_store_customer_vectors():
    bundle=load_recommendation_artifacts()
    assert 'CustomerID' not in bundle['catalog'].columns
    assert bundle['metadata']['customer_identifiers_saved'] is False
    assert set(bundle['neighbors'])=={'indices','cosine','support','scores'}
    assert bundle['neighbors']['indices'].shape==(3660,20)
