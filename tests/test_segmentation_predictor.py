"""Validation, trusted artifacts, cache replacement and inference without fitting."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans

from src.rfm import FEATURE_ORDER,load_rfm_features
from src.customer_segmentation import MODEL_DIR,MODEL_FILE
from src.segmentation_predictor import (
    validate_prediction_input,predict_customer_segment,predict_customer_segments_batch,
    load_segmentation_bundle,load_segmentation_model,load_segment_mapping,
    get_segment_description,get_segment_recommendations,
)


@pytest.mark.parametrize('field,value',[
    ('recency',-1),('recency',.5),('frequency',0),('frequency',1.2),('monetary',0),
    ('monetary',-1),('recency',None),('frequency',pd.NA),('monetary',np.nan),
    ('monetary',np.inf),('recency',-np.inf),('recency',True),('frequency',np.bool_(False)),
    ('monetary',False),('monetary','bad'),('frequency','5'),('recency',10**500),
    ('frequency',2**60),('monetary',1+2j),
])
def test_invalid_single_values(field,value):
    values={'recency':5,'frequency':3,'monetary':500.};values[field]=value
    with pytest.raises(ValueError):predict_customer_segment(**values)


def test_single_batch_zero_and_advisories():
    X=pd.DataFrame([[0,10,5000.],[30,5,1800.],[1000,500,1.e6]],columns=FEATURE_ORDER,index=[8,4,2])
    batch=predict_customer_segments_batch(X[FEATURE_ORDER[::-1]])
    assert batch.index.tolist()==[8,4,2]
    for i,values in enumerate(X.itertuples(index=False,name=None)):
        single=predict_customer_segment(*values)
        assert single['cluster_id']==batch.iloc[i].ClusterID
        assert single['segment']==batch.iloc[i].Segment
        assert 'confidence' not in single and 'probability' not in single
    assert batch.iloc[-1].InputWarnings and batch.iloc[-1].Recency==1000
    assert predict_customer_segment(0,1,1e308)['input_warnings']
    assert get_segment_description(batch.iloc[0].Segment)
    assert get_segment_recommendations(batch.iloc[0].Segment)


def test_batch_invalid_and_input_preserved():
    X=pd.DataFrame([[5,3,500.]],columns=FEATURE_ORDER)
    before=X.copy(deep=True);predict_customer_segments_batch(X)
    pd.testing.assert_frame_equal(X,before)
    with pytest.raises(ValueError):predict_customer_segments_batch(X.assign(CustomerID='001'))
    with pytest.raises(ValueError):predict_customer_segments_batch(X.iloc[:0])
    bad=X.astype(object);bad.loc[0,'Frequency']=True
    with pytest.raises(ValueError):predict_customer_segments_batch(bad)


def test_no_fit_during_prediction(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('Prediction must not fit')
    monkeypatch.setattr(Pipeline,'fit',forbidden)
    monkeypatch.setattr(Pipeline,'fit_transform',forbidden)
    monkeypatch.setattr(KMeans,'fit',forbidden)
    assert predict_customer_segment(5,20,12000.)['segment']


def copy_artifacts(tmp_path):
    for name in [MODEL_FILE,'segment_mapping.json','segmentation_metadata.json']:
        shutil.copyfile(MODEL_DIR/name,tmp_path/name)
    return tmp_path


def test_missing_corrupt_and_version_mismatch(tmp_path):
    with pytest.raises(FileNotFoundError):load_segmentation_bundle(tmp_path)
    copy_artifacts(tmp_path)
    original=(tmp_path/MODEL_FILE).read_bytes()
    (tmp_path/MODEL_FILE).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='hash'):load_segmentation_bundle(tmp_path)
    (tmp_path/MODEL_FILE).write_bytes(original)
    path=tmp_path/'segment_mapping.json';m=json.loads(path.read_text());m['model_version']='wrong'
    path.write_text(json.dumps(m));meta=json.loads((tmp_path/'segmentation_metadata.json').read_text())
    meta['mapping_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path/'segmentation_metadata.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='versions differ'):load_segmentation_bundle(tmp_path)


def test_cache_replacement_loads_new_mapping(tmp_path):
    copy_artifacts(tmp_path)
    first=load_segmentation_bundle(tmp_path)
    path=tmp_path/'segment_mapping.json';mapping=json.loads(path.read_text())
    key=next(iter(mapping['clusters']));old=mapping['clusters'][key]['description']
    mapping['clusters'][key]['description']=old+' Updated description.'
    path.write_text(json.dumps(mapping))
    metadata_path=tmp_path/'segmentation_metadata.json';metadata=json.loads(metadata_path.read_text())
    metadata['mapping_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    metadata_path.write_text(json.dumps(metadata))
    second=load_segmentation_bundle(tmp_path)
    assert second is not first
    assert second['mapping'][int(key)]['description'].endswith(' Updated description.')
    assert not first['mapping'][int(key)]['description'].endswith(' Updated description.')


def test_fresh_python_process_all_customer_predictions():
    code='''import json,numpy as np
from src.rfm import load_rfm_features,FEATURE_ORDER
from src.segmentation_predictor import predict_customer_segments_batch
from src.data_loader import PROJECT_ROOT
import pandas as pd
r=load_rfm_features();p=predict_customer_segments_batch(r[FEATURE_ORDER])
s=pd.read_csv(PROJECT_ROOT/'data/processed/customer_segments.csv')
assert np.array_equal(p.ClusterID,s.ClusterID)
assert p.Segment.tolist()==s.Segment.tolist()
print(json.dumps({'customers':len(p),'predictions_equal':True}))
'''
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)['customers']==4338


def test_corrupt_but_hash_matching_pickle_fails_clearly(tmp_path):
    copy_artifacts(tmp_path)
    path=tmp_path/MODEL_FILE;path.write_bytes(b'not a joblib file')
    meta_path=tmp_path/'segmentation_metadata.json';meta=json.loads(meta_path.read_text())
    meta['model_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='could not be loaded'):
        load_segmentation_bundle(tmp_path)
