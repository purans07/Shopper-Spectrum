"""Submission regressions with read-only project inputs and private failure fixtures."""
import json
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from qa.audit import protected
from src.data_loader import PROJECT_ROOT
from src.segmentation_predictor import load_segmentation_bundle
from src.recommendation_predictor import load_recommendation_artifacts, RecommendationArtifactError
from ui import data_service


def app():
    return AppTest.from_file(str(PROJECT_ROOT/'app.py'),default_timeout=60).run()


def click(a,label):
    next(b for b in a.button if b.label==label).click().run()
    assert not a.exception and not a.error


def test_integrity_and_portable_notebook():
    assert protected()==15
    cells=json.loads((PROJECT_ROOT/'notebooks/01_shopper_spectrum.ipynb').read_text())['cells']
    assert not any('/Users/' in str(c) for c in cells)
    assert all(o['output_type']!='error' for c in cells for o in c.get('outputs',[]))


@pytest.mark.parametrize('filename',['product_neighbors.npz','product_catalog.csv','recommendation_metadata.json'])
def test_catalog_recovery(tmp_path,filename):
    dest=tmp_path/'bundle'
    shutil.copytree(PROJECT_ROOT/'models/recommendation',dest)
    bundle=load_recommendation_artifacts(dest)
    path=dest/filename
    old=path.read_bytes()
    path.unlink()
    with pytest.raises(RecommendationArtifactError):
        load_recommendation_artifacts(dest)
    path.write_bytes(old)
    assert load_recommendation_artifacts(dest)['codes']==bundle['codes']


@pytest.mark.parametrize('filename',['segment_mapping.json','customer_segmentation_pipeline.joblib'])
def test_segment_recovery(tmp_path,filename):
    for file in (PROJECT_ROOT/'models').glob('*'):
        if file.is_file():
            shutil.copyfile(file,tmp_path/file.name)
    old=(tmp_path/filename).read_bytes()
    (tmp_path/filename).unlink()
    with pytest.raises((FileNotFoundError,ValueError,RuntimeError)):
        load_segmentation_bundle(tmp_path)
    (tmp_path/filename).write_bytes(old)
    assert len(load_segmentation_bundle(tmp_path)['mapping'])==4


def test_report_cache_returns_copies_and_recovers(tmp_path):
    f=tmp_path/'table.csv'
    f.write_text('Count\n5\n')
    copy=data_service.load(f)
    copy.iloc[0,0]=333
    assert data_service.load(f).iloc[0,0]==5
    f.write_text('')
    with pytest.raises(ValueError):
        data_service.load(f)
    f.write_text('Count\n6\n')
    assert data_service.load(f).iloc[0,0]==6
    f=tmp_path/'meta.json'
    f.write_text('{')
    with pytest.raises(json.JSONDecodeError):
        data_service.load(f)
    f.write_text('{"ok":true}')
    assert data_service.load(f)['ok']


def test_optional_profile_unavailable(monkeypatch):
    from ui.views import customer
    def missing(*args):
        raise FileNotFoundError('sensitive')
    monkeypatch.setattr(customer,'table',missing)
    a=app()
    click(a,'Predict Customer Segment')
    click(a,'Predict Cluster')
    assert a.warning and 'sensitive' not in a.warning[0].value
    assert any('Regular' in v.value for v in a.get('html'))


def test_search_cache_and_session_reset(monkeypatch):
    from ui.views import products
    calls=[]
    original=products.search_product_names
    def count(query):
        calls.append(query)
        return original(query)
    monkeypatch.setattr(products,'search_product_names',count)
    a=app()
    click(a,'Find Similar Products')
    a.text_input[0].set_value('85099B').run()
    a.run()
    click(a,'Get Recommendations')
    assert calls==['85099B']
    click(a,'Clear Search')
    assert 'suggestions' not in a.session_state
    a.text_input[0].set_value('a'*3000).run()
    assert a.warning and calls==['85099B']
    click(a,'Clear Search')
    assert a.text_input[0].value==''


def test_navigation_and_separate_sessions():
    a,b=app(),app()
    for session,label in [(a,'At-Risk'),(b,'High-Value')]:
        click(session,'Predict Customer Segment')
        click(session,label)
        click(session,'Predict Cluster')
        click(session,'About Project')
    for session,label in [(a,'At-Risk'),(b,'High-Value')]:
        click(session,'Customer Segmentation')
        assert session.subheader[0].value==label
