"""Small controlled clustering tests; primary experiment reports checked separately."""
import json
import warnings
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score
from src.cluster_evaluation import (fit_experimental_kmeans,evaluate_cluster_metrics,
    evaluate_k_range,evaluate_cluster_stability,aligned_ari,strict_value)


@pytest.fixture
def X():
    rng=np.random.default_rng(12)
    return np.r_[rng.normal(0,.15,(15,3)),rng.normal(5,.15,(15,3)),rng.normal(-5,.15,(15,3))]


def test_kmeans_reproducible(X):
    a=fit_experimental_kmeans(X,3);b=fit_experimental_kmeans(X,3)
    assert adjusted_rand_score(a.labels_,b.labels_)==1
    np.testing.assert_allclose(a.cluster_centers_,b.cluster_centers_)
    assert len(np.unique(a.labels_))==3


def test_k_range_and_metrics(X):
    t=evaluate_k_range(X,'test',range(1,5))
    assert t.K.tolist()==[1,2,3,4]
    assert pd.isna(t.iloc[0].Silhouette) and pd.isna(t.iloc[0].DaviesBouldin)
    assert pd.isna(t.iloc[0].CalinskiHarabasz)
    assert t.iloc[0].Inertia==pytest.approx(np.square(X-X.mean(axis=0)).sum())
    assert t.Silhouette.dropna().between(-1,1).all()
    assert t.DaviesBouldin.dropna().ge(0).all()
    assert t.CalinskiHarabasz.dropna().gt(0).all()
    assert all(sum(v)==len(X) for v in t.ClusterSizes)


def test_insufficient_and_degenerate():
    with pytest.raises(ValueError):fit_experimental_kmeans(np.ones((2,3)),3)
    with pytest.warns(ConvergenceWarning):m=fit_experimental_kmeans(np.ones((4,3)),2)
    v=evaluate_cluster_metrics(np.ones((4,3)),m)
    assert v['ActualClusters']==1 and v['Silhouette'] is None
    assert v['MinSize']==0
    t=evaluate_k_range(np.array([[0.,0,0],[0,0,0],[1,1,1],[1,1,1]]),'dup',[1,2])
    assert t.iloc[1].ActualClusters==2


def test_ari_alignment_and_permuted_labels():
    a=pd.Series([0,0,1,1],index=['a','b','c','d'])
    b=pd.Series([8,9,9,8],index=['d','a','b','c'])
    ari,n=aligned_ari(a,b)
    assert ari==1 and n==4
    assert adjusted_rand_score([0,0,1,1],[2,2,0,0])==1


def test_stability_small_fixture(X):
    rfm=pd.DataFrame({'CustomerID':pd.Series([f'{i:03d}' for i in range(len(X))],dtype='string'),
                      'Recency':np.arange(len(X),dtype='int64'),
                      'Frequency':np.arange(1,len(X)+1,dtype='int64'),
                      'Monetary':np.arange(1,len(X)+1,dtype=float)**2})
    summary,repeats=evaluate_cluster_stability(rfm,'E',3,seeds=[1,2,3])
    assert len(repeats)==6
    assert repeats.ARI.between(-1,1).all()
    assert all(sum(v)==len(rfm) for v in repeats.SortedClusterSizes)
    assert summary['InitializationMeanARI']<=1


def test_strict_json():
    payload=strict_value({'x':np.nan,'y':np.inf,'z':[np.int64(3),np.bool_(True)]})
    assert json.loads(json.dumps(payload,allow_nan=False))=={'x':None,'y':None,'z':[3,True]}


def candidate_fixture():
    from src.cluster_evaluation import TABLE_DIR
    def read(name):return pd.read_csv(TABLE_DIR/f'{name}.csv')
    return (read('kmeans_experiments'),read('cluster_stability'),
            read('sensitivity_analysis'),read('candidate_rfm_profiles'),read('inertia_improvements'))


def test_recommendation_separates_business_and_statistics():
    from src.cluster_evaluation import recommend_cluster_configuration
    c,r=recommend_cluster_configuration(*candidate_fixture())
    assert r['best_supported_statistical']['Pipeline']=='C'
    assert r['best_supported_statistical']['K']==2
    assert (r['recommended_pipeline'],r['recommended_k'])==('E',4)
    assert r['best_supported_k4']['BroadStableDiagnostic']
    assert all(r['business_evidence'].values())
    assert not c.loc[c.Pipeline.eq('B'),'BroadStableDiagnostic'].any()


def test_empty_shortlist_and_missing_k4():
    from src.cluster_evaluation import recommend_cluster_configuration,shortlist_configurations
    g,s,a,p,i=candidate_fixture()
    with pytest.raises(ValueError,match='No shortlisted'):
        recommend_cluster_configuration(g,s.iloc[:0],a)
    assert shortlist_configurations(g.iloc[:0])==[]
    s=s.loc[s.K.ne(4)]
    _,r=recommend_cluster_configuration(g,s,a,p,i)
    assert r['best_supported_k4'] is None
    assert r['recommended_k']==2


def test_unstable_k4_not_recommended():
    from src.cluster_evaluation import recommend_cluster_configuration
    g,s,a,p,i=candidate_fixture()
    s.loc[s.K.eq(4),'SubsamplingMeanARI']=.2
    _,r=recommend_cluster_configuration(g,s,a,p,i)
    assert r['best_supported_k4'] is None and r['recommended_k']==2
    s['InitializationMeanARI']=0
    with pytest.raises(ValueError,match='No candidate passes'):
        recommend_cluster_configuration(g,s,a,p,i)


def test_cache_integrity_and_no_expensive_recompute(monkeypatch):
    import src.cluster_evaluation as ce
    from pathlib import Path
    from copy import deepcopy
    summary=json.loads((ce.PROJECT_ROOT/'reports/cluster_selection_summary.json').read_text())
    assert ce.validate_cached_reports(summary,ce.PROJECT_ROOT,ce.experiment_fingerprint())
    bad=deepcopy(summary);bad['fingerprint']='stale'
    assert not ce.validate_cached_reports(bad,ce.PROJECT_ROOT,ce.experiment_fingerprint())
    bad=deepcopy(summary);key=next(iter(bad['report_hashes']));bad['report_hashes'][key]='corrupt'
    assert not ce.validate_cached_reports(bad,ce.PROJECT_ROOT,ce.experiment_fingerprint())
    bad=deepcopy(summary);bad['report_hashes']={}
    assert not ce.validate_cached_reports(bad,ce.PROJECT_ROOT,ce.experiment_fingerprint())
    def forbidden(*args,**kwargs):raise AssertionError('Valid cache must not refit models')
    monkeypatch.setattr(ce,'primary_experiments',forbidden)
    result=ce.run_cluster_selection()
    assert len(result['tables']['kmeans_experiments'])==60


def test_real_grid_accounting_and_reference_results():
    from src.cluster_evaluation import TABLE_DIR
    g=pd.read_csv(TABLE_DIR/'kmeans_experiments.csv')
    assert len(g)==60 and g.groupby('Pipeline').size().eq(10).all()
    assert g.loc[g.K.eq(1),['Silhouette','DaviesBouldin','CalinskiHarabasz']].isna().all().all()
    assert g.Silhouette.notna().sum()==54
    assert g.ActualClusters.eq(g.K).all() and not g.IterationLimitReached.any()
    assert all(sum(json.loads(v))==4338 for v in g.ClusterSizes)
    row=g.loc[g.Pipeline.eq('E')&g.K.eq(4)].iloc[0]
    assert row.Silhouette==pytest.approx(.380495,abs=1e-6)
    assert row.Inertia==pytest.approx(3241.939745,abs=1e-5)
    stability=pd.read_csv(TABLE_DIR/'stability_repetitions.csv')
    assert stability.groupby(['Pipeline','K','Kind']).size().eq(10).all()
    sensitivity=pd.read_csv(TABLE_DIR/'sensitivity_analysis.csv')
    assert sensitivity.loc[sensitivity.Scenario.str.startswith('B '),'LostCustomers'].eq(1).all()


def test_all_twelve_figures(tmp_path):
    from PIL import Image
    from src.cluster_evaluation import run_cluster_selection
    from src.visualization import create_cluster_selection_figures,CLUSTER_SELECTION_FILENAMES
    files=create_cluster_selection_figures(run_cluster_selection(),tmp_path)
    assert {p.name for p in files}==set(CLUSTER_SELECTION_FILENAMES)
    for path in files:
        with Image.open(path) as im:
            assert im.width>=3000 and im.height>=1900
            assert im.info['dpi'][0]==pytest.approx(300,abs=.1)
