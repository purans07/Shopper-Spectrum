"""Sparse aggregation, exact cosine/support and deterministic ranking."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from src.product_catalog import build_product_catalog
from src.recommendation_engine import *


def test_matrix_alignment_aggregation_frequency(product_purchases):
    c=build_product_catalog(product_purchases);i=prepare_purchase_interactions(product_purchases,c)
    assert not i.StockCode.eq('POST').any()
    assert i.loc[(i.CustomerID=='u1')&(i.StockCode=='001A'),'InvoiceFrequency'].item()==2
    b=build_customer_product_matrix(i)
    assert sparse.isspmatrix_csr(b['matrix']) and b['matrix'].shape==(5,5)
    assert b['codes']==['001A','B2','C3','D4','PADS']
    assert b['customers']==['u1','u2','u3','u4','u5']
    assert b['matrix'][0,0]==1
    freq=build_customer_product_matrix(i,'invoice_frequency',b['codes'])['matrix']
    log=build_customer_product_matrix(i,'log_frequency',b['codes'])['matrix']
    assert freq[0,0]==2 and log[0,0]==pytest.approx(np.log1p(2))
    assert b['statistics']['NonzeroInteractions']==8
    assert sparse_memory_bytes(b['matrix'])==b['statistics']['SparseMemoryBytes']
    with pytest.raises(ValueError):build_customer_product_matrix(pd.concat([i,i]))


def test_cosine_identical_disjoint_zero_and_manual():
    items=sparse.csr_matrix([[1,1,0],[1,1,0],[0,0,1],[1,0,1],[0,0,0]],dtype=np.int8)
    s=calculate_product_similarity(items).toarray()
    assert s[0,1]==pytest.approx(1) and s[0,2]==0
    assert s[0,3]==pytest.approx(1/2) and s[4,4]==0
    assert np.allclose(s,s.T) and np.isfinite(s).all()
    assert s.min()>=0 and s.max()<=1+1e-12
    assert np.allclose(calculate_product_similarity(items,[0]).toarray(),s[[0]])


def test_shared_customer_count_no_integer_overflow():
    matrix=sparse.csr_matrix(np.ones((400,2),dtype=np.int8))
    s=calculate_shared_customer_counts(matrix).toarray()
    assert s.dtype==np.int64 and (s==400).all()


def test_ranking_shrinkage_minimum_support_ties_and_names():
    codes=['Q','A','B','C','D'];names=['query','a','b','c','d']
    cos=np.array([1,.9,.8,.8,.8]);support=np.array([30,1,20,20,20])
    raw=rank_similar_products(0,cos,support,codes,names,RankingPolicy(),4)
    assert raw['indices'].tolist()==[1,2,3,4]
    shrink=rank_similar_products(0,cos,support,codes,names,RankingPolicy(alpha=5),4)
    assert shrink['indices'].tolist()==[2,3,4,1]
    assert shrink['scores'][0]==pytest.approx(.8*20/25)
    minimum=rank_similar_products(0,cos,support,codes,names,RankingPolicy(min_support=2),5)
    assert minimum['indices'].tolist()==[2,3,4]
    names=['query','same','same','other','query']
    diverse=rank_similar_products(0,cos,support,codes,names,RankingPolicy(),3)
    assert diverse['indices'].tolist()==[1,3,2]
    empty=rank_similar_products(0,cos,np.ones(5),codes,names,RankingPolicy(min_support=5),5)
    assert len(empty['indices'])==0


def test_batched_neighbors_match_full_exhaustive_ranking(product_purchases):
    c=build_product_catalog(product_purchases);i=prepare_purchase_interactions(product_purchases,c)
    b=build_customer_product_matrix(i);l=build_customer_product_matrix(i,'log_frequency',b['codes'])['matrix']
    policies=[RankingPolicy(),RankingPolicy('shrink',alpha=3),RankingPolicy('log',weighting='log_frequency')]
    alln=generate_neighbors_for_policies(b,l,c,policies,batch_size=2)
    names=c.set_index('StockCode').loc[b['codes']].NormalizedDescription.tolist()
    support=calculate_shared_customer_counts(b['matrix']).toarray()
    for p in policies:
        s=calculate_product_similarity((b['matrix'] if p.weighting=='binary' else l).T.tocsr()).toarray()
        for q in range(len(b['codes'])):
            expected=rank_similar_products(q,s[q],support[q],b['codes'],names,p,20)
            for field in expected:assert np.allclose(alln[p.name][q][field],expected[field])
            assert q not in alln[p.name][q]['indices']


@pytest.mark.parametrize('kwargs',[{'alpha':-1},{'min_support':0},{'weighting':'quantity'}])
def test_invalid_policies(kwargs):
    with pytest.raises(ValueError):RankingPolicy(**kwargs)
