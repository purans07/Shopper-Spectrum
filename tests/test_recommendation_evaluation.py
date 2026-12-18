"""Chronological invoice isolation, future blindness and exact metric examples."""
import numpy as np
import pandas as pd
import pytest
from src.product_catalog import build_product_catalog
from src.recommendation_evaluation import *


def test_metric_examples_fixed_precision_denominator():
    predicted=['a','x','b'];relevant={'a','b','c','d'}
    assert calculate_precision_at_k(predicted,relevant)==.4
    assert calculate_recall_at_k(predicted,relevant)==.5
    assert calculate_hit_rate_at_k(predicted,relevant)==1
    expected=1.5/sum(1/np.log2(i+2) for i in range(4))
    assert calculate_ndcg_at_k(predicted,relevant)==pytest.approx(expected)
    assert calculate_ndcg_at_k(['a','a'],{'a'})==1
    assert calculate_precision_at_k([],relevant)==0
    assert calculate_recall_at_k([],[])==0
    assert calculate_ndcg_at_k([],[])==0
    assert calculate_catalog_coverage([['a','b'],['b','z']],['a','b','c','d'])==.5


def test_complete_invoice_chronology_even_with_varied_times(product_purchases):
    d=product_purchases.copy()
    offsets=[0,1,5,7,0,7,20,20,29,31,35]
    d['InvoiceDate']=(pd.to_datetime('2023-01-01')+pd.to_timedelta(offsets,unit='D')).astype('datetime64[ns]')
    split=prepare_temporal_evaluation_split(d)
    groups=[set(split[k].InvoiceNo) for k in ['train','validation','test']]
    assert not groups[0]&groups[1] and not groups[0]&groups[2] and not groups[1]&groups[2]
    assert set.union(*groups)==set(d.InvoiceNo)
    assert split['train'].InvoiceDate.max()<pd.Timestamp(split['report']['train_end_exclusive'])
    assert split['validation'].InvoiceDate.max()<pd.Timestamp(split['report']['validation_end_exclusive'])
    assert len(split['train'])+len(split['validation'])+len(split['test'])==len(d)


def test_future_targets_do_not_choose_seed_and_unseen_targets_count(product_purchases):
    h=product_purchases.loc[product_purchases.CustomerID.isin(['u1','u2'])].copy()
    c=build_product_catalog(h)
    future=h.iloc[[0,1,2]].copy();future['InvoiceNo']='future';future['CustomerID']='u1'
    future['StockCode']=['001A','B2','UNSEEN'];future['InvoiceDate']=pd.Timestamp('2023-02-01')
    cases,report=prepare_evaluation_cases(h,future,c)
    assert cases[0]['seed']=='001A' # Latest historic invoice 2, independent of target.
    assert cases[0]['targets']=={'B2','UNSEEN'}
    assert report['unseen_relevant_product_count']==1
    assert calculate_recall_at_k(['B2'],cases[0]['targets'])==.5
    changed=future.copy();changed['StockCode']=['C','D','E']
    other,_=prepare_evaluation_cases(h,changed,c)
    assert other[0]['seed']==cases[0]['seed']
    assert 'UNSEEN' not in c.StockCode.tolist()
    assert 'UNSEEN' not in popularity_ranking(c)


def test_exclusion_reasons_new_customer_and_empty_target(product_purchases):
    h=product_purchases.loc[product_purchases.CustomerID.eq('u1')].copy();c=build_product_catalog(h)
    future=h.iloc[[0,1]].copy();future['InvoiceNo']=['future1','future2'];future['CustomerID']=['u1','new']
    cases,report=prepare_evaluation_cases(h,future,c)
    assert not cases
    assert report['exclusion_reasons']['new_customer']==1
    assert report['exclusion_reasons']['empty_target_after_seed_removal']==1


def test_historical_catalog_and_popularity_isolation(product_purchases):
    h=product_purchases.loc[product_purchases.CustomerID.isin(['u1','u2'])]
    c,b,l=build_historical_engine(h)
    assert 'PADS' not in b['codes'] and b['customers']==['u1','u2']
    before=popularity_predictions('001A',c)
    assert before==['B2']
    full=build_product_catalog(product_purchases)
    assert popularity_predictions('001A',c)==before
    assert set(popularity_predictions('001A',c)).issubset(set(h.StockCode))


def test_actual_split_report_and_validation_selection():
    from pathlib import Path
    import json
    result=json.loads(Path('reports/recommendation_evaluation_checkpoint.json').read_text())['results']
    table=pd.DataFrame(result['validation_results']);best=table.loc[table.Method.ne('Popularity')].sort_values(
        ['NDCG@5','Recall@5','FiveSupportedRate','Method'],ascending=[False,False,False,True]).iloc[0]
    assert result['selected_policy']['name']==best.Method
    assert result['test_case_report']['evaluated_queries']>0
    assert len(result['test_results'])==3
    assert result['chronological_split']['invoices_crossing_cutoff']==0
    assert sum(p['rows'] for p in result['chronological_split']['periods'].values())==397884
