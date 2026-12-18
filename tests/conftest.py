"""Small, transaction-level recommendation fixtures; no fabricated report metrics."""
import pandas as pd
import pytest
from src.data_preprocessing import standardize_data_types


@pytest.fixture
def product_purchases():
    rows = [
        ('1','001A','RED MUG','u1','2023-01-01'),
        ('1','001A','RED MUG','u1','2023-01-01'),
        ('2','001A',' red   mug ','u1','2023-01-03'),
        ('3','001A','RED CUP','u2','2023-01-04'),
        ('1','B2','BLUE MUG','u1','2023-01-01'),
        ('3','B2','BLUE MUG','u2','2023-01-04'),
        ('4','B2','BLUE MUG','u3','2023-01-06'),
        ('4','C3','GREEN MUG','u3','2023-01-06'),
        ('5','D4','RED CUP','u4','2023-01-07'),
        ('6','PADS','PADS TO MATCH ALL CUSHIONS','u5','2023-01-08'),
        ('7','POST','POSTAGE','u6','2023-01-08'),
    ]
    d=pd.DataFrame(rows,columns=['InvoiceNo','StockCode','Description','CustomerID','InvoiceDate'])
    d['InvoiceDate']=pd.to_datetime(d['InvoiceDate']).astype('datetime64[ns]')
    d['Quantity']=2;d['UnitPrice']=3.;d['Country']='UK'
    return standardize_data_types(d[['InvoiceNo','StockCode','Description','Quantity','InvoiceDate','UnitPrice','CustomerID','Country']])[0]


@pytest.fixture
def recommendation_artifacts(product_purchases,tmp_path):
    from src.product_catalog import build_product_catalog
    from src.recommendation_engine import (prepare_purchase_interactions,build_customer_product_matrix,
        generate_product_neighbors,save_recommendation_artifacts,RankingPolicy)
    catalog=build_product_catalog(product_purchases)
    interactions=prepare_purchase_interactions(product_purchases,catalog)
    bundle=build_customer_product_matrix(interactions)
    log=build_customer_product_matrix(interactions,'log_frequency',bundle['codes'])['matrix']
    policy=RankingPolicy('fixture',min_support=2)
    neighbors=generate_product_neighbors(bundle,log,catalog,policy)
    folder=tmp_path/'recommender'
    save_recommendation_artifacts(catalog,bundle,neighbors,policy,{},folder)
    return folder
