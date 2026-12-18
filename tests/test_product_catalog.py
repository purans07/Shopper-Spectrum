"""Product identity, aliases and explicit service exclusions."""
import json
import pandas as pd
from src.product_catalog import *


def test_normalization():
    assert normalize_product_name('  WHITE   HANGING\tHEART ')=='white hanging heart'
    assert normalize_product_name('ＭＵＧ')=='mug'
    assert normalize_product_name(None)==''


def test_codes_canonical_aliases_and_no_mutation(product_purchases):
    before=product_purchases.copy(deep=True)
    c=build_product_catalog(product_purchases).set_index('StockCode')
    assert '001A' in c.index and 'PADS' in c.index
    assert c.loc['001A','CanonicalDescription']=='RED MUG'
    assert set(json.loads(c.loc['001A','DescriptionAliases']))=={'RED MUG','red   mug','RED CUP'}
    assert c.loc['001A','PurchasingCustomers']==2 and c.loc['001A','PurchaseInvoices']==3
    pd.testing.assert_frame_equal(product_purchases,before)


def test_deterministic_tie_and_row_order(product_purchases):
    c=build_product_catalog(product_purchases)
    pd.testing.assert_frame_equal(c,build_product_catalog(product_purchases.sample(frac=1,random_state=42)))
    d=product_purchases.iloc[[0,3]].copy();d['Description']=pd.array(['Z NAME','A NAME'],dtype='string')
    assert build_product_catalog(d).iloc[0].CanonicalDescription=='A NAME'


def test_filtering_keeps_alphanumeric(product_purchases):
    c=build_product_catalog(product_purchases).set_index('StockCode')
    assert not c.loc['POST','RecommendationEligible']
    assert c.loc['PADS','RecommendationEligible'] and c.loc['001A','RecommendationEligible']
    assert identify_non_merchandise(product_purchases).sum()==1


def test_ambiguity_alias_code_partial_and_spelling(product_purchases):
    c=build_product_catalog(product_purchases);a=build_product_aliases(c)
    assert a['red cup']==['001A','D4']
    assert resolve_product_query('red cup',c,a)['status']=='ambiguous_product'
    assert resolve_product_query(' 001a ',c,a)['matches'][0]['stock_code']=='001A'
    assert resolve_product_query(' RED   MUG ',c,a)['matches'][0]['stock_code']=='001A'
    assert resolve_product_query('GREEN',c,a)['match_type']=='partial_name'
    miss=resolve_product_query('BULE MUG',c,a)
    assert miss['status']=='product_not_found' and miss['suggestions']
    assert resolve_product_query('',c,a)['status']=='invalid_input'
    assert resolve_product_query('POSTAGE',c,a)['status']=='excluded_product'
    assert search_products('MUG',c,a)


def test_identity_counts_and_rejection(product_purchases):
    import pytest
    c=build_product_catalog(product_purchases);a=product_identity_analysis(product_purchases,c)
    assert a['OriginalProducts']==6 and a['MultipleOriginalDescriptions']==1
    assert a['NormalizedNamesWithMultipleCodes']==1
    d=product_purchases.copy();d.loc[0,'Description']=''
    with pytest.raises(ValueError):build_product_catalog(d)
