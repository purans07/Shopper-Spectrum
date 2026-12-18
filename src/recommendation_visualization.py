"""Ten readable 300-DPI recommendation charts, using the established project style."""
from __future__ import annotations
from pathlib import Path
import textwrap
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import PROJECT_ROOT
from src.data_preprocessing import load_cleaned_data
from src.visualization import set_theme, BLUE, TEAL, ORANGE
from src.recommendation_predictor import load_recommendation_artifacts
from src.recommendation_engine import (prepare_purchase_interactions,build_customer_product_matrix,
    calculate_product_similarity,calculate_shared_customer_counts)

FILENAMES=[
    '01_product_customer_distribution.png','02_product_popularity.png',
    '03_customer_product_matrix_sample.png','04_product_similarity_heatmap.png',
    '05_similarity_score_distribution.png','06_shared_customer_support.png',
    '07_top_five_recommendations.png','08_recommendation_method_comparison.png',
    '09_recommendation_coverage.png','10_collaborative_vs_popularity.png']


def wrap(value: str,width: int=35) -> str:
    """Wrap display labels without truncation."""
    return '\n'.join(textwrap.wrap(str(value),width))


def create_recommendation_figures(summary: dict[str,Any],output_dir: Path|None=None) -> list[Path]:
    """Rebuild bounded display slices, never retrain or allocate a dense catalog square.

    Similarity distribution: seed-42 sample of 128 query products, positive
    nonself edges to all products, then up to 10,000 edges sampled uniformly.
    Heatmap: top eight jumbo bags and four leading neighbors of each of three
    example products, deduplicated, trimmed/padded deterministically to 20.
    """
    set_theme()
    folder=Path(output_dir) if output_dir else PROJECT_ROOT/'reports/figures/recommendation'
    folder.mkdir(parents=True,exist_ok=True)
    paths=[]
    bundle=load_recommendation_artifacts();catalog=bundle['catalog'];codes=bundle['codes']
    lookup=bundle['lookup'];eligible=catalog.loc[catalog.RecommendationEligible]
    data=load_cleaned_data();interactions=prepare_purchase_interactions(data,catalog)
    binary=build_customer_product_matrix(interactions,product_codes=codes)
    matrix=binary['matrix'];item=matrix.T.tocsr()

    def save(fig,number,note):
        fig.text(.015,.015,note,fontsize=9,color='#475569')
        fig.tight_layout(rect=(0,.05,1,.99))
        path=folder/FILENAMES[number-1]
        fig.savefig(path,dpi=300,facecolor='white');plt.close(fig);paths.append(path)

    fig,ax=plt.subplots()
    bins=np.geomspace(1,float(eligible.PurchasingCustomers.max())+1,40)
    ax.hist(eligible.PurchasingCustomers,bins=bins,color=BLUE,edgecolor='white')
    ax.set_xscale('log');ax.set(title='Purchasing evidence is uneven across merchandise',
        xlabel='Distinct purchasing customers per product (log scale)',ylabel='Number of products')
    save(fig,1,f"All {len(eligible):,} merchandise codes retained; {summary['single_customer_merchandise_products']} have one purchasing customer.")

    top=eligible.sort_values(['PurchasingCustomers','StockCode'],ascending=[False,True]).head(12).iloc[::-1]
    fig,ax=plt.subplots(figsize=(12,9))
    ax.barh([wrap(f'{r.CanonicalDescription} [{r.StockCode}]') for r in top.itertuples()],top.PurchasingCustomers,color=TEAL)
    for n,v in enumerate(top.PurchasingCustomers):ax.text(v+10,n,f'{v:,}',va='center',fontsize=9)
    ax.set_xlim(0,top.PurchasingCustomers.max()*1.16)
    ax.set(title='Most widely purchased merchandise',xlabel='Distinct purchasing customers')
    save(fig,2,'Popularity counts customers, not quantities or duplicated invoice lines; all codes stay distinct.')

    jumbo=eligible.loc[eligible.NormalizedDescription.str.contains('jumbo bag')].sort_values(
        ['PurchasingCustomers','StockCode'],ascending=[False,True]).head(8).StockCode.tolist()
    selected=list(jumbo)
    for e in summary['examples'][:3]:
        selected.append(e['matched_product']['stock_code'])
        selected.extend(r['stock_code'] for r in e['recommendations'][:4])
    selected=list(dict.fromkeys(selected))
    for code in eligible.sort_values(['PurchasingCustomers','StockCode'],ascending=[False,True]).StockCode:
        if len(selected)>=20:break
        if code not in selected:selected.append(code)
    selected=selected[:20];indices=[bundle['code_index'][c] for c in selected]
    sample_codes=selected[:12];sample_indices=indices[:12]
    activity=np.asarray(matrix[:,sample_indices].sum(axis=1)).ravel()
    active_rows=np.flatnonzero(activity>0)
    ordered_rows=active_rows[np.lexsort((active_rows,-activity[active_rows]))]
    row_indices=ordered_rows[np.linspace(0,len(ordered_rows)-1,min(12,len(ordered_rows)),dtype=int)]
    sample=matrix[row_indices][:,sample_indices].toarray()
    labels=[wrap(f'{lookup.loc[c,"CanonicalDescription"]} [{c}]',22) for c in sample_codes]
    fig,ax=plt.subplots(figsize=(14,10))
    sns.heatmap(sample,cmap=sns.color_palette(['#EFF6FF',BLUE],as_cmap=True),vmin=0,vmax=1,annot=True,fmt='d',
        xticklabels=labels,yticklabels=[f'Customer {n+1:02d}' for n in range(len(row_indices))],cbar_kws={'ticks':[0,1]},ax=ax)
    ax.tick_params(axis='x',labelsize=8);ax.set_xticklabels(ax.get_xticklabels(),rotation=45,ha='right')
    ax.set(title='Customer–Description purchase matrix: readable sparse sample',xlabel='Canonical product description [StockCode]',ylabel='CustomerID (masked local sample)')
    save(fig,3,'12 merchandise products; 12 customers spread across activity ranks on this subset. 1 = ever purchased; 0 = unobserved.')

    heat=calculate_product_similarity(item,indices)[:,indices].toarray()
    fig,ax=plt.subplots(figsize=(17,15))
    sns.heatmap(heat,vmin=0,vmax=1,cmap='YlGnBu',annot=True,fmt='.2f',annot_kws={'fontsize':7},
        xticklabels=selected,yticklabels=[wrap(f'{lookup.loc[c,"CanonicalDescription"]} [{c}]',38) for c in selected],ax=ax,
        cbar_kws={'label':'Raw binary cosine similarity'})
    ax.set_xticklabels(ax.get_xticklabels(),rotation=60,ha='right');ax.tick_params(axis='y',labelsize=8)
    ax.set(title='Purchase-history similarity among 20 related merchandise products',xlabel='StockCode',ylabel='Canonical description [StockCode]')
    save(fig,4,'Subset: eight leading jumbo bags + three example products and their leading neighbors; full 3,660-item catalog remains separate.')

    rng=np.random.default_rng(42);queries=np.sort(rng.choice(len(codes),min(128,len(codes)),replace=False))
    cos=calculate_product_similarity(item,queries).toarray()
    support=calculate_shared_customer_counts(matrix,queries).toarray()
    mask=cos>0;mask[np.arange(len(queries)),queries]=False
    similarities=cos[mask];supports=support[mask]
    take=rng.choice(len(similarities),min(10000,len(similarities)),replace=False)
    similarities=similarities[take];supports=supports[take]
    fig,ax=plt.subplots()
    ax.hist(similarities,bins=np.linspace(0,1,41),color=BLUE,edgecolor='white');ax.set_yscale('log')
    ax.set(title='Positive product similarities are mostly modest',xlabel='Raw binary cosine similarity',ylabel='Sampled product pairs (log count)',xlim=(0,1))
    save(fig,5,'Seed 42: 128 uniformly sampled query rows against all products; up to 10,000 positive nonself directed pairs. Zero overlaps omitted.')

    fig,ax=plt.subplots()
    ax.scatter(supports,similarities,s=14,alpha=.25,color=TEAL,rasterized=True)
    ax.set_xscale('log');ax.set(title='High cosine similarity can have little customer support',
        xlabel='Shared purchasing customers (log scale)',ylabel='Raw binary cosine similarity',ylim=(0,1.03))
    save(fig,6,'Same 10,000-pair sample as figure 05. Shrinkage ranks cosine × support / (support + 10), reducing rare-pair influence.')

    example=summary['examples'][0];recs=example['recommendations'][::-1]
    labels=[wrap(f"{r['product_name']} [{r['stock_code']}]",40) for r in recs]
    y=np.arange(len(recs));fig,ax=plt.subplots(figsize=(13,8))
    ax.barh(y+.17,[r['cosine_similarity'] for r in recs],height=.32,color=BLUE,label='Raw cosine')
    ax.barh(y-.17,[r['ranking_score'] for r in recs],height=.32,color=TEAL,label='Support-adjusted score')
    for n,r in enumerate(recs):ax.text(r['cosine_similarity']+.012,n+.17,f"{r['cosine_similarity']:.3f} · {r['shared_customers']} customers",va='center',fontsize=9)
    ax.set_yticks(y,labels);ax.set_xlim(0,1);ax.legend(loc='lower right')
    ax.set(title='Top five neighbors of WHITE HANGING HEART T-LIGHT HOLDER',xlabel='Similarity / ranking score (neither is a probability)')
    save(fig,7,'Actual saved-model output; order follows adjusted score, support, cosine and StockCode, with name diversity. Query code 85123A excluded.')

    val=pd.DataFrame(summary['evaluation']['validation_results']);x=np.arange(len(val))
    fig,ax=plt.subplots(figsize=(13,7))
    ax.bar(x-.18,val['NDCG@5'],width=.36,color=BLUE,label='NDCG@5')
    ax.bar(x+.18,val['Precision@5'],width=.36,color=TEAL,label='Precision@5')
    ax.set_xticks(x,val.Method,rotation=25,ha='right');ax.legend()
    ax.set(title='Validation selects support shrinkage with alpha = 10',ylabel='Held-out ranking metric',ylim=(0,float(val['NDCG@5'].max())*1.25))
    save(fig,8,'Eight prespecified collaborative policies; popularity diagnostic. Selection uses validation NDCG@5, then Recall@5 and supported coverage.')

    cf,pop=summary['evaluation']['test_results'][:2];cover=summary['full_catalog_coverage']
    labels=['Test catalog\ncoverage','Test query\ncoverage','Full-catalog queries\nwith five supported matches']
    cfvalues=[cf['CatalogCoverage'],cf['QueryCoverage'],cover['FiveSupportedRate']]
    fig,ax=plt.subplots(figsize=(11,7));bars=ax.bar(labels,np.array(cfvalues)*100,color=[BLUE,TEAL,ORANGE])
    for b,v in zip(bars,cfvalues):ax.text(b.get_x()+b.get_width()/2,v*100+1,f'{v:.2%}',ha='center')
    ax.set(title='Exposure and evidence coverage measure different things',ylabel='Percent',ylim=(0,112))
    save(fig,9,f"Test catalog coverage: distinct returned products / historical catalog. Query coverage: at least one supported match. Popularity catalog coverage: {pop['CatalogCoverage']:.2%}.")

    metrics=['Precision@5','Recall@5','HitRate@5','NDCG@5'];x=np.arange(4)
    fig,ax=plt.subplots(figsize=(11,7))
    ax.bar(x-.18,[cf[m] for m in metrics],width=.36,color=BLUE,label='Selected collaborative method')
    ax.bar(x+.18,[pop[m] for m in metrics],width=.36,color=ORANGE,label='Historical popularity')
    for pos,m in enumerate(metrics):
        for shift,row in [(-.18,cf),(.18,pop)]:ax.text(pos+shift,row[m]+.004,f'{row[m]:.3f}',ha='center',fontsize=9)
    ax.set_xticks(x,metrics);ax.set_ylim(0,max(cf['HitRate@5'],pop['HitRate@5'])*1.22)
    ax.set(title='Independent chronological test: improvement has trade-offs',ylabel='Held-out metric');ax.legend()
    save(fig,10,'Same 1,513 eligible queries. Collaborative method improves precision/recall/NDCG; popularity has slightly higher hit rate. No fallback used.')
    return paths
