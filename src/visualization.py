"""Consistent Matplotlib/Seaborn EDA charts with 300-DPI PNG exports."""
from pathlib import Path
import textwrap
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import PROJECT_ROOT

FILENAMES = [
    '01_top_countries_transactions.png', '02_top_countries_purchase_value.png',
    '03_international_markets.png', '04_top_products_quantity.png',
    '05_top_products_purchase_value.png', '06_monthly_purchase_value.png',
    '07_monthly_transactions.png', '08_monthly_customers.png',
    '09_weekday_transactions.png', '10_hourly_transactions.png',
    '11_weekday_hour_heatmap.png', '12_transaction_value_distribution.png',
    '13_customer_spending_distribution.png', '14_customer_spending_pareto.png',
    '15_basket_size_distribution.png', '16_monthly_average_order_value.png',
]
BLUE, TEAL, ORANGE = '#2563EB', '#0D9488', '#B45309'


def set_theme() -> None:
    """Accessible colors, light grid, consistent fonts and dimensions."""
    sns.set_theme(style='whitegrid', context='notebook', rc={
        'figure.figsize':(11,6.5), 'axes.titlesize':16, 'axes.titleweight':'bold',
        'axes.labelcolor':'#0F172A', 'text.color':'#0F172A',
        'grid.alpha':.2, 'axes.spines.top':False, 'axes.spines.right':False,
        'font.family':'DejaVu Sans', 'figure.facecolor':'white'})


def create_eda_figures(result: dict[str, Any], output_dir: Path | None = None) -> list[Path]:
    """Save all required charts; each histogram retains every observation.

    Histograms use log-scaled x axes and geometric bins for skewed values;
    the units on tick labels are original values, not log-transformed amounts.
    Figures are closed after export; notebook displays the exported PNGs.
    """
    set_theme()
    folder = Path(output_dir) if output_dir is not None else PROJECT_ROOT / 'reports/figures/eda'
    folder.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, number, note='Duplicates and outliers retained • Currency unspecified'):
        fig.text(.01,.015,note,fontsize=9,color='#475569')
        fig.tight_layout(rect=(0,.05,1,1))
        path = folder / FILENAMES[number-1]
        fig.savefig(path,dpi=300,facecolor='white')
        plt.close(fig)
        paths.append(path)

    def bar(table, column, number, title, labels=None):
        table = table.sort_values(column,ascending=False,kind='stable').head(10).iloc[::-1]
        names = table.index.astype(str) if labels is None else table[labels]
        names = ['\n'.join(textwrap.wrap(str(x),42)) for x in names]
        fig,ax = plt.subplots(figsize=(11,8) if labels else (11,6.5))
        values = table[column].to_numpy()
        ax.barh(names,values,color=TEAL if number==3 else BLUE)
        for i,v in enumerate(values):
            ax.text(v + max(values)*.012,i,f'{v:,.0f}',va='center',fontsize=9)
        ax.set_xlim(0,max(values)*1.25)
        ax.set(title=title,xlabel=column.replace('GrossPurchaseValue','Gross Purchase Value'))
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.grid(axis='y',visible=False)
        save(fig,number)

    tables = result['tables']
    countries = tables['country_analysis']
    bar(countries,'Transactions',1,'Top countries by distinct transactions')
    bar(countries,'GrossPurchaseValue',2,'Top countries by Gross Purchase Value')
    bar(countries.drop(index='United Kingdom',errors='ignore'),'GrossPurchaseValue',3,
        'International markets by Gross Purchase Value')
    products = tables['product_performance']
    merchandise = products.loc[products.Merchandise]
    bar(merchandise,'Units',4,'Top merchandise products by units purchased','Description')
    bar(merchandise,'GrossPurchaseValue',5,'Top merchandise products by Gross Purchase Value','Description')
    monthly = tables['monthly_trends']
    for column,number,title in [
        ('GrossPurchaseValue',6,'Monthly Gross Purchase Value'),
        ('Transactions',7,'Monthly distinct transactions'),
        ('Customers',8,'Monthly unique purchasing customers'),
        ('AverageOrderValue',16,'Monthly average order value')]:
        fig,ax=plt.subplots()
        x=np.arange(len(monthly))
        ax.plot(x,monthly[column],color=BLUE,marker='o')
        partial=~monthly.CompleteCalendarBoundary
        ax.scatter(x[partial],monthly.loc[partial,column],color=ORANGE,s=90,zorder=5,label='Partial calendar month')
        for i in x[partial]: ax.axvspan(i-.3,i+.3,color=ORANGE,alpha=.1)
        ax.set_xticks(x,monthly.index,rotation=45,ha='right')
        ax.set(title=title,ylabel=column.replace('GrossPurchaseValue','Gross Purchase Value'),ylim=(0,None))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        if partial.any(): ax.legend(frameon=False)
        save(fig,number,'Calendar-boundary completeness only; partial months excluded from ordinary MoM comparisons')
    for name,number,title in [('weekday_analysis',9,'Distinct transactions by recorded weekday'),
                               ('hourly_analysis',10,'Distinct transactions by recorded hour')]:
        t=tables[name]
        fig,ax=plt.subplots()
        ax.bar(t.index.astype(str),t.Transactions,color=BLUE)
        ax.set(title=title,ylabel='Distinct transactions',xlabel=t.index.name)
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        if number==9: ax.tick_params(axis='x',rotation=25)
        save(fig,number,'Earliest invoice timestamp; timezone unspecified • Zero recorded activity does not prove closure')
    fig,ax=plt.subplots()
    sns.heatmap(result['heatmap'],cmap='Blues',ax=ax,cbar_kws={'label':'Distinct transactions'})
    ax.set(title='Recorded weekday and hour: distinct transactions',xlabel='Recorded hour',ylabel='Weekday')
    ax.tick_params(axis='y',rotation=0)
    save(fig,11,'Earliest invoice timestamp; timezone unspecified • Every invoice counted once')
    for values,number,title,xlabel in [
        (result['baskets'].GrossPurchaseValue,12,'Complete invoice value distribution','Invoice Gross Purchase Value'),
        (result['spending'],13,'Customer gross spending distribution','Customer Gross Purchase Value'),
        (result['baskets'].DistinctProducts,15,'Shopping basket size distribution','Distinct product codes per invoice')]:
        fig,ax=plt.subplots()
        lo,hi=float(values.min()),float(values.max())
        bins=np.geomspace(lo,hi,45) if hi>lo else np.array([lo*.9,hi*1.1])
        ax.hist(values,bins=bins,color=BLUE,alpha=.85,edgecolor='white',linewidth=.3)
        ax.set_xscale('log')
        ax.axvline(values.mean(),color=ORANGE,label=f'Mean {values.mean():,.2f}',lw=2)
        ax.axvline(values.median(),color=TEAL,label=f'Median {values.median():,.2f}',lw=2,ls='--')
        ax.set(title=title,xlabel=xlabel+' (logarithmic axis)',ylabel='Count')
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.3g}'))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.legend(frameon=False)
        save(fig,number,'Full observed range retained • Geometric bins, logarithmic x axis • No currency assumed')
    fig,ax=plt.subplots()
    curve=result['curve']
    ax.plot(np.r_[0,curve.CustomerPct],np.r_[0,curve.GrossValuePct],color=BLUE,lw=2)
    ax.axhline(80,color=ORANGE,ls='--',label='80% of Gross Purchase Value')
    pct=result['summary']['concentration']['CustomerPctFor80Pct']
    ax.axvline(pct,color=TEAL,ls=':',label=f'80% reached by {pct:.2f}% of customers')
    ax.set(title='Customer spending concentration',xlabel='Cumulative customers (%) — highest spend first',
           ylabel='Cumulative Gross Purchase Value (%)',xlim=(0,100),ylim=(0,101))
    ax.legend(frameon=False,loc='lower right')
    save(fig,14,'Customer counts rounded up for top-share calculations • The 80/20 rule is tested, not assumed')
    return sorted(paths)


RFM_FILENAMES = [
    '01_recency_distribution.png', '02_frequency_distribution.png',
    '03_monetary_distribution.png', '04_rfm_boxplots.png',
    '05_rfm_correlation_heatmap.png', '06_recency_vs_frequency.png',
    '07_recency_vs_monetary.png', '08_frequency_vs_monetary.png',
    '09_frequency_groups.png', '10_recency_intervals.png',
]


def create_rfm_figures(result: dict[str, Any], output_dir: Path | None = None) -> list[Path]:
    """Raw RFM visual analysis. Log axes change display only, never features."""
    set_theme()
    folder = Path(output_dir) if output_dir is not None else PROJECT_ROOT / 'reports/figures/rfm'
    folder.mkdir(parents=True, exist_ok=True)
    rfm, tables = result['rfm'], result['tables']
    paths = []

    def save(fig, number, note='All customers retained • Raw RFM features • No segments or scores'):
        fig.text(.01, .015, note, fontsize=9, color='#475569')
        fig.tight_layout(rect=(0, .05, 1, .97))
        path = folder / RFM_FILENAMES[number-1]
        fig.savefig(path, dpi=300, facecolor='white')
        plt.close(fig)
        paths.append(path)

    def references(ax, values):
        ax.axvline(values.mean(), color=ORANGE, label=f'Mean {values.mean():,.2f}')
        ax.axvline(values.median(), color=TEAL, ls='--', label=f'Median {values.median():,.2f}')
        ax.legend(frameon=False)
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))

    fig, ax = plt.subplots()
    ax.hist(rfm.Recency, bins=30, color=BLUE, edgecolor='white')
    references(ax, rfm.Recency)
    ax.set(title='Recency: calendar days since latest purchase', xlabel='Recency (days; lower is more recent)', ylabel='Customers')
    save(fig, 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
    bins = np.arange(.5, rfm.Frequency.max()+1.5)
    for ax in axes:
        ax.hist(rfm.Frequency, bins=bins, color=BLUE, edgecolor='white', linewidth=.3)
        references(ax, rfm.Frequency)
        ax.set(xlabel='Frequency (distinct invoices)', ylabel='Customers')
    axes[0].set_title('Frequency — full observed range')
    axes[1].set(title='Detail: one to ten invoices', xlim=(.5, 10.5), xticks=range(1, 11))
    save(fig, 2, 'Left: all customers • Right: display zoom only • One invoice counts once regardless of line count')
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
    values = rfm.Monetary
    axes[0].hist(values, bins=45, color=BLUE, edgecolor='white')
    lo, hi = values.min(), values.max()
    bins = np.geomspace(lo, hi, 45) if hi > lo else [lo*.9, hi*1.1]
    axes[1].hist(values, bins=bins, color=BLUE, edgecolor='white')
    axes[1].set_xscale('log')
    for ax in axes:
        references(ax, values)
        ax.set(ylabel='Customers')
    axes[0].set(title='Monetary — full linear range', xlabel='Gross Purchase Value')
    axes[1].set(title='Monetary — logarithmic axis', xlabel='Gross Purchase Value (logarithmic axis)')
    save(fig, 3, 'Full range in both panels • No currency assumed • Gross positive purchases, not net revenue')
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.5))
    for ax, name in zip(axes, ['Recency', 'Frequency', 'Monetary']):
        ax.boxplot(rfm[name], showfliers=True, widths=.45,
                   flierprops={'markersize':3, 'alpha':.35, 'markerfacecolor':BLUE})
        ax.set(title=name, ylabel={'Recency':'Calendar days', 'Frequency':'Distinct invoices', 'Monetary':'Gross Purchase Value'}[name], xticks=[])
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    fig.suptitle('Raw RFM box plots — separate units, all extremes shown', fontsize=15)
    save(fig, 4)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
    for ax, name in zip(axes, ['pearson', 'spearman']):
        sns.heatmap(tables[f'rfm_{name}_correlation'], vmin=-1, vmax=1,
                    cmap='vlag', annot=True, fmt='.3f', square=True, ax=ax,
                    cbar_kws={'shrink':.7})
        ax.set_title(name.capitalize() + ' correlation')
        ax.tick_params(axis='y', rotation=0)
    save(fig, 5, 'Pearson: linear relationship • Spearman: rank relationship • Correlation is not causation')
    for number, x, y in [(6,'Recency','Frequency'), (7,'Recency','Monetary'), (8,'Frequency','Monetary')]:
        fig, ax = plt.subplots()
        ax.scatter(rfm[x], rfm[y], s=15, alpha=.3, color=BLUE, edgecolors='none')
        ax.set(title=f'{x} versus {y} — raw customer features', xlabel=x + (' (calendar days)' if x=='Recency' else ' (distinct invoices)'), ylabel=y + (' (Gross Purchase Value)' if y=='Monetary' else ' (distinct invoices)'))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        save(fig, number)
    for number, key, title, xlabel in [
        (9, 'rfm_frequency_groups', 'Customers by purchase frequency', 'Distinct purchase invoices'),
        (10, 'rfm_recency_intervals', 'Customers by calendar-day Recency', 'Days since latest recorded purchase')]:
        table = tables[key]
        fig, ax = plt.subplots()
        ax.bar(table.index.astype(str), table.Customers, color=BLUE)
        for i, row in enumerate(table.itertuples()):
            ax.text(i, row.Customers, f'{row.Customers:,}\n({row.Percentage:.1f}%)', ha='center', va='bottom', fontsize=10)
        ax.set(title=title, xlabel=xlabel, ylabel='Customers', ylim=(0, table.Customers.max()*1.2))
        save(fig, number, 'Descriptive intervals only • No business segment labels or RFM scores assigned')
    return paths


CLUSTER_SELECTION_FILENAMES = [
    '01_original_rfm_distributions.png', '02_log_transformation_comparison.png',
    '03_scaler_comparison.png', '04_scaled_feature_boxplots.png',
    '05_elbow_curves.png', '06_silhouette_comparison.png',
    '07_davies_bouldin_comparison.png', '08_calinski_harabasz_comparison.png',
    '09_cluster_size_comparison.png', '10_candidate_silhouette_plots.png',
    '11_cluster_stability.png', '12_sensitivity_comparison.png',
]


def compact_tick(value: float, position: int | None = None) -> str:
    """Compact tick labels avoid overlap in narrow raw-range panels."""
    return f'{value/1000:g}k' if abs(value)>=1000 else f'{value:g}'


def create_cluster_selection_figures(result: dict[str, Any], output_dir: Path | None = None) -> list[Path]:
    """Twelve report-only figures; numerical IDs do not imply business segments."""
    from src.rfm import load_rfm_features, FEATURE_ORDER
    from src.feature_scaling import compare_preprocessing
    set_theme()
    folder = Path(output_dir) if output_dir else PROJECT_ROOT/'reports/figures/cluster_selection'
    folder.mkdir(parents=True,exist_ok=True)
    rfm = load_rfm_features()
    pre = compare_preprocessing(rfm)
    tables = result['tables']; grid=tables['kmeans_experiments']
    paths=[]

    def save(fig,number,note='Experimental diagnostics only • No final model or customer business labels'):
        fig.text(.01,.012,note,fontsize=9,color='#475569')
        fig.tight_layout(rect=(0,.12 if number==11 else .04,1,.96))
        path=folder/CLUSTER_SELECTION_FILENAMES[number-1]
        fig.savefig(path,dpi=300,facecolor='white');plt.close(fig);paths.append(path)

    fig,axes=plt.subplots(1,3,figsize=(13,6.5))
    for ax,name in zip(axes,FEATURE_ORDER):
        ax.hist(rfm[name],bins=35,color=BLUE,edgecolor='white')
        ax.set(title=name,xlabel='Original units',ylabel='Customers')
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(compact_tick))
    fig.suptitle('Original RFM distributions — full ranges',fontsize=16);save(fig,1)
    fig,axes=plt.subplots(2,3,figsize=(13,9))
    for j,name in enumerate(FEATURE_ORDER):
        for i,values in enumerate([rfm[name],np.log1p(rfm[name])]):
            axes[i,j].hist(values,bins=35,color=BLUE if i==0 else TEAL,edgecolor='white')
            axes[i,j].set(title=name+(' — raw' if i==0 else ' — log1p'),
                          xlabel='Original units' if i==0 else 'ln(1 + value)',ylabel='Customers')
            if i==0:
                axes[i,j].xaxis.set_major_locator(plt.MaxNLocator(4))
                axes[i,j].xaxis.set_major_formatter(plt.FuncFormatter(compact_tick))
    fig.suptitle('Logarithmic transformation changes feature geometry',fontsize=16);save(fig,2)
    for number,names,title in [(3,['A','B'],'Untransformed features: StandardScaler versus RobustScaler'),
                                (4,list('ABCDEF'),'Scaled ranges across six preprocessing pipelines')]:
        fig,axes=plt.subplots(1,3,figsize=(13,6.5))
        for ax,feature in zip(axes,FEATURE_ORDER):
            ax.boxplot([pre['matrices'][name][feature] for name in names],tick_labels=names,
                       flierprops={'markersize':2,'alpha':.3})
            ax.set_yscale('symlog',linthresh=1)
            ax.set(title=feature,ylabel='Scaled value (symmetric log display)',xlabel='Pipeline')
        fig.suptitle(title,fontsize=15);save(fig,number,'All observations retained • Symmetric log axis displays large scaled extremes, including negative values')
    fig,axes=plt.subplots(2,3,figsize=(13,9))
    for ax,(name,t) in zip(axes.flat,grid.groupby('Pipeline',sort=True)):
        ax.plot(t.K,t.Inertia,marker='o',color=BLUE)
        ax.set(title='Pipeline '+name,xlabel='K',ylabel='Within-pipeline inertia',xticks=range(1,11))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    fig.suptitle('Elbow curves — inspect diminishing within-space improvement',fontsize=16)
    save(fig,5,'Inertia magnitudes are not directly comparable across different transformations/scalers')
    colors=sns.color_palette('colorblind',6)
    for number,column,title,ylabel in [(6,'Silhouette','Full-data silhouette comparison','Silhouette (higher is generally better)'),
                                       (7,'DaviesBouldin','Davies–Bouldin comparison','Davies–Bouldin index (lower is generally better)'),
                                       (8,'CalinskiHarabasz','Calinski–Harabasz comparison','Calinski–Harabasz index (logarithmic axis)')]:
        fig,ax=plt.subplots()
        for color,(name,t) in zip(colors,grid.loc[grid.K.gt(1)].groupby('Pipeline',sort=True)):
            ax.plot(t.K,t[column],label=name,marker='o',color=color)
        ax.set(title=title,xlabel='K',ylabel=ylabel,xticks=range(2,11))
        if number==8:ax.set_yscale('log')
        ax.legend(title='Pipeline',ncol=3,frameon=False)
        save(fig,number,'Internal metrics depend on geometry • High separation can reflect isolation of a few extreme customers')
    candidates=[(str(name),int(k)) for name,k in result['summary']['shortlist']]
    sizes=tables['cluster_sizes']
    fig,axes=plt.subplots(2,3,figsize=(13,9))
    for ax,(name,k) in zip(axes.flat,candidates):
        t=sizes.loc[sizes.Pipeline.eq(name)&sizes.K.eq(k)]
        ax.bar(t.Cluster.astype(str),t.Customers,color=BLUE)
        for row in t.itertuples():ax.text(row.Cluster,row.Customers,f'{row.Customers:,}',ha='center',va='bottom',fontsize=9)
        ax.set(title=f'{name}, K={k}',xlabel='Anonymous numerical cluster ID',ylabel='Customers',ylim=(0,t.Customers.max()*1.13))
    for ax in list(axes.flat)[len(candidates):]:ax.set_visible(False)
    fig.suptitle('Shortlisted cluster size distributions',fontsize=16);save(fig,9)
    samples=tables['candidate_silhouette_values']
    fig,axes=plt.subplots(2,3,figsize=(13,10))
    for ax,(name,k) in zip(axes.flat,candidates):
        t=samples.loc[samples.Pipeline.eq(name)&samples.K.eq(k)]
        start=5
        for cluster,values in t.groupby('Cluster').Silhouette:
            values=values.sort_values().to_numpy();end=start+len(values)
            ax.fill_betweenx(np.arange(start,end),0,values,alpha=.65)
            ax.text(-.08,(start+end)/2,str(cluster),fontsize=9)
            start=end+30
        ax.axvline(t.Silhouette.mean(),color=ORANGE,ls='--')
        ax.axvline(0,color='#64748B',lw=.7)
        ax.set(title=f'{name}, K={k}',xlabel='Sample silhouette',ylabel='Customers grouped by numerical ID',
               xlim=(min(-.15,float(t.Silhouette.min())-.02),1),yticks=[])
    for ax in list(axes.flat)[len(candidates):]:ax.set_visible(False)
    fig.suptitle('Detailed silhouettes — all customers, sorted within cluster',fontsize=16);save(fig,10)
    stability=tables['cluster_stability']
    labels=[f'{name}/{k}' for name,k in zip(stability.Pipeline,stability.K)]
    fig,axes=plt.subplots(1,2,figsize=(13,6.5))
    for ax,prefix,title in zip(axes,['Initialization','Subsampling'],['Initialization: pairwise ARI','Refitted 80% subsamples vs full candidate']):
        ax.bar(labels,stability[prefix+'MeanARI'],color=BLUE,label='Mean ARI')
        ax.scatter(labels,stability[prefix+'MinARI'],color=ORANGE,marker='_',s=180,label='Minimum ARI',zorder=4)
        ax.set(title=title,ylabel='Adjusted Rand Index',ylim=(min(-.02,float(stability[prefix+'MinARI'].min())-.03),1.04))
    handles, legend_labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='lower center',bbox_to_anchor=(.5,.035),ncol=2,frameon=False)
    fig.suptitle('Ten fixed seeds and ten reproducible subsamples per candidate',fontsize=15)
    save(fig,11,'ARI is invariant to cluster-number permutations • Stability does not prove future predictive accuracy')
    sensitivity=tables['sensitivity_analysis']
    fig,axes=plt.subplots(1,2,figsize=(13,6.5));x=np.arange(len(candidates))
    for j,scenario in enumerate(['B Exclude extreme invoices','C Exact deduplication']):
        t=sensitivity.loc[sensitivity.Scenario.eq(scenario)].set_index(['Pipeline','K'])
        aris=[t.loc[(name,k),'SharedCustomerARI'] for name,k in candidates]
        axes[0].bar(x+(j-.5)*.3,aris,width=.3,label=scenario[0])
    axes[0].set(title='Policy sensitivity: shared-customer ARI',ylabel='ARI',xticks=x,xticklabels=[f'{a}/{b}' for a,b in candidates])
    axes[0].legend(title='Scenario',frameon=False)
    for scenario,color in zip(['A Primary','B Exclude extreme invoices','C Exact deduplication'],[BLUE,TEAL,ORANGE]):
        t=sensitivity.loc[sensitivity.Scenario.eq(scenario)].set_index(['Pipeline','K'])
        axes[1].plot(x,[t.loc[(a,b),'Silhouette'] for a,b in candidates],marker='o',label=scenario[0],color=color)
    axes[1].set(title='Refitted scenario silhouettes',ylabel='Full-data silhouette',xticks=x,xticklabels=[f'{a}/{b}' for a,b in candidates])
    axes[1].legend(title='Scenario',frameon=False)
    fig.suptitle('Alternative policies — not corrected net revenue',fontsize=16)
    save(fig,12,'B loses customer 12346; compare only shared IDs • A remains the approved primary dataset')
    return paths
