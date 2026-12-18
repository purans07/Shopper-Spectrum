"""Final segment plots; reuses prior theme without invalidating Phase 5 cache."""
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import seaborn as sns
import plotly.express as px

from src.data_loader import PROJECT_ROOT
from src.visualization import set_theme

SEGMENT_COLORS = {'High-Value':'#059669', 'Regular':'#2563EB',
                  'Occasional':'#D97706', 'At-Risk':'#DC2626'}
SEGMENT_ORDER = list(SEGMENT_COLORS)
FILENAMES = [
    '01_segment_customer_distribution.png', '02_segment_customer_share.png',
    '03_segment_avg_recency.png', '04_segment_avg_frequency.png',
    '05_segment_avg_monetary.png', '06_segment_purchase_value_share.png',
    '07_segment_rfm_heatmap.png', '08_recency_vs_frequency_clusters.png',
    '09_recency_vs_monetary_clusters.png', '10_frequency_vs_monetary_clusters.png',
    '11_rfm_3d_clusters.png', '12_segment_boxplots.png',
]


def create_segmentation_figures(result: dict[str, Any], output_dir: Path | None = None) -> list[Path]:
    """Preserve all customer points; labelled original/logarithmic display axes.

    Interactive HTML contains only RFM and segment, never CustomerID. Plotly
    JavaScript is embedded for offline use. No hosted services or external APIs.
    """
    set_theme()
    folder = Path(output_dir) if output_dir else PROJECT_ROOT / 'reports/figures/segmentation'
    folder.mkdir(parents=True, exist_ok=True)
    data = result['segmented']
    p = result['profiles'].set_index('Segment').reindex(SEGMENT_ORDER)
    paths = []
    colors = [SEGMENT_COLORS[s] for s in SEGMENT_ORDER]

    def save(fig, number, note='Gross positive purchases • Currency unspecified • All 4,338 approved customers retained'):
        fig.text(.01, .012, note, fontsize=9, color='#475569')
        fig.tight_layout(rect=(0, .05, 1, .95))
        target = folder / FILENAMES[number-1]
        fig.savefig(target, dpi=300, facecolor='white')
        plt.close(fig); paths.append(target)

    fig, ax = plt.subplots(figsize=(11,6.5))
    ax.barh(SEGMENT_ORDER[::-1], p.Customers.iloc[::-1], color=colors[::-1])
    for i, row in enumerate(p.iloc[::-1].itertuples()):
        ax.text(row.Customers+20,i,f'{row.Customers:,} ({row.CustomerSharePct:.2f}%)',va='center')
    ax.set(title='Customer counts by segment', xlabel='Customers', xlim=(0,p.Customers.max()*1.3))
    save(fig,1)
    fig, ax = plt.subplots(figsize=(11,6.5))
    ax.pie(p.Customers, labels=SEGMENT_ORDER, colors=colors, autopct='%.1f%%',
           startangle=90, wedgeprops={'width':.4, 'edgecolor':'white'}, pctdistance=.8)
    ax.set_title('Share of identifiable customers by segment')
    save(fig,2)
    for number, feature, unit in [(3,'Recency','Calendar days (lower is more recent)'),
                                  (4,'Frequency','Distinct purchase invoices'),
                                  (5,'Monetary','Gross Purchase Value')]:
        fig, ax = plt.subplots(figsize=(11,6.5)); x=np.arange(4)
        ax.bar(x-.18,p[feature+'_mean'],width=.36,color=colors,label='Mean')
        ax.bar(x+.18,p[feature+'_median'],width=.36,color=colors,alpha=.4,
               edgecolor='#0F172A',hatch='//',label='Median')
        for j,(mean,median) in enumerate(zip(p[feature+'_mean'],p[feature+'_median'])):
            ax.text(j-.18,mean,f'{mean:,.1f}',ha='center',va='bottom',fontsize=10)
            ax.text(j+.18,median,f'{median:,.1f}',ha='center',va='bottom',fontsize=10)
        ax.set(xticks=x,xticklabels=SEGMENT_ORDER,title=f'{feature}: actual customer mean and median',ylabel=unit,
               ylim=(0,float(p[feature+'_mean'].max())*1.2))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.legend(frameon=False);save(fig,number)
    fig,ax=plt.subplots(figsize=(11,6.5))
    ax.barh(SEGMENT_ORDER[::-1],p.GrossValueSharePct.iloc[::-1],color=colors[::-1])
    for i,row in enumerate(p.iloc[::-1].itertuples()):
        ax.text(row.GrossValueSharePct+.5,i,f'{row.GrossValueSharePct:.2f}% • {row.TotalMonetary:,.2f}',va='center')
    ax.set(title='Contribution to Gross Purchase Value',xlabel='Share of total Gross Purchase Value (%)',xlim=(0,100))
    save(fig,6)
    means=p[['Recency_mean','Frequency_mean','Monetary_mean']].copy()
    normalized=(means-means.min())/(means.max()-means.min())
    normalized.columns=['Recency (higher = longer inactivity)','Frequency','Monetary']
    fig,ax=plt.subplots(figsize=(11,6.5))
    sns.heatmap(normalized,annot=True,fmt='.2f',vmin=0,vmax=1,cmap='Blues',ax=ax,
                cbar_kws={'label':'Within-feature min–max of segment means'})
    ax.set(title='Relative segment profiles — descriptive normalization',ylabel='')
    ax.tick_params(axis='y',rotation=0);ax.tick_params(axis='x',labelsize=10)
    save(fig,7,'Each column rescales its four segment means to [0,1] • Recency is NOT reversed: higher means less recent')
    for number,x,y in [(8,'Recency','Frequency'),(9,'Recency','Monetary'),(10,'Frequency','Monetary')]:
        fig,ax=plt.subplots(figsize=(11,6.5))
        for name in SEGMENT_ORDER:
            subset=data.loc[data.Segment.eq(name)]
            ax.scatter(subset[x],subset[y],color=SEGMENT_COLORS[name],alpha=.4,s=16,edgecolors='none',label=name)
        if y=='Monetary':ax.set_yscale('log')
        ax.set(title=f'{x} versus {y} by segment',xlabel=x+(' (calendar days)' if x=='Recency' else ' (distinct invoices)'),
               ylabel=y+(' (Gross Purchase Value; logarithmic axis)' if y=='Monetary' else ' (distinct invoices)'))
        ax.legend(frameon=False);save(fig,number,'All customer points retained • Segment colors reflect model assignments, not confirmed churn or profitability')
    fig=plt.figure(figsize=(11,8));ax=fig.add_subplot(111,projection='3d')
    for name in SEGMENT_ORDER:
        subset=data.loc[data.Segment.eq(name)]
        ax.scatter(subset.Recency,subset.Frequency,np.log1p(subset.Monetary),
                   color=SEGMENT_COLORS[name],alpha=.5,s=9,label=name)
    ax.set(title='Customer RFM segments — full customer set',xlabel='Recency (calendar days)',
           ylabel='Frequency (distinct invoices)',zlabel='ln(1 + Monetary) — display only')
    ax.view_init(elev=22,azim=40);ax.legend(loc='upper left',frameon=False)
    save(fig,11,'Only the plotted Monetary coordinate uses log1p for readability • Model E leaves Recency raw and logs Frequency/Monetary')
    fig,axes=plt.subplots(1,3,figsize=(14,7))
    for ax,name in zip(axes,['Recency','Frequency','Monetary']):
        boxes=ax.boxplot([data.loc[data.Segment.eq(s),name] for s in SEGMENT_ORDER],
                         tick_labels=SEGMENT_ORDER,patch_artist=True,
                         flierprops={'markersize':2,'alpha':.35})
        for box,color in zip(boxes['boxes'],colors):box.set_facecolor(color);box.set_alpha(.65)
        if name in ['Frequency','Monetary']:ax.set_yscale('log')
        ax.set(title=name,ylabel=(name+' (logarithmic axis)' if name!='Recency' else 'Calendar days'))
        ax.tick_params(axis='x',rotation=30)
    fig.suptitle('Actual customer RFM distributions by segment',fontsize=16)
    save(fig,12,'All observed extremes shown • Frequency/Monetary use log display axes; no customers removed')
    shareable=data[['Recency','Frequency','Monetary','Segment']].copy()
    shareable['LogMonetary']=np.log1p(shareable.Monetary)
    interactive=px.scatter_3d(shareable,x='Recency',y='Frequency',z='LogMonetary',color='Segment',
        color_discrete_map=SEGMENT_COLORS,category_orders={'Segment':SEGMENT_ORDER},opacity=.65,
        hover_data={'Recency':True,'Frequency':True,'Monetary':':,.2f','LogMonetary':False},
        labels={'Recency':'Recency (calendar days)','Frequency':'Frequency (distinct invoices)',
                'LogMonetary':'ln(1 + Monetary), display only'},
        title='RFM customer segments — raw Recency/Frequency, log1p Monetary display')
    interactive.update_traces(marker_size=3)
    interactive.update_layout(template='plotly_white',margin={'l':10,'r':10,'t':70,'b':20},
        legend_title_text='Segment (click to filter)',annotations=[{'text':'Gross purchases, not net revenue • Customer identifiers omitted',
        'xref':'paper','yref':'paper','x':0,'y':0,'showarrow':False}])
    interactive.write_html(folder/'interactive_rfm_3d.html',include_plotlyjs=True,full_html=True)
    return paths
