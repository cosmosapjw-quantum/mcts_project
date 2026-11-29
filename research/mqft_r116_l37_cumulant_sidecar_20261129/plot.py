from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
S=Path(__file__).resolve().parent
d=json.loads((S/'SUMMARY.json').read_text());ss=d['summary'];rows=list(csv.DictReader((S/'ROWS.csv').open()))
def save(fig,n):
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(S/'plots'/f'{n}.{ext}',dpi=160)
    plt.close(fig)
for L in (13,21):
    fig,ax=plt.subplots(figsize=(7.2,4.5))
    for be in (1,2):
        r=[a for a in ss if a['L']==L and a['beta_index']==be]
        for k in (1,2,3):ax.plot([a['b'] for a in r],[a[f'tv{k}'] for a in r],marker='o',label=f'beta {be}, order {k}')
    ax.set_xscale('log',base=2);ax.set_xticks([2,4,8,16],labels=['2','4','8','16']);ax.set_xlabel('Dyadic block width');ax.set_ylabel('History-mean TV error');ax.set_title(f'L={L}: fixed cumulant truncation');ax.legend(ncols=2,fontsize=8);ax.grid(alpha=.25);save(fig,f'fixed_order_L{L}')
fig,ax=plt.subplots(figsize=(7.2,4.5))
for L in (13,21):
    for be in (1,2):
        r=[a for a in ss if a['L']==L and a['beta_index']==be]
        ax.plot([a['b'] for a in r],[a['hybrid_exact1'] for a in r],marker='o',label=f'L={L}, beta index={be}')
ax.set_xscale('log',base=2);ax.set_xticks([2,4,8,16],labels=['2','4','8','16']);ax.set_xlabel('Dyadic block width');ax.set_ylabel('Exact fallback fraction (blocks)');ax.set_title('Certified hybrid: TV budget 0.01');ax.legend();ax.grid(alpha=.25);save(fig,'fallback_fraction')
fig,ax=plt.subplots(figsize=(7.2,4.5))
for ep in (1,5):
    v=np.sort([float(a[f'hybrid_tv{ep}']) for a in rows]);ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=f'TV budget={ep/100:g}')
ax.set_xlabel('Actual TV error (all registered wave-scale rows)');ax.set_ylabel('Empirical cumulative fraction');ax.set_title('Hybrid error distribution (dependent rows)');ax.legend();ax.grid(alpha=.25);save(fig,'hybrid_error_ecdf')
