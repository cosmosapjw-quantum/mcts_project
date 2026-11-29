from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
S=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def rows(f):
 with open(S/f) as h:return list(csv.DictReader(h))
manifest=[]
def save(fig,n):
 fig.tight_layout();p=S/'plots'/f'{n}.png';q=p.with_suffix('.pdf');fig.savefig(p,dpi=170);fig.savefig(q);plt.close(fig)
 manifest.append(dict(figure=n,ids=['L37','Q10'],png_sha=sha(p),pdf_sha=sha(q),png_bytes=p.stat().st_size,pdf_bytes=q.stat().st_size))
data=rows('STATE_RESULTS120.csv');names=['freeze','shift','hybrid2'];fig,ax=plt.subplots(1,2,figsize=(10,4.2))
for name in names:
 rr=[r for r in data if r['model']==name];x=np.arange(1,17);mean=[np.mean([float(r['mean_tv']) for r in rr if int(r['horizon'])==h]) for h in x];worst=[max(float(r['max_tv']) for r in rr if int(r['horizon'])==h) for h in x]
 ax[0].plot(x,mean,'o-',ms=3,label=name);ax[1].plot(x,worst,'o-',ms=3,label=name)
for i,(a,gate) in enumerate(zip(ax,[.01,.05])):
 a.set_yscale('symlog',linthresh=1e-6);a.axhline(gate,ls='--',color='black',label='registered gate');a.set_xlabel('Free waves');a.set_ylabel(['Mean paired TV','Maximum sampled TV'][i]);a.legend(fontsize=8);a.grid(alpha=.2)
fig.suptitle('Closed-loop temporal error, no exact intermediate state injection');save(fig,'recursive_temporal_error')
fig,ax=plt.subplots(1,2,figsize=(10,4.2))
for name in names:
 rr=[r for r in data if r['model']==name];x=np.arange(1,17)
 div=[np.mean([float(r['first_divergence_fraction']) for r in rr if int(r['horizon'])==h]) for h in x]
 haz=[np.mean([float(r['mean_hazard_sum']) for r in rr if int(r['horizon'])==h]) for h in x]
 ax[0].plot(x,div,label=name);ax[0].plot(x,haz,ls='--',color=ax[0].lines[-1].get_color())
ax[0].set(xlabel='Free waves',ylabel='Fraction / mean compensator',title='First ordered divergence (solid) / hazard (dashed)');ax[0].legend();ax[0].grid(alpha=.2)
q=json.load(open('SUMMARY120.json'));r=[x for x in q['overall'] if x['horizon']==16];xx=np.arange(len(r));u=[x['path_requests'] for x in r];v=[x['rank_requests'] for x in r]
ax[1].bar(xx,u,label='Selected-path requests');ax[1].bar(xx,v,bottom=u,label='Additional rank requests');ax[1].set_xticks(xx,[x['model'] for x in r]);ax[1].set_ylabel('Logical response requests (excluding initialization/audit)');ax[1].set_title('Not an evaluator runtime benchmark');ax[1].legend(fontsize=8);ax[1].grid(axis='y',alpha=.2);save(fig,'coupling_and_response_cost')
r=json.load(open('SPATIAL120.json'))['groups'];fig,ax=plt.subplots(1,2,figsize=(9.8,4.2))
for b in (2,4):
 x=[z for z in r if z['b']==b];h=[z['horizon'] for z in x]
 ax[0].plot(h,[z['mean_lift_tv'] for z in x],'o-',label=f'b={b}')
 ax[1].plot(h,[z['mean_next_block_tv'] for z in x],'o-',label=f'b={b}')
 ax[1].plot(h,[z['max_next_block_tv'] for z in x],'--',color=ax[1].lines[-1].get_color())
ax[0].set(xlabel='Elapsed free waves',ylabel='TV of fine law and fixed lift',title='Identical current block masses')
ax[1].set(xlabel='Elapsed free waves',ylabel='Next block mean TV',title='Temporal/spatial noncommutation: mean / max')
for a in ax:a.legend();a.grid(alpha=.2)
save(fig,'spatial_lift_commutator')
r=rows('TABLE_DIAGNOSTIC120.csv');fig,ax=plt.subplots(1,2,figsize=(10,4.2))
for name in names:
 for b in [2,4]:
  rr=[z for z in r if z['model']==name and int(z['b'])==b];x=[0,4,8,16]
  ax[0].plot(x,[np.mean([float(z['mean_table_tv']) for z in rr if int(z['horizon'])==h]) for h in x],marker='o',label=f'{name}, b{b}')
  ax[1].plot(x,[np.mean([float(z['variance_l1']) for z in rr if int(z['horizon'])==h]) for h in x],marker='o',label=f'{name}, b{b}')
for a,lab in zip(ax,['Normalized conditional mean TV','Scaled conditional variance discrepancy']):
 a.set_xlabel('Free waves');a.set_ylabel(lab);a.set_yscale('symlog',linthresh=1e-8);a.legend(fontsize=7);a.grid(alpha=.2)
fig.suptitle('Particle-0 successor moment tables, independently evolved states');save(fig,'recursive_moment_tables')
(S/'PLOT_MANIFEST120.json').write_text(json.dumps(dict(figures=manifest,animations=[],sources={n:sha(S/n) for n in ['SUMMARY120.json','STATE_RESULTS120.csv','SPATIAL120.json','SPATIAL120.csv','TABLE_DIAGNOSTIC120.csv','AUDIT120.json']}),indent=2)+'\n')
print('PLOTS',len(manifest))
