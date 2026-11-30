from spatial126 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
def rows(p):
 with (S/p).open() as f:return list(csv.DictReader(f))
c=rows('SPATIAL_COV126.csv');r=rows('SPATIAL_RESPONSE126.csv');lr=rows('CENTERED_LR126.csv');d=np.load(S/'SPATIAL_PATHS126.npz')
e=read(S/'EVALUATION126.json');manifest=[]
def save(fig,n,items):
 p=S/'plots'/f'{n}.png';q=p.with_suffix('.pdf');fig.savefig(p,dpi=170,bbox_inches='tight');fig.savefig(q,bbox_inches='tight');plt.close(fig)
 with Image.open(p) as im:im.verify()
 subprocess.run(['pdfinfo',str(q)],check=True,stdout=subprocess.DEVNULL)
 manifest.append(dict(figure=n,items=items,png_sha=sha(p),pdf_sha=sha(q),png_bytes=p.stat().st_size,pdf_bytes=q.stat().st_size))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(1,3,figsize=(12,4.3),layout='constrained')
for j,mode in enumerate(['total','low','high']):
 for bi in [0,1,2]:
  rr=[x for x in c if float(x['h'])==0 and int(x['beta_index'])==bi and x['mode']==mode]
  ns=[int(x['L']) for x in rr]
  ax[j].errorbar(ns,[float(x['C_mean']) for x in rr],yerr=[float(x['C_se']) for x in rr],fmt='o-',capsize=2,label=['beta=0','beta=10/3','beta=log n'][bi])
  ax[j].plot(ns,[float(x['A_mean']) for x in rr],'--',color=ax[j].lines[-3].get_color() if len(ax[j].lines)>=3 else None,alpha=.6)
 rr=[x for x in c if float(x['h'])==0 and int(x['beta_index'])==0 and x['mode']==mode]
 ax[j].plot([int(x['L']) for x in rr],[float(x['C0_mean']) for x in rr],'k:',label='Fixed-law exact')
 ax[j].set(title=mode,xlabel='Board side L',ylabel='Variance / budget');ax[j].grid(alpha=.2);ax[j].legend(fontsize=7)
fig.suptitle('Endpoint discovery modes: empirical pair variance (solid), predictable innovation (dashed)')
save(fig,'discovery_spatial_variance',['L07','L28','Q14','Q31'])
fig,ax=plt.subplots(1,3,figsize=(12,4.3),layout='constrained');xx=np.arange(3)
for j,mode in enumerate(['total','low','high']):
 rr=[x for x in c if x['L']=='21' and float(x['h'])==0 and x['mode']==mode]
 for k,key in enumerate(['DD','MM','X']):
  ax[j].bar(xx+(k-1)*.23,[float(x[key+'_mean']) for x in rr],.23,label=['Drift','Innovation','Cross'][k])
 ax[j].scatter(xx,[float(x['C_mean']) for x in rr],marker='D',c='black',label='Total')
 ax[j].axhline(0,c='black',lw=.6);ax[j].set_xticks(xx,['0','10/3','log n']);ax[j].set(xlabel='beta',ylabel='Component / budget',title=f'L=21 {mode}');ax[j].legend(fontsize=7);ax[j].grid(axis='y',alpha=.2)
fig.suptitle('Exact paired covariance decomposition; cross term can have either sign')
save(fig,'discovery_adaptation_components',['L17','L28','Q14'])
fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for i,bi in enumerate([1,2]):
 rr=[x for x in r if x['L']=='21' and int(x['beta_index'])==bi and x['mode'] in ['source','r1_2','r3_4','r5plus']]
 xx=np.arange(len(rr));lab=['source','r1-2','r3-4','r>=5']
 for j,k in enumerate(['Robs','R0']):
  ax[i,0].bar(xx+(j-.5)*.33,[float(x[k+'_mean']) for x in rr],.33,yerr=[float(x[k+'_se']) for x in rr],capsize=3,label=['Actual secant','Fixed-law null'][j])
 ax[i,0].set_xticks(xx,lab);ax[i,0].set_ylabel('Discovery count / logit');ax[i,0].set_title(['','beta=10/3','beta=log n'][bi]);ax[i,0].legend(fontsize=8)
 for j,k in enumerate(['RD','RM']):
  ax[i,1].bar(xx+(j-.5)*.33,[float(x[k+'_mean']) for x in rr],.33,yerr=[float(x[k+'_se']) for x in rr],capsize=3,label=['Drift secant','Innovation secant'][j])
 ax[i,1].set_xticks(xx,lab);ax[i,1].set_title('Exact excess decomposition');ax[i,1].legend(fontsize=8)
 for a in ax[i]:a.axhline(0,c='black',lw=.6);a.grid(axis='y',alpha=.2)
fig.suptitle('Matched historical source intervention, L=21, eight blocks (one SE)')
save(fig,'spatial_discovery_source_response',['L17','Q14','Q15'])
fig,ax=plt.subplots(1,3,figsize=(12.5,4.4),layout='constrained')
w=d['wave'];m=w[:,10]>0
for k in [1,2,4]:
 q=m&(w[:,1]==k);ax[0].scatter(w[q,7],w[q,8],s=4,alpha=.2,label=f'width {k}')
x=np.linspace(0,max(w[:,7].max(),w[:,8].max()),100);ax[0].plot(x,x,'k--');ax[0].set(xlabel='Discovery variance',ylabel='Discovery-count response',title='Conditional FDT mismatch');ax[0].legend(fontsize=8)
rr=[x for x in c if float(x['h'])==0 and x['beta_index']=='0' and x['mode']=='total']
ax[1].errorbar([int(x['L']) for x in rr],[float(x['diag_resid_mean']) for x in rr],yerr=[e['tcrit']*float(x['diag_resid_se']) for x in rr],fmt='o-',capsize=4)
ax[1].axhline(0,c='black',lw=.6);ax[1].set(xlabel='L',ylabel='(M² - bracket) / B',title='Uniform null: pointwise t7')
rr=[x for x in lr if x['mode']=='total' and x['L']=='21'];xx=np.arange(2)
for j,k in enumerate(['raw','centered','actual']):
 ax[2].errorbar(xx+(j-1)*.14,[float(x[k+'_mean']) for x in rr],yerr=[float(x[k+'_se']) for x in rr],fmt='o',capsize=3,label=k)
ax[2].axhline(0,c='black',lw=.6);ax[2].set_xticks(xx,['10/3','log n']);ax[2].set(xlabel='beta',ylabel='Total novelty response',title='LR overlap remains weak');ax[2].legend(fontsize=8)
for a in ax:a.grid(alpha=.2)
fig.suptitle('Conditional response, finite-sample null diagnostics, and centered LR (one SE)')
save(fig,'discovery_response_null_diagnostics',['L07','Q14','Q15','Q31'])
dump(S/'PLOT_MANIFEST126.json',dict(status='GENERATED_STRUCTURALLY_CHECKED',count=4,figures=manifest,sources={k:sha(S/k) for k in ['SPATIAL_COV126.csv','SPATIAL_RESPONSE126.csv','CENTERED_LR126.csv','EVALUATION126.json','AUDIT126.json','plot126.py']},visual_qa='PNG decode and PDF parse checked; independent visual review not run.'))
print('PLOTS',len(manifest))
