from common113 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
A=read(S/'SUMMARY113.json');E=read(S/'COUPLING113.json')['states'];W=read(S/'WAVE113.json');F=[]
def save(f,n,ids):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=150);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);F.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b),scope='R113 exact source-scoped conditional replay and finite one-wave law; not physical time or autonomous finite-dimensional closure.'))
f,ax=plt.subplots(1,2,figsize=(11,4.8));f.suptitle('Conditional native branch replay: downstream ablations')
r=A['replay_by_family'];x=np.arange(3)
for j,m in enumerate(['noVL','zeroQ','depth1']):
 for k,(num,den) in enumerate([('_path_match','_tested'),('_visited_path_match','_visited_tested')]):
  ax[k].bar(x+(j-1)*.24,[100*v[m+num]/v[m+den] for v in r],.24,label=m)
for k,a in enumerate(ax):a.set(xticks=x,xticklabels=['g0','g3','Rapfi'],ylabel='Exact conditional path match (%)',ylim=(0,105),title=['All selected paths','Previously visited root action'][k]);a.axhline(100,ls=':',c='gray',label='Exact replay');a.legend(fontsize=8)
save(f,'L39_L40_local_branch_replay_ablations',['L39','L40','L41','L42','L43'])
f,ax=plt.subplots(1,2,figsize=(12,4.7));f.suptitle('Branch multiplicity history versus local summary')
r=A['local_state'];x=np.arange(4);lab=['Local history','N only','N,W,S2,depth','Same clock + stats']
a=ax[0];a.bar(x-.17,[v['counts'].get('path_mismatch',0) for v in r],.34,label='Path');a.bar(x+.17,[v['counts'].get('mark_mismatch',0) for v in r],.34,label='Mark');a.set(xticks=x,xticklabels=lab,yscale='symlog',ylabel='Mismatched actual pairs');a.tick_params(axis='x',rotation=23);a.legend()
a=ax[1];a.bar(x,[v['counts']['pairs'] for v in r]);a.set(xticks=x,xticklabels=lab,ylabel='Compared pairs');a.tick_params(axis='x',rotation=23)
save(f,'L40_L43_local_multiplicity_state_collisions',['L37','L38','L40','L43','L44','L48','L49'])
f,ax=plt.subplots(1,3,figsize=(14,4.6));f.suptitle('Exact conditional one-wave count-mark law: first-response approximation')
q=A['max_TV'];z=np.load(S/'WAVE113.npz');ix=np.flatnonzero(np.all(z['meta']==[q['family'],q['core'],q['clock']],1));assert len(ix)==1;p=z['pmf'][ix[0]];mx=max(p.max(),1e-12)
for j,name in enumerate(['Exact local response','Repeat first response']):
 a=ax[j];im=a.imshow(p[j],origin='lower',extent=[-4.05,4.05,-.5,4.5],aspect='auto',vmin=0,vmax=mx);a.set(title=name,xlabel='Total projected mark',ylabel='Sector count',yticks=range(5))
a=ax[2];im2=a.imshow(p[0]-p[1],origin='lower',extent=[-4.05,4.05,-.5,4.5],aspect='auto',vmin=-mx,vmax=mx,cmap='coolwarm');a.set(title=f'Difference, TV={q["TV"]:.3f}',xlabel='Total projected mark',ylabel='Sector count',yticks=range(5));f.colorbar(im,ax=ax[:2],fraction=.045,pad=.03);f.colorbar(im2,ax=a,fraction=.045,pad=.03)
# avoid tight_layout warning with manual panel layout
f.subplots_adjust(left=.06,right=.95,wspace=.36,top=.82,bottom=.13)
p0=S/'plots/L41_L43_exact_wave_joint_law';f.savefig(str(p0)+'.png',dpi=150);f.savefig(str(p0)+'.pdf');plt.close(f)
a=Path(str(p0)+'.png');b=Path(str(p0)+'.pdf')
with Image.open(a) as im:im.verify()
subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);F.append(dict(figure=p0.name,ids=['L16','L41','L42','L43','L48','L49'],png_sha=sha(a),pdf_sha=sha(b),scope='Exact conditional projected count-mark PMF at registered g0 core3 clock64, first-response comparator.'))
f,ax=plt.subplots(1,3,figsize=(14,4.6));f.suptitle('Finite one-wave information loss and conditional fluctuations (48 actual states)')
for g in [0,1]:
 for h in [16,64]:
  q=[v for v in E if (v['family'],v['clock'])==(g,h)];label=f'g{[0,3][g]}, h{h}'
  ax[0].scatter([v['quantized_coupling_bound'] for v in q],[v['TV'] for v in q],label=label)
  ax[1].scatter([v['iid_var'] for v in q],[v['exact_var'] for v in q],label=label)
  ax[2].scatter([v['iid_mean'] for v in q],[v['exact_mean'] for v in q],label=label)
ax[0].plot([0,1],[0,1],':',c='gray');ax[0].set(xlabel='Exact changed-response event bound',ylabel='Joint TV')
m=max(max(v['exact_var'],v['iid_var']) for v in E);ax[1].plot([0,m],[0,m],':',c='gray');ax[1].set(xlabel='First-response variance',ylabel='Exact total-mark variance')
ax[2].plot([-4,4],[-4,4],':',c='gray');ax[2].set(xlabel='First-response mean',ylabel='Exact total-mark mean');ax[0].legend(fontsize=8)
save(f,'L16_L41_wave_coupling_moment_error',['L16','L38','L39','L41','L42','L43','L44'])
dump(S/'PLOT_MANIFEST113.json',dict(figures=F,animations=[],sources={f:sha(S/f) for f in ['SUMMARY113.json','REPLAY113.json','LOCAL_STATE113.json','WAVE113.json','WAVE113.npz','COUPLING113.json','CONTROLS113.json','INDEPENDENT113.json','ORIGINAL_SOURCE113.json']},scope='Four substantive new static diagnostics; no original acceptance inflation.'))
print('PLOTS',len(F),flush=True)
