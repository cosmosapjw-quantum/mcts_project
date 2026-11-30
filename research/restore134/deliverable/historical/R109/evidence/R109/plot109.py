from common109 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
A=read(S/'BRIDGE109.json');G=A['groups'];figs=[]
def save(f,n,ids):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=145);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b),scope='R109 supplementary declared record state coherence accounting; not new native physical identification or replacement acceptance.'))
def get(pr,mo,d,xi):return next(g for g in G if (g['protocol'],g['mode'],g['depth'],g['xi'])==(pr,mo,d,xi))
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('R109 | exact mutual-information decomposition in declared record states')
for i,pr in enumerate(['native_repeat','pair_diagnostic']):
 for j,d in enumerate([1,2,3]):
  a=ax[i,j];x=np.array([0.,.5,1.]);v=np.array([get(pr,'plus81',d,z)['cut_mean'] for z in x])
  a.bar(x-.06,v[:,3],.11,label='Diagonal MI');a.bar(x-.06,v[:,4],.11,bottom=v[:,3],label='Coherence MI loss');a.plot(x+.04,v[:,2],'o',label='QMI');a.set(title=f'{pr}, depth {d}',xlabel='Declared record tag',ylabel='Mean over full cuts (nat)',xticks=x);a.legend(fontsize=7)
save(f,'Q35_G23_correlated_coherence_budget',['Q35','G23','Q40'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('R109 | dephasing conditioning B can increase or decrease CMI')
with np.load(S/'BRIDGE109.npz') as q:
 T=q['triple'];M=q['state_meta'];tm=q['triple_state'];keys=A['state_keys'];pr=np.array([x['protocol'] for x in keys]);mo=np.array([x['mode'] for x in keys])
 for i,p in enumerate(['native_repeat','pair_diagnostic']):
  for j,xi in enumerate([0.,.5,1.]):
   a=ax[i,j];s=(pr==p)&(mo=='plus81')&(M[:,2]==3)&(M[:,3]==xi);v=T[s[tm]]
   a.scatter(v[:,8],v[:,6],s=5,alpha=.3,label='Actual declared cuts');z=np.linspace(0,max(v[:,8].max(),.01),100);a.plot(z,z,ls=':',c='gray',label='Exact bound');a.plot(z,-z,ls=':',c='gray');a.axhline(0,color='black',lw=.6);a.set(title=f'{p}, xi={xi}',xlabel='C_B(ABC) - C_B(B) (nat)',ylabel='CMI after B dephasing minus before (nat)');a.legend(fontsize=7)
save(f,'Q37_Q40_conditioning_dephasing_CMI',['Q37','Q40','G23'])
dump(S/'PLOT_MANIFEST109.json',dict(figures=figs,animations=[],sources={f:sha(S/f) for f in ['BRIDGE109.json','BRIDGE109.npz']},scope='Supplementary declared finite states; no original acceptance change.'))
print('PLOTS',len(figs),flush=True)
