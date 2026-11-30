from pathlib import Path
import json,csv,hashlib,math,subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
S=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvr(name):
 with (S/name).open() as f:return list(csv.DictReader(f))
R=read(S/'REGISTRATION.json');A=read(S/'AUDIT131.json');C=read(S/'COMPUTATION131.json');n=read(S/'NATIVE_RG131.json')
assert all(sha(S/k)==h for k,h in {**C['files'],**A['files']}.items())
chain=csvr('CHAIN_RG131.csv');strip=csvr('STRIP_BLOCK131.csv');grid=csvr('PHASE_GRID131.csv');maps=csvr('PHASE_MAP131.csv');cross=read(S/'CROSSINGS131.json');cp=csvr('CPUCT131.csv')
figs=[];plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titlesize':11})
def save(fig,id,name):
 p=S/'plots'/f'{id}_{name}.png';q=p.with_suffix('.pdf');fig.savefig(p,dpi=170,bbox_inches='tight');fig.savefig(q,bbox_inches='tight');plt.close(fig)
 with Image.open(p) as im:im.verify()
 subprocess.run(['pdfinfo',str(q)],check=True,stdout=subprocess.DEVNULL)
 figs.append(dict(figure=p.stem,items=[id],png_sha=sha(p),pdf_sha=sha(q),png_bytes=p.stat().st_size,pdf_bytes=q.stat().st_size))
def setup(a,t,x,y):
 a.set(title=t,xlabel=x,ylabel=y);a.grid(alpha=.2)
def col(r,k):return np.array([float(z[k]) for z in r])
fig,ax=plt.subplots(2,3,figsize=(14.4,8.6),layout='constrained')
a=ax[0,0]
for i,K in enumerate(R['oneD_K']):
 for H in R['oneD_H']:
  z=[r for r in chain if float(r['K0'])==K and float(r['H0'])==H]
  a.plot(col(z,'m'),col(z,'r'),'o-',ms=3,color=f'C{i}',label=f'K={K:g}' if H==0 else None)
  a.annotate('',xy=(float(z[1]['m']),float(z[1]['r'])),xytext=(float(z[0]['m']),float(z[0]['r'])),arrowprops=dict(arrowstyle='->',color=f'C{i}'))
a.axhline(0,c='k',ls='--',label='Fixed locus');a.set_xlim(-1.03,1.03);a.set_ylim(-.045,1.03);setup(a,'Exact 1D decimation: fixed locus r=0','Stationary m (invariant)','Spectral ratio r');a.legend(fontsize=8)
a=ax[0,1];r=np.linspace(0,1,100);a.plot(r,r*r,label='r → r²');a.plot(r,r,'k--',label='Identity');a.scatter([0,1],[0,1],c=['#377c62','#ab5839']);a.text(.06,.11,'Normal multiplier 0\nTangent multiplier 1',fontsize=9);a.text(.65,.90,'Boundary multiplier 2',fontsize=9);setup(a,'Stability of exact normalized flow','r','Next r');a.legend(fontsize=8,loc='lower right')
a=ax[0,2]
for K in R['projection_K']:
 q=[r for r in strip if int(r['L'])==8 and float(r['K'])==K];a.plot(col(q,'b'),col(q,'projector_distance'),'o-',label=f'Exact to PF, K={K:.3f}');a.plot(col(q,'b'),col(q,'pair_TV'),'s--',label=f'Projected pair TV, K={K:.3f}')
a.set_xscale('log',base=2);a.set_yscale('log');a.set_xticks([2,4,8],labels=['2','4','8']);setup(a,'2D strip: exact vs truncated operator','Longitudinal block b','Distance (different metrics)');a.legend(fontsize=7)
a=ax[1,0];q=[r for r in strip if int(r['b'])==2]
for K in R['projection_K']:
 z=[r for r in q if float(r['K'])==K];a.plot(col(z,'L'),col(z,'composition_pair_TV'),'o-',label=f'K={K:.3f}')
setup(a,'Projected composition defect','Circumference L','TV: projected direct 4 vs 2×2');a.legend(fontsize=8)
a=ax[1,1];e=np.linspace(-.5,1.5,100);a.plot(e,-(e-.5)**2-.25,c='C3');a.axhline(0,c='k',ls=':');setup(a,'Original Wilson–Fisher candidate fails','epsilon','beta_g / g');a.text(.03,.11,'R77: frozen-tau candidate unstable\nGaussian point singular at T=0',transform=a.transAxes,fontsize=9,va='bottom')
a=ax[1,2]
for model in ['freeze','shift','hybrid2']:
 z=[r for r in n['native_free'] if r['model']==model];a.plot([r['horizon'] for r in z],[r['max_tv'] for r in z],'o-',label=model)
a.axhline(.05,c='k',ls=':',label='Registered max-TV bound');setup(a,'R120 free temporal forecast (not spatial RG)','Horizon (waves)','Maximum conditional TV');a.legend(fontsize=8);a.text(.03,.91,'R105 exact scalar collision TV=3/8',transform=a.transAxes,fontsize=8)
fig.suptitle('L37 | Exact reference scale flow, fixed-locus stability and native closure obstruction',fontsize=14,fontweight='bold')
save(fig,'L37','rg_fixed_loci_and_closure')
# independent anisotropic phase map; numerical grids not imposed contours
fig,ax=plt.subplots(2,3,figsize=(14.5,8.6),layout='constrained')
q=[r for r in maps if int(r['L'])==6];x=R['Kx'];y=R['Ky'];X,Y=np.meshgrid(x,y,indexing='xy')
lookup={(float(r['Kx']),float(r['Ky'])):r for r in q}
Z=np.array([[float(lookup[i,j]['log_xi_ratio'])-math.log(2) for i in x] for j in y])
a=ax[0,0];im=a.pcolormesh(X,Y,Z,shading='nearest',cmap='coolwarm',vmin=-max(abs(Z).max(),1),vmax=max(abs(Z).max(),1));fig.colorbar(im,ax=a,label='log(xi12/xi6) − log 2');cc=a.contour(X,Y,Z,levels=[0],colors='k',linewidths=1.2);a.clabel(cc,fmt={0:'grid zero'},fontsize=8)
xx=np.linspace(.3,.6,100);ky=.5*np.arcsinh(1/np.sinh(2*xx));a.plot(xx,ky,'w--',label='Exact reference line');z=[r for r in cross if r['L']==6];a.scatter([r['Kx'] for r in z],[r['Ky'] for r in z],c='k',s=18,label='Refined roots');setup(a,'Actual finite-size crossing diagnostic','Kx','Ky');a.legend(fontsize=7)
a=ax[0,1];Z1=np.array([[float(lookup[i,j]['row_abs_m']) for i in x] for j in y]);im=a.pcolormesh(X,Y,Z1,shading='nearest',vmin=0,vmax=1,cmap='viridis');fig.colorbar(im,ax=a,label='PF row mean |m|');a.plot(xx,ky,'w--');setup(a,'Finite row order proxy, L=12','Kx','Ky')
a=ax[0,2];im=a.scatter([float(r['Ky'])/float(r['Kx']) for r in q],[1/float(r['Kx']) for r in q],c=[float(r['log_xi_ratio'])-math.log(2) for r in q],cmap='coolwarm',s=36,vmin=-max(abs(Z).max(),1),vmax=max(abs(Z).max(),1));fig.colorbar(im,ax=a,label='log(xi12/xi6) − log 2');a.plot(ky/xx,1/xx,'k--',label='Exact reference only');setup(a,'Same measured grid in reference T–coupling axes','Jy/Jx','k_B T/Jx');a.legend(fontsize=7)
a=ax[1,0]
for L in [4,6]:
 z=[r for r in cross if r['L']==L];a.plot([r['Kx'] for r in z],[r['inverse_nu_fine'] for r in z],'o-',label=f'L={L}/{2*L}')
a.axhline(1,c='k',ls='--',label='Known 2D 1/nu');setup(a,'Finite crossing-slope exponent','Kx','Effective 1/nu');a.legend(fontsize=8);a.text(.04,.83,'No measured native quantum strength',transform=a.transAxes,fontsize=8)
a=ax[1,1]
for L in [13,15,17,19,21]:
 z=[r for r in cp if int(r['L'])==L];v=col(z,'capacity');a.errorbar(col(z,'c'),v,yerr=[v-col(z,'capacity_lo'),col(z,'capacity_hi')-v],fmt='o-',ms=3,capsize=2,label=f'L={L}')
setup(a,'Native R76: actual cPUCT sensitivity','cPUCT (B=16, beta=10/3)','Score capacity');a.legend(fontsize=7,ncol=2)
a=ax[1,2];h=np.array([.5,1,1.5,2]);f=1+.1*(h-1);t=.5/f;a.plot(h,t,'o-',label='Interpolated contour fraction');a.plot(h,np.ones(4),'s--',label='Discrete class at original 1');a.plot(h,np.zeros(4),'s--',label='Discrete class at original 0');a.set_ylim(-.08,1.08);setup(a,'Original hbar rescaling: no class change','Legacy hbar label','Edge fraction / class');a.legend(fontsize=8);a.text(.04,.28,'Algebraic rendering effect only;\nnot an independent hbar experiment.',transform=a.transAxes,fontsize=9)
fig.suptitle('Q10 | Independent anisotropic coupling reference, actual native cPUCT and legacy contour obstruction',fontsize=14,fontweight='bold')
save(fig,'Q10','anisotropic_reference_phase_map')
assert len(figs)==2
(S/'PLOT_MANIFEST131.json').write_text(json.dumps(dict(status='GENERATED_STRUCTURALLY_CHECKED',count=len(figs),figures=figs,matplotlib=matplotlib.__version__,sources={k:sha(S/k) for k in ['COMPUTATION131.json','AUDIT131.json','CHAIN_RG131.csv','STRIP_BLOCK131.csv','PHASE_MAP131.csv','CROSSINGS131.json','CPUCT131.csv','NATIVE_RG131.json','plot131.py']},visual_qa='PDF raster review recorded separately'),indent=2,sort_keys=True)+'\n')
print('PLOTS',len(figs))
