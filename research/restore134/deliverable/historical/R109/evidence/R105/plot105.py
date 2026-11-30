from rg105 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
R=read(S/'RG105.json');D=read(S/'DECODER105.json');Q=read(S/'SUMMARY105.json');G=R['groups'];figs=[]
def save(f,n,ids):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=145);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b)))
def legend(a):a.legend(fontsize=7)
def get(L,bi,h=64):return next(x for x in G if (x['L'],x['cohort'],x['arm'],x['bi'],x['budget'],x['h'])==(L,2,1,bi,64,h))
def band(a,g,k,l):
 z=np.array(g['ci'])[:,:,k];a.plot(BS,z[0],'o-',ms=3,label=l);a.fill_between(BS,z[1],z[2],alpha=.12)
def axscale(a):a.set(xscale='log',xticks=BS,xticklabels=BS,xlabel='Spatial block width')
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L13 | actual legal-reference relative density hierarchy')
for j,bi in enumerate([0,1,3]):
 for L in LS:
  g=get(L,bi);band(ax[0,j],g,0,f'L{L}');band(ax[1,j],g,1,f'L{L}')
 for i,k in [(0,'Predictable chi-square'),(1,'Empirical chi-square')]:a=ax[i,j];a.set(title=f'Fresh dense beta index {bi}',ylabel=k);axscale(a);legend(a)
save(f,'L13_relative_density_scale_flow',['L13','L35','L38'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L13/L36 | orthogonal adjacent detail and reference-lift discrepancy')
for j,bi in enumerate([0,1,3]):
 for L in LS:
  g=get(L,bi);v=np.array(g['ci']);ax[0,j].plot(BS[:-1],v[0,:-1,17],'o-',label=f'L{L} A');ax[0,j].plot(BS[:-1],v[0,:-1,18],'x--',label=f'L{L} X');band(ax[1,j],g,23,f'L{L} A');band(ax[1,j],g,24,f'L{L} X')
 for i,y in [(0,'Discarded squared norm'),(1,'Fine vs reference-lift TV')]:a=ax[i,j];a.set(title=f'beta index {bi}',ylabel=y);axscale(a);legend(a)
save(f,'L13_orthogonal_detail_and_lift',['L13','L36','L38'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L35/L38 | marked backup measure and exact variance decomposition')
for j,bi in enumerate([0,1,3]):
 for L in LS:
  g=get(L,bi);band(ax[0,j],g,12,f'L{L} mark mean')
  v=np.array(g['ci'])[0];ax[1,j].plot(BS,v[:,14],'o-',label=f'L{L} between');ax[1,j].plot(BS,v[:,15],'x--',label=f'L{L} within')
 for i,y in [(0,'Global observed backup mark mean'),(1,'Observed mark variance components')]:a=ax[i,j];a.set(title=f'beta index {bi}',ylabel=y);axscale(a);legend(a)
save(f,'L35_marked_measure_moments',['L35','L38'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L35/L36 | finite log-scale differences, not autonomous beta functions')
for j,bi in enumerate([0,1,3]):
 for L in LS:
  g=get(L,bi);v=np.array(g['ci'])[0];ax[0,j].plot(BS[1:],-v[:-1,17]/np.log(2),'o-',label=f'L{L}')
  ax[1,j].plot(v[:,4],v[:,14],'o-',label=f'L{L}');ax[1,j].scatter(v[0,4],v[0,14],marker='s',s=25)
 ax[0,j].set(title=f'beta index {bi}',ylabel='Delta chi-square / ln2');axscale(ax[0,j]);legend(ax[0,j]);ax[1,j].set(xlabel='KL(A_b || u_b)',ylabel='Between-block mark variance',title='Projected finite trajectory');legend(ax[1,j])
save(f,'L35_L36_finite_flow_coordinates',['L35','L36','L13'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L38 | reference-relative participation and raw/drift/innovation separation')
for j,bi in enumerate([0,1,3]):
 for L in LS:
  g=get(L,bi);band(ax[0,j],g,8,f'L{L} A');v=np.array(g['ci'])[0];ax[1,j].plot(BS,v[:,2],'o-',label=f'L{L} innovation');ax[1,j].plot(BS,v[:,3],'x--',label=f'L{L} cross')
 for i,y in [(0,'Relative participation 1/(1+chi2)'),(1,'Innovation / signed cross')]:a=ax[i,j];a.set(title=f'beta index {bi}',ylabel=y);axscale(a);legend(a)
save(f,'L38_participation_and_innovation',['L38','L36'])
f,ax=plt.subplots(2,2,figsize=(11,8));f.suptitle('L37 partial | scalar closure obstruction and prior original fixed-point audit')
c=Q['control'];vmax=max(c['p'])
for a,k,l in [(ax[0,0],'p','Fine law A'),(ax[0,1],'q','Fine law B')]:
 im=a.imshow(np.array(c[k]).reshape(4,4),vmin=0,vmax=vmax);a.set(title=l+'; same H and chi-square');f.colorbar(im,ax=a,shrink=.8)
a=ax[1,0];a.bar(np.arange(4)-.17,c['coarse_p'],.34,label='A');a.bar(np.arange(4)+.17,c['coarse_q'],.34,label='B');a.set(xlabel='Coarse block',ylabel='Mass',title='Exact coarse TV=3/8');legend(a)
a=ax[1,1];e=np.linspace(-1,2,121);a.plot(e,-e**2+e-.5);a.axhline(0,ls=':',color='gray');a.set(xlabel='Original epsilon',ylabel='Original beta_g / g',title='R77 candidate residual (strictly negative)')
save(f,'L37_scalar_collision_original_fixed_point_partial',['L37','L36','L13'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L29 | heldout L21 late conditional allocation, actual late block masses supplied')
for j,co in enumerate([0,1,2]):
 for i,t in enumerate([0,1]):
  a=ax[i,j]
  for e,l,sty in [(0,'early A','o-'),(1,'early X','s--')]:
   y=[]
   for b in BS[1:5]:
    z=[r['gain_ci'][0][0] for r in D['tests'] if (r['cohort'],r['target'],r['early'],r['b'])==(co,t,e,b) and r['bi']>0];y.append(np.mean(z))
   a.plot(BS[1:5],y,sty,label=l)
  a.axhline(0,color='gray',lw=.5);a.set(title=f'Cohort {co}, late '+('A' if t==0 else 'X'),xscale='log',xticks=BS[1:5],xticklabels=BS[1:5],xlabel='Block width',ylabel='Baseline minus selected conditional KL');legend(a)
save(f,'L29_heldout_conditional_decoder',['L29','L13','L36'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L29 | full forecast without late block masses; lambda chosen by conditional risk')
for j,co in enumerate([0,1,2]):
 for i,t in enumerate([0,1]):
  a=ax[i,j]
  for e,l,sty in [(0,'early A','o'),(1,'early X','s')]:
   rows=[r for r in D['tests'] if (r['cohort'],r['target'],r['early'])==(co,t,e) and r['bi']>0];x=np.array([r['gain_ci'][0] for r in rows]);a.scatter(x[:,0],x[:,2],marker=sty,s=20,label=l)
  a.axhline(0,color='gray',lw=.5);a.axvline(0,color='gray',lw=.5);a.set(title=f'Cohort {co}, late '+('A' if t==0 else 'X'),xlabel='Conditional KL gain',ylabel='Full forecast KL gain');legend(a)
save(f,'L29_full_forecast_and_conditional_comparison',['L29','L13','L35'])
dump(S/'PLOT_MANIFEST105.json',dict(figures=figs,animations=[],sources={k:sha(S/k) for k in ['RG105.json','RG105.npz','DECODER105.json','SUMMARY105.json','INDEPENDENT105.json','ORIGINAL_SOURCE105.json']},scope='Finite nested density and mark hierarchy and explicit decoder; no physical fixed point.'))
print('PLOTS',len(figs),flush=True)
