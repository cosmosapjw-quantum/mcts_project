from rg105 import *
from itertools import product
def main():
 t=time.monotonic();r=read(S/'RG105.json');err={};src=r['source_hashes'].copy();raw=r['raw_receipts'];assert len(raw)==4320 and sha(S/'RG105.npz')==r['array_sha']
 for k,v in src.items():assert sha(B/k)==v
 p=pin(102,'SELECTION102.npz',src);old=pin(103,'MEASURE103.npz',src)
 arrays={};count=0;dc=0;groups=[]
 with np.load(S/'RG105.npz') as z,np.load(old) as o,np.load(p) as se:
  for L in LS:
   M=z[f'M{L}'];V=z[f'V{L}'];DM=z[f'DM{L}'];DV=z[f'DV{L}'];Z=o[f'Z{L}'];assert np.array_equal(M,o[f'M{L}']);look={tuple(x):i for i,x in enumerate(M)};lookup={h:{tuple(x):i for i,x in enumerate(se[f'M{L}_{h}'])} for h in [16,64]};marks={h:se[f'Z{L}_{h}'] for h in [16,64]}
   for i,(m,vs,zz) in enumerate(zip(M,V,Z)):
    legal=np.flatnonzero(zz[0]>0);n=len(legal);A,X,Q=zz[:3,legal];y,x=np.divmod(legal,L);h=m[-1];mark=marks[m[-2]][lookup[m[-2]][tuple(m[:-1])],:h];mu=mark.mean();var=mark.var();ck(err,'independent_mark_mean_var',vs[:,12:14],np.tile([mu,var],(6,1)))
    for j,b in enumerate(BS):
     k=(y//b)*((L+b-1)//b)+x//b;_,a=np.unique(k,return_inverse=True);u=np.zeros(a.max()+1);pa=u.copy();px=u.copy();w=u.copy();np.add.at(u,a,1/n);np.add.at(pa,a,A);np.add.at(px,a,X);np.add.at(w,a,X*Q)
     chi=np.array([np.sum(p0*p0/u)-1 for p0 in [pa,px]]);bv=float(np.sum(np.divide(w*w,px,out=np.zeros_like(px),where=px>0))-mu*mu)
     ck(err,'independent_chi',chi,vs[j,:2]);ck(err,'independent_mark_between',bv,vs[j,14]);ck(err,'independent_mark_within',var-bv,vs[j,15]);ck(err,'independent_pr',[1/(1+chi[0]),1/(1+chi[1]),1/(pa@pa),1/(px@px)],vs[j,8:12]);count+=1
   for i,(m,D0) in enumerate(zip(DM,DV)):
    a0=Z[look[tuple(m)+(16,)]];a1=Z[look[tuple(m)+(64,)]];legal=np.flatnonzero(a0[0]>0);n=len(legal);early=a0[:2,legal];late=(4*a1[:2,legal]-early)/3;assert late.min()>-1e-12;late=np.maximum(late,0);yy,xx=np.divmod(legal,L)
    for j,b in enumerate(BS[1:5]):
     k=(yy//b)*((L+b-1)//b)+xx//b;_,a=np.unique(k,return_inverse=True);u=np.bincount(a)/n;ref=1/(n*u[a])
     for v,t0 in product(range(2),repeat=2):
      z0=early[v];y0=late[t0];Z0=np.bincount(a,weights=z0);Y=np.bincount(a,weights=y0);c=np.divide(z0,Z0[a],out=ref.copy(),where=Z0[a]>0)
      cc=(1-LAM[:,None])*ref+LAM[:,None]*c;target=Y[a]*cc;qb=(1-LAM[:,None])*u+LAM[:,None]*Z0;full=qb[:,a]*cc;mask=y0>0;mm=Y>0
      val=np.stack([np.sum(y0[mask]*np.log(y0[mask]/target[:,mask]),1),.5*abs(target-y0).sum(1),np.sum(y0[mask]*np.log(y0[mask]/full[:,mask]),1),np.sum(Y[mm]*np.log(Y[mm]/qb[:,mm]),1)],axis=1)
      ck(err,'independent_decoder',val,D0[j,v,t0]);dc+=len(LAM)
   arrays[L]=(DM,DV)
   print('VERIFY L',L,count,dc,flush=True)
 assert count==62400 and dc==243200
 selections=[];tests=[]
 for arm,bi,j,v,t0 in product(range(2),range(4),range(4),range(2),range(2)):
  train=[]
  for L in LS[:-1]:
   m,d=arrays[L];a=(m[:,0]==0)&(m[:,2]==arm)&(m[:,3]==bi);assert a.sum()==32
   train.extend([d[a&(m[:,1]==k),j,v,t0].mean(0) for k in range(8)])
  risk=np.mean(train,0);mi=risk[:,0].min();k=int(np.flatnonzero(risk[:,0]<=mi+1e-12)[0]);sel=dict(arm=arm,bi=bi,b=BS[j+1],early=v,target=t0,lam=float(LAM[k]),train_risk=risk.tolist());selections.append(sel)
  m,d=arrays[21]
  for co in range(3):
   a=(m[:,0]==co)&(m[:,2]==arm)&(m[:,3]==bi)
   if not a.any():continue
   root=np.stack([d[a&(m[:,1]==i),j,v,t0].mean(0) for i in range(8)])
   delta=root[:,0]-root[:,k];tests.append(dict(**{key:sel[key] for key in ['arm','bi','b','early','target','lam']},cohort=co,roots=8,reps=int(a.sum()/8),baseline_ci=ci(root[:,0]).tolist(),selected_ci=ci(root[:,k]).tolist(),gain_ci=ci(delta).tolist()))
 assert len(selections)==128 and len(tests)==352
 # exact scalar collision also has distinct coarse chi-square, same global marks for constant z.
 ctrl=r['control'];p=np.array(ctrl['p']);q=np.array(ctrl['q']);a=np.array(ctrl['coarse_p']);b=np.array(ctrl['coarse_q']);ck(err,'collision_coarse_chi',[4*(a@a)-1,4*(b@b)-1],[0,.75])
 # Reproduce old exact obstruction and fit audit, only pinned not recomputed all prior models.
 oldaudit=read(B/'mqft_restore77_20261127'/'ORIGINAL_RG_AUDIT77.json');assert oldaudit['wilson_fisher_beta_g_over_g']=='-epsilon**2 + epsilon - 1/2'
 fresh=[]
 for bi in [0,1,3,4]:
  rows=[g for g in r['groups'] if (g['cohort'],g['arm'],g['bi'],g['budget'],g['h'])==(2,1,bi,64,64)];assert len(rows)==5
  fresh.append(dict(bi=bi,mean=np.mean([g['ci'][0] for g in rows],0).tolist()))
 summary=[]
 for co,early,target in product([0,1,2],range(2),range(2)):
  aa=[x for x in tests if (x['cohort'],x['early'],x['target'])==(co,early,target) and x['bi']>0];z=np.array([x['gain_ci'] for x in aa]);base=np.array([x['baseline_ci'][0] for x in aa]);sel=np.array([x['selected_ci'][0] for x in aa]);summary.append(dict(cohort=co,early=early,target=target,cases=len(aa),mean_gain=z[:,0].mean(0).tolist(),positive_point=(z[:,0]>1e-12).sum(0).tolist(),positive_interval=(z[:,1]>1e-12).sum(0).tolist(),negative_interval=(z[:,2]<-1e-12).sum(0).tolist(),mean_baseline=base.mean(0).tolist(),mean_selected=sel.mean(0).tolist()))
 dump(S/'DECODER105.json',dict(status='PASS_SCOPED',selections=selections,tests=tests,summary=summary,scope='Target coarse mass supplied only conditional KL and TV; unconditional full forecast separately; heldout existing L21; root intervals pointwise.'))
 counts=dict(raw_paths=len(raw),native_draws=r['draws'],prefixes=r['prefixes'],scale_rows=count,decoder_paths=r['decoder_paths'],decoder_evaluations=dc,trained_choices=len(selections),heldout_cases=len(tests),physical_fixed_points_certified=0)
 dump(S/'SUMMARY105.json',dict(status='PASS_SCOPED',counts=counts,fields=FIELDS,fresh=fresh,decoder=summary,control=ctrl,scope='Exact finite hierarchical density and observed mark moment projection; conditional and full forecasts separate, no physical RG fixed point.'))
 dump(S/'INDEPENDENT105.json',dict(status='PASS_SCOPED',counts=counts,checks={**r['checks'],**err},raw_receipts=raw,source_hashes=src,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),independence='Raw replay versus R103/R98; independent scatter add density and mark moments from R103/R102, all decoder grid from prefix differences; exact control; same agent.'))
 print('COUNTS',counts,'CHECKS',err,'elapsed',time.monotonic()-t,flush=True)
 for x in summary:print('DEC',x,flush=True)
 for x in fresh:print('FRESH',x['bi'],np.array(x['mean'])[:,[0,1,2,4,8,12,13,14,15]].tolist(),flush=True)
if __name__=='__main__':main()
