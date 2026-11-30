from phase106 import *
def main():
 m=read(S/'PHASE106.json');err={};src=m['source_hashes'].copy();raw=m['raw_receipts'];assert len(raw)==4640 and sha(S/'PHASE106.npz')==m['array_sha']
 for k,h in src.items():assert sha(B/k)==h
 p=pin(103,'MEASURE103.npz',src);groups=[];rew=[];peak=[];nrew=0;nt=0;npeak=0
 with np.load(S/'PHASE106.npz') as z,np.load(p) as old:
  for L in LS:
   M=z[f'M{L}'];V=z[f'V{L}'];F=z[f'F{L}'];T=z[f'T{L}'];SH=z[f'SH{L}'];ix={tuple(v):i for i,v in enumerate(old[f'M{L}'])};Z=old[f'Z{L}'];K=old[f'F{L}']
   I=np.array([i for i,a in enumerate(M) if a[0]!=3]);jj=np.array([ix[tuple(M[i,:6].astype(int).tolist()+[int(M[i,7])])] for i in I])
   ck(err,'R103_Fisher_entropy',V[I][:,[2,4,15]],K[jj][:,[2,4,5]]);ck(err,'R103_pmax',V[I][:,[13,10]],Z[jj,:2].max(2));ck(err,'R103_entropy_A',V[I,14],H(Z[jj,0]))
   ck(err,'path_bracket',V[I,8],V[I,2]*M[I,7]);ck(err,'score_EP_residual',V[:,9],V[:,7]**2-V[:,8])
   # All snapshot grid thermodynamic identities, monotonicity and nonnegative curvature
   assert np.min(F[:,:,2])>=-1e-12 and np.max(np.diff(F[:,:,4],axis=1))<=1e-10
   ck(err,'grid_capacity',F[:,:,5],GRID[None,:]**2*F[:,:,2]);assert np.all(np.diff(F[:,:,1],axis=1)>=-1e-10)
   for a in [v for v in m['groups'] if v['L']==L]:
    mask=np.all(M[:,[0,2,3,5,6,7]]==[a[k] for k in ['cohort','arm','bi','budget','c','h']],1)
    root=[mask&(M[:,1]==c) for c in range(8)];ck(err,'root_mean',np.array([V[i].mean(0) for i in root]).mean(0),a['ci'][0])
    f=np.stack([F[i].mean(0) for i in root]);ck(err,'root_grid',f.mean(0),a['frozen_ci'][0]);pk=np.argmax(f[:,:,5],axis=1);pk2=np.argmax(f.mean(0)[:,5]);peak.append(dict(**{k:a[k] for k in ['L','cohort','arm','bi','budget','h','c']},grid_max_beta=float(GRID[pk2]),root_peak_beta=GRID[pk].tolist(),interior_roots=int(((pk>0)&(pk<len(GRID)-1)).sum()),boundary=bool(pk2 in (0,len(GRID)-1)),grid_max_capacity=float(f.mean(0)[pk2,5])))
    if a['shuffle_delta_ci'] is not None:
     ck(err,'shuffle_aggregate',np.stack([(T[i]-SH[i]).mean(0) for i in root]).mean(0),a['shuffle_delta_ci'][0]);nt+=int(mask.sum())
   # Per root source-to-target weight, source beta 10/3, same declared fixed cpuct and budget.
   for a in [g for g in m['groups'] if g['L']==L and g['cohort']<3 and g['bi']==1 and g['c']==1.4]:
    co,arm,bud,h=(a[k] for k in ['cohort','arm','budget','h']);base=(M[:,0]==co)&(M[:,2]==arm)&(M[:,5]==bud)&(M[:,7]==h)&(M[:,6]==1.4)
    for k,b in enumerate(TGT):
     bi=BT.index(b);srcmask=base&(M[:,3]==1);dstmask=base&(M[:,3]==bi)
     if not dstmask.any():continue
     zz=[]
     for c in range(8):
      u=V[srcmask&(M[:,1]==c)];v=V[dstmask&(M[:,1]==c)];assert len(u)==len(v)==a['reps']
      lw=u[:,17+k];w=np.exp(lw-logsumexp(lw));logm=float(logsumexp(lw)-np.log(len(lw)));ess=float(1/(w@w));y=u[:,[10,11,12]];direct=v[:,[10,11,12]].mean(0);sn=w@y
      # explicit long-double normalized weights independent of logsumexp
      e=np.exp(lw.astype(np.longdouble));ck(err,'independent_weighted',e@y/e.sum(),sn);ck(err,'independent_ESS',e.sum()**2/(e@e),ess)
      zz.append(np.r_[ess/len(lw),logm,sn,direct,sn-direct])
     zz=np.array(zz);rew.append(dict(L=L,cohort=co,arm=arm,budget=bud,h=h,target=b,reps=a['reps'],ci=ci(zz).tolist(),root=zz.tolist()));nrew+=8
  # counts based on enumerated manifest, not presumed complete factorial
 assert nt==1280
 # finite analytic two-level frozen capacity, exact entropy derivative and likelihood score.
 for d in [.1,1.,2.]:
  p0=soft(np.array([0.,d])*GRID[:,None]);vv=d*d*p0[:,0]*p0[:,1]
  ck(err,'two_level_variance',vv,d*d/(2+2*np.cosh(GRID*d)))
 # root-level aggregate: fresh L21, separate B and beta.
 for bi in range(4):
  g=next(x for x in m['groups'] if (x['L'],x['cohort'],x['arm'],x['bi'],x['budget'],x['h'])==(21,2,1,bi,64,64));groups.append(dict(bi=bi,mean=g['ci'][0],peak=next(x for x in peak if all(x[k]==g[k] for k in ['L','cohort','arm','bi','budget','h','c'])),topo=g['topo_ci'][0],shuffle=g['shuffle_delta_ci'][0]))
 cc=[]
 for c in [.7,1.4,2.8]:
  g=[v for v in m['groups'] if v['cohort']==(0 if c==1.4 else 3) and v['arm']==1 and v['bi']==1 and v['budget']==16 and v['h']==16 and v['c']==c];assert len(g)==5
  cc.append(dict(c=c,mean=np.mean([a['ci'][0] for a in g],0).tolist(),topo=np.mean([a['topo_ci'][0] for a in g],0).tolist(),shuffle=np.mean([a['shuffle_delta_ci'][0] for a in g],0).tolist()))
 rr=[]
 for b in TGT:
  r=[a for a in rew if a['target']==b];x=np.array([a['root'] for a in r]).reshape(-1,11);rr.append(dict(target=b,conditions=len(r),mean_ess_fraction=float(x[:,0].mean()),min_ess_fraction=float(x[:,0].min()),mean_log_mass=float(x[:,1].mean()),mean_abs_error=np.mean(abs(x[:,8:]),0).tolist(),fresh_L21=[a for a in r if (a['L'],a['cohort'],a['arm'],a['h'])==(21,2,1,64)]))
 counts=dict(raw_paths=len(raw),draws=m['draws'],prefixes=m['prefixes'],frozen_grid_evals=m['prefixes']*len(GRID),topo_cases=m['prefixes']*2,shuffle_cases=m['shuffle_prefixes']*16,root_reweight_cases=nrew,reweight_strata=len(rew),physical_critical_points_certified=0)
 dump(S/'REWEIGHT106.json',dict(status='PASS_SCOPED',rows=rew,summary=rr,scope='Finite same-history RN weights conditional on shared downstream kernels, normalized estimates not exact population; overlap failure retained.'))
 dump(S/'SUMMARY106.json',dict(status='PASS_SCOPED',counts=counts,fresh=groups,cpuct=cc,peaks=peak,reweight=rr,scope='Actual adaptive finite path and frozen reference, legal graph H0, no physical critical point.'))
 dump(S/'INDEPENDENT106.json',dict(status='PASS_SCOPED',counts=counts,checks={**m['checks'],**err},raw_receipts=raw,source_hashes=src,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),independence='R103 prior arrays, connected components and maximum spanning forest, independent long-double path reweight, two-level CAS control; same agent.'))
 print('COUNTS',counts,'CHECKS',err,flush=True)
 for v in groups:print('FRESH',v,flush=True)
 for v in cc:print('CPUCT',v,flush=True)
 for v in rr:print('REWEIGHT',v,flush=True)
if __name__=='__main__':main()
