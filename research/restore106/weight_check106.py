from phase106 import *
def main():
 r=read(S/'PHASE106.json');a=read(S/'INDEPENDENT106.json');q=read(S/'SUMMARY106.json');f=read(S/'REWEIGHT106.json');err={};n=0
 # exact direct likelihood-ratio reconstruction on fixed rep0 R87 and cpuct paths.
 for L in LS:
  au=read(B/'mqft_restore87_20261128'/f'AUDIT_L{L}.json')['raw_receipts'];au=[v for v in au if v['rep']==0]
  with np.load(S/'PHASE106.npz') as z:
   M=z[f'M{L}'];V=z[f'V{L}'];look={tuple(x):i for i,x in enumerate(M)}
   for row in au:
    with gzip.open(B/row['path'],'rt') as f0:_,tr,_=map(json.loads,f0)
    tr=tr['trace'];beta=tr['spec']['root_law']['beta_p'][0];es=sorted(tr['replicas'][0]['events'],key=lambda e:e['root_selection']['clock']);S0=br=0.;lr=np.zeros(3)
    for t,e in enumerate(es):
     p=e['root_selection']['law'];x=np.array(p['scores'],np.longdouble);p0=np.array(p['p'],np.longdouble);x-=x.mean();mu=p0@x;S0+=x[p['picked']]-mu;br+=p0@((x-mu)**2)
     for j,b in enumerate(TGT):
      v=b*x;v-=v.max();pp=np.exp(v);pp/=pp.sum();lr[j]+=float(np.log(pp[p['picked']]/p0[p['picked']]))
     if t+1 in HS:
      key=tuple([row[k] for k in ['cohort','core','arm','beta_index','rep','budget']]+[1.4,t+1]);v=V[look[key]]
      ck(err,'independent_path_score',S0,v[7]);ck(err,'independent_path_bracket',br,v[8]);ck(err,'independent_direct_RN',lr,v[17:]);n+=1
 # Include raw-weight unnormalized mean in stable signed log representation, so underflow is explicit.
 for row in f['rows']:
  x=np.array(row['root']);logm=x[:,1];sn=x[:,2:5];logabs=np.where(sn!=0,logm[:,None]+np.log(np.maximum(abs(sn),np.finfo(float).tiny)),-np.inf)
  row['unnormalized_root_sign']=np.sign(sn).tolist();row['unnormalized_root_logabs']=[[None if not np.isfinite(v) else float(v) for v in z] for z in logabs]
  # root-balanced unnormalized means, long-double; finite float representability not assumed.
  u=np.exp(logm.astype(np.longdouble))[:,None]*sn;mu=u.mean(0);row['unnormalized_mean_sign']=np.sign(mu).astype(float).tolist();row['unnormalized_mean_logabs']=[float(np.log(abs(v))) if v!=0 else None for v in mu]
 q['counts']['independent_RN_prefix_checks']=n;a['counts']=q['counts'];a['checks'].update(err);a['independence']+='; direct long-double chosen-probability RN and path score replay on fixed rep0; signed log unnormalized means'
 dump(S/'REWEIGHT106.json',f);dump(S/'SUMMARY106.json',q);dump(S/'INDEPENDENT106.json',a)
 print('RN CHECK',n,err,flush=True)
if __name__=='__main__':main()
