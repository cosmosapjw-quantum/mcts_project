from replay113 import *
from itertools import combinations_with_replacement,islice
from math import factorial,comb
W=4
def projected(z):
 return np.clip(np.rint((z+1)*10).astype(int),0,20)-10
def exact_law(p,z,c,e):
 # z[a,r-1] deterministic local response mark for the r-th selection of a.
 # DP coefficient of product over a, each term p_a^k/k! times cumulative local response.
 n=len(p);R=np.concatenate([np.zeros((n,1)),np.cumsum(z,axis=1)],axis=1);Q=np.concatenate([np.zeros((n,1),int),np.cumsum(projected(z),axis=1)],axis=1)
 # m0,m1,m2 preserve continuous total mark; pmf for explicitly quantized mark.
 dp=np.zeros((5,5,81));dp[0,0,40]=1.;mm=np.zeros((5,5,3));mm[0,0,0]=1.
 for i in range(n):
  nd=np.zeros_like(dp);nm=np.zeros_like(mm)
  for k in range(5):
   a=p[i]**k/factorial(k);y=int(Q[i,k]);cc=int(c[i])*k
   for j in range(5-k):
    for l in range(5-cc):
     v=mm[j,l];r=R[i,k];nm[j+k,l+cc]+=a*np.array([v[0],v[1]+r*v[0],v[2]+2*r*v[1]+r*r*v[0]])
     if y>=0:nd[j+k,l+cc,y:]+=a*dp[j,l,:81-y]
     else:nd[j+k,l+cc,:81+y]+=a*dp[j,l,-y:]
  dp=nd;mm=nm
 pmf=24*dp[4];m=24*mm[4];ck(e,'wave_norm',pmf.sum(),1);ck(e,'count_projection',pmf.sum(1),m[:,0])
 ps=p[c].sum();bk=np.array([comb(4,k)*ps**k*(1-ps)**(4-k) for k in range(5)]);ck(e,'count_binomial',pmf.sum(1),bk)
 mu=m[:,1].sum();va=m[:,2].sum()-mu**2;cross=float(np.arange(5)@m[:,1]-4*ps*mu)
 # Independent moments: sum binomial marginals, pair multinomial cross-products.
 marg=np.stack([comb(4,k)*p**k*(1-p)**(4-k) for k in range(5)],axis=1)
 mu0=np.sum(marg*R);raw2=np.sum(marg*R**2);cc0=np.sum(marg*R*np.arange(5)[None,:]*c[:,None])
 left=np.maximum(0,1-p[:,None]-p[None,:]);off=~np.eye(n,dtype=bool)
 for k in range(1,5):
  for l in range(1,5-k):
   a=factorial(4)/(factorial(k)*factorial(l)*factorial(4-k-l));w=a*(p[:,None]**k)*(p[None,:]**l)*left**(4-k-l);w*=off
   raw2+=float(R[:,k]@w@R[:,l]);cc0+=float((k*c)@w@R[:,l])
 ck(e,'marginal_mean',mu,mu0);ck(e,'pair_variance',va,raw2-mu0**2);ck(e,'pair_count_mark_cov',cross,cc0-4*ps*mu0)
 # mean and variance by ordered position, from number of earlier occurrences of selected action
 pos=[]
 for t in range(4):
  w=np.stack([comb(t,k)*p**k*(1-p)**(t-k)*p for k in range(t+1)],1);mu1=np.sum(w*z[:,:t+1]);v=np.sum(w*z[:,:t+1]**2)-mu1**2;pos.append([mu1,v])
 pos=np.array(pos);ck(e,'position_mean_sum',pos[:,0].sum(),mu)
 avgcov=(va-pos[:,1].sum())/12.
 # iid-first mark comparator still exact when no branch responses vary.
 return pmf,dict(mean=float(mu),var=float(va),count_mark_cov=cross,sector_p=float(ps),position_means=pos[:,0].tolist(),position_vars=pos[:,1].tolist(),average_pair_cov=float(avgcov))
def enum(p,z,c):
 # Independent direct enumeration of sorted root multisets; no DP.
 Q=projected(z);n=len(p);pmf=np.zeros((5,81));mean=0.;m2=0.;cm=0.;total=0.;ct=0
 it=combinations_with_replacement(range(n),4)
 while True:
  a=np.array(list(islice(it,50000)),dtype=np.int32)
  if not len(a):break
  r=np.zeros(a.shape,int)
  for k in range(1,4):r[:,k]=(a[:,:k]==a[:,k,None]).sum(1)
  mult=24/np.prod(r+1,1);w=mult*np.prod(p[a],axis=1);C=c[a].sum(1);v=z[a,r].sum(1);y=Q[a,r].sum(1)
  np.add.at(pmf,(C,y+40),w);total+=w.sum();mean+=w@v;m2+=w@(v*v);cm+=w@(C*v);ct+=len(a)
 return pmf,dict(norm=total,mean=mean,var=m2-mean**2,count_mark_cov=cm-4*p[c].sum()*mean,multisets=ct)
def main():
 t=time.monotonic();R0=read(S/'RESPONSES113.json')['states'];assert len(R0)==48;E={};out=[];A=[];extra=[];vchecks=[]
 for g in range(2):
  P=loadpol(g);states=[x for x in R0 if x['family']==g];keys=set()
  for r in states:
   m=tuple(r['opening'])
   for a in r['responses']:
    for path in a['paths']:
     k=m+tuple(path)
     if terminal(k,9) is None and k not in P:keys.add(k)
  C=infer9(sorted(keys),g,'counterfactual');assert not set(C)&set(P)
  p0=S/f'COUNTERFACTUAL113_{g}.json.gz'
  with gzip.open(p0,'wt',compresslevel=3) as f:json.dump([[list(k),v] for k,v in C.items()],f,separators=(',',':'),allow_nan=False)
  extra.append(dict(family=g,new_ordered_leaf_boards=len(C),sha256=sha(p0),bytes=p0.stat().st_size));P.update(C)
  for r in states:
   m=tuple(r['opening']);p=np.array([a['p'] for a in r['responses']]);z=np.array([[value(P,m,tuple(x),9) for x in a['paths']] for a in r['responses']]);c=np.array([a['action'] in r['source'] for a in r['responses']]);N=np.array([a['pre_n'] for a in r['responses']])
   assert np.all(np.abs(z)<=1) and np.all(z[N==0]==z[N==0,:1]);ck(E,'root_mass',p.sum(),1)
   pmf,mom=exact_law(p,z,c,E);z0=np.repeat(z[:,:1],4,axis=1);iid,m0=exact_law(p,z0,c,E)
   ck(E,'iid_mean',m0['mean'],4*(p@z[:,0]));ck(E,'iid_variance',m0['var'],4*(p@(z[:,0]**2)-(p@z[:,0])**2));ck(E,'iid_pair_cov',m0['average_pair_cov'],0)
   # Exact mass that at least one branch receives repeated choices and has nonconstant responses.
   # Descriptive union upper bound, not exact event probability of error (cancellation possible).
   varying=np.any(z!=z[:,:1],axis=1);prob_repeat=1-(1-p)**4-4*p*(1-p)**3
   ub=float(p[varying]@np.zeros(varying.sum())) if False else float(prob_repeat[varying].sum());tv=.5*abs(pmf-iid).sum();assert tv<=min(1,ub)+1e-12
   if (r['core'],r['clock'])==((0,16) if g==0 else (8,64)):
    pp,ss=enum(p,z,c);ck(E,'direct_multiset_pmf',pp,pmf,2e-12)
    for k in ['mean','var','count_mark_cov']:ck(E,'direct_multiset_'+k,ss[k],mom[k],2e-12)
    vchecks.append(dict(family=g,core=r['core'],clock=r['clock'],**ss))
   out.append(dict(family=g,core=r['core'],clock=r['clock'],source=r['source'],raw_path=r['raw_path'],legal=len(p),visited=int((N>0).sum()),varying_mark_branches=int(varying.sum()),probability_mass_varying=float(p[varying].sum()),varying_repeat_union_bound=ub,projected_joint_TV=tv,continuous=mom,iid_first=m0,max_branch_mark_change=float(np.max(abs(z-z[:,:1]))),branch_response_records=[dict(**a,marks=z[i].tolist()) for i,a in enumerate(r['responses'])]))
   A.append(np.stack([pmf,iid]))
 np.savez_compressed(S/'WAVE113.npz',pmf=np.array(A),meta=np.array([[r['family'],r['core'],r['clock']] for r in out]))
 dump(S/'WAVE113.json',dict(status='PASS_SCOPED',states=out,checks=E,new_evaluator_boards=extra,independent_multiset_controls=vchecks,array_sha=sha(S/'WAVE113.npz'),seconds=time.monotonic()-t,scope='Exact one-wave conditional law given restored 9x9 prewave tree and full legal root law, counterfactual deterministic leaf values from frozen native evaluator. Quantized mark PMF and exact continuous moments separate. No 15x15 counterfactual law or autonomous reduced closure.'))
 print('WAVE',len(out),extra,E,vchecks,flush=True)
 for g in range(2):
  for h in [16,64]:
   r=[x for x in out if (x['family'],x['clock'])==(g,h)];print('GROUP',g,h,'TV',np.mean([x['projected_joint_TV'] for x in r]),'max',max(x['projected_joint_TV'] for x in r),'var ratio',np.mean([x['continuous']['var']/x['iid_first']['var'] for x in r if x['iid_first']['var']>1e-12]),'paircov',np.mean([x['continuous']['average_pair_cov'] for x in r]),flush=True)
if __name__=='__main__':main()
