from common104 import *
def alternative(a,b,K,w):
 # Independent log interpolation: compute total work as expected cross entropy
 # change minus endpoint entropy, use explicit pairwise row refresh.
 a=np.atleast_2d(a);b=np.atleast_2d(b);w=np.asarray(w)
 l0=np.log(a);l1=np.log(b);previous=a;v=0.
 for j in range(1,K+1):
  ll=l0+(l1-l0)*(j/K);p=np.exp(ll-ll.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
  v+=float(w@np.sum(previous*np.log(previous/p),1));previous=p
 return float(w@(H(a)-H(b)))+v,v
def main():
 t=time.monotonic();a=read(S/'NATIVE104.json');b=read(S/'THERMO104.json');err={};src=a['source_hashes']|b['source_hashes'];raw=a['raw_receipts']|b['raw_receipts'];assert len(raw)==5520 and not set(a['raw_receipts'])&set(b['raw_receipts'])
 assert all(sha(B/k)==h for k,h in src.items()) and sha(S/'NATIVE104.npz')==a['array_sha']
 with np.load(S/'NATIVE104.npz') as z:
  M=z['meta'];V=z['values'];arm=M[:,3,None]
  L=V[:,:,0].astype(np.longdouble);w=1/(1+np.exp(-L));ck(err,'independent_posterior',w,V[:,:,1])
  own=np.where(arm==0,w,1-w);ck(err,'independent_pointwise_info',np.log(2*own),V[:,:,2]);ck(err,'independent_entropy_reduction',np.log(2)+w*np.log(w)+(1-w)*np.log(1-w),V[:,:,3])
  assert np.all(np.diff(V[:,:,4],axis=1)>-1e-12);assert V[:,:,2].max()<=np.log(2)+1e-12
  for g in a['groups']:
   z=np.stack([V[(M[:,0]==g['generation'])&(M[:,1]==c)].mean(0)[3::4] for c in range(48)]);ck(err,'native_group_mean',z.mean(0),np.array(g['ci'])[0])
  native=[]
  for g in [0,3]:
   z=np.stack([V[(M[:,0]==g)&(M[:,1]==c),-1].mean(0) for c in range(48)])
   native.append(dict(generation=g,means=z.mean(0).tolist(),point_minus_gain_ci=ci(z[:,2]-z[:,4]).tolist(),posterior_entropy_minus_gain_ci=ci(z[:,3]-z[:,4]).tolist(),equal_minus_posterior_ci=ci(z[:,5]-z[:,4]).tolist(),surprisal_minus_entropy_ci=ci(z[:,9]-z[:,8]).tolist()))
 C=read(B/'mqft_restore85_20261127'/'BRANCH_ENERGY85.json')['contexts'];ix={(x['protocol'],x['family'],x['core']):x for x in C}
 finite=0;singular=0;mem=0;alternate=0;neg=0;k1=[]
 for i,row in enumerate(b['cases']):
  c=ix[tuple(row[k] for k in ['protocol','family','core'])];E=np.array(c['e0']);B0=np.array(c['em']);p=gib(E);pi=gib(B0);eps=row['eps'];al=row['alpha'];n=len(p);m=len(pi);D=np.full((n,m),eps/m);D[np.arange(n),c['group']]+=1-eps;J=p[:,None]*D;pm=J.sum(0)
  # independent terminal joint via identity and complete refresh mixture, no posterior matrix needed.
  J1=(1-al)*J+al*pi.T*pm;Y=J1.sum(1);cond=J1/Y[:,None];q=np.full(m,.05/(m-1));q[0]=.95;qq=np.broadcast_to(q,cond.shape)
  i0=H(pm)-p@H(D);i1=H(pm)-Y@H(cond);ck(err,'independent_information',[i0,i1],[row['I0'],row['I1']]);ck(err,'independent_record_marginal',J1.sum(0),pm);ck(err,'independent_system_energy',Y@E-p@E,row['DE'])
  for r in row['reset']:
   K=r['K'];s=r['side'];bl=r['blind'];me=r['measurement'];ck(err,'stage_side_work',r['side_stages'][-1][0],s['W']);ck(err,'stage_blind_work',r['blind_stages'][-1][0],bl['W']);ck(err,'reset_cost_identity',bl['W']-s['W'],i1+bl['diss']-s['diss'])
   if K==1:k1.append(abs(bl['W']-s['W']));ck(err,'one_step_reset_no_saving',bl['W'],s['W'])
   if K==1 or i%16==0: # all one-step plus 52 contexts/cases at all K
    for x,y,w,v in [(cond,qq,Y,s),(pm,q,[1.],bl)]+([] if me is None else [(qq,D,p,me)]):
     W,d=alternative(x,y,K,w);ck(err,'independent_memory_work',[W,d],[v['W'],v['diss']]);alternate+=1
   mem+=2
   if me is None:
    assert eps==0 and r['Wtotal_side'] is None and r['Wtotal_blind'] is None;singular+=1
   else:
    mem+=1;finite+=1;ck(err,'independent_meas_bound',me['bound'],H(q)-p@H(D));ck(err,'cycle_joint_entropy_closure',r['Wtotal_side'],row['sigma_rel']+row['D_final']+me['diss']+s['diss']);ck(err,'cycle_blind_extra',r['Wtotal_blind']-r['Wtotal_side'],r['finite_reset_saving']);ck(err,'measurement_stage_work',r['measurement_stages'][-1][0],me['W'])
    neg+=r['Wtotal_side']<-1e-10 or r['Wtotal_blind']<-1e-10
 assert finite==2496 and singular==832 and mem==9152 and not neg
 # Replay independent driven sample joint hist with explicit bin edges (all cases).
 d=read(B/'mqft_restore100_20261129'/'THERMAL100.json');ns=0
 with np.load(B/'mqft_restore100_20261129'/'THERMAL_SAMPLES100.npz') as z:
  for row,old,ar in zip(b['driven'],d['cases'],z['indices']):
   c=C[row['context']];u=np.array(c['e0']);v=np.array(c['em'][0]);delta=(v-u)/2;mid=(u+v)/2
   for k,sign in [(0,1),(1,-1)]:
    i,j,h=ar[k].T;w=sign*(delta[i]+delta[j]);Q=sign*(mid[j]-mid[i]+v[h]-v[j]);r=row['rows'][k];hist=np.histogram2d(w,Q,bins=[r['W_edges'],r['Q_edges']])[0]
    # edge roundoff may shift exact bin-boundary samples: compare with original arithmetic W separately
    w0=sign*(mid[i]-u[i]+v[j]-mid[j]);q0=mid[j]-mid[i]+v[h]-v[j] if sign==1 else mid[i]-mid[j]+v[j]-v[h];h0=np.histogram2d(w0,q0,bins=[r['W_edges'],r['Q_edges']])[0];ck(err,'joint_histogram',h0,r['hist']);ck(err,'independent_work_heat_cov',np.mean((w-w.mean())*(Q-Q.mean())),r['cov']);ns+=len(w)
 assert ns==2555904
 groups=[]
 for ep in EPS:
  for al in ALPHAS:
   x=[r for r in b['cases'] if (r['eps'],r['alpha'])==(ep,al)];assert len(x)==104
   rows=[]
   for K in KS:
    rr=[r['reset'][KS.index(K)] for r in x];v=np.array([[r['side']['W'],r['blind']['W'],r['finite_reset_saving'],r['side']['diss'],r['blind']['diss']] for r in rr]);z=None if ep==0 else np.array([[r['measurement']['W'],r['measurement']['diss'],r['Wtotal_side'],r['Wtotal_blind']] for r in rr])
    rows.append(dict(K=K,reset_mean=v.mean(0).tolist(),reset_min=v.min(0).tolist(),reset_max=v.max(0).tolist(),negative_saving=sum(r['finite_reset_saving']<-1e-10 for r in rr),cycle_mean=None if z is None else z.mean(0).tolist(),cycle_min=None if z is None else z.min(0).tolist()))
   groups.append(dict(eps=ep,alpha=al,contexts=104,means={k:float(np.mean([r[k] for r in x])) for k in ['I0','I1','W','Q','sigma_rel','D_final','measurement_bound','side_bound','blind_bound','exact_support','IFT','sample_reverse_support','ess']},work_negative=sum(r['W']<0 for r in x),rows=rows))
 dr=[]
 for r0 in [.1,.5,1.]:
  x=[r for r in b['driven'] if r['refresh']==r0];dr.append(dict(refresh=r0,exact_mean_W=float(np.mean([r['exact_W'] for r in x])),exact_mean_Q=float(np.mean([r['exact_Q'] for r in x])),exact_mean_cov=float(np.mean([r['exact_cov'] for r in x])),sample_mean_cov=float(np.mean([r['rows'][0]['cov'] for r in x]))))
 counts=dict(raw_paths=len(raw),native_paths=3072,native_draws=393216,feedback_cases=832,feedback_archived_samples=b['archived_feedback_samples'],driven_cases=312,driven_archived_samples=ns,finite_cycles=finite,singular_cycles=singular,memory_protocols=mem,independent_memory_refits=alternate,physical_bath_identified=0)
 dump(S/'SUMMARY104.json',dict(status='PASS_SCOPED',counts=counts,native=native,feedback=groups,driven=dr,scope='Exact finite matched reference, no actual native thermodynamic cycle, native path information separate.'))
 dump(S/'INDEPENDENT104.json',dict(status='PASS_SCOPED',counts=counts,checks={**a['checks'],**b['checks'],**err},raw_receipts=raw,source_hashes=src,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),independence='Independent long-double path posterior, terminal joint mixture, all cycle identities, alternative memory protocol KL sums subset, full driven sample rebinning and covariance; same agent.'))
 print('COUNTS',counts,flush=True);print('CHECKS',err,flush=True)
 for x in groups:print('GROUP',x['eps'],x['alpha'],x['means'],x['rows'][-1],flush=True)
 print('NATIVE',native,flush=True);print('DRIVEN',dr,flush=True)
if __name__=='__main__':main()
