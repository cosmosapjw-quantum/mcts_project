from thermal132 import *
from fractions import Fraction as Fr
from collections import defaultdict,Counter
def main():
 st=time.monotonic();err=defaultdict(float);count=Counter()
 def ck(k,a,b,tol=1e-9):
  v=float(np.max(np.abs(np.asarray(a,float)-np.asarray(b,float)),initial=0));err[k]=max(err[k],v);assert v<=tol,(k,v,tol)
 def rg(e,b):
  e=np.array(e,np.longdouble);p=np.exp(-np.longdouble(b)*(e-e.min()));return p/p.sum()
 def mat(e,b,r):
  p=rg(e,b);return np.array([[(1-r)*(i==j)+r*p[j] for j in range(len(e))] for i in range(len(e))],np.longdouble)
 c=read(S/'COMPUTATION132.json');assert all(sha(S/k)==h for k,h in c['files'].items())
 for z in R['input_receipts']:
  p=B/z['path'];m=B/z['manifest'];assert sha(p)==z['sha256'] and sha(m)==z['manifest_sha'] and read(m)['files'][p.relative_to(m.parent).as_posix()]==z['sha256'];count['published_inputs']+=1
 for z in read(S/'SOURCE_CROSSWALK132.json')['items']:assert sha(S/z['file'])==z['span_sha'];count['source_spans']+=1
 # Exact rational Otto control independently from Wolfram.
 q0,q1,rh,rc=map(Fr,['1/5','2/5','3/4','1/2']);x=(rc*q0+(1-rc)*rh*q1)/(rh+rc-rh*rc);y=(1-rh)*x+rh*q1;assert (x,y)==(Fr(2,7),Fr(13,35))
 p=lambda q,i:q if i else 1-q
 k=lambda q,r,i,j:(1-r)*(i==j)+r*p(q,j)
 vals=[(p(x,i)*k(q1,rh,i,j)*k(q0,rc,j,l),i-j,2*(j-i),l-j) for i,j,l in itertools.product([0,1],repeat=3)]
 av=[sum(z[0]*z[j] for z in vals) for j in range(1,4)]
 assert av==[Fr(-3,35),Fr(6,35),Fr(-3,35)] and sum(z[0] for z in vals)==1
 assert sum(z[0]*z[1]**2 for z in vals)-av[0]**2==Fr(411,1225);count['rational_otto_words']=len(vals)
 # Separate scalar probability for all cycle cases, periodic initial state from a matrix eigenproblem.
 cycles=read(S/'CYCLES132.json');raw=np.load(S/'CYCLE_PATHS132.npz')
 def loop_ledger(ops,e0,p0,states):
  x=states[:,0].astype(np.int16);j=0;e=e0;w=np.zeros(len(x));q=np.zeros((2,len(x)));lp=np.log(np.where(x,p0,1-p0))
  for kind,ee,b,r in ops:
   if kind=='W':w+=x*(ee-e);e=ee
   else:
    y=states[:,j+1].astype(np.int16);q[int(b==bc)]+=e*(y-x);lp+=np.log(np.asarray(mat([0,e],b,r),float)[x,y]);j+=1;x=y
  s=np.log(np.where(states[:,0],p0,1-p0)/np.where(x,p0,1-p0))-bh*q[0]-bc*q[1]
  ck('cycle_path_first_law',w+q.sum(0),e*x-e0*states[:,0])
  return w,q,s,lp
 for z in cycles['cases']:
  e0,ops=cycle_ops(z['kind'],z['M'],z['rh'],z['rc']);P=np.eye(2,dtype=np.longdouble)
  for kind,e,b,r in ops:
   if kind=='Q':P=P@mat([0,e],b,r)
  p0=float(P[0,1]/(P[0,1]+P[1,0]));ck('period_matrix',p0,z['p0'])
  # Independent propagation of all means using 2x2 kernels.
  p=np.array([1-p0,p0],np.longdouble);e=e0;W=Qh=Qc=0.
  for kind,ee,b,r in ops:
   if kind=='W':W+=(ee-e)*p[1];e=ee
   else:
    p1=p@mat([0,e],b,r);heat=e*(p1[1]-p[1]);p=p1
    if b==bh:Qh+=heat
    else:Qc+=heat
  ck('cycle_mean_matrix',[W,Qh,Qc,p[1]],[z['W'],z['Qh'],z['Qc'],p0])
  rv=reverse_ops(e0,ops)
  for d,op in enumerate([ops,rv]):
   a=raw[f'c{z["id"]}_d{d}'];xs=a.reshape(-1,a.shape[-1]);w,q,s,lp=loop_ledger(op,e0,p0,xs);wr,qr,sr,lpr=loop_ledger(rv if d==0 else ops,e0,p0,xs[:,::-1])
   ck('cycle_reverse_sign',np.stack([w,q[0],q[1],s])+np.stack([wr,qr[0],qr[1],sr]),0)
   ck('cycle_logratio',lp-lpr,s)
   m=z[['F','R'][d]];ck('cycle_sample_means',[w.mean(),q[0].mean(),q[1].mean(),s.mean()],[m['W']['mean'],m['Qh']['mean'],m['Qc']['mean'],m['EP']['mean']]);v=np.exp(-s);ck('cycle_sample_IFT',v.mean(),m['IFT']['mean']);ck('cycle_sample_ESS',v.sum()**2/(v@v),m['IFT']['ess'],1e-7);count['cycle_paths']+=len(xs)
  if z['M']==1:
   xs=np.array(list(itertools.product([0,1],repeat=3)));w,q,s,l=loop_ledger(ops,e0,p0,xs);p=np.exp(l);ck('enumerated_cycle',[p.sum(),p@np.exp(-s)],[1,1]);ck('enumerated_cycle_moments',p@w,z['W']);count['cycle_words']+=len(xs)
 # Independently reconstruct count distributions via destination-state recurrence on a flattened count array.
 ctx=read(S/'CONTEXTS132.json')['contexts'];work=read(S/'WORK132.json');raw=np.load(S/'WORK_PATHS132.npz');exact=np.load(S/'WORK_EXACT132.npz')
 def alt(E,r,d):
  M=len(E)-1;N=M+1;z=np.zeros((3,N*N),np.longdouble);z[:,0]=rg(E[0 if d==0 else -1],b0)
  shifts=[N,1,0]
  for t in range(M):
   k=t+1 if d==0 else M-t;K=mat(E[k],b0,r);n=np.zeros_like(z)
   # Forward counts state before transition; reverse counts state after transition.
   if d==0:
    for i,s in enumerate(shifts):
     for j in range(3):
      if s:n[j,s:]+=K[i,j]*z[i,:-s]
      else:n[j]+=K[i,j]*z[i]
   else:
    v=K.T@z
    for j,s in enumerate(shifts):
     if s:n[j,s:]=v[j,:-s]
     else:n[j]=v[j]
   z=n
  return z
 # Independent scalar law of paths from independently generated F/R arrays.
 rate=list(csv.DictReader(open(S/'RATE132.csv')));rates=defaultdict(list)
 for r in rate:rates[int(r['context']),int(r['M'])].append(r)
 for rec in work['cases']:
  i,M=rec['context'],rec['M'];z=ctx[i];A=np.array(z['A']);D=np.array(z['B']);ee=(1+.8*np.arange(M+1)/M)[:,None]*A+(1-.6*np.arange(M+1)/M)[:,None]*D
  key=f'x{i}_m{M}';v=exact[key];cnt=v[:,:3].astype(int);assert np.all(cnt.sum(1)==M);indices=cnt[:,0]*(M+1)+cnt[:,1];wa=cnt@A*.8/M;wb=cnt@D*(-.6)/M;W=wa+wb
  ck('component_values',np.stack([wa,wb],1),v[:,3:5])
  f=alt(ee,R['work_refresh'],0);r=alt(ee,R['work_refresh'],1);p=f[:,indices].sum(0);q=r[:,indices].sum(0)
  ck('independent_DP',np.stack([p,q],1),v[:,5:]);ck('independent_DP_norm',[p.sum(),q.sum()],[1,1]);count['count_support']+=len(p);count['DP_cases']+=1
  m=p@W;z0=W-m;var=p@(z0*z0);ck('cumulants',[m,var,p@(z0**3),p@(z0**4)-3*var*var],[rec['F'][k] for k in ['mean','var','k3','k4']])
  # All 201 rate points recomputed using long double and centered tilt.
  for r0 in rates[i,M]:
   t=float(r0['t']);w=np.exp(np.longdouble(t)*W);Z=p@w;mu=(p*w)@W/Z;ck('rate',[mu,t*mu-np.log(Z)],[float(r0['w']),float(r0['I'])]);count['rate_rows']+=1
  # Independent direct scalar exact paths for M1 and M4, full count support.
  if M<=4:
   acc=[defaultdict(np.longdouble),defaultdict(np.longdouble)]
   for seq in itertools.product(range(3),repeat=M+1):
    prob=rg(ee[0],b0)[seq[0]];rev=rg(ee[-1],b0)[seq[-1]]
    for j in range(M):
     K=mat(ee[j+1],b0,R['work_refresh']);prob*=K[seq[j],seq[j+1]];rev*=K[seq[j+1],seq[j]]
    k=tuple(seq[:-1].count(j) for j in range(3));acc[0][k]+=prob;acc[1][k]+=rev;count['exact_work_words']+=1
   ck('word_DP',np.array([[acc[0][tuple(z)],acc[1][tuple(z)]] for z in cnt]),v[:,5:])
  for d in [0,1]:
   arr=raw[key+f'_d{d}'];xs=arr.reshape(-1,M+1);x=xs if d==0 else xs[:,::-1];sign=1-2*d
   w1=np.zeros(len(x));w2=w1.copy();heat=w1.copy();logF=np.log(np.asarray(rg(ee[0],b0),float)[x[:,0]]);logR=np.log(np.asarray(rg(ee[-1],b0),float)[x[:,-1]])
   for j in range(M):
    aa=x[:,j];bb=x[:,j+1];w1+=.8/M*A[aa];w2-=.6/M*D[aa];heat+=ee[j+1,bb]-ee[j+1,aa]
    K=np.asarray(mat(ee[j+1],b0,R['work_refresh']),float);logF+=np.log(K[aa,bb]);logR+=np.log(K[bb,aa])
   ww=sign*(w1+w2);ck('work_sample_first_law',w1+w2+heat,ee[-1,x[:,-1]]-ee[0,x[:,0]])
   ck('work_sample_Crooks',logF-logR,b0*(w1+w2-rec['df']))
   m=rec[['sampleF','sampleR'][d]];ck('sample_mean',[ww.mean(),sign*w1.mean(),sign*w2.mean(),sign*heat.mean()],[m[k]['mean'] for k in ['W','WA','WB','Q']])
   weight=np.exp(-b0*(ww-sign*rec['df']));ck('sample_JE',weight.mean(),m['JE']['mean']);ck('sample_JE_ESS',weight.sum()**2/(weight@weight),m['JE']['ess'],1e-7);count['work_paths']+=len(xs)
 # Independent force covariance and samples from raw saved categorical state indices.
 fdt=read(S/'FDT132.json');raw=np.load(S/'FDT_SAMPLES132.npz')
 for rec in fdt['rows']:
  i,l=rec['context'],rec['lambdaA'];z=ctx[i];A=np.array(z['A']);D=np.array(z['B']);F=-np.stack([A,D],1);p=rg(l*A+D,b0);mu=p@F;v=np.einsum('i,ij,ik->jk',p,F,F)-np.outer(mu,mu)
  ck('FDT_covariance',v,rec['cov']);ck('FDT_response',b0*v,rec['response']);h=.05
  q=(rg((l+h)*A+D,b0)@F[:,0]-rg((l-h)*A+D,b0)@F[:,0])/(2*h);ck('FDT_secant',q,rec['finite_secant'])
  a,b,c=[F[raw[f'x{i}_l{int(l*2)}_d{k}'],0] for k in range(3)];sec=(c.mean(1)-a.mean(1))/(2*h);var=b0*b.var(1,ddof=1)
  ck('FDT_sample_blocks',sec-var,rec['sample_difference']['blocks']);count['FDT_samples']+=a.size+b.size+c.size
 # Native historical R100 actual prefix ledgers retained: independently verify score switch + score action-change = delta.
 p=next(B.glob('mqft_restore100_20*'))/'NATIVE100.npz';assert sha(p)==R['source_hashes'][str(p.relative_to(B))]
 q=np.load(p)
 for L in [13,15,17,19,21]:
  v=q[f'V{L}'];ck('historical_native_score_ledger',v[:,:,6]+v[:,:,7],v[:,:,8],1e-8);count['historical_prefix_rows']+=len(v)
 # Actual R100 312 protocols and archived F/R work samples: preserve previous evidence, not double-count fresh runs.
 old=stage(100,'THERMAL100.json');assert len(old['cases'])==312 and len(old['cycles'])==624
 p=next(B.glob('mqft_restore100_20*'))/'THERMAL_SAMPLES100.npz';assert sha(p)==R['source_hashes'][str(p.relative_to(B))];x=np.load(p)
 assert x['indices'].shape==(312,2,4096,3)
 count['prior_work_paths_authenticated']=x['indices'].shape[0]*x['indices'].shape[1]*x['indices'].shape[2]
 assert stage(122,'THERMAL_SOURCE_AUDIT122.json')['result']['physical_metrology_found']==False
 out=dict(status='PASS_SCOPED_SAME_AGENT_AUDIT',counts=dict(count),checks=dict(err),inputs={k:sha(S/k) for k in ['REGISTRATION.json','COMPUTATION132.json','CYCLES132.json','WORK132.json','FDT132.json','HISTORICAL132.json']},scope='Exact rational, independent matrix and flattened DP, full raw path/force readback, historical ledger check. Same agent; no native physical calibration.')
 dump(S/'AUDIT132.json',out);print('AUDIT',json.dumps(out),flush=True)
if __name__=='__main__':main()
