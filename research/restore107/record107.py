from common107 import *
from itertools import combinations,product
from scipy.linalg import svdvals
from scipy.special import xlogy
DELTA=[.1,.5,.9];E={}
FIELDS=['H_pointer','p0','QMI','chi','conditional_total_correlation','conditional_product_TD','coherence_TD','max_local_Bayes_error','min_equal_prior_TD','SBS_lower','SBS_candidate_upper','all_correct','consensus_wrong','product_all_correct','Z_all_correct','joint_readout_MI','weighted_all_correct','weighted_SBS_lower','weighted_chi','weighted_candidate_upper']
def adj(a):return a.conj().T
def red(a,keep,n):
 rest=[i for i in range(n) if i not in keep];p=list(keep)+rest;d=2**len(keep);e=2**len(rest)
 return np.trace(a.reshape([2]*(2*n)).transpose(p+[i+n for i in p]).reshape(d,e,d,e),axis1=1,axis2=3)
def vn(a):
 v=np.linalg.eigvalsh((a+adj(a))/2);assert v.min()>-1e-9
 return float(H(np.maximum(v,0)))
def td(a,b):return float(.5*np.abs(np.linalg.eigvalsh((a-b+adj(a-b))/2)).sum())
def MI(j):return float(H(j.sum(0))+H(j.sum(1))-H(j.ravel()))
def kron(xs):
 a=np.ones((1,1),complex)
 for x in xs:a=np.kron(a,x)
 return a
def measure(a,fs,s,old):
 k=len(fs);d=2**k;u=a.reshape(2,d,2,d);B=np.stack([u[i,:,i,:] for i in range(2)]);p=np.trace(B,axis1=1,axis2=2).real;ck(E,'pointer_prob',p.sum(),1)
 p=np.maximum(p,0);p/=p.sum();hp=float(H(p));deph=np.zeros_like(a);deph[:d,:d]=B[0];deph[d:,d:]=B[1]
 coherence=td(a,deph);z=np.diag(np.r_[np.ones(d),-np.ones(d)]);ck(E,'dephase_phaseflip',coherence,.5*td(a,z@a@z))
 chi=vn(B.sum(0))-sum(p[i]*vn(B[i]/p[i]) for i in range(2) if p[i]>1e-15);qmi=vn(red(a,[0],k+1))+vn(B.sum(0))-vn(a)
 # Unnormalized blocks used for exact prior-weighted Bayes error. Rank-one projectors for explicit SBS candidate.
 local=[];basis=[];err=[];sep=[];correct=[];corr=0.;prodtd=0.
 for j in range(k):
  U=np.stack([red(v,[j],k) for v in B]);local.append(U);v=U[0]-U[1];ev,w=np.linalg.eigh(v);er0=max(0.,float((1-abs(ev).sum())/2));err.append(er0);ck(E,'Helstrom_SVD',abs(ev).sum(),svdvals(v).sum())
  basis.append(w[:,::-1]);pp=np.array([np.trace(U[i]@np.outer(w[:,1-i],w[:,1-i].conj())).real for i in range(2)]);correct.append(pp)
  if p.min()>1e-15:sep.append(td(U[0]/p[0],U[1]/p[1]))
 for i in range(2):
  if p[i]<=1e-15:continue
  v=B[i]/p[i];sub=[u0[i]/p[i] for u0 in local];corr+=p[i]*(sum(vn(t) for t in sub)-vn(v));prodtd+=p[i]*td(v,kron(sub))
 U=kron(basis);Y=np.stack([np.diag(adj(U)@v@U).real for v in B]);ck(E,'joint_readout_mass',Y.sum(),1);assert Y.min()>-1e-9;Y=np.maximum(Y,0)
 allgood=float(Y[0,0]+Y[1,-1]);allbad=float(Y[1,0]+Y[0,-1]);prod=float(sum(p[i]*np.prod([x[i]/p[i] for x in correct]) for i in range(2) if p[i]>1e-15));zgood=float(B[0,0,0].real+B[1,-1,-1].real)
 # Joint diagonalization in product measurement basis and conditional marginal checks.
 bits=np.array(list(product(range(2),repeat=k)))
 for j in range(k):
  for i in range(2):ck(E,'readout_marginal',Y[i,bits[:,j]==i].sum(),correct[j][i])
 cand=np.zeros_like(a)
 for i in range(2):
  psi=np.array([1.+0j])
  for v in basis:psi=np.kron(psi,v[:,i])
  cand[i*d:(i+1)*d,i*d:(i+1)*d]=p[i]*np.outer(psi,psi.conj())
 lo=max(coherence,max(err));hi=td(a,cand);assert lo<=hi+1e-9 and hi<=1+1e-9
 ck(E,'SBS_candidate_SVD',hi,.5*svdvals(a-cand).sum())
 ck(E,'R96_chi',chi,old['chi']);ck(E,'R96_QMI',qmi,old['QMI'])
 if old['conditional_product_TD'] is not None:ck(E,'R96_conditional_product',prodtd,old['conditional_product_TD'])
 assert -1e-9<=allgood<=1+1e-9 and corr>=-1e-8 and allgood<=min(sum(x) for x in correct)+1e-9
 return [hp,float(p[0]),qmi,chi,float(corr),float(prodtd),coherence,max(err),min(sep) if sep else -1.,lo,hi,allgood,allbad,prod,zgood,MI(Y),s*allgood,s*lo,s*chi,s*hi]
def one(arg):
 g,c,prot,mode,d,xi,s,J,old=arg;E.clear();n=d+1;bits=np.array(list(product(range(2),repeat=d)));dist=np.sum(bits[:,None,:]!=bits[None,:,:],-1);Jx=J*np.kron(xi**dist,np.ones((2,2)));ck(E,'state_trace',np.trace(Jx),1)
 rows=[]
 for pp in old['pointers']:
  ptr=0 if pp['pointer']=='first_record' else d
  for f in pp['fragments']:
   fs=f['fragment'];a=red(Jx,[ptr]+fs,n);r=measure(a,fs,s,f)
   rows.append(dict(pointer=pp['pointer'],fragment=fs,values=r,prior_accessible_lower=f['lower'],prior_accessible_upper=f['upper'],prior_packing=pp['packing']))
 return dict(family=g,core=c,protocol=prot,mode=mode,depth=d,xi=xi,success=s,fragments=rows),dict(E)
def controls(e):
 # Same local readable record, very different global coherence. GHZ vs dephased broadcast.
 v=np.zeros(8,complex);v[[0,7]]=1/np.sqrt(2);a=np.outer(v,v.conj());b=np.diag(np.diag(a))
 c=[]
 for x in [a,b]:
  d=td(x,b);ck(e,'GHZ_coherence',d,.5 if x is a else 0);j=x.diagonal().real.reshape(2,2,2);ck(e,'GHZ_readout',j[0,0,0]+j[1,1,1],1);c.append(d)
 # Conditional XOR noise in three records with two pointer outcomes, local copy is perfect yet noise not independent.
 p=np.zeros((2,4,4,4))
 for x,a,b in product(range(2),repeat=3):p[x,2*x+a,2*x+b,2*x+(a^b)]=1/8
 t=0.;pairmax=0.
 for x in range(2):
  z=2*p[x];h=float(H(z.ravel()));hh=[float(H(z.sum(tuple(i for i in range(3) if i!=j)))) for j in range(3)];t+=.5*(sum(hh)-h)
  for i,j in combinations(range(3),2):
   v=z.sum(tuple(k for k in range(3) if k not in (i,j)));pairmax=max(pairmax,abs(hh[i]+hh[j]-float(H(v.ravel()))))
 ck(e,'XOR_pair_MI',pairmax,0);ck(e,'XOR_total_correlation',t,np.log(2))
 return dict(GHZ_SBS_distance=c,conditional_XOR_pair_MI=pairmax,conditional_XOR_total_correlation=t)
def main():
 t=time.monotonic();src={};err={};old=read(pin(96,'DARWIN96.json',src));a=read(pin(95,'ENTANGLE95.json',src));p=pin(95,'JOINT95.npz',src);assert sha(p)==a['joint_sha']
 for n,f in [(96,'SUMMARY96.json'),(97,'SUMMARY97.json'),(101,'QUANTUM101.json'),(94,'RECORD94.json')]:pin(n,f,src)
 raw=read(B/'mqft_restore96_20261128'/'RUN_MANIFEST96.json')['prior_raw_receipts'];assert len(raw)==4104
 with cf.ThreadPoolExecutor(max_workers=6) as pool:assert dict(pool.map(rehash,raw.items()))==raw
 with np.load(p) as z:D={k:z[k] for k in z.files}
 ix={(int(g),int(c),pr,mo):i for i,(g,c,pr,mo) in enumerate(D['meta'])}
 args=[]
 for r,o in zip(a['rows'],old['rows']):
  k=tuple(r[v] for v in ['family','core','protocol','mode']);assert k==tuple(o[v] for v in ['family','core','protocol','mode']) and r['depth']==o['depth'] and r['xi']==o['xi']
  args.append((*k,r['depth'],r['xi'],r['success'],D['J'+str(r['depth'])][ix[k]],o))
 rows=[]
 with cf.ProcessPoolExecutor(max_workers=10) as pool:
  for r,e in pool.map(one,args,chunksize=8):
   rows.append(r)
   for k,v in e.items():err[k]=max(err.get(k,0.),v)
   if len(rows)%1728==0:print('RECORD',len(rows),flush=True)
 count=sum(len(x['fragments']) for x in rows);assert len(rows)==5184 and count==25920
 dump(S/'RECORD107.json',dict(status='PASS_SCOPED',states=len(rows),fragment_cases=count,fields=FIELDS,rows=rows,checks=err,controls=controls(err),raw_receipts=raw,source_hashes=src,elapsed_s=time.monotonic()-t,scope='Fixed pointer-basis finite declared joint states, SBS bounds and constructed product readout, not physical native SBS.'))
 print('RECORD DONE',count,err,flush=True)
if __name__=='__main__':main()
