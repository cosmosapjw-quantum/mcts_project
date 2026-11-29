from common109 import *
from itertools import product
import gzip
E={}
def ent(p):
 p=np.maximum(np.asarray(p).real,0.);return float(-np.sum(xlogy(p,p)))
def vn(a):
 v=np.linalg.eigvalsh(a);assert v.min()>-1e-10;return ent(v)
def maskset(m,n):return [i for i in range(n) if m&(1<<i)]
def red(a,K,n):
 rest=[i for i in range(n) if i not in K];p=list(K)+rest;d=2**len(K);e=2**len(rest)
 return np.trace(a.reshape([2]*(2*n)).transpose(p+[i+n for i in p]).reshape(d,e,d,e),axis1=1,axis2=3)
def direct(a,K,n):
 r=[i for i in range(n) if i not in K];idx=np.empty((2**len(K),2**len(r)),int)
 for i,j in product(range(idx.shape[0]),range(idx.shape[1])):
  bits=[0]*n
  for k,l in enumerate(K):bits[l]=(i>>(len(K)-1-k))&1
  for k,l in enumerate(r):bits[l]=(j>>(len(r)-1-k))&1
  idx[i,j]=sum(v<<(n-1-k) for k,v in enumerate(bits))
 return sum(a[np.ix_(v,v)] for v in idx.T)
def dephase(a,part,n):
 mask=sum(1<<(n-1-k) for k in part);i=np.arange(len(a));return a*((((i[:,None]^i[None,:])&mask)==0))
def classical_conditional(p,ka,kb,kc,n):
 a=2**len(ka);b=2**len(kb);c=2**len(kc);q=p.reshape([2]*n).transpose(ka+kb+kc).reshape(a,b,c);res=0.
 for j in range(b):
  m=q[:,j,:];w=m.sum()
  if w>1e-15:
   m=m/w;res+=w*(ent(m.sum(0))+ent(m.sum(1))-ent(m.ravel()))
 return res
def one(arg):
 rho,old=arg;E.clear();n=old['depth']+1;xi=old['xi'];dim=2**n;full=dim-1
 bits=np.arange(dim)//2;diff=np.array([[int(i^j).bit_count() for j in bits] for i in bits]);a=rho*xi**diff
 ck(E,'trace',np.trace(a),1);ck(E,'hermitian',a,a.conj().T)
 R={};S0={};H0={};C0={}
 for q in old['subsets']:
  m=q['mask'];ks=maskset(m,n);v=red(a,ks,n);ck(E,'partial_trace',v,direct(a,ks,n));R[m]=v;S0[m]=vn(v);H0[m]=ent(v.diagonal());C0[m]=H0[m]-S0[m]
  ck(E,'R97_entropy',S0[m],q['S']);ck(E,'R97_diag_entropy',H0[m],q['Hdiag']);assert C0[m]>-1e-9
 cuts=[];trip=[]
 for q in old['cuts']:
  x,y=q['mask'],q['other'];iq=S0[x]+S0[y]-S0[full];iz=H0[x]+H0[y]-H0[full];gap=iq-iz
  ck(E,'R97_QMI',iq,q['MI']);ck(E,'MI_coherence_budget',gap,C0[full]-C0[x]-C0[y]);assert iz>=-1e-9 and gap>=-1e-9
  cuts.append([x,y,iq,iz,gap,C0[full],C0[x]+C0[y],old['success']*gap,q['N']])
 j=0
 # Reuse each conditioning marginal's dephased entropies across its endpoint partitions.
 store={}
 for x,y,z in product(range(1,dim),repeat=3):
  if x>=z or (x&y or x&z or y&z) or x|y|z!=full:continue
  kx,ky,kz=[maskset(v,n) for v in (x,y,z)];iq=S0[x|y]+S0[y|z]-S0[y]-S0[full];iz=H0[x|y]+H0[y|z]-H0[y]-H0[full]
  ck(E,'R97_CMI',iq,old['conditional_MI'][j]);ck(E,'classical_CMI_direct',iz,classical_conditional(a.diagonal().real,kx,ky,kz,n));j+=1
  if y not in store:
   ab=dephase(a,ky,n);e0={m:vn(red(ab,maskset(m,n),n)) for m in R if m&y==y};store[y]=(ab,e0)
  ab,eb=store[y];ib=eb[x|y]+eb[y|z]-eb[y]-eb[full];d=ib-iq;loss=ib-iz
  c={m:eb[m]-S0[m] for m in [x|y,y|z,y,full]};bound=c[full]-c[y]
  ck(E,'conditioning_coherence_budget',d,c[x|y]+c[y|z]-c[y]-c[full]);ck(E,'complete_CMI_budget',iq-iz,C0[full]-C0[x|y]-C0[y|z]+C0[y])
  assert min(iq,ib,iz,bound,loss)>-1e-9 and abs(d)<=bound+1e-9
  # Independent block-conditioned quantum MI on the actual B-dephased state.
  rr=red(ab,ky+kx+kz,n);nb,na,nc=2**len(ky),2**len(kx),2**len(kz);u=rr.reshape(nb,na*nc,nb,na*nc);iv=0.
  for t in range(nb):
   v=u[t,:,t,:];p=np.trace(v).real
   if p>1e-15:
    v=v/p;iv+=p*(vn(red(v,list(range(len(kx))),len(kx)+len(kz)))+vn(red(v,list(range(len(kx),len(kx)+len(kz))),len(kx)+len(kz)))-vn(v))
  ck(E,'conditioning_block_CMI',iv,ib)
  trip.append([x,y,z,iq,ib,iz,d,loss,bound,old['success']*d,old['success']*loss])
 assert j==len(old['conditional_MI'])
 return cuts,trip,dict(E)
def controls(err):
 v=np.zeros(8);v[[0,7]]=1/np.sqrt(2);ghz=np.outer(v,v)
 v0=np.zeros(8);v0[[0,2]]=1/np.sqrt(2);v1=np.zeros(8);v1[[5,7]]=[1/np.sqrt(2),-1/np.sqrt(2)]
 cl=(np.outer(v0,v0)+np.outer(v1,v1))/2
 def cmi(a):return vn(red(a,[0,1],3))+vn(red(a,[1,2],3))-vn(red(a,[1],3))-vn(a)
 out=[]
 for a,tar in [(ghz,[np.log(2),0,0]),(cl,[0,np.log(2),np.log(2)])]:
  q=[cmi(a),cmi(dephase(a,[1],3)),cmi(np.diag(a.diagonal()))];ck(err,'exact_controls',q,tar);out.append(q)
 return dict(labels=['GHZ','classically_correlated_endpoints_orthogonal_X_condition'],CMI_before_B_only_full_Z=out)
def main():
 t=time.monotonic();src={};err={};p=pin(95,'JOINT95.npz',src);a=read(pin(95,'ENTANGLE95.json',src));p0=pin(97,'ENTROPY97.json.gz',src);q=read(pin(97,'ENTROPY97.json',src));assert sha(p0)==q['raw_gzip_sha']
 with gzip.open(p0,'rt') as f:old=__import__('json').load(f)
 with np.load(p) as z:D={k:z[k] for k in z.files}
 ix={(int(g),int(c),pr,mo):i for i,(g,c,pr,mo) in enumerate(D['meta'])};assert len(ix)==576 and len(old)==5760
 raw=read(B/'mqft_restore97_20261128'/'RUN_MANIFEST97.json')['prior_raw_receipts'];assert len(raw)==4184
 with cf.ThreadPoolExecutor(max_workers=8) as pool:assert dict(pool.map(rehash,raw.items()))==raw
 args=[]
 for r in old:
  k=tuple(r[v] for v in ['family','core','protocol','mode']);args.append((D[f'J{r["depth"]}'][ix[k]],r))
 rows=[];cuts=[];trips=[];cm=[];tm=[]
 for i,(c,t0,e) in enumerate(map(one,args)):
  for k,v in e.items():err[k]=max(err.get(k,0.),v)
  cuts.extend(c);trips.extend(t0);cm.extend([i]*len(c));tm.extend([i]*len(t0))
  if (i+1)%1440==0:print('STATE',i+1,flush=True)
 C=np.array(cuts);T=np.array(trips);CM=np.array(cm);TM=np.array(tm);assert C.shape==(19008,9) and T.shape==(36288,11)
 meta=np.array([[r['family'],r['core'],r['depth'],r['xi'],r['success']] for r in old]);groups=[]
 for pr in ['native_repeat','pair_diagnostic']:
  for mo in sorted(set(r['mode'] for r in old)):
   for d in [1,2,3]:
    for xi in [0.,.5,1.]:
     s=np.array([r['protocol']==pr and r['mode']==mo and r['depth']==d and r['xi']==xi for r in old]);assert s.sum()==72
     c=C[s[CM]];tt=T[s[TM]]
     gg=dict(protocol=pr,mode=mo,depth=d,xi=xi,states=int(s.sum()),cuts=len(c),triples=len(tt),cut_mean=c.mean(0).tolist(),cut_gap_positive=int((c[:,4]>1e-10).sum()))
     if len(tt):gg.update(triple_mean=tt.mean(0).tolist(),increase=int((tt[:,6]>1e-10).sum()),decrease=int((tt[:,6]<-1e-10).sum()),zero=int((abs(tt[:,6])<=1e-10).sum()),full_Z_increase=int((tt[:,5]>tt[:,3]+1e-10).sum()),full_Z_decrease=int((tt[:,5]<tt[:,3]-1e-10).sum()),max_abs=float(abs(tt[:,6]).max()))
     groups.append(gg)
 np.savez_compressed(S/'BRIDGE109.npz',state_meta=meta,cut_state=CM,cut=C,triple_state=TM,triple=T)
 ctrl=controls(err)
 summary=dict(states=len(old),cuts=len(C),triples=len(T),cut_positive=int((C[:,4]>1e-10).sum()),conditioning_increase=int((T[:,6]>1e-10).sum()),conditioning_decrease=int((T[:,6]<-1e-10).sum()),conditioning_zero=int((abs(T[:,6])<=1e-10).sum()),full_Z_increase=int((T[:,5]>T[:,3]+1e-10).sum()),full_Z_decrease=int((T[:,5]<T[:,3]-1e-10).sum()),largest_increase=float(T[:,6].max()),largest_decrease=float(T[:,6].min()),max_endpoint_loss=float(T[:,7].max()),max_MI_loss=float(C[:,4].max()))
 dump(S/'BRIDGE109.json',dict(status='PASS_SCOPED',summary=summary,groups=groups,controls=ctrl,checks=err,raw_receipts=raw,source_hashes=src,array_sha=sha(S/'BRIDGE109.npz'),fields=dict(cut=['A','B','IQ','IZ','MI_loss','C_full','C_local_sum','success_weighted_loss','negativity'],triple=['A','B','C','IQ','IB','IZ','B_only_delta','endpoint_loss','absolute_B_change_bound','success_weighted_B_delta','success_weighted_endpoint_loss']),state_keys=[{k:r[k] for k in ['family','core','protocol','mode','depth','xi','success']} for r in old],elapsed_s=time.monotonic()-t,scope='Declared R95/R97 finite states and fixed computational product basis; correlated coherence and conditioning dephasing, not native physical record identification.'))
 print('BRIDGE',summary,err,flush=True)
 for x in groups:
  if x['mode']=='plus81' and x['depth']==3 and x['xi']==1.:print('PLUS',x,flush=True)
if __name__=='__main__':main()
