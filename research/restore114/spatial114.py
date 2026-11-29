from common114 import *
import gzip
from math import comb
from collections import Counter
R=read(S/'REGISTRATION.json');R87=B/'mqft_restore87_20261128'
def h2(p):
 p=np.clip(p,0,1);return -xlogy(p,p)-xlogy(1-p,1-p)
def raw(r):
 f=B/r['path'];assert sha(f)==r['sha256'] and f.stat().st_size==r['bytes']
 with gzip.open(f,'rt') as z:hd,row,end=map(json.loads,z)
 t=row['trace'];L=r['L'];n=L*L;b=np.asarray(t['root']['board']);leg=np.flatnonzero(b==0)
 es=sorted(t['replicas'][0]['events'],key=lambda e:e['root_selection']['clock']);assert len(es)==64 and end['backups']==64
 a=np.array([e['actions'][0] for e in es]);P=np.zeros((64,n));err=0.
 for i,e in enumerate(es):
  l=e['root_selection']['law'];ac=np.asarray(l['actions']);p=np.asarray(l['p']);s=np.asarray(l['scores']);assert set(ac)==set(leg) and l['t']==i and l['logit_h']==0 and ac[l['picked']]==a[i] and all(l['active'])
  beta=l['beta_p'];assert beta==(0.,10/3,8.,16.,math.log(n))[r['beta_index']]
  q=soft(beta*s);err=max(err,float(abs(q-p).max()));P[i,ac]=p
 assert err<1e-10 and np.max(abs(P[32:36]-P[32]))<1e-12
 return r,P[32],P.mean(0),np.bincount(a,minlength=n)/64,err
def edges(L):
 e=np.array([(y*L+x,y*L+x+1) for y in range(L) for x in range(L-1)]+[(y*L+x,(y+1)*L+x) for y in range(L-1) for x in range(L)],int)
 e0=np.array([x%2 for y in range(L) for x in range(L-1)]+[2+y%2 for y in range(L-1) for x in range(L)])
 h=L//2;far=np.array([(y*L+x,y*L+x+h) for y in range(L) for x in range(h)],int)
 assert all(len(set(e[e0==i].ravel()))==2*sum(e0==i) for i in range(4)) and len(set(far.ravel()))==2*len(far)
 return e,e0,far
def cuts(L):
 y,x=np.indices((L,L));q=[]
 for w in range(1,L//2+1):q.append((f'strip_{w}',x<w))
 for w,h in [(2,6),(3,4),(3,5),(4,4),(2,2),(L//2,L//2)]:
  q.append((f'rect_{w}x{h}',(x>=1)&(x<1+w)&(y>=1)&(y<1+h)))
 return [(s,m.ravel()) for s,m in q]
def pair(r,e,phi,err):
 a,b=r[e[:,0]],r[e[:,1]];amp=np.stack([np.sqrt((1-a)*(1-b)),np.sqrt((1-a)*b),np.sqrt(a*(1-b)),np.sqrt(a*b)*np.exp(1j*phi)],1).astype(complex)
 rho=amp[:,:,None]*amp[:,None,:].conj();diag=np.stack([(1-a)*(1-b),(1-a)*b,a*(1-b),a*b],1)
 ck(err,'pair_diag',rho.diagonal(axis1=1,axis2=2).real,diag);ck(err,'pair_trace',np.trace(rho,axis1=1,axis2=2),1)
 ck(err,'pair_hermitian',rho,rho.conj().transpose(0,2,1));assert np.linalg.eigvalsh(rho).min()>-1e-12
 A=amp.reshape(-1,2,2);d=4*a*(1-a)*b*(1-b)*np.sin(phi/2)**2;lam=(1-np.sqrt(np.maximum(0,1-4*d)))/2
 # Use determinant alternative numerically stable small eigenvalue.
 lam=np.divide(2*d,1+np.sqrt(np.maximum(0,1-4*d)));ss=np.linalg.svd(A,compute_uv=False)**2
 ck(err,'pair_schmidt',ss[:,1],lam)
 PT=rho.reshape(-1,2,2,2,2).transpose(0,1,4,3,2).reshape(-1,4,4);eig=np.linalg.eigvalsh(PT);neg=np.maximum(0,-eig).sum(1)
 ck(err,'pair_negativity',neg,np.sqrt(d));de=np.zeros_like(rho);de[:,np.arange(4),np.arange(4)]=diag;assert np.linalg.eigvalsh(de).min()>=0
 # Probe O=i|00><11|-i|11><00|, sign fixed by matrix product.
 O=np.zeros((4,4),complex);O[0,3]=-1j;O[3,0]=1j
 probe=np.einsum('nij,ji->n',rho,O).real
 ck(err,'probe',probe,2*np.sqrt(diag[:,0]*diag[:,3])*np.sin(phi))
 return h2(lam),lam,neg,probe
def entropy_spectrum(lam,k=64):
 vals=np.array([1.])
 for x in lam:
  vals=np.sort(np.r_[vals*(1-x),vals*x])[-k:]
 return vals[::-1].tolist()
def model(L,p,X,phi,err,save_spectrum=False):
 n=int((p>0).sum());r=-np.expm1(-n*p);E,j,F=edges(L)
 se,le,ne,pe=pair(r,E,phi,err);sf,lf,nf,pf=pair(r,F,phi,err)
 rows=[];spect=[]
 for name,A in cuts(L):
  c=A[E[:,0]]^A[E[:,1]];f=A[F[:,0]]^A[F[:,1]];P=float(p[A].sum());P=min(1.,max(0.,P))
  b=np.array([comb(4,k)*P**k*(1-P)**(4-k) for k in range(5)])
  ck(err,'binomial_norm',b.sum(),1)
  if H(b)>math.log(5)+1e-10:raise ValueError('occupation entropy bound')
  # Average over four separately prepared pure local states; no mixing entropy.
  loc=np.array([se[c&(j==i)].sum() for i in range(4)])
  ck(err,'local_weighted_cut',loc.mean(),se[c].sum()/4);assert loc.mean()<=c.sum()*math.log(2)/4+1e-10
  vol=int(A.sum());v=float(sf[f].sum());assert v<=min(vol,L*L-vol)*math.log(2)+1e-10
  rows.append(dict(cut=name,volume=vol,area=int(c.sum()),prob=P,occupancy_pure=float(H(b)),local=float(loc.mean()),far=v,native_visit_H=float(H(X)),native_p_H=float(H(p)),local_crossings=int(c.sum()),far_crossings=int(f.sum()),local_neg_max=float(ne[c].max()) if c.any() else 0.,far_neg_max=float(nf[f].max()) if f.any() else 0.,phase_probe_mean=float(np.mean(pe[c])) if c.any() else 0.))
  if save_spectrum and name==f'strip_{L//2}':
   k=(L//2-1)%2;lc=le[c&(j==k)];fc=lf[f]
   for typ,x in [('local_crossing_matching',lc),('far',fc)]:
    spect.append(dict(kind=typ,cut=name,lambda_small=x.tolist(),rank_log2=int(sum(x>1e-14)),S=float(h2(x).sum()),top64=entropy_spectrum(x)))
 return rows,spect
def controls(err):
 # Independent explicit dense 6-site pure states with 3 disjoint complex phase gates.
 r=np.array([.19,.43,.73,.25,.91,.52]);e=np.array([[0,1],[2,3],[4,5]])
 s,lam,neg,probe=pair(r,e,np.pi/2,err);v=np.array([1.],complex)
 for p in r:v=np.kron(v,[np.sqrt(1-p),np.sqrt(p)])
 bits=np.array([[(a>>(5-i))&1 for i in range(6)] for a in range(64)]);v*=np.exp(1j*np.pi/2*sum(bits[:,a]*bits[:,b] for a,b in e))
 n=0
 for mask in range(1,63):
  A=[i for i in range(6) if mask>>i&1];B0=[i for i in range(6) if i not in A];mat=v.reshape([2]*6).transpose(A+B0).reshape(2**len(A),-1);spec=np.linalg.svd(mat,compute_uv=False)**2
  ck(err,'dense_entropy',H(spec),sum(s[i] for i,(a,b) in enumerate(e) if (a in A)!=(b in A)));n+=1
 # Four-mode boson Fock state with independent enumeration, all spatial partitions.
 import itertools
 p=np.array([.1,.2,.3,.4]);phi=np.array([0.,.2,.5,.8]);q=np.zeros((5,5,5,5),complex)
 for a in itertools.product(range(5),repeat=4):
  if sum(a)!=4:continue
  k=math.factorial(4)*math.prod(p[i]**a[i]/math.factorial(a[i]) for i in range(4));q[a]=math.sqrt(k)*np.exp(1j*np.dot(phi,a))
 ck(err,'fock_norm',np.sum(abs(q)**2),1);m=0
 for mask in range(1,15):
  A=[i for i in range(4) if mask>>i&1];B0=[i for i in range(4) if i not in A];v=q.transpose(A+B0).reshape(5**len(A),-1);lam=np.linalg.svd(v,compute_uv=False)**2;pa=p[A].sum();b=np.array([comb(4,k)*pa**k*(1-pa)**(4-k) for k in range(5)])
  ck(err,'fock_spectrum',np.sort(lam)[-5:],np.sort(b));ck(err,'fock_entropy',H(lam),H(b));m+=1
 return dict(dense_qubit_cuts=n,dense_fock_cuts=m)
def fermion(err):
 # Independent reference: L rows of decoupled open even chains with a defined dimensionless Hamiltonian.
 out=[]
 for L in [16,24,32,48,64,96,128]:
  for delta in [0.,.6]:
   H0=np.zeros((L,L));v=-1-delta*(-1.)**np.arange(L-1);H0[np.arange(L-1),np.arange(1,L)]=v;H0+=H0.T
   eig,U=np.linalg.eigh(H0);V=U[:,:L//2];C=V@V.T;ck(err,'fermi_projector',C@C,C);ck(err,'fermi_trace',np.trace(C),L//2)
   vals=[]
   for w in range(2,L//2+1,2):
    z=np.linalg.eigvalsh(C[:w,:w]);zz=np.linalg.svd(V[:w],compute_uv=False)**2;ck(err,'fermi_spectrum',z,np.sort(zz));assert z.min()>-1e-10 and z.max()<1+1e-10
    vals.append(dict(w=w,entropy=float(h2(z).sum()),stack_entropy=float(L*h2(z).sum()),spectrum=z.tolist() if w==L//2 else None))
   out.append(dict(L=L,delta=delta,gap=float(eig[L//2]-eig[L//2-1]),values=vals))
 return out
def main():
 t=time.monotonic();err={};out=[];spect=[];rawmap={};src=R['source_hashes'];inputs={}
 with cf.ProcessPoolExecutor(max_workers=8) as pool:
  for r,p,A,X,e in pool.map(raw,R['rows'],chunksize=8):
   L=r['L'];rawmap[r['path']]=r['sha256'];err['native_softmax']=max(err.get('native_softmax',0.),e)
   if L not in inputs:
    with np.load(R87/f'OBS_L{L}.npz') as z:inputs[L]={k:z[k] for k in ['meta','A','X']}
   z=inputs[L];key=[2,r['core'],r['arm'],r['beta_index'],r['rep'],64,64];i=np.flatnonzero(np.all(z['meta']==key,1));assert len(i)==1
   ck(err,'native_A',A,z['A'][i[0]]);ck(err,'native_X',X,z['X'][i[0]])
   for phi in [np.pi/2,np.pi]:
    rows,sp=model(L,p,X,phi,err,save_spectrum=r['core']==r['arm']==r['rep']==0 and r['beta_index'] in [0,3])
    out.append(dict(L=L,core=r['core'],arm=r['arm'],beta_index=r['beta_index'],rep=r['rep'],phi=float(phi),raw_path=r['path'],rows=rows))
    for v in sp:spect.append(dict(L=L,beta_index=r['beta_index'],phi=float(phi),**v))
   if len(rawmap)%160==0:print('SPATIAL',len(rawmap),flush=True)
 # Uniform all-legal controlled reference independent of actual native size sweep.
 uniform=[]
 for L in [8,12,16,24,32,48]:
  p=np.full(L*L,1/(L*L));rows,sp=model(L,p,p,np.pi/2,err,True);r0=-math.expm1(-1.);lam=(1-math.sqrt(1-16*r0*r0*(1-r0)**2*.5))/2;s=float(h2(lam))
  for q in rows:
   ck(err,'uniform_area',q['local'],s*q['area']/4)
   if q['cut'].startswith('strip'):ck(err,'uniform_volume',q['far'],s*q['volume'])
  uniform.append(dict(L=L,pair_entropy=s,rows=rows,spectrum=sp))
 # Same diagonal but real product zero entanglement and phase-sensitive probe contrast.
 r=np.linspace(.05,.95,9);e=np.array([[0,1],[2,3],[4,5],[6,7]])
 a,b,c,d=pair(r,e,0.,err);ck(err,'ungated_entropy',a,0);ck(err,'ungated_probe',d,0)
 ctrl=controls(err);fer=fermion(err)
 dump(S/'SPATIAL114.json',dict(status='PASS_SCOPED',states=out,uniform=uniform,spectra=spect,fermion_reference=fer,checks=err,controls=ctrl,raw_receipts=rawmap,source_hashes=src,scope='Native h32 selector p from actual B64 traces; pure boson multinomial lift and separate Poissonized spatial qubit preparations, explicit coherent phase control not native quantum observation. Entropy average across pure local matching preparations, not mixed state.',seconds=time.monotonic()-t))
 print('DONE',len(out),sum(len(x['rows']) for x in out),ctrl,err,flush=True)
if __name__=='__main__':main()
