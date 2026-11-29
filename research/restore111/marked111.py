from common111 import *
from scipy.special import xlogy
MODELS=['C','M','D'];DIM=[576,6912,20736];ALPHA=8.;K=84;BETA=10/3
def load(p):
 with np.load(p) as z:return {k:z[k] for k in z.files}
def state(P):
 return [np.zeros(P.shape,np.int32)]+[np.zeros(P.shape,np.float64) for _ in range(3)]
def indices(A):
 return np.broadcast_to(np.arange(len(A))[:,None],A.shape)
def update(s,A,Z,D):
 n,w,s2,d=s;i=indices(A)
 for arr,val in zip(s,[np.ones_like(A),Z,Z*Z,np.minimum(D,4)]):np.add.at(arr,(i,A),val)
def root_law(s,P,h):
 n,w,s2,d=s;nf=n.astype(np.float32)
 Q=np.divide(w.astype(np.float32),nf,out=np.zeros(n.shape,np.float32),where=n>0)
 score=Q+np.float32(1.4)*P.astype(np.float32)*np.sqrt(np.float32(h))/(np.float32(1)+nf)
 z=score.astype(float)*BETA;z=np.where(P>0,z,-np.inf);z-=z.max(1,keepdims=True)
 p=np.exp(z);p/=p.sum(1,keepdims=True)
 return p,score.astype(float)
def sector_mask(P,src):
 z=np.zeros(P.shape,bool);z[np.arange(len(P))[:,None],src]=True;return z
def encode(Z,D):
 m=np.clip(np.rint((Z+1)*10).astype(int),0,20);return 4*m+np.minimum(D,4)-1
def decode(k):
 return (k//4-10)/10.,k%4+1
def features(s,P,srcmask,h,A):
 n,w,s2,d=s;i=indices(A);nn=n[i,A];q=np.divide(w[i,A],nn,out=np.zeros(A.shape,float),where=nn>0);v=np.divide(s2[i,A],nn,out=np.zeros(A.shape,float),where=nn>0)-q*q
 dep=np.divide(d[i,A],nn,out=np.zeros(A.shape,float),where=nn>0)
 c=(nn>=1).astype(int)+(nn>=2)+(nn>=4)
 p0=P[i,A]*np.count_nonzero(P,axis=1)[:,None];p=(p0>=.5).astype(int)+(p0>=2)
 r=np.zeros(A.shape,int)
 for k in range(1,4):r[:,k]=np.minimum(2,np.sum(A[:,:k]==A[:,k,None],axis=1))
 C=((((min(h//16,7)*2+srcmask[i,A].astype(int))*4+c)*3+p)*3+r)
 M=(C*4+np.digitize(q,[-.5,0,.5]))*3+np.digitize(v,[.05,.25])
 D=M*3+np.digitize(dep,[1.25,2.25])
 return [C,M,D]
def subset(a,ix):return {k:v[ix] for k,v in a.items()}
def weights(M):
 r=M[:,2]+np.array([0,48,72])[M[:,0]];c=np.bincount(r);w=1/c[r];return w*len(w)/w.sum()
def fit(g,a):
 a=subset(a,a['meta'][:,0]<3);assert len(a['meta'])==1344
 w=weights(a['meta']);P=a['prior'];sm=sector_mask(P,a['sources']);s=state(P)
 counts=[np.zeros((d,K),float) for d in DIM];ec=np.zeros(K)
 for h in range(0,128,4):
  A=a['actions'][:,h:h+4];Z=a['marks'][:,h:h+4];D=a['depth'][:,h:h+4];k=encode(Z,D)
  ids=features(s,P,sm,h,A)
  for j,(d,x) in enumerate(zip(DIM,ids)):
   assert x.max()<d and x.min()>=0
   counts[j]+=np.bincount((x*K+k).ravel(),weights=np.repeat(w,4),minlength=d*K).reshape(d,K)
  ec+=np.bincount(k.ravel(),weights=np.repeat(w,4),minlength=K);update(s,A,Z,D)
 p0=(ec+ALPHA/K)/(ec.sum()+ALPHA);out=[];prior=p0
 for j,d in enumerate(DIM):
  ref=prior if j==0 else prior[np.arange(d)//(12 if j==1 else 3)]
  c=counts[j];prior=(c+ALPHA*ref)/(c.sum(1,keepdims=True)+ALPHA)
  assert np.max(abs(prior.sum(1)-1))<1e-12 and prior.min()>0
  out.append(prior)
 return out,dict(events=int(len(a['meta'])*128),nonempty=[int((c.sum(1)>0).sum()) for c in counts],rows=DIM,minimum=[float(x.min()) for x in out])
def main():
 t=time.monotonic();v=read(S/'EXTRACT_old111.json');assert v['status']=='PASS';assert all(sha(S/k)==h for k,h in v['files'].items())
 out={};summary=[]
 for g in range(3):
  a=load(S/f'DATA111_old_{g}_128.npz');p,q=fit(g,a);summary.append(q);out.update({f'{g}_{name}':z for name,z in zip(MODELS,p)})
 np.savez_compressed(S/'MODELS111.npz',**out)
 dump(S/'MODEL_FREEZE111.json',dict(status='FROZEN_DEVELOPMENT_ONLY',registration_sha=sha(S/'REGISTRATION.json'),contract_sha=sha(S/'THEORY_REGISTERED111.md'),model_sha=sha(S/'MODELS111.npz'),fit_code_sha=sha(S/'marked111.py'),old_extract_sha=sha(S/'EXTRACT_old111.json'),training_paths=4032,training_events=516096,models=MODELS,summary=summary,seconds=time.monotonic()-t))
 print('FROZEN',sha(S/'MODELS111.npz'),summary,flush=True)
if __name__=='__main__':main()
