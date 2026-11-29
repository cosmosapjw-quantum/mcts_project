from common110 import *
from itertools import product
from math import comb
MODELS=['clock','lag2','P','V','PV'];DIMS=[9,81,27,27,81];EX=[1,9,3,3,9];HS=[1,2,4,8];ALPHA=8.
def states(F):
 y=F[:,:,0].astype(int);p=np.digitize(F[:,:,1],[1/16,1/4]);v=np.digitize(F[:,:,2],[.05,.25])
 lag=np.concatenate([np.zeros_like(y[:,:1]),y[:,:-1]],1)
 return [y,y*9+lag,y*3+p,y*3+v,y*9+p*3+v]
def bins(p):
 p=np.asarray(p);return np.stack([comb(4,k)*p**k*(1-p)**(4-k) for k in range(5)],-1)
def hist(x,y,w,n,m):
 return np.bincount(x*m+y,weights=w,minlength=n*m).reshape(n,m)
def smooth(a,b,alpha=ALPHA):
 p=(a+alpha*b)/(a.sum(-1,keepdims=True)+alpha);assert p.min()>=0 and np.max(abs(p.sum(-1)-1))<1e-12
 return p
def weight(M):
 r=M[:,2]+np.array([0,48,72,104,152])[M[:,0]];w=np.array([1/sum(r==i) for i in r]);return w*len(w)/w.sum()
def main():
 t0=time.monotonic();err={};A={}
 with np.load(S/'HISTORY110_B128.npz') as z:M=z['meta'];F=z['features'];W=z['waves'];P=z['prob']
 assert len(M)==7488
 for g in range(3):
  ix=(M[:,1]==g)&(M[:,0]<3);m=M[ix];w=weight(m);fs=F[ix];ww=W[ix];pp=P[ix];Y=states(fs);y=Y[0];assert len(m)==1344
  marginal=np.array([smooth(np.bincount(y[:,t],weights=w,minlength=9),np.ones(9)/9) for t in range(16)])
  counts=np.array([hist(y[:,t],y[:,t+1],w,9,9) for t in range(15)])
  K=np.array([smooth(c,marginal[t+1]) for t,c in enumerate(counts)])
  A[f'H{g}']=smooth(counts.sum(0),np.ones(9)/9)
  for j,(name,d,e,st) in enumerate(zip(MODELS,DIMS,EX,Y)):
   T=np.zeros((15,d,d));T[0]=np.eye(d) if j==1 else 0
   for t in range(int(j==1),15):
    if j==0:T[t]=K[t];continue
    if j==1:
     # fixed next lag equals current Y; exact deterministic lift
     C=hist(st[:,t],y[:,t+1],w,d,9)
     q=smooth(C,K[t][np.arange(d)//9]);T[t,np.arange(d)[:,None],np.arange(9)[None,:]*9+np.arange(d)[:,None]//9]=q
    else:
     C=hist(st[:,t],st[:,t+1],w,d,d)
     aux=smooth(np.bincount(st[:,t+1],weights=w,minlength=d).reshape(9,e),np.ones(e)/e)
     back=(K[t,np.arange(d)//e,:,None]*aux[None,:,:]).reshape(d,d);T[t]=smooth(C,back)
   assert np.max(abs(T.sum(-1)-1))<1e-12
   A[f'T{g}_{name}']=T
   # Direct models for exact same endpoint Y at each horizon.
   for h in HS:
    arr=[]
    for t in range(1,16-h):
     ref=smooth(hist(y[:,t],y[:,t+h],w,9,9),marginal[t+h])
     q=ref if j==0 else smooth(hist(st[:,t],y[:,t+h],w,d,9),ref[np.arange(d)//e])
     arr.append(q)
    A[f'D{g}_{name}_{h}']=np.array(arr)
   # One-wave joint categorical response at h=8(t+1), before next wave. 
   joint=[];mix=[];mp=[];ep=[]
   for t in range(1,15):
    k=2*(t+1);target=3*ww[:,k,0].astype(int)+np.digitize(ww[:,k,1]/4,[-.2,.2]);p=pp[:,k];b=bins(p)
    base=smooth(hist(y[:,t],target,w,9,15),np.ones(15)/15)
    jj=base if j==0 else smooth(hist(st[:,t],target,w,d,15),base[np.arange(d)//e])
    # positive backoff mixture, with exactly corresponding first/second moments
    def pooled(x,d,p,bb,prior_b,prior_p,prior_p2):
     c=np.bincount(x,weights=w,minlength=d);a=np.stack([np.bincount(x,weights=w*bb[:,i],minlength=d) for i in range(5)],1)
     m1=np.bincount(x,weights=w*p,minlength=d);m2=np.bincount(x,weights=w*p*p,minlength=d)
     return ((a+ALPHA*prior_b)/(c[:,None]+ALPHA),(m1+ALPHA*prior_p)/(c+ALPHA),(m2+ALPHA*prior_p2)/(c+ALPHA))
    mb0,m0,e0=pooled(y[:,t],9,p,b,np.average(b,axis=0,weights=w),np.average(p,weights=w),np.average(p*p,weights=w))
    if j==0:mb,m1,m2=mb0,m0,e0
    else:mb,m1,m2=pooled(st[:,t],d,p,b,mb0[np.arange(d)//e],m0[np.arange(d)//e],e0[np.arange(d)//e])
    ck(err,'mix_norm',mb.sum(1),1);ck(err,'mix_mean',mb@np.arange(5),4*m1)
    var=mb@(np.arange(5)**2)-(mb@np.arange(5))**2
    ck(err,'mix_variance',var,4*m1*(1-m1)+12*(m2-m1*m1));assert mb.min()>0 and min(m2-m1*m1)>-1e-12
    joint.append(jj);mix.append(mb);mp.append(m1);ep.append(m2)
   A[f'J{g}_{name}']=np.array(joint);A[f'B{g}_{name}']=np.array(mix);A[f'M{g}_{name}']=np.array(mp);A[f'E{g}_{name}']=np.array(ep)
 np.savez_compressed(S/'MODELS110.npz',**A)
 r=read(S/'REGISTRATION.json');dump(S/'MODEL_FREEZE110.json',dict(status='FROZEN_DEVELOPMENT_ONLY',registration_sha=sha(S/'REGISTRATION.json'),contract_sha=r['contract_sha'],training_paths=4032,train_groups=[0,1,2],train_geometries_per_family=104,models=MODELS,dims=DIMS,horizons=[8*h for h in HS],alpha=ALPHA,history_sha=sha(S/'HISTORY110_B128.npz'),model_sha=sha(S/'MODELS110.npz'),fit_code_sha=sha(S/'fit110.py'),checks=err,seconds=time.monotonic()-t0,scope='Models fitted only on development R86 group0-2, before fresh acquisition. Direct and autonomous endpoint forecasts distinct.'))
 print('FROZEN',sha(S/'MODELS110.npz'),err,flush=True)
if __name__=='__main__':main()
