from marked_base112 import *
from collections import Counter
R=B/'mqft_restore111_20261129'
MODELS=['C','M','D','S','T','J']
DIMJ=4*3*4*2
def state6(P):return state(P)+[np.zeros(P.shape,np.int8)]
def update6(s,A,Z,D):
 update(s[:4],A,Z,D);np.maximum.at(s[4],(indices(A),A),np.minimum(D,4))
def jids(h,n,m,r):
 return (((min(h//32,3)*3+(n>=2).astype(int)+(n>=4))*4+np.clip(m-1,0,3))*2+np.minimum(r-1,1)).astype(int)
def repeat_info(A):
 last=np.full(A.shape,-1,int);r=np.zeros(A.shape,int)
 for k in range(1,4):
  z=A[:,:k]==A[:,k,None];r[:,k]=z.sum(1);last[:,k]=np.max(np.where(z,np.arange(k),-1),axis=1)
 return last,r
def restrict(q,n,m,t):
 # terminal outcome z=0 or1 and d=1; all other unvisited draws d=1;
 # visited nonterminal must descend to at least depth2; max+1 is safe.
 dep=np.arange(K)%4+1;zz=np.arange(K)//4-10
 low=np.where((n==0)|(t!=2),1,2);high=np.where((n==0)|(t!=2),1,np.minimum(m+1,4))
 # The baseline may generate an invalid visited depth1 before a later wave. Only S/T/J call this.
 ok=(dep>=low[...,None])&(dep<=high[...,None])&((t[...,None]==2)|((zz==10*t[...,None])&(dep==1)))
 mass=np.sum(q*ok,axis=-1);assert mass.min()>0
 return q*ok/mass[...,None],mass,ok
def all_q(s,P,sm,term,h,A,models,g,k,syms,j):
 # syms contains only earlier symbols (or observed earlier projected symbols for path scoring).
 ix=features(s[:4],P,sm,h,A)[min(j,2) if j<3 else 1][:,k];q=models[f'{g}_{MODELS[j] if j<3 else "M"}'][ix]
 if j<3:return q,None
 i=np.arange(len(P));a=A[:,k];n=s[0][i,a];m=s[4][i,a];t=term[i,a];p,mass,ok=restrict(q,n,m,t)
 if j==3:return p,mass
 last,r=repeat_info(A);last=last[:,k];r=r[:,k];copy=(last>=0)&(n==0)&(t==2)
 visited=(last>=0)&(n>0)&(t==2)
 old=syms[i,np.maximum(last,0)]
 if np.any(copy):assert np.all(ok[i[copy],old[copy]]);p[copy]=0;p[i[copy],old[copy]]=1
 if j==5 and np.any(visited):
  a=i[visited];lam=models[f'J{g}'][jids(h,n[a],m[a],r[a])];assert np.all(ok[a,old[a]])
  p[a]*=1-lam[:,None];p[a,old[a]]+=lam
 return p,mass
def fitj(g):
 a=load(S/f'TOPOLOGY112_old_{g}_128.npz');ix=a['meta'][:,0]<3;M=a['meta'][ix];w=weights(M);n=a['pre_n'][ix];mx=a['pre_max'][ix];t=a['terminal_action'][ix];r=a['repeats'][ix];y=a['previous_same_leaf'][ix]
 mask=(n>0)&(t==2)&(r>0);assert np.all(y[mask]>=0)
 h=np.broadcast_to((np.arange(128)//4*4)[None,:],n.shape);idx=(((np.minimum(h//32,3)*3+(n>=2)+(n>=4))*4+np.clip(mx-1,0,3))*2+np.minimum(r-1,1)).astype(int)
 wt=np.broadcast_to(w[:,None],n.shape)[mask];x=idx[mask];z=y[mask]
 c=np.bincount(x,weights=wt,minlength=DIMJ);s=np.bincount(x,weights=wt*z,minlength=DIMJ)
 glob=(s.sum()+1)/(c.sum()+2);cb=c.reshape(12,8).sum(1);sb=s.reshape(12,8).sum(1);parent=(sb+8*glob)/(cb+8);p=(s+8*parent[np.arange(DIMJ)//8])/(c+8)
 assert p.min()>0 and p.max()<1;return p,dict(events=int(mask.sum()),same_leaf=int(z.sum()),weighted_global=float(glob),nonempty=int((c>0).sum()),min=float(p.min()),max=float(p.max()))
def main():
 r=read(S/'REGISTRATION.json');a=read(S/'TOPOLOGY_old112.json');assert len(a['raw_receipts'])==7488 and all(sha(S/k)==v for k,v in a['files'].items())
 fr=read(R/'MODEL_FREEZE111.json');assert sha(R/'MODELS111.npz')==fr['model_sha'] and sha(R/'marked111.py')==fr['fit_code_sha']
 p=load(R/'MODELS111.npz');q=[]
 for g in range(3):
  p[f'J{g}'],v=fitj(g);q.append(v)
 np.savez_compressed(S/'MODELS112.npz',**p)
 dump(S/'MODEL_FREEZE112.json',dict(status='FROZEN_DEVELOPMENT_ONLY',model_sha=sha(S/'MODELS112.npz'),registration_sha=sha(S/'REGISTRATION.json'),contract_sha=sha(S/'THEORY_REGISTERED112.md'),fit_code_sha=sha(S/'support112.py'),parent_model_sha=fr['model_sha'],topology_sha=sha(S/'TOPOLOGY_old112.json'),training_paths=4032,variants=MODELS,J_fit=q))
 print('FROZEN',read(S/'MODEL_FREEZE112.json'),flush=True)
if __name__=='__main__':main()
