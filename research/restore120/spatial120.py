from pathlib import Path
import sys,json,gzip,math,hashlib,csv,time
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent
sys.path.insert(0,str(B/'mqft_restore118_20261129'))
import wave118 as W
from independent118 import integral
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tv(a,b):return float(.5*np.abs(a-b).sum())
def load(p):
 with gzip.open(S/p,'rt') as f:return json.load(f)
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
def group(a,b):
 g=np.unique(np.stack([(a//9)//b,(a%9)//b],1),axis=0,return_inverse=True)[1];G=(np.arange(g.max()+1)[:,None]==g[None,:]).astype(float);return g,G
def weights(z,pr,t):
 n=np.array(z['n']);w=np.array(z['w']);r=np.array(z['r']);v=w.copy();a=[]
 for k in range(5):
  if k:v+=r[:,k-1]
  a.append(W.score(n+k,v,np.array(pr,np.float32),t+4)*10/3)
 return np.exp(np.stack(a,1))
def direct(p,u):
 return W.enumerate_mean(p,u)[0]
def main():
 st=time.monotonic();sm=json.load(open(S/'SUMMARY120.json'));assert sha(S/'CHECKPOINTS120.json.gz')==sm['checkpoint_sha']
 ck=load('CHECKPOINTS120.json.gz');rows=[];tables=[];mx=0.;mass=0.;decomp=0.;bound_ex=0.;qc=0;ne=0.;maxproj=0.
 for j,z in enumerate(ck):
  a=np.array(z['a']);p0=np.array(z['p0']);p=np.array(z['models']['exact']['p']);t=z['clock']+4*z['horizon'];u=weights(z['models']['exact'],z['prior'],t)
  exact,err=integral(p,u);mass=max(mass,abs(exact.sum()-1));ne=max(ne,err);assert abs(exact.sum()-1)<5e-10
  if z['horizon']==16 and z['core']==8:
   d=direct(p,u);mx=max(mx,tv(d,exact));assert tv(d,exact)<5e-10;qc+=1
  for bs in (2,4):
   g,G=group(a,bs);pb=G@p;pb0=G@p0;rho=p0/pb0[g];lift=pb[g]*rho
   res=tv(G@lift,pb);maxproj=max(maxproj,res);assert res<1e-12
   d=tv(p,lift);de=float(sum(pb[b]*tv(p[g==b]/pb[b],rho[g==b]) for b in range(len(pb))))
   decomp=max(decomp,abs(d-de));assert abs(d-de)<1e-12
   if z['horizon']==0:assert d<1e-12
   nxt,e=integral(lift,u);ne=max(ne,e);mass=max(mass,abs(nxt.sum()-1));v=tv(G@exact,G@nxt);fine=tv(exact,nxt)
   bound=1-(1-d)**4
   bound_ex=max(bound_ex,v-bound,fine-bound);assert fine<=bound+5e-10 and v<=fine+5e-10
   if z['horizon']==16 and z['core']==8:
    d0=direct(lift,u);mx=max(mx,tv(d0,nxt));assert tv(d0,nxt)<5e-10;qc+=1
   rows.append(dict(id=z['id'],family=z['family'],core=z['core'],clock=z['clock'],horizon=z['horizon'],b=bs,lift_tv=d,next_block_mean_tv=v,next_fine_mean_tv=fine,product_coupling_bound=bound,coarse_prob_residual=res,quadrature_error=max(e,err)))
   _,_,_,m,v0=W.table(p,u,g)
   mn=m/m.sum(0,keepdims=True);scale=m[:,0].sum()
   for name in ('freeze','shift','hybrid2'):
    yy=z['models'][name];pp=np.array(yy['p']);uu=weights(yy,z['prior'],t);_,_,_,mm,vv=W.table(pp,uu,g)
    m2=mm/mm.sum(0,keepdims=True);sc2=mm[:,0].sum()
    tables.append(dict(id=z['id'],family=z['family'],clock=z['clock'],horizon=z['horizon'],b=bs,model=name,mean_table_tv=float(.5*np.abs(m2-mn).sum(0).mean()),variance_l1=float(np.mean(abs(vv/sc2**2-v0/scale**2))),rank_mae=float(np.mean(abs(np.array(yy['r'])-np.array(z['models']['exact']['r']))))))
  if (j+1)%8==0:print('SPATIAL',j+1,'elapsed',round(time.monotonic()-st,2),flush=True)
 # single-block control: projection to 1 scalar, exact mean remains 1 for any fine distribution.
 assert abs(float(exact.sum()-nxt.sum()))<5e-10
 def write(name,r):
  with open(S/name,'w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
 write('SPATIAL120.csv',rows);write('TABLE_DIAGNOSTIC120.csv',tables)
 groups=[]
 for h in (0,4,8,16):
  for bs in (2,4):
   rr=[x for x in rows if (x['horizon'],x['b'])==(h,bs)];assert len(rr)==16
   groups.append(dict(horizon=h,b=bs,mean_lift_tv=float(np.mean([x['lift_tv'] for x in rr])),mean_next_block_tv=float(np.mean([x['next_block_mean_tv'] for x in rr])),max_next_block_tv=max(x['next_block_mean_tv'] for x in rr),mean_bound=float(np.mean([x['product_coupling_bound'] for x in rr]))))
 dump(S/'SPATIAL120.json',dict(status='PASS_BOUNDED',states=len(ck),lift_cases=len(rows),quadratures=len(ck)+len(rows),direct_enumerations=qc,max_direct_tv=mx,max_quadrature_est_error=ne,max_normalization_error=mass,max_block_projection_error=maxproj,max_decomposition_error=decomp,max_bound_excess=bound_ex,table_cases=len(tables),groups=groups,seconds=time.monotonic()-st))
 print('SPATIAL RESULT',json.dumps(json.load(open(S/'SPATIAL120.json'))),flush=True)
if __name__=='__main__':main()
