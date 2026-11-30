from pathlib import Path
import json,hashlib,time,csv,sys,gzip,math
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore49_20261126';P=B/'mqft_restore39_20261125/repo'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
def write(p,rows):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
R=read(S/'REGISTRATION.json');assert sha(S/'THEORY_REGISTERED128.md')==R['contract_sha']
def rot(a):return (a%13)*13+12-a//13
def leg(g,arm):return np.array(sorted(set(range(169))-set(R['cores'][g]['arms'][arm])),int)
def aligned(g,arm):
 a=leg(g,0);return np.array([rot(int(x)) for x in a]) if arm==3 else a
def spec(seed,B,beta,w):
 return dict(mode='wave',workers=w,budget=B,cuts=[1] if B==1 else [1,2,4,8,16,32,64,80],seed=seed,c_puct=1.4,evaluator='rapfi_nnue_lookahead_v1',rollout_depth=1,samples_per_eval=4,prior='local',record_rollouts=True,root_law=dict(kind='iid',beta_p=[beta],beta_q=[beta],proposal='p',logit_h=0.))
def gz(p,d):
 tmp=p.with_suffix(p.suffix+'.part')
 with gzip.open(tmp,'wt',compresslevel=3) as f:json.dump(d,f,separators=(',',':'),allow_nan=False)
 tmp.replace(p)
def ungz(p):
 with gzip.open(p,'rt') as f:return json.load(f)
def score(N,W,pr,t):
 return W.astype(np.float32)/np.maximum(N,1).astype(np.float32)+np.float32(1.4)*pr.astype(np.float32)*np.sqrt(np.float32(t))/(1+N).astype(np.float32)
def soft(s,beta):
 a=beta*np.asarray(s,float);a-=a.max(axis=-1,keepdims=True);a=np.exp(a);return a/a.sum(axis=-1,keepdims=True)
def p1(pr,marks,beta):
 # rows a=first action, columns j=second action; marks shape n,R.
 n=len(pr);r=marks.shape[1];N=np.eye(n,dtype=np.int32)
 W=N[:,None,:]*marks[:,:,None]
 z=score(N[:,None,:],W,pr,1);return soft(z,beta).mean(1)
def observ(P):
 n=len(P);J=P/n;Pbar=J.sum(0);G=1/n+Pbar-np.diag(J);K=G.sum()
 assert abs(K-(2-np.trace(J)))<1e-12
 return np.r_[Pbar,G,K]
def audit_eval(ev):
 sc=np.array(ev['nnue_scores'],float);z=np.exp((sc[:,1]-sc[:,1].max())/32.);p=(1-1e-6)*z/z.sum()+1e-6/len(z);pro=dict(zip(sc[:,0].astype(int),p))
 e0=e1=0.
 for a in ev['samples']:
  assert a['plies']==1
  e0=max(e0,abs(math.log(pro[a['actions'][0]])-a['log_path_prob']))
  if not a['terminal']:
   v=a['nnue_wdl'];e1=max(e1,abs(float(np.float32(ev['side']*(v[0]-v[1])/sum(v)))-a['value']))
 e2=abs(float(np.float32(math.fsum(x['value'] for x in ev['samples'])/len(ev['samples'])))-ev['value'])
 assert e0<1e-10 and e1<1e-7 and e2==0
 return e0,e1,e2
