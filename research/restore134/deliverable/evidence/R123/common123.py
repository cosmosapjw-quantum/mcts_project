from pathlib import Path
import json,hashlib,math,csv,time
import numpy as np
S=Path(__file__).resolve().parent; B=S.parent; O=B/'mqft_restore122_20261130'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(8<<20),b''):h.update(c)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def csvout(p,rows):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
R=read(S/'REGISTRATION.json')
assert sha(S/'THEORY_REGISTERED123.md')==R['contract_sha']
def score(N,W,pr,c,t):
    return W.astype(np.float32)/np.maximum(N,1).astype(np.float32)+np.float32(c)*pr.astype(np.float32)*np.sqrt(np.float32(t))/(1+N).astype(np.float32)
def soft(s,beta):
    x=s.astype(np.float64)*beta;x-=x.max(axis=-1,keepdims=True);x=np.exp(x);return x/x.sum(axis=-1,keepdims=True)
def sector(N):return np.searchsorted([1,2,4,8],N,side='right')
def bins(q):return np.searchsorted([-.5,0.,.5],q,side='right')
def pbin(pr):return np.searchsorted([-2.,0.,2.],np.log(len(pr)*pr),side='right')
def code_key(bi,sc,qb,pb,gb):return ((((bi*5+sc)*4+qb)*4+pb)*4+gb)
def key_tuple(code):
    bi,gb=divmod(int(code),4);bi,pb=divmod(bi,4);bi,qb=divmod(bi,4);bi,sc=divmod(bi,5);return bi,sc,qb,pb,gb
def pools(k):
    b,s,q,p,g=k;u=int(s>0)
    return [(b,s,q,p,g),(b,s,q,-1,g),(b,s,-1,-1,g),(b,5+u,-1,-1,g),(b,5+u,-1,-1,-1),(-1,5+u,-1,-1,-1)]
def pmf_columns(p,U,m=16):
    # F[d,k] is k! times the EGF coefficient of the partial polynomial.
    p=np.asarray(p,float);U=np.asarray(U,bool);assert abs(p.sum()-1)<1e-10 and np.all(p>=0)
    pv=float(p[~U].sum());A=np.zeros((m+1,m+1));A[0]=pv**np.arange(m+1)
    j,k=np.indices((m+1,m+1));mask=k>j;choose=np.zeros_like(A)
    choose[mask]=[math.comb(int(y),int(x)) for x,y in zip(j[mask],k[mask])]
    for v in p[U]:
        M=np.zeros_like(A);M[mask]=choose[mask]*v**(k[mask]-j[mask])
        A[1:]+=A[:-1]@M
    assert np.max(abs(A.sum(0)-1))<1e-10 and np.min(A)>=0
    return A
def stats(p):
    a=np.arange(len(p));mu=float(a@p);return mu,float((a-mu)**2@p)
