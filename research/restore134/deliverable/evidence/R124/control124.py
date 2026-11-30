from pathlib import Path
import math,time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.stats import poisson
from acquire124 import S,R,sha,dump
def wave_kernel(nplus,nminus,a,b,r,s,w):
    i,j=np.ogrid[:nplus+1,:nminus+1]
    u=a*(nplus-i);v=b*(nminus-j);Z=u+v+a*r*i+b*s*j
    A={(0,0):np.ones_like(Z)}
    for q in range(w):
        out={}
        def add(key,v):
            if key not in out:out[key]=np.zeros_like(Z)
            out[key]+=v
        for (d,e),p in A.items():
            x=np.maximum(u-a*d,0)/Z;y=np.maximum(v-b*e,0)/Z
            assert np.max(x+y)<=1+1e-12
            add((d,e),p*np.maximum(0,1-x-y));add((d+1,e),p*x);add((d,e+1),p*y)
        A=out
    assert np.max(abs(sum(A.values())-1))<1e-12
    return A
def advance(P,A):
    out=np.zeros_like(P)
    n,m=P.shape
    for (i,j),v in A.items():
        if i<n and j<m:out[i:,j:]+=P[:n-i,:m-j]*v[:n-i,:m-j]
    assert np.min(out)>=0 and abs(out.sum()-P.sum())<1e-12
    return out
def schedule(B,w):
    if w==1:return [1]*B
    sizes=[1,1,2];out=[];t=0
    while t<B:
        z=min(sizes[len(out)] if len(out)<3 else w,B-t);out.append(z);t+=z
    return out
def finite(nplus,nminus,a,b,r,s,B,w):
    P=np.zeros((nplus+1,nminus+1));P[0,0]=1.
    ks={u:wave_kernel(nplus,nminus,a,b,r,s,u) for u in set(schedule(B,w))}
    for u in schedule(B,w):P=advance(P,ks[u])
    assert abs(P.sum()-1)<1e-10
    return P
def marginal(P):
    i,j=np.indices(P.shape);return np.bincount((i+j).ravel(),weights=P.ravel(),minlength=sum(P.shape)-1)
def limit_critical(omega,lam,rho,cap=80):
    states=[(i,j) for i in range(1,cap+1) for j in range(cap+1-i)]
    idx={s:i for i,s in enumerate(states)};overflow=len(states);rows=[];cols=[];data=[]
    v=np.zeros(overflow+1)
    for j in range(cap):v[idx[(1,j)]]=omega*(1-omega)**j
    v[overflow]=(1-omega)**cap
    for k,(i,j) in enumerate(states):
        q=lam/i;rows.append(k);cols.append(k);data.append(-q)
        for z,p in [((i+1,j),omega),((i,j+1),1-omega)]:
            rows.append(idx.get(z,overflow));cols.append(k);data.append(q*p)
    Q=coo_matrix((data,(rows,cols)),shape=(overflow+1,overflow+1)).tocsr()
    u=expm_multiply(rho*Q,v)
    assert np.min(u)>-1e-12 and abs(u.sum()-1)<1e-12
    p=np.zeros(cap+2)
    for k,(i,j) in enumerate(states):p[i+j]+=u[k]
    p[-1]=u[overflow]
    bound=(1-omega)**(cap//2)+poisson.sf(cap//2-1,rho*lam)
    assert p[-1]<=bound+1e-13
    return p,float(bound)
def clipped(p,cap=80):
    q=np.zeros(cap+2);q[:min(len(p),cap+1)]=p[:cap+1];q[-1]=sum(p[cap+1:]);return q
def main():
    st=time.monotonic();rows=[];pmfs={}
    for n in [32,128,512]:
        for f in [.25,.5]:
            np0=int(f*n);nm=n-np0;a=2.;b=1.;abar=f*a+(1-f)*b;omega=f*a/abar;lam=abar/a
            pc,tail=limit_critical(omega,lam,1.)
            pg=np.r_[0.,omega*(1-omega)**np.arange(80),(1-omega)**80]
            for alpha in [.5,1.,1.5,2.,2.5]:
                for width in ([1,4] if n<=128 and alpha>=2 else [1]):
                    P=finite(np0,nm,a,b,n**alpha,n**(-alpha),n,width);q=marginal(P);k=np.arange(len(q))
                    key=f'n{n}_f{int(f*100)}_a{alpha}_w{width}'
                    pmfs[key]=q;pmfs[key+'_joint']=P
                    mu=float(k@q);var=float((k-mu)**2@q);tvcrit=float(.5*abs(clipped(q)-pc).sum()) if alpha==2 else None
                    tvsuper=float(.5*abs(clipped(q)-pg).sum()) if alpha>2 else None
                    rows.append(dict(key=key,n=n,f=f,alpha=alpha,width=width,omega=omega,mean=mu,var=var,mean_positive=float(np.arange(np0+1)@P.sum(1)),p_one=float(q[1]),scaled_mean=mu/n**(1-alpha/2) if alpha<2 else None,mesoscopic_limit=math.sqrt(2*abar/(a*omega)) if alpha<2 else None,critical_tv=tvcrit,critical_tail_bound=tail if alpha==2 else None,supercritical_tv=tvsuper,supercritical_mean=1/omega if alpha>2 else None))
            pmfs[f'limit_f{int(f*100)}']=pc
    import csv
    with (S/'CONTROL_CASES124.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    np.savez_compressed(S/'CONTROL_PMFS124.npz',**pmfs)
    small=finite(2,2,2.,1.,3.,1/3,4,1)
    wol=np.array([[0,1/12288,417/200704],[18/125,5463683/18816000,497039/4076800],[1314/6125,18589/94080,857/29120]])
    err=float(np.max(abs(small-wol)));assert err<1e-14
    out=dict(status='PASS_SCOPED',cases=len(rows),sequential_cases=sum(r['width']==1 for r in rows),wave_cases=sum(r['width']==4 for r in rows),wolfram_error=err,normalization_max=max(abs(x.sum()-1) for x in pmfs.values()),scope='Sequential asymptotic law; width4 comparisons finite only, no asserted limiting equivalence.',files={k:sha(S/k) for k in ['CONTROL_CASES124.csv','CONTROL_PMFS124.npz']},seconds=time.monotonic()-st)
    dump(S/'CONTROL124.json',out);print('CONTROL',out,flush=True)
if __name__=='__main__':main()
