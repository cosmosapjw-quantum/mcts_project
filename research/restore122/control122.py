"""Exact finite discovery laws and independently sampled holding times, R122."""
from pathlib import Path
import json, hashlib, csv, math, time, platform, sys
import numpy as np
import scipy
from scipy.linalg import expm
from scipy.optimize import brentq
S=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+"\n")
def table(p,rows):
    with Path(p).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
def schedule(B,width):
    if width==1: return [1]*B
    out=[];t=0
    for w in (1,1,2):
        if t==B: return out
        u=min(w,B-t);out.append(u);t+=u
    while t<B:
        u=min(width,B-t);out.append(u);t+=u
    return out
def kernel(n,r,w):
    """Positive within-wave discovery recursion; k frozen at wave start."""
    k=np.arange(n+1,dtype=float)
    z=n-k+r*k
    a=np.zeros((n+1,w+1));a[:,0]=1.
    for ell in range(w):
        v=np.zeros_like(a)
        for d in range(ell+1):
            p=np.maximum(0.,n-k-d)/z
            v[:,d]+=a[:,d]*(1-p)
            v[:,d+1]+=a[:,d]*p
        a=v
    return a
def birth_pmf(n,B,r,width):
    kernels={w:kernel(n,r,w) for w in set(schedule(B,width))}
    p=np.zeros(n+1);p[0]=1.
    for w in schedule(B,width):
        v=np.zeros_like(p)
        for d in range(min(w,n)+1):
            v[d:]+=p[:n+1-d]*kernels[w][:n+1-d,d]
        p=v
    return p
def ctmc(rho,theta,cap=80):
    rates=np.exp(-theta)/np.arange(1,cap+1,dtype=float)
    Q=np.diag(-rates);Q[np.arange(cap-1),np.arange(1,cap)]=rates[:-1]
    Q[-1,-1]=0.
    p=expm(rho*Q)[0]
    # Last state aggregates the tail; bound first arrival at cap.
    logtail=(cap-1)*math.log(rho*math.exp(-theta))-2*math.lgamma(cap)
    return p, min(1.,math.exp(logtail))
def pmf_stats(p):
    k=np.arange(len(p))
    mean=float(k@p)
    return mean,float((k-mean)**2@p)
def geom_sample(n,B,r,size,rng):
    t=np.ones(size,dtype=np.int64);k=np.ones(size,dtype=np.int32)
    active=np.arange(size);j=1;draws=0
    while len(active) and j<n:
        prob=(n-j)/(n-j+r*j)
        g=rng.geometric(prob,size=len(active))
        draws+=len(active);t[active]+=g
        active=active[t[active]<=B]
        k[active]+=1;j+=1
    return k,draws
def main():
    start=time.monotonic();reg=json.loads((S/"REGISTRATION.json").read_text())
    assert sha(S/"THEORY_REGISTERED122.md")==reg["contract_sha"]
    initial={"REGISTRATION.json":sha(S/"REGISTRATION.json"),"control122.py":sha(__file__)}
    rows=[];arrays={};errs={"normalization":0.,"kernel_normalization":0.,"negative_probability":0.,"survival":0.,"uniform_mean":0.}
    def compute(kind,n,B,alpha,theta,width,rho,beta=None):
        logr=alpha*math.log(n)+theta if beta is None else beta
        r=math.exp(logr);p=birth_pmf(n,B,r,width)
        key=f"p{len(rows):03d}";arrays[key]=p
        mean,var=pmf_stats(p)
        errs["normalization"]=max(errs["normalization"],abs(float(p.sum())-1))
        errs["negative_probability"]=max(errs["negative_probability"],max(0.,-float(p.min())))
        for w in set(schedule(B,width)):
            errs["kernel_normalization"]=max(errs["kernel_normalization"],float(np.max(abs(kernel(n,r,w).sum(1)-1))))
        surv=math.exp(-(B-1)*math.log1p((n-1)/r))
        errs["survival"]=max(errs["survival"],abs(float(p[1])-surv))
        if logr==0:
            eu=n*(-math.expm1(B*math.log1p(-1/n)))
            errs["uniform_mean"]=max(errs["uniform_mean"],abs(mean-eu))
        lim=float(math.sqrt(2*rho)) if kind=="scaling" and 0<alpha<2 else None;scale=n**(1-alpha/2) if alpha<2 else 1.
        tv=None;tail=None
        if kind=="critical":
            q,tail=ctmc(rho,theta);m=max(len(p),len(q)+1)
            pp=np.zeros(m);qq=np.zeros(m);pp[:len(p)]=p;qq[1:len(q)+1]=q
            tv=float(.5*np.abs(pp-qq).sum())
        rows.append(dict(key=key,kind=kind,n=n,B=B,rho=rho,alpha=alpha,theta=theta,width=width,log_r=logr,
                         mean=mean,variance=var,p_one=float(p[1]),survival_exact=surv,
                         scaled_mean=mean/scale,mesoscopic_limit=lim,critical_tv=tv,ct_tail_bound=tail))
        return p
    for n in [32,128,512,2048]:
        for rho in [.5,1.,2.]:
            B=int(rho*n)
            for alpha in [0.,.5,1.,1.5,2.,2.5]:
                for w in [1,4]:compute("scaling",n,B,alpha,0.,w,rho)
    print("SCALING",len(rows),flush=True)
    for n in [32,128,512,2048]:
        for rho in [.5,1.,2.]:
            for theta in [-2.,-1.,0.,1.,2.]:
                for w in [1,4]:compute("critical",n,int(rho*n),2.,theta,w,rho)
    print("CRITICAL",len(rows),flush=True)
    for n in [159,211,271,339,415]:
        B=4*(n//4)
        for beta in [0.,10/3,math.log(n)]:
            compute("native_sized_q1",n,B,beta/math.log(n),0.,4,B/n,beta=beta)
    assert len(rows)==279
    # Independent geometric holding-time samples, no action-path inverse CDF reuse.
    rng=np.random.default_rng(reg["seeds"]["geometric"]);gr=[];ga={};draws=0
    for n in [256,4096,65536]:
        for alpha in [.5,1.,1.5,2.,2.5]:
            r=n**alpha;k,d=geom_sample(n,n,r,8192,rng);draws+=d
            key=f"g{len(gr):02d}";ga[key]=k
            se=float(k.std(ddof=1)/math.sqrt(len(k)))
            gr.append(dict(key=key,n=n,B=n,alpha=alpha,samples=len(k),mean=float(k.mean()),se=se,
                           scaled_mean=float(k.mean()/n**max(0.,1-alpha/2)),
                           scaled_se=se/n**max(0.,1-alpha/2),p_one=float(np.mean(k==1)),
                           survival_exact=math.exp(-(n-1)*math.log1p((n-1)/r))))
    # Exact hitting-time moments discriminate asymptotic speed without another native scan.
    moments=[]
    for n in [2**10,2**14,2**18,2**22]:
        for alpha in [.5,1.,1.5]:
            for x in [1.,math.sqrt(2),2.]:
                k=min(n,int(x*n**(1-alpha/2)));j=np.arange(1,k,dtype=float)
                a=n**alpha*j/(n-j)
                moments.append(dict(n=n,alpha=alpha,x=x,k=k,mean_over_n=float((k+a.sum())/n),
                                    variance_over_n2=float(np.sum(a+a*a)/n**2),limit=x*x/2))
    # A rational Wolfram control read independently from the tool result.
    wp=np.array([0.,59049/371293,505263420/891474493,
        420059313720/1672474723829,570289612680/25160636229911,3478792/9534155449])
    errs["wolfram_pmf"]=float(np.max(abs(birth_pmf(5,6,9,1)-wp)))
    assert max(errs.values())<1e-10,errs
    for name,h in initial.items():assert sha(S/name)==h
    np.savez_compressed(S/"CONTROL_DISTRIBUTIONS122.npz",**arrays)
    np.savez_compressed(S/"GEOMETRIC_SAMPLES122.npz",**ga)
    table(S/"CONTROL_CASES122.csv",rows)
    table(S/"GEOMETRIC_CASES122.csv",gr)
    table(S/"HITTING_MOMENTS122.csv",moments)
    outputs={f:sha(S/f) for f in ["CONTROL_DISTRIBUTIONS122.npz","GEOMETRIC_SAMPLES122.npz","CONTROL_CASES122.csv","GEOMETRIC_CASES122.csv","HITTING_MOMENTS122.csv"]}
    out=dict(status="PASS_BOUNDED",assertion_tested="Positive finite DP, exact survival and uniform moments, independently sampled geometric holding times; derived controlled-model limit, no native critical certification",
             scaling_cases=144,critical_cases=120,native_sized_controls=15,geometric_samples=122880,
             geometric_waiting_draws=draws,hitting_moment_cases=len(moments),checks=errs,
             seconds=time.monotonic()-start,inputs=initial,outputs=outputs,
             environment=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()),
             finite=[r for r in rows if r["kind"]=="scaling" and r["rho"]==1. and r["n"]==2048],
             critical=[r for r in rows if r["kind"]=="critical" and r["rho"]==1. and r["theta"]==0.],
             simulation=gr)
    dump(S/"CONTROL122.json",out)
    print(json.dumps({k:out[k] for k in ["status","scaling_cases","critical_cases","native_sized_controls","geometric_samples","checks","seconds"]}),flush=True)
if __name__=="__main__":main()
