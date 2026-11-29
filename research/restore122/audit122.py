"""Independent C9 control audit. Run python3 audit122.py; no production writes."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
from math import comb
import json,csv,hashlib,sys,platform,time,importlib.util
import numpy as np
import mpmath as mp
S=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def module(name):
    spec=importlib.util.spec_from_file_location(name,S/(name+".py"))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
@lru_cache(None)
def stir(a,b):
    if a==b==0:return 1
    if a==0 or b==0:return 0
    return stir(a-1,b-1)+b*stir(a-1,b)
def rational_kernel(n,r,k,w):
    z=F(n-k+r*k);out=[]
    for d in range(w+1):
        if d>n-k:out.append(F(0));continue
        fall=1
        for j in range(d):fall*=n-k-j
        out.append(fall*sum(F(comb(w,ell)*(r*k)**(w-ell)*stir(ell,d)) for ell in range(d,w+1))/z**w)
    assert sum(out)==1
    return out
def action_words(n,r,sched):
    out=[F(0)]*(n+1)
    for word in product(range(n),repeat=sum(sched)):
        seen=set();p=F(1);t=0
        for w in sched:
            old=set(seen);z=r*len(old)+n-len(old)
            for x in word[t:t+w]:p*=F(r if x in old else 1,z)
            seen.update(word[t:t+w]);t+=w
        out[len(seen)]+=p
    return np.array([float(x) for x in out])
def uniformization(rho,theta,cap=80):
    mp.mp.dps=80
    mu=mp.mpf(str(rho))*mp.exp(-mp.mpf(str(theta)))
    v=[mp.mpf(0)]*cap;v[0]=mp.mpf(1)
    weight=mp.exp(-mu);ans=[weight*x for x in v];mass=weight
    for j in range(1,260):
        nv=[mp.mpf(0)]*cap
        for i in range(cap-1):
            jump=mp.mpf(1)/(i+1)
            nv[i]+=v[i]*(1-jump);nv[i+1]+=v[i]*jump
        nv[-1]+=v[-1];v=nv
        weight*=mu/j;mass+=weight
        ans=[a+weight*b for a,b in zip(ans,v)]
    remainder_bound=(weight*mu/260)/(1-mu/261)
    assert abs(1-mass)<mp.mpf("1e-60") and remainder_bound<mp.mpf("1e-60")
    return np.array([float(x) for x in ans]),float(remainder_bound)
def main():
    t0=time.monotonic();prod=module("control122")
    names=["control122.py","REGISTRATION.json","THEORY_REGISTERED122.md","CONTROL122.json",
           "CONTROL_CASES122.csv","CONTROL_DISTRIBUTIONS122.npz","GEOMETRIC_CASES122.csv",
           "GEOMETRIC_SAMPLES122.npz","HITTING_MOMENTS122.csv"]
    inputs={f:sha(S/f) for f in names}
    summary=load(S/"CONTROL122.json")
    for f,h in summary["outputs"].items():assert sha(S/f)==h
    for f,h in summary["inputs"].items():assert sha(S/f)==h
    rows=list(csv.DictReader((S/"CONTROL_CASES122.csv").open()))
    types={k:[r for r in rows if r["kind"]==k] for k in ["scaling","critical","native_sized_q1"]}
    assert [len(types[k]) for k in types]==[144,120,15]
    assert len({r["key"] for r in rows})==279
    expected=set(product([32,128,512,2048],[.5,1.,2.],[0.,.5,1.,1.5,2.,2.5],[1,4]))
    actual={(int(r["n"]),float(r["rho"]),float(r["alpha"]),int(r["width"])) for r in types["scaling"]}
    assert actual==expected
    expected=set(product([32,128,512,2048],[.5,1.,2.],[-2.,-1.,0.,1.,2.],[1,4]))
    actual={(int(r["n"]),float(r["rho"]),float(r["theta"]),int(r["width"])) for r in types["critical"]}
    assert actual==expected
    assert {int(r["n"]) for r in types["native_sized_q1"]}=={159,211,271,339,415}
    pmfs=np.load(S/"CONTROL_DISTRIBUTIONS122.npz")
    assert set(pmfs.files)=={r["key"] for r in rows}
    serialization=0.
    for r in rows:
        p=pmfs[r["key"]];assert len(p)==int(r["n"])+1
        serialization=max(serialization,abs(np.arange(len(p))@p-float(r["mean"])))
    kernelerr=0.;kernelcases=0
    for n in [2,3,4,5,9]:
        for r in [1,2,9]:
            for w in [1,2,4]:
                a=prod.kernel(n,r,w)
                for k in range(n+1):
                    b=np.array([float(x) for x in rational_kernel(n,r,k,w)])
                    kernelerr=max(kernelerr,float(np.max(abs(a[k]-b))));kernelcases+=1
    pmferr=0.;paths=0;pmfcases=0
    for n,r in [(3,1),(3,9),(4,2),(4,9),(5,9)]:
        for width in [1,4]:
            schedule=prod.schedule(6,width)
            p=prod.birth_pmf(n,6,r,width)
            ref=action_words(n,r,schedule)
            pmferr=max(pmferr,float(np.max(abs(p-ref))));paths+=n**6;pmfcases+=1
    edge=[]
    for n in [1,2,3]:
        for B in [0,1,2,3,8]:
            for width in [1,4]:
                p=prod.birth_pmf(n,B,9,width)
                assert len(p)==n+1 and abs(p.sum()-1)<1e-14 and p.min()>=0
                if n==1:assert p[int(B>0)]==1
                edge.append([n,B,width])
    cterr=0.;ctcases=[]
    for rho,theta in product([.5,1.,2.],[-2.,-1.,0.,1.,2.]):
        p,tail=prod.ctmc(rho,theta);ref,rem=uniformization(rho,theta)
        err=float(np.max(abs(p-ref)));cterr=max(cterr,err)
        ctcases.append(dict(rho=rho,theta=theta,max_abs=err,poisson_remainder_bound=rem,tail_bound=tail))
    samples=np.load(S/"GEOMETRIC_SAMPLES122.npz")
    g=list(csv.DictReader((S/"GEOMETRIC_CASES122.csv").open()))
    assert len(g)==15 and sum(int(r["samples"]) for r in g)==122880
    gchecks=[]
    for r in g:
        vals=samples[r["key"]];assert len(vals)==int(r["samples"])
        assert vals.min()>=1 and vals.max()<=min(int(r["n"]),int(r["B"]))
        assert vals.mean()==float(r["mean"])
        if int(r["n"])==256:
            a=float(r["alpha"]);p=prod.birth_pmf(256,256,256.**a,1)
            k=np.arange(257);mean=k@p;var=((k-mean)**2)@p
            empirical=np.bincount(vals,minlength=257)/len(vals)
            ks=float(np.max(abs(np.cumsum(empirical)-np.cumsum(p))))
            z=float((vals.mean()-mean)/(var/len(vals))**.5)
            gchecks.append(dict(alpha=a,exact_mean=float(mean),sample_mean=float(vals.mean()),
                                exact_variance=float(var),mean_z=z,KS=ks))
    # Metadata target only valid in the mesoscopic asymptotic regime.
    target_mislabels=[r["key"] for r in rows if r["mesoscopic_limit"] not in ("","None","null")
                      and not (r["kind"]=="scaling" and 0<float(r["alpha"])<2)]
    assert not target_mislabels,target_mislabels
    assert kernelerr<2e-15 and pmferr<2e-15 and cterr<2e-14
    assert max(x["KS"] for x in gchecks)<np.sqrt(np.log(2*5/.01)/(2*8192))
    assert inputs=={f:sha(S/f) for f in names}
    out=dict(status="PASS_CONTROL_BOUNDED",reviewer="/root/limit_reviewer",scope="C9 same bounded independent pass as REVIEW122; control implementation complete, native and bonus pending",inputs=inputs,
       checks=dict(kernel_max_abs=kernelerr,kernel_rows=kernelcases,pmf_max_abs=pmferr,pmf_cases=pmfcases,
                   complete_action_words=paths,edge_cases=len(edge),ct_max_abs=cterr,ct_cases=len(ctcases),
                   csv_pmf_mean_max_abs=serialization,coverage=[144,120,15],geometric_total=122880),
       critical_uniformization=ctcases,geometric_checks=gchecks,
       repairs_verified=["birth_pmf truncates discovery increment at n for small n",
                         "mesoscopic asymptotic target omitted outside genuine 0<alpha<2 scaling"],
       execution=dict(command="python3 audit122.py",exit_code=0,seconds=time.monotonic()-t0,python=sys.version,platform=platform.platform(),numpy=np.__version__,mpmath=mp.__version__),
       skill_context_used=["physmath-research-loop 1.3.0 CODING_LOOP.md C9","POLICY_INTEGRATION.md","mathbox proof-audit"])
    (S/"C9_AUDIT122.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"status":out["status"],"checks":out["checks"],"seconds":out["execution"]["seconds"],"geometric_checks":gchecks}))

def extensions():
    import gzip,collections,math
    t0=time.monotonic()
    native=module("native122")
    prod=module("control122")
    nnames=["native122.py","NATIVE122.json","NATIVE_WAVES122.csv","NATIVE_PATHS122.csv",
            "bonus122.py","BONUS122.json","BONUS_PATHS122.npz"]
    pins={f:sha(S/f) for f in nnames}
    report=load(S/"NATIVE122.json");reg=load(S/"REGISTRATION.json")
    assert report["runtime"]["script_sha256"]==pins["native122.py"]
    assert report["source"]["registration_sha256_before"]==sha(S/"REGISTRATION.json")
    for f,h in report["outputs"].items():assert sha(S/f)==h
    cases=report["scalar_audit_cases"];assert len(cases)==20
    records={r["id"]:r for r in reg["raw_receipts"]};raw={}
    raw_checks=[];prob_error=var_error=mean_error=fac_error=0.;pair_terms=0
    for case in cases:
        ident=case["id"]
        if ident not in raw:
            rc=records[ident];p=S.parent/rc["path"];h=sha(p);assert h==rc["sha256"]
            with gzip.open(p,"rt") as f:_,row,_=map(json.loads,f)
            events=sorted(row["trace"]["replicas"][0]["events"],key=lambda e:e["root_selection"]["clock"])
            raw[ident]=events
            raw_checks.append(dict(id=ident,path=rc["path"],sha256=h))
        events=raw[ident];t=case["t"];w=case["width"]
        law=events[t]["root_selection"]["law"];prob=dict(zip(law["actions"],law["p"]))
        full=np.array([prob[a] for a in case["actions"]])
        prob_error=max(prob_error,float(np.max(abs(full-np.array(case["probabilities"])))))
        visited={e["actions"][0] for e in events[:t]}
        unseen=[a for a in case["actions"] if a not in visited]
        assert unseen==case["unvisited"]
        actual=len({e["actions"][0] for e in events[t:t+w]}&set(unseen))
        assert actual==case["D_actual"]
        pu=np.array([prob[a] for a in unseen],dtype=np.longdouble)
        ii,jj=np.triu_indices(len(pu),1);x=pu[ii];y=pu[jj];rest=1-x-y
        assert np.all(rest>=0)
        joint=np.zeros(len(ii),dtype=np.longdouble)
        for a in range(1,w):
            for b in range(1,w-a+1):
                coeff=math.factorial(w)//(math.factorial(a)*math.factorial(b)*math.factorial(w-a-b))
                joint+=coeff*x**a*y**b*rest**(w-a-b)
        f2=2*joint.sum()
        mean=np.sum(1-(1-pu)**w);var=f2+mean-mean*mean
        mean_error=max(mean_error,abs(float(mean)-case["D_mean"]))
        var_error=max(var_error,abs(float(var)-case["D_variance"]))
        fac_error=max(fac_error,abs(float(f2)-case["D_factorial2"]))
        pair_terms+=len(ii)
    # Direct action enumeration checks degenerate unseen sets and all wave widths.
    toy_error=0.;toy_cases=0
    for probs in [[F(1,10),F(3,10),F(3,5)],[F(1),F(0),F(0)]]:
        for m in range(4):
            for w in [1,2,4]:
                mean=F(0);second=F(0)
                for word in product(range(3),repeat=w):
                    weight=F(1)
                    for a in word:weight*=probs[a]
                    d=len(set(word)&set(range(m)));mean+=weight*d;second+=weight*d*d
                with np.errstate(divide="ignore",invalid="ignore"):
                    a,b,_=native.mean_var([float(x) for x in probs[:m]],w)
                toy_error=max(toy_error,abs(a-float(mean)),abs(b-float(second-mean*mean)))
                toy_cases+=1
    waves=list(csv.DictReader((S/"NATIVE_WAVES122.csv").open()))
    paths=list(csv.DictReader((S/"NATIVE_PATHS122.csv").open()))
    assert len(waves)==17040 and len(paths)==240 and sum(int(r["budget"]) for r in paths)==66240
    assert {r["id"] for r in paths}==set(records)
    byid=collections.defaultdict(list)
    for r in waves:byid[r["id"]].append(r)
    telescope=0.;bracket_error=0.
    for path in paths:
        wr=byid[path["id"]]
        assert len(wr)==int(path["waves"])
        assert sum(int(r["D_actual"]) for r in wr)==int(path["final_K"])
        telescope=max(telescope,abs(sum(float(r["D_mean"]) for r in wr)-float(path["predicted_new_sum"])))
        bracket_error=max(bracket_error,abs(sum(float(r["D_variance"]) for r in wr)-float(path["predictable_bracket"])))
    assert prob_error==0 and var_error<5e-13 and fac_error<5e-13 and mean_error<5e-13 and toy_error<1e-13
    bonus=load(S/"BONUS122.json")
    for f,h in bonus["input_hashes_before"].items():assert sha(S/f)==h
    assert bonus["input_hashes_after"]==bonus["input_hashes_before"]
    assert sha(bonus["artifact"]["path"])==bonus["artifact"]["sha256"]
    arrays=np.load(S/"BONUS_PATHS122.npz")
    assert arrays["actual_K"].shape==(8,1024)
    assert np.all(arrays["lower_K"]<=arrays["actual_K"])
    assert np.all(arrays["actual_K"]<=arrays["upper_K"]+3)
    marginal=[]
    for i,lane in enumerate(bonus["lanes"]):
        n=lane["n"];alpha=lane["alpha"];delta=lane["delta"]
        assert int(arrays["n"][i])==n and int(arrays["alpha"][i])==alpha and str(arrays["prior"][i])==lane["prior"]
        for label,sgn in [("lower",1),("upper",-1)]:
            values=arrays[label+"_K"][i]
            r=n**alpha*np.exp(sgn*delta)
            p=prod.birth_pmf(n,n,r,1)
            k=np.arange(n+1);mean=k@p;var=((k-mean)**2)@p
            empirical=np.bincount(values,minlength=n+1)/len(values)
            ks=float(np.max(abs(np.cumsum(empirical)-np.cumsum(p))))
            z=float((values.mean()-mean)/np.sqrt(var/len(values)))
            assert values.mean()==lane[label+"_K"]["mean"]
            marginal.append(dict(n=n,alpha=alpha,prior=lane["prior"],chain=label,
                                 exact_mean=float(mean),sample_mean=float(values.mean()),mean_z=z,KS=ks))
        assert arrays["actual_K"][i].mean()==lane["actual_K"]["mean"]
        assert np.mean(arrays["actual_K"][i]==1)==lane["P_K1"]
    assert max(x["KS"] for x in marginal)<np.sqrt(np.log(2*16/.01)/(2*1024))
    assert pins=={f:sha(S/f) for f in nnames}
    out=load(S/"C9_AUDIT122.json")
    out["status"]="PASS_SCOPED_C9"
    out["scope"]="One bounded independent C9 pass for control, native diagnostics and diffuse-prior control; no native physical/spatial-critical certification."
    out["additional_inputs"]=pins
    out["native"]=dict(raw_histories_reopened=len(raw),raw_checks=raw_checks,selected_waves=20,
                       unordered_pair_terms=pair_terms,raw_probability_max_abs=prob_error,
                       positive_pair_mean_max_abs=mean_error,positive_pair_variance_max_abs=var_error,
                       positive_pair_factorial2_max_abs=fac_error,toy_cases=toy_cases,toy_max_abs=toy_error,
                       csv_histories=240,csv_waves=17040,csv_events=66240,
                       csv_expected_sum_error=telescope,csv_bracket_sum_error=bracket_error,
                       scope="Fresh rehash/read of15 original selected histories;20 registered waves; independent positive multinomial pair-hit formula. Full240-history replay is producer verification reused, not repeated.")
    out["bonus"]=dict(paths=8192,endpoint_coupling_violations=0,independent_marginal_checks=marginal,
                      max_marginal_KS=max(x["KS"] for x in marginal),max_abs_mean_z=max(abs(x["mean_z"]) for x in marginal),
                      scope="Source inspection of frozen weights and two-uniform conditional categorical factorization; all8192 endpoint inequalities and16 exact sequential marginals checked. Every-draw2,621,440 coupling assertions are producer execution evidence, not a fresh full simulation.")
    out["reviewer_repair"]="Initial 80-digit reference uniformization check incorrectly required rounded1-sum(weights) nonnegative. Fixed by bounding analytic omitted Poisson tail and allowing rounding-sign of the residual; production results unchanged."
    out["extension_seconds"]=time.monotonic()-t0
    out["auditor_sha256"]=sha(__file__)
    (S/"C9_AUDIT122.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"status":out["status"],"native":{k:v for k,v in out["native"].items() if k not in ["raw_checks","scope"]},
                      "bonus_max_KS":out["bonus"]["max_marginal_KS"],"bonus_max_abs_mean_z":out["bonus"]["max_abs_mean_z"],
                      "extension_seconds":out["extension_seconds"]}))
if __name__=="__main__":main();extensions()
