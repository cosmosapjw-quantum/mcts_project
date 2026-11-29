"""R122 exact native wave discovery diagnostics; no native engine executions.
Run: python3 native122.py
All histories come from immutable REGISTRATION.json, R116 full engine/RNG audit reused.
Outputs: NATIVE_WAVES122.csv, NATIVE_PATHS122.csv, NATIVE122.json.
"""
from pathlib import Path
import csv, gzip, hashlib, json, math, platform, sys, time, collections
import numpy as np

S=Path(__file__).resolve().parent; B=S.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
REG=json.loads((S/'REGISTRATION.json').read_text())
assert sha(S/'THEORY_REGISTERED122.md')==REG['contract_sha']
ERR={}; COUNTS=collections.Counter(); SUBSET=[]

def check(name,a,b,tol=1e-10):
    d=float(np.max(np.abs(np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64))))
    ERR[name]=max(ERR.get(name,0.),d)
    assert math.isfinite(d) and d<=tol,(name,d,tol)
    return d

def mean_var(p,w):
    """Exact indicator mean and factorial second moment by power sums; no clipping."""
    p=np.asarray(p,dtype=np.float64)
    mu=float(np.sum(-np.expm1(w*np.log1p(-p)))) if len(p) else 0.
    powers={a:float(np.sum(p**a)) for a in range(1,w+1)}
    factorial=0.
    for a in range(1,w):
        for bb in range(1,w-a+1):
            coeff=(-1)**(a+bb)*math.factorial(w)/(math.factorial(a)*math.factorial(bb)*math.factorial(w-a-bb))
            factorial+=coeff*(powers[a]*powers[bb]-powers[a+bb])
    var=factorial+mu-mu*mu
    assert var>=-1e-10,(mu,var,w)
    return mu,var,factorial

def scalar_pairs(p,w):
    """Independent pairwise inclusion-exclusion in extended precision."""
    p=np.asarray(p,dtype=np.longdouble)
    f=-np.expm1(w*np.log1p(-p));mu=np.sum(f)
    pair=np.longdouble(0)
    for i in range(len(p)):
        pj=p[i+1:]
        joint=f[i]+f[i+1:]+np.expm1(w*np.log1p(-(p[i]+pj)))
        pair+=2*np.sum(joint)
    return float(mu),float(pair+mu-mu*mu),float(pair)

def wmean(rows,key):
    rr=[r for r in rows if r[key] is not None]
    return float(sum(r['width']*r[key] for r in rr)/sum(r['width'] for r in rr)) if rr else None

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def one(rc):
    p=B/rc['path'];before=sha(p);assert before==rc['sha256'] and p.stat().st_size==rc['bytes']
    with gzip.open(p,'rt') as f:header,row,end=map(json.loads,f)
    tr=row['trace'];sp=tr['spec'];rep=tr['replicas'][0]
    es=sorted(rep['events'],key=lambda e:e['root_selection']['clock'])
    budget=sp['budget'];assert budget==rc['budget']==len(es) and end['status']=='root_complete' and end['backups']==budget
    beta=float(sp['root_law']['beta_p'][0]);assert float(sp['root_law']['logit_h'])==rc['h']==0.
    c=np.float32(sp['c_puct']);L=rc['L'];N=L*L
    board=np.array(tr['root']['board']);leg=np.flatnonzero(board==0);n=len(leg)
    assert [e['root_selection']['law']['t'] for e in es]==list(range(budget))
    pr=np.zeros(N,dtype=np.float64)
    for ed in rep['cuts'][0]['edges']:pr[ed['action']]=ed['prior']
    assert np.all(pr[leg]>0) and abs(pr.sum()-1)<2e-6
    nn=np.zeros(N,dtype=np.int64);ww=np.zeros(N,dtype=np.float64)
    phases=collections.OrderedDict()
    for t,e in enumerate(es):phases.setdefault(e['phase'],[]).append(t)
    assert [len(v) for v in phases.values()]==[1,1,2]+[4]*((budget-4)//4)
    rows=[];marks=[]
    for wi,ix in enumerate(phases.values()):
        t=ix[0];w=len(ix);assert nn.sum()==t and ix==list(range(t,t+w))
        Q=ww.astype(np.float32)/np.maximum(nn,1).astype(np.float32)
        bonus=c*pr.astype(np.float32)*np.sqrt(np.float32(t))/(1+nn).astype(np.float32)
        scores=(Q+bonus).astype(np.float32)
        law0=es[t]['root_selection']['law'];pall=np.zeros(N,dtype=np.float64)
        for j in ix:
            e=es[j];law=e['root_selection']['law'];ac=np.asarray(law['actions'],dtype=int);ps=np.asarray(law['p'],dtype=float);ss=np.asarray(law['scores'],dtype=float)
            assert set(ac)==set(leg) and all(law['active']) and law['kind']=='iid' and law['proposal']=='p' and law['beta_p']==beta
            assert ac[law['picked']]==e['actions'][0]
            check('native_fp32_score',scores[ac],ss,1e-5)
            logw=beta*ss;logw-=logw.max();norm=np.sum(np.exp(logw));logp=logw-math.log(norm)
            check('probability_normalization',np.sum(ps),1.)
            check('softmax_probability',np.exp(logp),ps)
            check('softmax_logprob',logp,np.log(ps))
            check('picked_logprob',logp[law['picked']],law['log_p'])
            current=np.zeros(N);current[ac]=ps
            if j==t:pall=current
            else:check('quiescent_wave_frozen',current,pall)
        U=leg[nn[leg]==0];V=leg[nn[leg]>0];m=len(U);K=len(V);pu=pall[U];pU=float(np.sum(pu))
        mu,var,fac=mean_var(pu,w)
        uniform_mu=float(m*(-np.expm1(w*np.log1p(-pU/m)))) if m else 0.
        assert uniform_mu-mu>=-1e-10
        actual_actions=[es[j]['actions'][0] for j in ix]
        D=len(set(actual_actions)&set(U.tolist()))
        sr=scores[leg].astype(float);gaps=float(sr.max())-sr
        weights=np.exp(-beta*gaps);partition=float(weights.sum());partition2=float((weights*weights).sum())
        check('pmax_gap_partition',float(pall.max()),1/partition)
        check('collision_gap_partition',float(np.sum(pall*pall)),partition2/partition**2)
        reff=logreff=qeff=None
        if K and m:
            a=beta*scores[V].astype(float);b=beta*scores[U].astype(float)
            logav=float(a.max()+np.log(np.exp(a-a.max()).sum())-np.log(K))
            logau=float(b.max()+np.log(np.exp(b-b.max()).sum())-np.log(m))
            logreff=logav-logau;reff=math.exp(logreff)
            check('effective_ratio_mass',pU,m/(m+K*reff))
            if beta>0:qeff=logreff/beta
        qv=Q[V].astype(float)
        q1prob=1/(m+math.exp(beta)*K) if m else 0.
        q1_mass=m*q1prob;q1mu=float(m*(-np.expm1(w*np.log1p(-q1prob)))) if m else 0.
        r={'id':rc['id'],'raw_path':rc['path'],'L':L,'n':n,'core':rc['core'],'rep':rc['rep'],'beta_index':rc['beta_index'],'beta':beta,'budget':budget,'wave_index':wi,'t':t,'width':w,'K_before':K,'unvisited':m,'D_actual':D,'D_mean':mu,'D_variance':var,'D_factorial2':fac,'D_innovation':D-mu,'p_U':pU,'uniform_unseen_mean':uniform_mu,'Jensen_gap':uniform_mu-mu,'r_eff':reff,'log_r_eff':logreff,'q_eff':qeff,'pmax':float(pall.max()),'gap_partition':partition,'gap_partition2':partition2,'collision':float(np.sum(pall*pall)),'n_prior_max':float(n*pr.max()),'bonus_max':float(bonus[leg].max()),'bonus_logit_max':float(beta*bonus[leg].max()),'bonus_unsuppressed_logit_bound':float(beta*c*np.sqrt(t)*pr.max()),'visited_Q_min':float(qv.min()) if K else None,'visited_Q_max':float(qv.max()) if K else None,'visited_Q_mean':float(qv.mean()) if K else None,'visited_Q_sd':float(qv.std()) if K else None,'visited_Q_negative_fraction':float(np.mean(qv<0)) if K else None,'visited_Q_nonpositive_fraction':float(np.mean(qv<=0)) if K else None,'visited_Q_max_abs_from_one':float(np.max(np.abs(qv-1))) if K else None,'constant_q1_mass':q1_mass,'constant_q1_D_mean':q1mu,'constant_q1_mass_error':pU-q1_mass,'constant_q1_D_error':mu-q1mu}
        # Prespecified subset: first width4 wave for each L,beta,core0,rep0 (15), plus final width4 for each L,beta_index1,core0,rep0 (5).
        if rc['core']==0 and rc['rep']==0 and (t==4 or (rc['beta_index']==1 and t==budget-4)):
            sm,sv,sf=scalar_pairs(pu,w)
            check('direct_pair_mean',mu,sm);check('direct_pair_variance',var,sv);check('direct_pair_factorial2',fac,sf)
            SUBSET.append(dict(id=rc['id'],L=L,beta=beta,t=t,width=w,actions=leg.tolist(),unvisited=U.tolist(),probabilities=pall[leg].tolist(),scores=scores[leg].astype(float).tolist(),Q=Q[leg].astype(float).tolist(),N=nn[leg].tolist(),prior=pr[leg].tolist(),D_actual=D,D_mean=mu,D_variance=var,D_factorial2=fac,direct_pair_variance=sv,scalar_precision=str(np.finfo(np.longdouble))))
        for j in ix:
            e=es[j];a=e['actions'][0];z=float(e['root_value']);assert z==(-1)**len(e['actions'])*e['leaf_value']
            nn[a]+=1;ww[a]+=z;marks.append(z)
        r['K_after']=int(np.sum(nn[leg]>0));assert r['K_after']-K==D
        rows.append(r)
    finalK=int(np.sum(nn[leg]>0));sumD=sum(r['D_actual'] for r in rows);assert finalK==sumD
    expected=sum(r['D_mean'] for r in rows);bracket=sum(r['D_variance'] for r in rows);M=finalK-expected
    check('martingale_telescope',sum(r['D_innovation'] for r in rows),M)
    path={'id':rc['id'],'raw_path':rc['path'],'L':L,'n':n,'core':rc['core'],'rep':rc['rep'],'beta_index':rc['beta_index'],'beta':beta,'budget':budget,'rho':budget/n,'waves':len(rows),'final_K':finalK,'occupancy':finalK/n,'predicted_new_sum':expected,'martingale':M,'predictable_bracket':bracket,'martingale_square_minus_bracket':M*M-bracket,'martingale_over_sqrt_bracket':M/math.sqrt(bracket) if bracket>0 else None,'n_prior_max':float(n*pr.max()),'prior_max':float(pr.max()),'max_bonus':max(r['bonus_max'] for r in rows),'max_bonus_logit':max(r['bonus_logit_max'] for r in rows),'max_unsuppressed_bonus_logit':max(r['bonus_unsuppressed_logit_bound'] for r in rows),'marks_min':min(marks),'marks_max':max(marks),'marks_mean':float(np.mean(marks)),'marks_sd':float(np.std(marks)),'marks_negative_fraction':float(np.mean(np.array(marks)<0)),'marks_max_abs_from_one':float(np.max(np.abs(np.array(marks)-1))),'mean_D_per_wave':expected/len(rows),'mean_D_variance_per_wave':bracket/len(rows),'Jensen_gap_sum':sum(r['Jensen_gap'] for r in rows),'q1_conditional_D_error_sum':sum(r['constant_q1_D_error'] for r in rows)}
    for key in ['p_U','q_eff','log_r_eff','pmax','collision','bonus_max','bonus_logit_max','visited_Q_mean','visited_Q_sd','visited_Q_negative_fraction','visited_Q_nonpositive_fraction','visited_Q_max_abs_from_one','constant_q1_mass_error']:
        path['time_mean_'+key]=wmean(rows,key)
    after=sha(p);assert before==after
    COUNTS['histories']+=1;COUNTS['events']+=budget;COUNTS['waves']+=len(rows)
    return rows,path,dict(rc,sha256_before=before,sha256_after=after)

def main():
    start=time.time();reg_before=sha(S/'REGISTRATION.json');source_before={k:sha(B/k) for k in REG['source_hashes']}
    assert source_before==REG['source_hashes']
    waves=[];paths=[];receipts=[]
    for ix,rc in enumerate(REG['raw_receipts']):
        a,p,r=one(rc);waves.extend(a);paths.append(p);receipts.append(r)
        if (ix+1)%24==0:print('NATIVE122_PROGRESS',ix+1,COUNTS['events'],COUNTS['waves'],flush=True)
    assert COUNTS['histories']==240 and COUNTS['events']==66240 and len(SUBSET)==20
    groups=[]
    metrics=['final_K','occupancy','predicted_new_sum','martingale','predictable_bracket','martingale_square_minus_bracket','n_prior_max','max_bonus_logit','max_unsuppressed_bonus_logit','marks_mean','marks_sd','marks_negative_fraction','marks_max_abs_from_one','Jensen_gap_sum','q1_conditional_D_error_sum']+[k for k in paths[0] if k.startswith('time_mean_')]
    for L in sorted({r['L'] for r in paths}):
        for bi in range(3):
            rr=[r for r in paths if r['L']==L and r['beta_index']==bi];assert len(rr)==16
            cores=sorted({r['core'] for r in rr});assert len(cores)==8
            gg={'L':L,'n':sorted({r['n'] for r in rr}),'beta_index':bi,'beta':rr[0]['beta'],'paths':16,'geometry_blocks':8,'replicas_per_block':2,'metrics':{}}
            for key in metrics:
                vals=[]
                for core in cores:
                    v=[r[key] for r in rr if r['core']==core and r[key] is not None]
                    if v:vals.append(float(np.mean(v)))
                if vals:gg['metrics'][key]={'mean':float(np.mean(vals)),'geometry_block_se':float(np.std(vals,ddof=1)/np.sqrt(len(vals))),'blocks':vals}
            groups.append(gg)
    assert sha(S/'REGISTRATION.json')==reg_before and {k:sha(B/k) for k in source_before}==source_before
    write_csv(S/'NATIVE_WAVES122.csv',waves);write_csv(S/'NATIVE_PATHS122.csv',paths)
    result={'status':'PASS_IMPLEMENTATION_AND_FINITE_NATIVE_IDENTITIES','counts':dict(COUNTS),'new_native_searches':0,'checks':ERR,'tolerances':{'probability_identity_absolute':1e-10,'source_fp32_score':1e-5},'group_uncertainty':'Each L/beta: 8 geometry blocks, each the average of 2 replicas. Conditions share source streams/geometries; no independence claim across beta. SE is descriptive conditional on these geometry blocks, not a CLT certificate.','groups':groups,'scalar_audit_subset_design':'first width4 wave t4 of core0 rep0 for15 L/beta cells, plus final wave of beta_index1 core0 rep0 for5 sizes; chosen before diagnostics','scalar_audit_cases':SUBSET,'source':{'authority':'RESTORE69','parent_commit':REG['parent'],'registration_sha256_before':reg_before,'registration_sha256_after':sha(S/'REGISTRATION.json'),'theory_contract_sha256':REG['contract_sha'],'reused_full_native_audit':'RESTORE116 source_hashes AUDIT_L*_116.json; no RNG/backend rerun','dependencies':source_before,'raw_receipts_before_after':receipts},'outputs':{f:sha(S/f) for f in ['NATIVE_WAVES122.csv','NATIVE_PATHS122.csv']},'runtime':{'python':sys.version,'executable':sys.executable,'numpy':np.__version__,'platform':platform.platform(),'elapsed_seconds':time.time()-start,'command':'python3 native122.py','script_sha256':sha(__file__)},'scope':'Actual native h0 joint-budget trajectories. D moments are exact conditional wave quantities. State-dependent r_eff/q_eff are identities, not predictive autonomous closure; no fitted q. Equal positive marks/diffuse-prior asymptotic hypotheses are diagnosed, not assumed for native data. Negative group martingale offsets or large residuals are preserved. No original spatial criticality certification.','skill_context_used':'physmath-research-loop1.3.0 CODING_LOOP C2,C5-C8 and POLICY_INTEGRATION; parent owns control runs and C9 review.'}
    out=S/'NATIVE122.json';out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');assert json.loads(out.read_text())==result
    print('NATIVE122_COMPLETE',json.dumps({'counts':dict(COUNTS),'checks':ERR,'output_sha256':sha(out),'elapsed_seconds':time.time()-start}),flush=True)

if __name__=='__main__':main()
