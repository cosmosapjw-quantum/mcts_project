import csv,gzip,hashlib,json,math,time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
S=Path(__file__).resolve().parent; B=S.parent; R=B/'mqft_restore116_20261129'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
reg=json.loads((S/'REGISTRATION.json').read_text())
assert sha(S/'THEORY_REGISTERED.md')==reg['theory_sha']
def soft(v):return np.exp(v-logsumexp(v))
def tv(x,y):return float(.5*np.abs(x-y).sum())
def blocks(z,g,p,epss=(.01,.05)):
    # independent group normalization uses native logged p via bincount
    n=np.bincount(g); assert n.min()>0
    mu=np.bincount(g,weights=z)/n; dz=z-mu[g]
    m2=np.bincount(g,weights=dz**2)/n;m3=np.bincount(g,weights=dz**3)/n
    low=np.full(len(n),np.inf);high=-low.copy()
    np.minimum.at(low,g,z);np.maximum.at(high,g,z)
    r=high-low
    exact=high+np.log(np.bincount(g,weights=np.exp(z-high[g]))/n)
    target=np.bincount(g,weights=p)
    direct=soft(np.log(n)+exact)
    assert abs(target.sum()-1)<1e-8
    norm_err=tv(target,direct);assert norm_err<1e-8
    approx=np.stack([mu,mu+m2/2,mu+m2/2+m3/6])
    bounds=np.stack([r*r/8,r**3/24,r**4/96])
    err=np.abs(approx-exact);assert np.all(err<=bounds+5e-12),float(np.max(err-bounds))
    assert np.min(exact-mu)>-5e-12
    out={'nblocks':len(n),'nlegal':int(n.sum()),'max_range':float(r.max()),'native_direct_tv':norm_err,
         'max_bound_violation':float(np.max(err-bounds))}
    for i in range(3):
        a=soft(np.log(n)+approx[i]);actual=tv(direct,a)
        # Jensen makes first-order error one-sided, so oscillation <= max bound
        bound=math.tanh(float(bounds[i].max())/(4 if i==0 else 2))
        assert actual<=bound+5e-12
        out.update({f'tv{i+1}':actual,f'bound{i+1}':bound,f'fraction{i+1}_local01':float(np.mean(bounds[i]<=2*math.atanh(.01)))})
    for eps in epss:
        cap=2*math.atanh(eps);ok=bounds<=cap
        chosen=np.where(ok.any(0),ok.argmax(0),3)
        vals=np.vstack([approx,exact])[chosen,np.arange(len(n))]
        actual=tv(direct,soft(np.log(n)+vals))
        assert actual<=eps+5e-12
        key=str(int(eps*100))
        out.update({f'hybrid_tv{key}':actual,f'hybrid_exact{key}':float(np.mean(chosen==3)),
                    **{f'hybrid_order{j+1}_{key}':float(np.mean(chosen==j)) for j in range(3)}})
    return out,direct
def tests():
    rng=np.random.default_rng(271169)
    mx=0.;cases=0
    for k in [1,2,4,16,49]:
        for scale in [0.,.01,.1,1,3,10,100]:
            for _ in range(20):
                z=rng.normal(size=5*k)*scale;g=np.repeat(np.arange(5),k);p=soft(z)
                a,pr=blocks(z,g,p);b,pr2=blocks(z+17.25,g,p)
                mx=max(mx,tv(pr,pr2),abs(a['hybrid_tv1']-b['hybrid_tv1']))
                assert tv(pr,pr2)<1e-12
                cases+=1
    for v in [0,1,5,50,500]:
        z=np.array([v,-v,0,0,0,0],float);g=np.array([0,0,0,1,1,1]);blocks(z,g,soft(z));cases+=1
    # sharp TV control using two-point odds perturbation, base p=(1/(1+e^d/2),...)
    for d in [0.,.01,1.,5.,20.]:
        a=soft(np.array([-d/2,0.]));b=soft(np.array([d/2,0.]))
        assert abs(tv(a,b)-math.tanh(d/4))<1e-13;cases+=1
    return {'synthetic_cases':cases,'max_shift_tv':mx}
def main():
    start=time.monotonic();test=tests();print('UNIT',test,flush=True)
    rows=[];receipts=[];counts={};native_err=0.;tower_err=0.;total=0
    for L in (13,21):
        audit=R/f'AUDIT_L{L}_116.json';assert sha(audit)==reg['audits'][str(L)]
        aud=json.loads(audit.read_text());backend=json.loads((R/f'REGISTRATION_L{L}.json').read_text())['backend_sha']
        selected=[r for r in aud['raw_receipts'] if r['core'] in (0,1,6,7) and r['rep']==0]
        assert len(selected)==40
        counts[str(L)]=0
        for rc in selected:
            f=B/rc['path'];assert f.stat().st_size==rc['bytes'] and sha(f)==rc['sha256']
            with gzip.open(f,'rt') as h:hd,x,end=map(json.loads,h)
            assert hd['backend_sha']==backend and end['backups']==rc['budget']
            tr=x['trace'];ev=sorted(tr['replicas'][0]['events'],key=lambda e:e['root_selection']['clock'])
            assert len(ev)==rc['budget']; assert [e['root_selection']['law']['t'] for e in ev]==list(range(len(ev)))
            legal=np.flatnonzero(np.array(tr['root']['board'])==0)
            times=[t for t in range(len(ev)) if t in (0,1,2,4,len(ev)-4) or (t>=32 and t%32==0)]
            for t in times:
                law=ev[t]['root_selection']['law'];a=np.array(law['actions']);p=np.array(law['p']);s=np.array(law['scores'])
                assert np.array_equal(np.sort(a),legal) and np.all(law['active'])
                z=law['beta_p']*s+law['logit_h']*(a==law['source'])
                assert np.isfinite(z).all();ne=tv(p,soft(z));native_err=max(native_err,ne);assert ne<1e-8
                last=None
                for b in [2,4,8,16]:
                    cell=np.stack([(a//L)//b,(a%L)//b],axis=1)
                    uniq,g=np.unique(cell,axis=0,return_inverse=True)
                    o,pr=blocks(z,g,p)
                    if last is not None:
                        old,prob=last;lookup={tuple(v):j for j,v in enumerate(uniq)}
                        idx=np.array([lookup[tuple(v//2)] for v in old]);project=np.bincount(idx,weights=prob,minlength=len(pr))
                        te=tv(project,pr);tower_err=max(tower_err,te);assert te<1e-12
                    last=(uniq,pr)
                    if law['beta_p']==0 and law['logit_h']==0:
                        assert max(o['tv1'],o['tv2'],o['tv3'])<1e-12 and o['hybrid_exact1']==0
                    rows.append(dict(L=L,core=rc['core'],rep=rc['rep'],budget=rc['budget'],beta_index=rc['beta_index'],h=rc['h'],seed=rc['seed'],raw_id=rc['id'],t=t,b=b,**o))
                counts[str(L)]+=1
            receipts.append(rc)
            total+=len(ev)
        print('L',L,'wave snapshots',counts[str(L)],'total rows',len(rows),flush=True)
    with open(S/'ROWS.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (S/'RAW_RECEIPTS.json').write_text(json.dumps(receipts,indent=2))
    fields=['tv1','tv2','tv3','bound1','bound2','bound3','hybrid_tv1','hybrid_exact1','hybrid_tv5','hybrid_exact5']
    summary=[]
    for L in (13,21):
        for be in (0,1,2):
            for b in (2,4,8,16):
                rr=[r for r in rows if r['L']==L and r['beta_index']==be and r['b']==b]
                # Equal weight by history then wave-average (not independent draws).
                ids=sorted({r['raw_id'] for r in rr})
                avg={k:float(np.mean([np.mean([r[k] for r in rr if r['raw_id']==i]) for i in ids])) for k in fields}
                summary.append(dict(L=L,beta_index=be,b=b,histories=len(ids),waves=len(rr),**avg))
    d=dict(status='PASS_BOUNDED',histories=len(receipts),distinct_seed_streams=len({r['seed'] for r in receipts}),raw_backups_in_selected_histories=total,new_native_searches=0,selected_waves=counts,rows=len(rows),max_native_probability_tv=native_err,max_nested_projection_tv=tower_err,max_direct_tv=max(r['native_direct_tv'] for r in rows),max_bound_excess=max(r['max_bound_violation'] for r in rows),max_hybrid_tv1=max(r['hybrid_tv1'] for r in rows),max_hybrid_tv5=max(r['hybrid_tv5'] for r in rows),test=test,summary=summary,elapsed_s=time.monotonic()-start)
    (S/'SUMMARY.json').write_text(json.dumps(d,indent=2))
    print('RESULT',json.dumps({k:v for k,v in d.items() if k!='summary'}),flush=True)
if __name__=='__main__':main()
