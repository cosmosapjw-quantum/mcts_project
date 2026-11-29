from pathlib import Path
import csv,json,gzip,hashlib,math,time,sys,itertools,functools
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent;Q=B/'mqft_restore113_20261129';F=np.float32
reg=json.loads((S/'REGISTRATION.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,x): (S/name).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
def tv(a,b):return float(np.abs(a-b).sum()/2)
def normalize(a):return a/a.sum()
def soft(a):return normalize(np.exp(a-np.max(a)))
def clip_simplex(q):
    z=np.maximum(q,0)
    return normalize(z)
def binom(p,w):
    return np.stack([math.comb(w,k)*p**k*(1-p)**(w-k) for k in range(w+1)],axis=1)
def moments(p,d,w):
    # d_i(0)=0. Exact expectation and covariance by binomial marginal / two-cell multinomial.
    p=np.asarray(p,float); d=np.asarray(d,float)[:,:w+1]
    assert np.all(d[:,0]==0) and abs(p.sum()-1)<1e-12
    m=binom(p,w);e=(m*d).sum(1)
    diag=(m*d*d).sum(1)
    cross=np.zeros((len(p),len(p)));left=np.maximum(0,1-p[:,None]-p[None,:])
    for k in range(1,w+1):
        for l in range(1,w-k+1):
            c=math.factorial(w)/(math.factorial(k)*math.factorial(l)*math.factorial(w-k-l))
            v=d[:,k]*p**k; u=d[:,l]*p**l
            cross+=c*v[:,None]*u[None,:]*left**(w-k-l)
    np.fill_diagonal(cross,diag)
    return e,cross-e[:,None]*e[None,:]
def table(p,u,g,w=4):
    # Given block allocations K_B, within-block allocations independent.
    n=g.max()+1;pb=np.bincount(g,p,minlength=n);m=np.empty((n,w+1));v=np.empty_like(m)
    for b in range(n):
        q=p[g==b]/pb[b];a=u[g==b];base=a[:,0].sum();d=a-a[:,:1]
        for k in range(w+1):
            mean,cov=moments(q,d,k);m[b,k]=base+mean.sum();v[b,k]=max(0,float(cov.sum()))
    e,c=moments(pb,m-m[:,:1],w)
    c+=np.diag((binom(pb,w)*v).sum(1))
    return m[:,0]+e,c,pb,m,v
def forecast(e,c):
    mu=e.sum();v=float(c.sum());assert v>=-1e-10*mu**2
    cv2=max(v,0)/mu**2; r=e/mu
    raw=r-c.sum(1)/mu**2+r*cv2;assert abs(raw.sum()-1)<1e-11
    q=clip_simplex(raw)
    return r,q,raw,cv2
def score(n,w,pr,t):
    n=n.astype(F);w=w.astype(F)
    q=np.divide(w,n,out=np.zeros_like(w),where=n>0)
    return (q+F(1.4)*pr*np.sqrt(F(t))/(F(1)+n)).astype(float)
@functools.lru_cache(maxsize=1)
def multisets(n):
    # lexicographic combinations with repetition, each repeated action rank 1..4
    a=np.array(list(itertools.combinations_with_replacement(range(n),4)),dtype=np.int16)
    r=np.ones(a.shape,np.int8)
    for j in range(1,4):r[:,j]+=np.sum(a[:,:j]==a[:,j,None],axis=1).astype(np.int8)
    mult=(24//np.prod(r,axis=1)).astype(np.int8)
    assert len(a)==math.comb(n+3,4) and mult.sum(dtype=np.int64)==n**4
    return a,r,mult
def enumerate_mean(p,u):
    # sparse updates of normalized weights; no dense n-vector per multiset.
    a,r,mult=multisets(len(p));d=u-u[:,:1]
    # Small supports can have all baseline mass removed: use direct positive sums.
    if len(p)<=5:
        k=np.stack([(a==i).sum(1) for i in range(len(p))],1)
        ww=u[np.arange(len(p))[None,:],k];s=ww.sum(1);pr=mult*np.prod(p[a],axis=1);tot=pr.sum()
        e=pr@ww;mu=pr@s;dd=s-mu;cov=(pr*dd)@ww
        return (pr/s)@ww,e,cov,float(pr@(dd**2)),tot,len(a)
    base=u[:,0];s0=base.sum();tot=iv=0.;ev=np.zeros(len(p));ed=np.zeros(len(p));eds=np.zeros(len(p));eD=eD2=0.
    for j in range(0,len(a),100000):
        aa=a[j:j+100000];rr=r[j:j+100000];w=mult[j:j+100000]*np.prod(p[aa],axis=1)
        last=np.concatenate([aa[:,:-1]!=aa[:,1:],np.ones((len(aa),1),bool)],1)
        dd=np.where(last,d[aa,rr],0.);D=dd.sum(1)
        den=s0-np.where(last,base[aa],0.).sum(1)+np.where(last,u[aa,rr],0.).sum(1)
        assert np.min(den)>0
        y=w/den;tot+=w.sum();iv+=y.sum()
        eD+=w@D;eD2+=w@(D*D)
        for k in range(4):
            ev+=np.bincount(aa[:,k],weights=y*dd[:,k],minlength=len(p))
            ed+=np.bincount(aa[:,k],weights=w*dd[:,k],minlength=len(p))
            eds+=np.bincount(aa[:,k],weights=w*D*dd[:,k],minlength=len(p))
    return base*iv+ev,base*tot+ed,eds-ed*eD,eD2-eD**2,tot,len(a)
def groupmap(actions,b):
    xy=np.stack([(actions//9)//b,(actions%9)//b],1)
    cells,g=np.unique(xy,axis=0,return_inverse=True)
    G=(np.arange(len(cells))[:,None]==g[None,:]).astype(float)
    return cells,g,G
def tests():
    from fractions import Fraction as Z
    p=np.array([1/3,2/3]);u=np.array([[1,2,4,5,7],[3,2,3,6,8]],float)
    mean,e,c,var,mass,n=enumerate_mean(p,u);ee,C=moments(p,u-u[:,:1],4);ee+=u[:,0]
    r,q,raw,cv2=forecast(ee,C)
    assert np.max(abs(mean-np.array([18841/51030,32189/51030])))<1e-14
    assert np.max(abs(r-np.array([223/634,411/634])))<1e-14
    assert np.max(abs(raw-np.array([23498983/63710026,40211043/63710026])))<1e-14
    assert abs(cv2-1004/100489)<1e-14
    rng=np.random.default_rng(11869);maxe=0.;ncheck=0
    for n0 in range(1,6):
        for k in range(20):
            p=normalize(rng.random(n0));u=np.exp(rng.normal(size=(n0,5))*2)
            e,c=moments(p,u-u[:,:1],4);e+=u[:,0]
            a,b,cc,v,mass,N=enumerate_mean(p,u);r,q,raw,cv2=forecast(e,c)
            brute=np.zeros(n0);raw1=np.zeros(n0);raw2=np.zeros((n0,n0))
            for aa in itertools.product(range(n0),repeat=4):
                nn=np.bincount(aa,minlength=n0);pr=float(np.prod(p[list(aa)]));ww=u[np.arange(n0),nn]
                brute+=pr*normalize(ww);raw1+=pr*ww;raw2+=pr*np.outer(ww,ww)
            err=max(np.max(abs(brute-a)),np.max(abs(raw1-e)),np.max(abs(raw2-np.outer(raw1,raw1)-c)))/(1+np.max(u)**2)
            maxe=max(maxe,float(err));assert err<1e-12
            assert tv(a,r)<=math.sqrt(cv2)/2+1e-12 and tv(a,q)<=cv2+1e-12
            assert tv(a,q)<=tv(a,raw)+1e-12
            g=np.arange(n0)//2;ee,C,pb,_,_=table(p,u,g);G=(np.arange(len(pb))[:,None]==g[None,:]).astype(float)
            assert np.max(abs(ee-G@e))/(1+np.max(u))<1e-12 and np.max(abs(C-G@c@G.T))/(1+np.max(u)**2)<1e-12
            ncheck+=1
    # exact constant weights and signed clipping check
    a,e,c,var,mass,n=enumerate_mean(np.array([1.]),np.ones((1,5)))
    assert a[0]==1 and var==0
    raw=np.array([-.3,.5,.8]);q=clip_simplex(raw);target=np.array([.2,.2,.6])
    assert tv(q,target)<=tv(raw,target)
    return dict(synthetic_ordered_cases=ncheck,max_scaled_moment_error=maxe,wolfram_rational_control='PASS',singleton='PASS',clipping='PASS')
def extract(st):
    raw=reg['raw_receipts'][st['raw_path']];path=B/st['raw_path'];assert sha(path)==raw['sha256']
    x=json.load(gzip.open(path,'rt'));tr=x['trace'];t=st['clock'];events=tr['events'];a=np.array([r['action'] for r in st['branch_response_records']],int)
    assert np.array_equal(np.sort(a),np.flatnonzero(np.array(tr['board'])==0))
    ix={int(v):i for i,v in enumerate(a)}
    N=np.zeros(len(a),np.int32);W=np.zeros(len(a))
    pr=np.array(tr['cuts'][0]['prior'],F)[a]
    for ev in events[:t]:
        i=ix[ev['actions'][0]];N[i]+=1;W[i]+=ev['root_value']
    assert np.array_equal(N,[r['pre_n'] for r in st['branch_response_records']])
    m=np.array([r['marks'] for r in st['branch_response_records']]);assert np.max(abs(m))<=1
    p=np.array([r['p'] for r in st['branch_response_records']])
    l=events[t]['root_selection']['law'];l2=events[t+4]['root_selection']['law']
    assert l['actions']==l2['actions']==a.tolist() and l['kind']==l2['kind']=='iid' and l['logit_h']==l2['logit_h']==0
    assert abs(l['beta_p']-10/3)<1e-14 and l2['beta_p']==l['beta_p'] and all(l['active']) and all(l2['active'])
    z=score(N,W,pr,t);ep=float(np.max(abs(z-np.array(l['scores']))));pp=tv(soft(z*10/3),p);assert ep<3e-6 and pp<2e-12 and tv(p,np.array(l['p']))<2e-12
    kk=np.zeros(len(a),int)
    for ev in events[t:t+4]:
        i=ix[ev['actions'][0]];j=kk[i]
        assert ev['root_value']==m[i,j] and ev['actions']==st['branch_response_records'][i]['paths'][j]
        kk[i]+=1
    def weights(m):
        w=W.copy();zs=[]
        for k in range(5):
            if k:w+=m[:,k-1]
            zs.append(score(N+k,w,pr,t+4)*10/3)
        return np.stack(zs,1)
    zt=weights(m);zi=weights(np.repeat(m[:,:1],4,axis=1));shift=max(float(zt.max()),float(zi.max()))
    u=np.exp(zt-shift);ui=np.exp(zi-shift)
    actual=np.array(l2['p']);post=tv(normalize(u[np.arange(len(a)),kk]),actual)
    assert post<2e-12
    return a,p,u,ui,zt,actual,dict(pre_score=ep,pre_tv=pp,post_tv=post)
def main():
    assert sha(S/'THEORY_REGISTERED118.md')==reg['contract_sha']
    for p,h in reg['source_hashes'].items():assert sha(B/p)==h
    t0=time.monotonic();test=tests();print('TESTS',test,flush=True)
    states=json.loads((Q/'WAVE113.json').read_text())['states'];rows=[];records=[];arrays={};err={};total=0;states=sorted(states,key=lambda s:(s['legal'],s['family'],s['core'],s['clock']))
    def ck(k,v,tol=1e-10):
        err[k]=max(err.get(k,0.),float(abs(v)));assert abs(v)<=tol,(k,v,tol)
    for st in states:
        a,p,u,ui,zt,actual,checks=extract(st)
        for k,v in checks.items():ck(k,v,3e-6 if k=='pre_score' else 2e-12)
        e,c=moments(p,u-u[:,:1],4);e+=u[:,0]
        ei,ci=moments(p,ui-ui[:,:1],4);ei+=ui[:,0]
        ref,ee,cc,v,mass,ns=enumerate_mean(p,u);total+=ns
        ck('norm',mass-1);ck('predict_norm',ref.sum()-1);ck('mean_weight',np.max(abs(e-ee)));ck('cov_weight_total',np.max(abs(c.sum(1)-cc)));ck('var_partition',c.sum()-v)
        pr,pq,raw,cv2=forecast(e,c);ri,qi,rawi,cvi2=forecast(ei,ci)
        # Exact event probability that branch rank differs from first mark.
        m=np.array([r['marks'] for r in st['branch_response_records']])
        first=np.array([next((j+1 for j,x in enumerate(row) if x!=row[0]),5) for row in m])
        coef=np.array([1.,0,0,0,0])
        for pi,k0 in zip(p,first):
            coeff=np.array([pi**k/math.factorial(k) if k<k0 else 0 for k in range(5)])
            coef=np.convolve(coef,coeff)[:5]
        event=max(0.,1-24*coef[4]);assert event<=1+1e-12
        # E softmax vs softmax E logit, additional simple comparator.
        plug=soft(np.sum(binom(p,4)*zt,axis=1))
        prev=None
        sid=f"g{st['family']}_c{st['core']:02d}_t{st['clock']}"
        records.append(dict(id=sid,family=st['family'],core=st['core'],clock=st['clock'],legal=len(a),multisets=ns,cv2=cv2,event_bound=event,checks=checks))
        for b in [1,2,4,8,16]:
            cells,g,G=groupmap(a,b)
            be,bc,pb,mm,vv=table(p,u,g)
            ck('block_mean',np.max(abs(be-G@e)));ck('block_cov',np.max(abs(bc-G@c@G.T)))
            r,q,qr,bcv2=forecast(be,bc)
            ck('block_cv',bcv2-cv2)
            ck('annealed_tower',tv(r,G@pr))
            ck('signed_corrected_tower',tv(qr,G@raw))
            exact=G@ref;real=G@actual
            if prev is not None:
                oldcells,oldref=prev;lookup={tuple(v):i for i,v in enumerate(cells)}
                idx=np.array([lookup[tuple(v//2)] for v in oldcells])
                ck('exact_nested_projection',tv(np.bincount(idx,oldref,minlength=len(exact)),exact))
            prev=(cells,exact)
            ar=tv(exact,r);aq=tv(exact,q);signed=tv(exact,qr)
            br=min(1.,math.sqrt(cv2)/2);bq=min(1.,cv2)
            ck('annealed_bound_excess',max(0.,ar-br));ck('corrected_bound_excess',max(0.,aq-bq));ck('clipping_excess',max(0.,aq-signed))
            iid_err=tv(exact,G@ri);iid_bound=min(1.,event+math.sqrt(cvi2)/2);ck('iid_annealed_bound_excess',max(0.,iid_err-iid_bound))
            chosen=q if bq<br else r;cert=min(br,bq);actualerr=tv(exact,chosen)
            rows.append(dict(id=sid,family=st['family'],core=st['core'],clock=st['clock'],b=b,blocks=len(cells),legal=len(a),tv_frozen=tv(exact,pb),tv_plugin=tv(exact,G@plug),tv_annealed=ar,tv_corrected=aq,tv_iid_first_annealed=iid_err,tv_chosen=actualerr,bound_annealed=br,bound_corrected=bq,bound_chosen=cert,bound_iid=iid_bound,negative_raw=int(np.sum(qr<0)),realized_exact_mean_tv=tv(real,exact),realized_chosen_tv=tv(real,chosen),realized_frozen_tv=tv(real,pb),micro_weights=5*len(a),table_values=11*len(cells),**checks))
            arrays[sid+f'_b{b}_mean']=exact;arrays[sid+f'_b{b}_actual']=real;arrays[sid+f'_b{b}_table_mean']=mm;arrays[sid+f'_b{b}_table_var']=vv;arrays[sid+f'_b{b}_block_p']=pb;arrays[sid+f'_b{b}_cov']=bc
        if len(records)%8==0:print('STATES',len(records),'multisets',total,'seconds',round(time.monotonic()-t0,2),flush=True)
    with (S/'ROWS118.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    np.savez_compressed(S/'TABLES118.npz',**arrays)
    group=[]
    for family in (0,1):
        for clock in (16,64):
            for b in (1,2,4,8,16):
                rr=[r for r in rows if (r['family'],r['clock'],r['b'])==(family,clock,b)]
                fields=['tv_frozen','tv_plugin','tv_annealed','tv_corrected','tv_iid_first_annealed','tv_chosen','bound_chosen','realized_exact_mean_tv','realized_chosen_tv','realized_frozen_tv']
                group.append(dict(family=family,clock=clock,b=b,states=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in fields}))
    z=[r for r in rows if r['b']==1]
    out=dict(status='PASS_BOUNDED',states=len(records),raw_histories=len(reg['raw_receipts']),new_native_searches=0,multisets=total,wave_scale_rows=len(rows),checks=err,tests=test,corrected_better_fine=sum(r['tv_corrected']<r['tv_annealed']-1e-12 for r in z),certified_001_fine=sum(r['bound_chosen']<=.01 for r in z),certified_005_fine=sum(r['bound_chosen']<=.05 for r in z),max_chosen_tv_fine=max(r['tv_chosen'] for r in z),max_chosen_bound_fine=max(r['bound_chosen'] for r in z),max_cv2=max(r['cv2'] for r in records),negative_raw_rows=sum(r['negative_raw']>0 for r in rows),records=records,groups=group,array_sha=sha(S/'TABLES118.npz'),seconds=time.monotonic()-t0)
    dump('SUMMARY118.json',out);print('SUMMARY',json.dumps({k:v for k,v in out.items() if k not in ['records','groups']},default=lambda v:v.item()),flush=True)
if __name__=='__main__':main()
