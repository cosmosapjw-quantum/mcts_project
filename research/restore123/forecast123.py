from common123 import *
import collections,concurrent.futures,platform,sys,os
# No target file is opened by this module. Prediction and evaluation are separate.
def fit():
    tr=np.load(S/'DEVELOPMENT_MARKS123.npz',allow_pickle=False)
    assert all(R['raw_receipts'][int(i)]['core'] in R['fit_cores'] for i in np.unique(tr['idx']))
    assert len(tr['mark'])==33120
    store=collections.defaultdict(list)
    for k,z in zip(tr['key'],tr['mark']):
        for p in pools(key_tuple(k)):store[p].append(float(z))
    flat=[];offset=[];sizes=[];level=[]
    for k in range(3*5*4*4*4):
        found=None
        for j,p in enumerate(pools(key_tuple(k))):
            a=store[p]
            if len(a)>=32 or (j==5 and a):found=(j,p,a);break
        assert found is not None,k
        j,p,a=found;offset.append(len(flat));sizes.append(len(a));level.append(j);flat.extend(a)
    z=np.array(flat,float);off=np.array(offset,np.int64);sz=np.array(sizes,np.int32);lev=np.array(level,np.int8)
    mean=np.array([z[i:i+n].mean() for i,n in zip(off,sz)]);sd=np.array([z[i:i+n].std() for i,n in zip(off,sz)])
    neg=np.array([(z[i:i+n]<0).mean() for i,n in zip(off,sz)])
    np.savez_compressed(S/'MARK_KERNEL123.npz',values=z,offset=off,size=sz,level=lev,mean=mean,sd=sd,negative=neg)
    meta=dict(status='FIT_DEVELOPMENT_ONLY',marks=len(tr['mark']),histories=len(np.unique(tr['idx'])),keys=len(off),fallback_levels={str(j):int((lev==j).sum()) for j in range(6)},min_pool=int(sz.min()),max_pool=int(sz.max()),fit_source_sha=sha(S/'DEVELOPMENT_MARKS123.npz'),kernel_sha=sha(S/'MARK_KERNEL123.npz'),fit_core=R['fit_cores'],features='beta index, count sector, Q bin, log(n*pi) bin, root mean bin; empirical values, deterministic registered fallback')
    dump(S/'FIT123.json',meta);return (z,off,sz,lev,mean,sd,neg)
def choose(p,rng,w=4):
    # Binary search vectorized across particles and draws; each row has its own law.
    cdf=np.cumsum(p,axis=1);cdf[:,-1]=1.
    u=rng.random((len(p),w));lo=np.zeros_like(u,dtype=np.int32);hi=np.full_like(lo,p.shape[1]);rows=np.arange(len(p))[:,None]
    while np.any(lo<hi):
        mid=(lo+hi)//2;v=cdf[rows,np.minimum(mid,p.shape[1]-1)];go=(u>=v)&(lo<hi)
        hi=np.where((u<v)&(lo<hi),mid,hi);lo=np.where(go,mid+1,lo)
    assert np.max(lo)<p.shape[1]
    return lo
def roll(x,prior,N0,W0,kernel,P,seed):
    z,off,sz,lev,_,_,_=kernel
    ss=np.random.SeedSequence([seed,x['idx'],x['t']]);ra,rm=[np.random.default_rng(s) for s in ss.spawn(2)]
    n=len(prior);pr=prior.astype(np.float32);pb=pbin(prior);N=np.tile(N0,(P,1));W=np.tile(W0,(P,1));row=np.arange(P)[:,None];K0=int((N0>0).sum())
    hist=np.zeros((3,17),dtype=np.int32);fallback=np.zeros(6,dtype=np.int64)
    maxnorm=0.;mark_stats=np.zeros((4,2,3))
    for i in range(4):
        t=x['t']+4*i;Q=W.astype(np.float32)/np.maximum(N,1).astype(np.float32)
        p=soft(score(N,W,pr,x['c'],t),x['beta'])
        maxnorm=max(maxnorm,float(np.max(abs(p.sum(1)-1))))
        a=choose(p,ra);cnt=N[row,a];qb=bins(Q[row,a]);gb=bins(W.sum(1)/max(t,1))[:,None]
        k=code_key(x['beta_index'],sector(cnt),qb,pb[a],gb)
        v=z[off[k]+np.floor(rm.random(k.shape)*sz[k]).astype(np.int64)]
        fallback+=np.bincount(lev[k].ravel(),minlength=6)
        for sector_id in [0,1]:
            mask=(cnt>0)==bool(sector_id);vals=v[mask]
            mark_stats[i,sector_id]=[len(vals),vals.sum(),(vals<0).sum()]
        np.add.at(N,(row,a),1);np.add.at(W,(row,a),v)
        assert np.all(N.sum(1)==t+4)
        if i+1 in R['horizons']:
            h=R['horizons'].index(i+1);D=(N>0).sum(1)-K0
            assert np.min(D)>=0 and np.max(D)<=min(4*(i+1),n-K0)
            hist[h]=np.bincount(D,minlength=17)
    return hist,fallback,maxnorm,mark_stats
# Globals initialized once per process from prefix-only archive and immutable fitted kernel.
def init():
    global arr,ker
    arr=np.load(S/'PREFIX_STATES123.npz',allow_pickle=False)
    d=np.load(S/'MARK_KERNEL123.npz',allow_pickle=False)
    ker=tuple(d[k] for k in ['values','offset','size','level','mean','sd','negative'])
def work(x):
    start=time.monotonic();k=x['key'];N,W,pr,p=(arr[k+'_'+f] for f in ['N','W','pr','p'])
    assert N.sum()==x['t'] and len(N)==x['n'] and x['initial_K']==int((N>0).sum())
    q=soft(score(N,W,pr,x['c'],x['t']),x['beta']);assert np.max(abs(q-p))<=1e-10
    F=pmf_columns(p,N==0,16);base=F[:,[4,8,16]].T.copy()
    mu,var=stats(base[0]);err=[abs(mu-x['mean_ref']),abs(var-x['var_ref'])]
    assert max(err)<=1e-10,(x,err)
    candidate=base.copy();hist=np.full((2,3,17),-1,np.int32);fallback=np.zeros(6,np.int64);maxnorm=0.;markstats=np.zeros((2,4,2,3))
    if x['beta_index']>0:
        for b,seed in enumerate(R['seeds']):
            hist[b],f,norm,markstats[b]=roll(x,pr,N,W,ker,R['particles_per_batch'],seed)
            fallback+=f;maxnorm=max(maxnorm,norm)
        assert np.all(hist.sum(2)==R['particles_per_batch'])
        candidate[1:]=hist[:,1:].sum(0)/(2*R['particles_per_batch'])
    assert np.max(abs(candidate.sum(1)-1))<1e-10 and candidate.min()>=0
    return base,candidate,hist,fallback,maxnorm,err,markstats,time.monotonic()-start
def main():
    start=time.monotonic();fit();x=read(S/'PREFIXES123.json')
    assert len(x)==480 and sum(y['beta_index']>0 for y in x)==320
    ex=read(S/'EXTRACT123.json');assert all(sha(S/f)==ex['files'][f] for f in ['PREFIX_STATES123.npz','PREFIXES123.json','DEVELOPMENT_MARKS123.npz'])
    before={f:sha(S/f) for f in ['REGISTRATION.json','THEORY_REGISTERED123.md','PREFIX_STATES123.npz','PREFIXES123.json','DEVELOPMENT_MARKS123.npz','MARK_KERNEL123.npz','forecast123.py','common123.py']}
    out=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8,initializer=init) as pool:
        for i,y in enumerate(pool.map(work,x,chunksize=2)):
            out.append(y)
            if (i+1)%48==0:print('FORECAST',i+1,'elapsed',round(time.monotonic()-start,2),flush=True)
    base,cand,hist,fb,norm,err,marks,seconds=map(np.asarray,zip(*out))
    assert np.sum(fb)==320*2*2048*16
    assert all(sha(S/k)==v for k,v in before.items())
    np.savez_compressed(S/'FORECAST123.npz',key=np.array([y['key'] for y in x]),baseline=base,candidate=cand,hist=hist,level_counts=fb,markstats=marks,seconds=seconds)
    pos=np.array([y['beta_index']>0 for y in x])
    pmc=hist[pos]/R['particles_per_batch'];pairTV=.5*np.abs(pmc[0:,0]-pmc[0:,1]).sum(-1)
    firstTV=.5*np.abs(pmc.mean(1)[:,0]-base[pos,0]).sum(-1)
    report=dict(status='PASS_IMPLEMENTATION_FORECASTS',prefixes=len(x),exact_pmf=1440,positive_beta_prefixes=int(pos.sum()),particle_paths=int(pos.sum())*2*R['particles_per_batch'],simulated_draws=int(fb.sum()),max_normalization=float(max(norm)),max_one_wave_mean_error=float(err[:,0].max()),max_one_wave_variance_error=float(err[:,1].max()),sample_first_wave_tv_mean=float(firstTV.mean()),sample_first_wave_tv_max=float(firstTV.max()),batch_tv_mean=pairTV.mean(0).tolist(),batch_tv_max=pairTV.max(0).tolist(),fallback_counts=fb.sum(0).tolist(),inputs=before,output_sha=sha(S/'FORECAST123.npz'),elapsed_seconds=time.monotonic()-start,workers=8,python=sys.version,numpy=np.__version__,hardware=platform.platform(),scope='No TARGETS123.json read; 1-wave exact, beta0 exact; empirical model surrogate only.')
    dump(S/'FORECAST_RECEIPT123.json',report);print('FORECAST COMPLETE',json.dumps(report),flush=True)
if __name__=='__main__':main()
