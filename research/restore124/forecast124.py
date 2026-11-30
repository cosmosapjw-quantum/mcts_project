from pathlib import Path
import sys,time
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore123_20261130'
sys.path.insert(0,str(O))
import common123 as C
from forecast123 import choose
from acquire124 import R,sha,read,dump
def roll(x,pr,N0,W0,field,ker,P,seed,mode):
    rng=np.random.SeedSequence([seed,x['idx'],x['t']]);ra,rm=[np.random.default_rng(s) for s in rng.spawn(2)]
    N=np.tile(N0,(P,1));W=np.tile(W0,(P,1));pb=C.pbin(pr);row=np.arange(P)[:,None];K0=int((N0>0).sum())
    z,off,sz=ker;hist=np.zeros((3,17),np.int32);ns=0;norm=0.
    for i in range(4):
        t=x['t']+4*i;Q=W.astype(np.float32)/np.maximum(N,1).astype(np.float32)
        p=C.soft(C.score(N,W,pr,x['c'],t),x['beta']);norm=max(norm,float(np.max(abs(p.sum(1)-1))))
        a=choose(p,ra);cnt=N[row,a]
        k=C.code_key(x['beta_index'],C.sector(cnt),C.bins(Q[row,a]),pb[a],C.bins(W.sum(1)/max(t,1))[:,None])
        u=rm.random(k.shape)
        marks=z[off[k]+np.floor(u*sz[k]).astype(np.int64)]
        if mode=='field':
            unseen=cnt==0;marks[unseen]=field[a[unseen],np.floor(u[unseen]*4).astype(int)]
            ns+=int(unseen.sum())
        assert np.isfinite(marks).all()
        np.add.at(N,(row,a),1);np.add.at(W,(row,a),marks)
        assert np.all(N.sum(1)==t+4)
        if i+1 in R['horizons']:
            h=R['horizons'].index(i+1);D=(N>0).sum(1)-K0
            hist[h]=np.bincount(D,minlength=17)
    return hist,ns,norm
def main():
    st=time.monotonic()
    ex=read(S/'EXTRACT124.json');inputs={k:sha(S/k) for k in ['FIELD124.npz','PREFIXES124.json','PREFIX_STATES124.npz']}
    assert all(ex['files'][k]==v for k,v in inputs.items())
    kd=np.load(O/'MARK_KERNEL123.npz');ker=tuple(kd[k] for k in ['values','offset','size'])
    assert sha(O/'MARK_KERNEL123.npz')==R['source_hashes'][str((O/'MARK_KERNEL123.npz').relative_to(B))]
    a=np.load(S/'PREFIX_STATES124.npz');f=np.load(S/'FIELD124.npz')['mark'];xs=read(S/'PREFIXES124.json')
    allbase=[];allh=[];allp=[];field_use=0;maxnorm=0
    for x in xs:
        k=x['key'];N,W,pr,p,legal=[a[k+'_'+s] for s in ['N','W','pr','p','legal']]
        assert np.max(abs(C.soft(C.score(N,W,pr,x['c'],x['t']),x['beta'])-p))<1e-12
        base=C.pmf_columns(p,N==0,16)[:,[4,8,16]].T.copy();allbase.append(base)
        hh=np.zeros((2,2,3,17),np.int32)
        for m,mode in enumerate(['empirical','field']):
            for b,seed in enumerate(R['particle_seeds']):
                hh[m,b],ns,norm=roll(x,pr,N,W,f[x['g'],legal],ker,R['particles'],seed,mode);field_use+=ns;maxnorm=max(maxnorm,norm)
        assert np.all(hh.sum(-1)==R['particles'])
        pm=hh.sum(1)/(2*R['particles']);pm[:,0]=base[0]
        allh.append(hh);allp.append(pm)
    out=S/'FORECAST124.npz';np.savez_compressed(out,keys=np.array([x['key'] for x in xs]),baseline=np.array(allbase),hist=np.array(allh),models=np.array(allp))
    rec=dict(status='PASS_SCOPED',prefixes=len(xs),particle_paths=len(xs)*2*2*R['particles'],sampled_draws=len(xs)*2*2*R['particles']*16,field_mark_draws=field_use,exact_baseline_pmfs=len(xs)*3,max_normalization=maxnorm,inputs=inputs,output_sha=sha(out),seconds=time.monotonic()-st,scope='Forecast loads only prefixes and independent field; R123 kernel unchanged; no TARGETS124 read.')
    dump(S/'FORECAST_RECEIPT124.json',rec);print(rec,flush=True)
if __name__=='__main__':main()
