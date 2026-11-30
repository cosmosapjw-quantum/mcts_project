from common123 import *
from fractions import Fraction as F
from itertools import product
import sys,gzip,importlib.util,collections
import forecast123 as forecast
start=time.monotonic()
ex=read(S/'EXTRACT123.json');fr=read(S/'FORECAST_RECEIPT123.json');ev=read(S/'EVALUATION123.json')
assert all(sha(S/k)==v for k,v in {**ex['files'],**fr['inputs'],**ev['inputs'],**ev['outputs']}.items())
assert sha(S/'FORECAST123.npz')==fr['output_sha']
pdat=np.load(S/'PREFIX_STATES123.npz');fdat=np.load(S/'FORECAST123.npz');d=np.load(S/'DEVELOPMENT_MARKS123.npz');ker=np.load(S/'MARK_KERNEL123.npz')
prefix=read(S/'PREFIXES123.json');target={x['key']:x for x in read(S/'TARGETS123.json')}
checks={};counts=collections.Counter()
def ck(k,x,y,tol=1e-10):
    err=float(np.max(np.abs(np.asarray(x,dtype=float)-np.asarray(y,dtype=float)),initial=0))
    checks[k]=max(checks.get(k,0.),err);assert err<=tol,(k,err,tol)
def enum(p,U,m):
    out=[F(0) for _ in range(m+1)]
    for word in product(range(len(p)),repeat=m):
        w=F(1)
        for i in word:w*=p[i]
        out[len(set(word)&set(U))]+=w;counts['exact_words']+=1
    return np.array(out,float)
for p in [[F(1,5),F(3,10),F(1,2)],[F(0),F(1,3),F(2,3)],[F(1)]]:
    for U in [[],list(range(len(p))),[0]]:
        for m in [0,1,2,4]:
            q=pmf_columns(np.array(p,float),[i in U for i in range(len(p))],m)[:,m];ck('exact_word_pmf',q,enum(p,U,m));counts['exact_cases']+=1
q=pmf_columns(np.array([.2,.3,.5]),[True,True,False],4)[:,4]
ck('wolfram_rational_control',q,[1/16,5247/10000,258/625,0,0])
def uniform(n,u,m):
    p=np.zeros(m+1);p[0]=1
    for j in range(m):
        k=np.arange(m+1);h=np.maximum(0,u-k)/n
        q=p*(1-h);q[1:]+=p[:-1]*h[:-1];p=q
    return p
# Independent coefficient convolution (EGF rather than binomial-coefficient matrix).
def convolution(p,U,m):
    C=np.zeros((m+1,m+1));fact=np.array([math.factorial(k) for k in range(m+1)],float)
    C[0]=float(np.sum(p[~U]))**np.arange(m+1)/fact
    for v in p[U]:
        g=v**np.arange(m+1)/fact;g[0]=0
        V=C.copy()
        for j in range(m):V[j+1]+=np.convolve(C[j],g)[:m+1]
        C=V
    return C*fact
for i,x in enumerate(prefix):
    if x['beta_index']==0:
        for j,h in enumerate(R['horizons']):
            q=uniform(x['n'],x['n']-x['initial_K'],4*h)
            ck('uniform_count_pmf',fdat['baseline'][i,j,:4*h+1],q)
            assert np.array_equal(fdat['baseline'][i,j],fdat['candidate'][i,j])
            counts['uniform_controls']+=1
    if x['core']==4 and x['rep']==0 and x['t']==16:
        key=x['key'];p=pdat[key+'_p'];N=pdat[key+'_N'];u=N==0
        q=convolution(p,u,16)
        ck('egf_independent_convolution',q[:,[4,8,16]].T,fdat['baseline'][i]);counts['convolution_prefixes']+=1
# All 960 pools independently reconstructed by direct masks on training features.
keys=d['key'].astype(int);mark=d['mark'];a=keys.copy();g=a%4;a//=4;p=a%4;a//=4;q=a%4;a//=4;s=a%5;b=a//5
for code in range(960):
    bi,sc,qb,pb,gb=key_tuple(code);nov=(sc>0)
    masks=[(b==bi)&(s==sc)&(q==qb)&(p==pb)&(g==gb),(b==bi)&(s==sc)&(q==qb)&(g==gb),(b==bi)&(s==sc)&(g==gb),(b==bi)&((s>0)==nov)&(g==gb),(b==bi)&((s>0)==nov),((s>0)==nov)]
    eligible=next(j for j,m in enumerate(masks) if int(m.sum())>=32 or (j==5 and m.any()))
    vals=mark[masks[eligible]];off=int(ker['offset'][code]);sz=int(ker['size'][code])
    assert eligible==int(ker['level'][code]) and len(vals)==sz and np.array_equal(vals,ker['values'][off:off+sz])
    counts['pool_checks']+=1
assert {R['raw_receipts'][int(i)]['core'] for i in np.unique(d['idx'])}==set(R['fit_cores'])
# Re-open independently selected original paths; prefix and observed endpoint identity.
for i,x in enumerate(prefix):
    if x['core']!=4 or x['rep']!=0 or x['t']!=16:continue
    r=R['raw_receipts'][x['idx']];raw=B/r['path'];assert sha(raw)==r['sha256']
    with gzip.open(raw,'rt') as f:_,row,_=map(json.loads,f)
    rep=row['trace']['replicas'][0];es=sorted(rep['events'],key=lambda e:e['root_selection']['clock']);legal=pdat[x['key']+'_legal'];a={v:j for j,v in enumerate(legal)}
    N=np.zeros(len(legal),int);W=np.zeros(len(legal));tt=x['t']
    for e in es[:tt]:j=a[e['actions'][0]];N[j]+=1;W[j]+=e['root_value']
    ck('raw_prefix_N',N,pdat[x['key']+'_N'],0);ck('raw_prefix_W',W,pdat[x['key']+'_W'],0)
    for h,y in zip(R['horizons'],target[x['key']]['D']):
        z={a[e['actions'][0]] for e in es[tt:tt+4*h] if N[a[e['actions'][0]]]==0}
        assert len(z)==y
    counts['raw_prefixes']+=1
# Independent CDF sampling checks with RNG cloning, zero probability edges included.
rng=np.random.default_rng(12371)
for k in range(50):
    n=1+k%13;P=rng.dirichlet(np.ones(n),size=17)
    if n>1:P[:,0]=0;P/=P.sum(1,keepdims=True)
    a=np.random.default_rng(k);b=np.random.default_rng(k);u=b.random((17,4));expect=np.array([np.searchsorted(np.r_[np.cumsum(p)[:-1],1.],v,side='right') for p,v in zip(P,u)])
    assert np.array_equal(forecast.choose(P,a),expect);counts['categorical_draws_checked']+=expect.size
# The actual rollout engine with point-mass mark law, c=0, matched R122 kernel.
spec=importlib.util.spec_from_file_location('r122control',O/'control122.py');ctrl=importlib.util.module_from_spec(spec);spec.loader.exec_module(ctrl)
n=9;N0=np.zeros(n,np.int32);N0[0]=16;W0=N0.astype(float);pr=np.ones(n)/n
point=(np.ones(1),np.zeros(960,np.int64),np.ones(960,np.int32),np.zeros(960,np.int8),np.ones(960),np.zeros(960),np.zeros(960))
x=dict(idx=10000,t=16,c=0.,beta=math.log(2),beta_index=1)
P=65536;hist,_,_,_=forecast.roll(x,pr,N0,W0,point,P,12372)
dist=np.zeros(n+1);dist[1]=1.;d0=ctrl.kernel(n,2.,4);exact=[];tvs=[]
for i in range(4):
    a=np.zeros_like(dist)
    for j in range(5):a[j:]+=dist[:n+1-j]*d0[:n+1-j,j]
    dist=a
    if i+1 in R['horizons']:
        expected=np.pad(dist[1:],(0,17-n));j=R['horizons'].index(i+1)
        obs=hist[j]/P;tv=float(.5*np.abs(obs-expected).sum());tvs.append(tv)
        # Finite sampling diagnostic: per-cell error less than 6 binomial SE + 6/P.
        assert np.all(abs(obs-expected)<=6*np.sqrt(expected*(1-expected)/P)+6/P)
        exact.append(expected.tolist())
counts['constant_mark_control_particles']=P
# Verify published candidate means reconstruct from retained counts; exact controls immutable.
for i,x in enumerate(prefix):
    for j,h in enumerate(R['horizons']):
        if x['beta_index']>0 and h>1:ck('histogram_pmf',fdat['candidate'][i,j],fdat['hist'][i,:,j].sum(0)/(2*R['particles_per_batch']),0)
        else:ck('exact_control_pmf',fdat['candidate'][i,j],fdat['baseline'][i,j],0)
        counts['pmf_readbacks']+=1
out=dict(status='PASS_SCOPED_SAME_AGENT_AUDIT',counts=dict(counts),checks=checks,constant_mark_control_tv=tvs,constant_mark_control_pmf=exact,native_subagent='NOT_RUN',scope='Distinct exact-word, convolution, uniform, raw and pool checks; point-mass sampling diagnostic. No independent model reviewer or native truth kernel certification.',seconds=time.monotonic()-start,inputs={f:sha(S/f) for f in ['REGISTRATION.json','FORECAST123.npz','PREFIX_STATES123.npz','DEVELOPMENT_MARKS123.npz','MARK_KERNEL123.npz','TARGETS123.json','EVALUATION123.json']})
dump(S/'AUDIT123.json',out);print('AUDIT',json.dumps(out),flush=True)
