from evaluate119 import *
from fractions import Fraction
def scalar_selector(n,w,pr,t):
    # independent scalar implementation of native arithmetic
    z=[]
    for a,b,c in zip(n,w,pr):
        a=F(a);b=F(b);c=F(c)
        q=F(b/a) if a>0 else F(0.)
        s=F(q+F(F(F(1.4)*c)*np.sqrt(F(t)))/F(F(1)+a))
        z.append(beta*float(s))
    v=[math.exp(x-max(z)) for x in z];sm=math.fsum(v)
    return np.array([x/sm for x in v])
def scalar_update(n,w,m,k):
    n=list(map(int,n));w=list(map(float,w))
    for i,j in enumerate(k):
        for r in range(int(j)):w[i]+=float(m[i,r]);n[i]+=1
    return np.array(n),np.array(w)
def bounded_event(p,rank):
    # probability of at least one branch whose second count reaches first differing rank
    co=np.array([1.,0.,0.,0.,0.])
    for a,j in zip(p,rank):
        v=np.array([a**k/math.factorial(k) if k<j else 0 for k in range(5)])
        co=np.convolve(co,v)[:5]
    return float(np.clip(1-24*co[4],0.,1.))
def tests():
    # Exact finite two-action probability: mismatch threshold k_0 >=2, k_1>=3.
    p=[Fraction(1,3),Fraction(2,3)];v=sum(Fraction(math.comb(4,k))*p[0]**k*p[1]**(4-k) for k in range(5) if k>=2 or 4-k>=3)
    assert v==1
    # nontrivial thresholds k0>=3, k1>=4: disjoint outcomes.
    v=sum(Fraction(math.comb(4,k))*p[0]**k*p[1]**(4-k) for k in range(5) if k>=3 or 4-k>=4)
    assert abs(bounded_event(np.array([1/3,2/3]),np.array([3,4]))-float(v))<1e-14
    assert bounded_event(np.array([1.]),np.array([5]))==0.
    assert bounded_event(np.array([1.]),np.array([4]))==1.
    rng=np.random.default_rng(119)
    mx=0.
    for _ in range(100):
        p=rng.dirichlet(np.ones(3));r=rng.integers(1,6,3)
        exact=0.
        for a in itertools.product(range(3),repeat=4):
            k=np.bincount(a,minlength=3)
            if np.any(k>=r):exact+=float(np.prod(p[list(a)]))
        mx=max(mx,abs(bounded_event(p,r)-exact))
    assert mx<2e-14
    return dict(synthetic=100,max_event_error=mx,fraction_control=str(v))
def main():
    t0=time.monotonic();test=tests();states=load('STATES119.json.gz');cf=load('COUNTERFACTUAL119.json.gz')
    sm={(z['id'],z['clock']):z for z in states};mfile=json.load(open(S/'MODEL119.json'))
    models={(g,k):{a:np.array(v) for a,v in mfile['models'][str((g,k))].items()} for g in (0,1) for k in ('T','M')}
    names=['freeze','shift','table','memory'];rng=np.random.default_rng(R['seed']);rows=[];scalar=0;worst=0.;maxbound=0.;maxmismatch=0.
    for z in cf:
        b=sm[z['id'],z['clock']];a,n,w,pr,p,m,k=asstate(b);c=np.array(z['marks'])
        first=rng.multinomial(4,p,size=256);n1,w1=rootupdate(n[None,:],w[None,:],m[None,:,:],first)
        p1=soft(beta*score(n1,w1,pr[None,:],b['clock']+4));second=np.stack([rng.multinomial(4,pp) for pp in p1])
        real=c[np.arange(len(a))[None,:],first];pred=candidate(b,first,models);allm=np.concatenate([real[:,None],pred],1)
        n2,w2=rootupdate(n1[:,None,:],w1[:,None,:],allm,second[:,None,:]);z2=beta*score(n2,w2,pr[None,None,:],b['clock']+8);p2=soft(z2)
        fine=tv(p2[:,1:],p2[:,:1]);delta=z2[:,1:]-z2[:,:1]
        local=delta!=0
        assert not np.any(local&((first==0)|(second==0))[:,None,:])
        bound=np.tanh(np.ptp(delta,axis=-1)/4)
        mass=np.maximum((p2[:,:1]*local).sum(-1),(p2[:,1:]*local).sum(-1))
        maxbound=max(maxbound,float(np.max(fine-np.minimum(bound,mass))));assert np.max(fine-np.minimum(bound,mass))<1e-12
        # matched local response mismatch probability conditional on first counts.
        dif=real[:,None]!=pred;threshold=np.where(dif.any(-1),dif.argmax(-1)+1,5)
        mismatch=(second[:,None]>=threshold).any(-1)
        assert np.max(fine[~mismatch],initial=0.)<1e-14
        for j,name in enumerate(names):
            ev=np.array([bounded_event(p1[i],threshold[i,j]) for i in range(256)])
            ret=1-(1-(p1*(first>0)).sum(1))**4
            assert np.max(ev-ret)<1e-12
            maxmismatch=max(maxmismatch,float(np.max(ev-ret)))
            rows.append(dict(id=b['id'],family=b['family'],clock=b['clock'],model=name,mean_return_prob=float(ret.mean()),mean_rank_change_event=float(ev.mean()),empirical_rank_change=float(mismatch[:,j].mean()),mean_selector_tv=float(fine[:,j].mean()),mean_local_mass_bound=float(mass[:,j].mean()),mean_osc_bound=float(bound[:,j].mean()),mean_min_bound=float(np.minimum(bound[:,j],mass[:,j]).mean())))
        # Separate scalar implementation over 8 fixed draws and all 5 response models.
        for i in range(8):
            nn,ww=scalar_update(n,w,m,first[i]);p0=scalar_selector(nn,ww,pr,b['clock']+4)
            assert np.array_equal(nn,n1[i]) and np.array_equal(ww,w1[i])
            worst=max(worst,float(tv(p0,p1[i])))
            for j in range(5):
                nn2,ww2=scalar_update(nn,ww,allm[i,j],second[i]);p0=scalar_selector(nn2,ww2,pr,b['clock']+8)
                assert np.array_equal(nn2,n2[i,0]) and np.array_equal(ww2,w2[i,j])
                worst=max(worst,float(tv(p0,p2[i,j])));scalar+=1
    assert worst<1e-12
    writecsv(S/'LOCAL_BOUNDS119.csv',rows)
    groups=[]
    for name in names:
        rr=[x for x in rows if x['model']==name]
        keys=['mean_return_prob','mean_rank_change_event','empirical_rank_change','mean_selector_tv','mean_local_mass_bound','mean_osc_bound','mean_min_bound']
        groups.append(dict(model=name,**{k:float(np.mean([r[k] for r in rr])) for k in keys}))
    out=dict(status='PASS_BOUNDED',scalar_checks=scalar,scalar_tv_error=worst,local_bound_excess=maxbound,rank_event_le_return_excess=maxmismatch,tests=test,groups=groups,seconds=time.monotonic()-t0)
    dump(S/'INDEPENDENT119.json',out);print(json.dumps(out))
if __name__=='__main__':main()
