from recursive120 import *
from fractions import Fraction
def scalar_prob(n,w,pr,t):
 zz=[]
 for a,b,c in zip(n,w,pr):
  a=F(a);b=F(b);c=F(c);q=F(b/a) if a>0 else F(0)
  zz.append(beta*float(F(q+F(F(F(1.4)*c)*np.sqrt(F(t)))/F(F(1)+a))))
 e=[math.exp(x-max(zz)) for x in zz];s=math.fsum(e);return np.array([x/s for x in e])
def scalar_pick(p,u):
 # same left-closed/right-open CDF intervals, cumulative in native order.
 out=[]
 for v in u:
  x=0.
  for i,a in enumerate(p):
   x+=a
   if v<x or i==len(p)-1:out.append(i);break
 return np.array(out)
def match_sweep(p,q):
 a=np.r_[0.,np.cumsum(p)];b=np.r_[0.,np.cumsum(q)];a[-1]=b[-1]=1.
 edges=np.unique(np.r_[a,b]);total=0.
 for lo,hi in zip(edges[:-1],edges[1:]):
  m=(lo+hi)/2
  if np.searchsorted(a,m,side='right')==np.searchsorted(b,m,side='right'):total+=hi-lo
 return total
def tests():
 p=[Fraction(1,2),Fraction(1,4),Fraction(1,4)];q=[Fraction(1,4),Fraction(1,4),Fraction(1,2)]
 # intersections 1/4, 0, 1/4; exact common-uniform c=1/2, TV=1/4.
 c=Fraction(1,2);assert abs(matchprob(np.array(p,float),np.array(q,float))-float(c))<1e-15
 assert c**4==Fraction(1,16) and (1-Fraction(1,4))**4==Fraction(81,256)
 rng=np.random.default_rng(120);err=0.
 for i in range(100):
  a=rng.dirichlet(np.ones(5));b=rng.dirichlet(np.ones(5));x=match_sweep(a,b);err=max(err,abs(x-matchprob(a,b)));assert x<=1-tv(a,b)+1e-12
 assert err<1e-12
 return dict(synthetic=100,max_interval_sweep_error=err,fraction_common_wave='1/16',fraction_maximal_wave='81/256')
def main():
 st=time.monotonic();test=tests();summary=json.load(open(S/'SUMMARY120.json'))
 assert sha(S/'TRAJECTORIES120.json.gz')==summary['trajectory_sha'] and sha(S/'CHECKPOINTS120.json.gz')==summary['checkpoint_sha']
 rows=json.load(gzip.open(S/'TRAJECTORIES120.json.gz','rt'));cp=json.load(gzip.open(S/'CHECKPOINTS120.json.gz','rt'));initials={z['id']:z for z in cp if z['horizon']==0}
 lookup={(r['id'],r['particle'],r['horizon'],r['model']):r for r in rows};assert len(lookup)==len(rows)
 rng=np.random.default_rng(reg['seed']);names=['exact','freeze','shift','hybrid2'];scalar_count=0;maxp=0.;max_haz=0.;max_increment=0.;exact_steps=0;uniform_hash=hashlib.sha256();all_count=0
 for g in (0,1):
  cache=P.loadpol(g)
  for f in [Q/f'COUNTERFACTUAL113_{g}.json.gz',S/f'NEW_EVAL120_{g}.json.gz']:
   for k,v in json.load(gzip.open(f,'rt')):cache[tuple(k)]=v
  zs=[]
  for r in reg['raw_receipts']:
   if r['family']==g:zs+=initial(r,cache,collections.defaultdict(float))
  for z in zs:
   a=z['a'];t0=z['t'];init=initials[z['id']];r0=np.array(init['models']['exact']['r']);pr=z['pr'];assert np.array_equal(r0,[[mark(cache,z['m'],p) for p in rr] for rr in z['paths']])
   for j in range(32):
    us=rng.random((16,4));uniform_hash.update(us.tobytes());prev={name:dict(n=z['n'].copy(),w=z['w'].copy(),p=np.array(init['models'][name]['p']),r=r0.copy(),first=-1,haz=0.,touch=np.zeros(len(a),int)) for name in names}
    if j in (0,1):
     for name in ('exact','hybrid2'):prev[name]['T']=copy.deepcopy(z['tree'])
    for h in range(1,17):
     t=t0+4*h;ref=prev['exact']['p'];acts0=scalar_pick(ref,us[h-1])
     for name in names:
      old=prev[name];r=lookup[z['id'],j,h,name];pn=scalar_pick(old['p'],us[h-1]);k=np.bincount(pn,minlength=len(a));n=np.array(r['n']);w=np.array(r['w']);p=np.array(r['p']);assert np.array_equal(old['n']+k,n)
      # all states use same reference coupling, retain first discrepancy.
      if name!='exact' and old['first']<0:
       c=matchprob(ref,old['p']);old['haz']+=max(0.,min(1.,1-c**4))
       if not np.array_equal(pn,acts0):old['first']=h
      assert old['first']==r['first_divergence'];max_haz=max(max_haz,abs(old['haz']-r['hazard_sum']))
      if j in (0,1):
       pp=scalar_prob(n,w,pr,t);maxp=max(maxp,tv(pp,p));assert tv(pp,p)<1e-12;scalar_count+=1
      else:
       pp=prob(n,w,pr,t);assert tv(pp,p)<1e-12
      assert abs(p.sum()-1)<1e-12 and n.sum()==t
      if name in ('freeze','shift') or j in (0,1):
       rr=old['r'];wc=old['w'].copy();touched=np.flatnonzero(k);selected=[]
       if name in ('exact','hybrid2'):
        # prepare grouped branch order; local response stream identical to interleaving.
        T=old['T'];by={}
        for i in touched:
         if name=='hybrid2' and old['touch'][i]%2==1:
          rr[i]=[mark(cache,z['m'],p0) for p0 in ranks(T,a[i])]
         pp=[p0 for p0,_ in R.prepare(T,[int(a[i])]*int(k[i]))];by[i]=pp;selected+=pp
        for i in touched:
         vals=[mark(cache,z['m'],p0) for p0 in by[i]]
         for l,v in enumerate(vals):wc[i]+=v if name=='exact' else rr[i,l]
        commit(T,selected,cache,z['m']);exact_steps+=1
       else:
        for i in touched:
         for v in rr[i,:k[i]]:wc[i]+=v
       max_increment=max(max_increment,float(np.max(abs(wc-w))));assert np.array_equal(wc,w)
       if name in ('shift','hybrid2'):
        for i in touched:rr[i]=rr[i,np.minimum(np.arange(4)+k[i],3)]
       old['touch'][touched]+=1
      old.update(n=n,w=w,p=p);all_count+=1
 assert all_count==32768 and scalar_count==2048 and exact_steps==1024
 out=dict(status='PASS_BOUNDED',all_count_recurrences=all_count,scalar_selector_checks=scalar_count,grouped_shadow_tree_steps=exact_steps,max_scalar_tv=maxp,max_hazard_disagreement=max_haz,max_weight_increment_error=max_increment,uniform_sha256=uniform_hash.hexdigest(),tests=test,seconds=time.monotonic()-st)
 dump(S/'AUDIT120.json',out);print('AUDIT',json.dumps(out),flush=True)
if __name__=='__main__':main()
