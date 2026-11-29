from mc115 import *
from scipy.stats import t
from collections import Counter
P=read(S/'MC_PLAN115.json');Z=np.load(S/'MC_BLOCKS115.npz')['blocks'];assert Z.shape==(804,4,8,20)
def obs(v,g):
 m,ab,m2,m4,b,b2,mb,m2b,m4b,xr,xi,yr,yi,x2,y2,f,f2,bf,mf,m3=v;n=g['n'];K=g['K'];L=g['L']
 symmetric=g['H']==0 and not any(g['field'])
 m0=0. if symmetric else m
 s0=n*max(0.,m2-m0*m0);sk=n*.5*max(0.,x2+y2-(0 if symmetric else xr*xr+xi*xi+yr*yr+yi*yi))
 ratio=s0/sk if sk>0 else float('nan')
 xiL=math.sqrt(ratio-1)/(2*L*math.sin(math.pi/L)) if g['role']=='uniform' and ratio>=1 else None
 U=1-m4/(3*m2*m2) if m2>0 else 0.
 dlog=n*(m2b-m2*b)/m2 if m2>0 else 0.
 du=-n*((m4b-m4*b)/(3*m2*m2)-2*m4*(m2b-m2*b)/(3*m2**3)) if m2>0 else 0.
 return dict(m=float(m),abs_m=float(ab),chi=float(s0),chi_abs=float(n*max(0.,m2-ab*ab)),capacity=float(K*K*n*max(0.,b2-b*b)),binder=float(U),xiL=xiL,Sk=float(sk),S0_over_Sk=float(ratio) if np.isfinite(ratio) else None,bond=float(b),dlog_m2_dK=float(dlog),dU_dK=float(du),dmdK=float(n*(mb-m*b)),field_mean=float(f))
def jack(a,g):
 v=obs(a.mean((0,1)),g);leave=[obs(a[np.arange(4)!=k].mean((0,1)),g) for k in range(4)];out={}
 for k,x in v.items():
  z=[r[k] for r in leave]
  if x is None or any(y is None for y in z):out[k]=None;continue
  z=np.array(z);se=math.sqrt(.75*np.sum((z-z.mean())**2));w=t.ppf(.975,3)*se;out[k]=[float(x),float(x-w),float(x+w)]
 return out
def exact(g):
 n=g['n'];s=2*((np.arange(2**n)[:,None]>>np.arange(n))&1)-1;m=s.mean(1);E=np.asarray(g['edges']);b=np.sum(s[:,E[:,0]]*s[:,E[:,1]],axis=1)/n
 f=s@np.asarray(g['field'])/n;theta=2*np.pi*np.array(g['site'])% (2*np.pi*g['L']);cx=np.cos(2*np.pi*(np.array(g['site'])%g['L'])/g['L']);sx=np.sin(2*np.pi*(np.array(g['site'])%g['L'])/g['L']);cy=np.cos(2*np.pi*(np.array(g['site'])//g['L'])/g['L']);sy=np.sin(2*np.pi*(np.array(g['site'])//g['L'])/g['L'])
 xr=s@cx/n;xi=s@sx/n;yr=s@cy/n;yi=s@sy/n
 a=np.stack([m,abs(m),m*m,m**4,b,b*b,m*b,m*m*b,m**4*b,xr,xi,yr,yi,xr*xr+xi*xi,yr*yr+yi*yi,f,f*f,b*f,m*f,m**3],1)
 l=n*(g['K']*b+g['H']*m+f);p=soft(l)
 return obs(p@a,g),float(logsumexp(l))
def product(g):
 h=np.asarray(g['field'])+g['H'];m=np.tanh(h);n=g['n'];E=np.asarray(g['edges'])
 return dict(m=float(m.mean()),chi=float(np.mean(1-m*m)),bond=float(np.sum(m[E[:,0]]*m[E[:,1]])/n),entropy=float(np.sum(-xlogy((1+m)/2,(1+m)/2)-xlogy((1-m)/2,(1-m)/2))))
def dbcheck(e):
 # Direct Markov transition via summing all bond patterns on a 2x2 open graph.
 n=4;_,A=graph(2);E=np.array([(i,j) for i in range(n) for j in range(i+1,n) if A[i,j]])
 s=2*((np.arange(16)[:,None]>>np.arange(n))&1)-1;K=.35;h=np.array([-.2,.1,.3,-.17]);p=soft(K*np.sum(s[:,E[:,0]]*s[:,E[:,1]],1)+s@h);T=np.zeros((16,16));b=-math.expm1(-2*K)
 for i,row in enumerate(s):
  eligible=[(a,c) for a,c in E if row[a]==row[c]]
  for mask in range(2**len(eligible)):
   parent=list(range(n))
   def find(i):
    while parent[i]!=i:i=parent[i]
    return i
   k=mask.bit_count();q=b**k*(1-b)**(len(eligible)-k)
   for j,(a,c) in enumerate(eligible):
    if mask>>j&1:parent[find(a)]=find(c)
   parts=[np.array([j for j in range(n) if find(j)==i]) for i in range(n) if find(i)==i]
   for j,ss in enumerate(s):
    if all(np.all(ss[a]==ss[a[0]]) for a in parts):
     w=math.prod(float(expit(2*ss[a[0]]*h[a].sum())) for a in parts);T[i,j]+=q*w
 ck(e,'SW_transition_rows',T.sum(1),1);ck(e,'SW_detailed_balance',T*p[:,None],T.T*p[None,:]);ck(e,'SW_stationary',p@T,p)
 return dict(states=16,edges=len(E),K=K,h=h.tolist())
def stats():
 rows=[];e={};exact_rows=[];prod=[];split=[]
 for g,z in zip(P['groups'],Z):
  a=jack(z,g);v=obs(z.mean((0,1)),g)
  c=[obs(y.mean(0),g) for y in z]
  # Chain split diagnostic (not exact IAT): normalized difference of first/last half across chains.
  x=z[:,:4,1].mean(1);y=z[:,4:,1].mean(1);dd=y-x;se=dd.std(ddof=1)/2
  split.append(dict(group=g['group'],abs_m_half_diff=float(dd.mean()),half_diff_CI=ci(dd).tolist(),chain_abs_m=[u['abs_m'] for u in c],block_mean_abs_m_std=float(z[:,:,1].std(ddof=1))))
  r={k:g[k] for k in ['group','role','L','K','H','n','samples']};r.update({k:g[k] for k in ['core','beta','x'] if k in g});r.update(obs=v,ci=a);rows.append(r)
  if g['role']=='exact_control':
   p,W=exact(g);err={k:v[k]-p[k] for k in ['m','abs_m','chi','capacity','bond','binder']}
   exact_rows.append(dict(**r,exact=p,logZ=W,errors=err,inside95={k:a[k][1]<=p[k]<=a[k][2] for k in err}))
  if g['role']=='native' and g['K']==0:
   p=product(g);err={k:v[k]-p[k] for k in ['m','chi','bond']};prod.append(dict(group=g['group'],L=g['L'],core=g['core'],beta=g['beta'],exact=p,mc={k:v[k] for k in err},errors=err,inside95={k:a[k][1]<=p[k]<=a[k][2] for k in err}))
 db=dbcheck(e);dump(S/'MC_STATS115.json',dict(status='COMPLETE_SCOPED',rows=rows,checks=e,exact_controls=exact_rows,K0_product_controls=prod,split=split,db_control=db,scope='Exact stationary law and finite Monte Carlo estimates. Four independent chain jackknife pointwise t intervals, no exact IAT from saved block means. Pure zero-field symmetry mean imposed only where exact. xi/L only periodic uniform reference.'))
 print('EXACT',[(x['K'],x['H'],x['errors'],x['inside95']) for x in exact_rows],flush=True)
 print('K0',len(prod),{k:sum(x['inside95'][k] for x in prod) for k in ['m','chi','bond']},{k:max(abs(x['errors'][k]) for x in prod) for k in ['m','chi','bond']},flush=True)
 return rows,e
def scaling(rows):
 uni=[r for r in rows if r['role']=='uniform'];critical=[r for r in uni if r['x']==0];train=[r for r in critical if r['L']<=48];test=[r for r in critical if r['L']>48];rng=np.random.default_rng(1150003);fs=[]
 for f,sign,truth in [('abs_m',-1,.125),('chi',1,1.75),('dlog_m2_dK',1,1),('dU_dK',1,1)]:
  for correction in [False,True]:
   L=np.array([r['L'] for r in train],float);X=np.stack([np.ones(len(L)),np.log(L)]+([1/L] if correction else []),1);y=np.array([r['obs'][f] for r in train]);assert min(y)>0;coef=np.linalg.lstsq(X,np.log(y),rcond=None)[0];bs=[]
   for j in range(1200):
    ys=[]
    for r in train:
     g=P['groups'][r['group']];a=Z[r['group']];i=rng.integers(0,4,4);v=obs(a[i].mean((0,1)),g)[f];ys.append(v)
    if min(ys)>0:bs.append(sign*np.linalg.lstsq(X,np.log(ys),rcond=None)[0][1])
   assert len(bs)>1000
   pred=[]
   for r in test:
    l=r['L'];u=np.array([1,np.log(l)]+([1/l] if correction else []));p=float(np.exp(u@coef));pred.append(dict(L=l,observed=r['obs'][f],predicted=p,relative_error=p/r['obs'][f]-1))
   fs.append(dict(field=f,correction=correction,estimate=float(sign*coef[1]),CI=np.quantile(bs,[.025,.975]).tolist(),truth=truth,train_sizes=L.astype(int).tolist(),heldout=pred,bootstrap=len(bs)))
 # Held-out shared-x scaling curve uses literature exponents fixed, not fitted to heldout. Fit independent each x with intercept+1/L; compare raw polynomial smooth in K with/without 1/L.
 collapse=[]
 for f,b in [('abs_m',-.125),('chi',1.75),('binder',0.),('xiL',0.)]:
  tr=[r for r in uni if r['L']<=48 and r['obs'][f] is not None];te=[r for r in uni if r['L']>48 and r['obs'][f] is not None];pred=[]
  for r in te:
   same=[z for z in tr if z['x']==r['x']];L=np.array([z['L'] for z in same],float);Y=np.array([z['obs'][f]/z['L']**b for z in same]);coef=np.linalg.lstsq(np.stack([np.ones(len(L)),1/L],1),Y,rcond=None)[0];p=(coef[0]+coef[1]/r['L'])*r['L']**b
   # Fixed-width null with degree-3 smooth in K and 1/L, all training points; for chi use log positive, otherwise raw.
   def design(rr,deg=3):
    a=np.array([(z['K']-KC)*8 for z in rr]);u=np.array([1/z['L'] for z in rr]);return np.stack([a**k for k in range(deg+1)]+[u*a**k for k in range(deg+1)],1)
   X=design(tr);v=np.array([z['obs'][f] for z in tr]);log=f in ['chi','abs_m'];cf=np.linalg.lstsq(X,np.log(v) if log else v,rcond=None)[0];q=float(design([r])[0]@cf);q=math.exp(q) if log else q
   # Compare in scaled units on same observation; not a likelihood test.
   pred.append(dict(L=r['L'],x=r['x'],K=r['K'],observed=r['obs'][f],critical=float(p),smooth=float(q),scaled_observed=float(r['obs'][f]/r['L']**b),scaled_critical=float(p/r['L']**b),scaled_smooth=float(q/r['L']**b)))
  for key in ['critical','smooth']:
   pass
  collapse.append(dict(field=f,power=b,heldout=pred,RMSE_scaled={k:float(np.sqrt(np.mean([(z['scaled_'+k]-z['scaled_observed'])**2 for z in pred]))) for k in ['critical','smooth']}))
 # peaks and crossings without extrapolation, distinct chi_abs not conjugate chi
 peaks=[]
 for L in sorted(set(r['L'] for r in uni)):
  q=[r for r in uni if r['L']==L];k=max(q,key=lambda x:x['obs']['capacity']);m=max(q,key=lambda x:x['obs']['chi_abs'])
  peaks.append(dict(L=L,capacity_peak_K=k['K'],capacity_peak=k['obs']['capacity'],capacity_internal=k['x'] not in [-3,3],chi_abs_peak_K=m['K'],chi_abs_peak=m['obs']['chi_abs'],chi_abs_internal=m['x'] not in [-3,3]))
 fields=[]
 for L in [16,32]:
  base=next(r for r in critical if r['L']==L)
  for h in [.005,.02]:
   q=[r for r in rows if r['role']=='field_control' and r['L']==L and r['K']==KC and abs(r['H'])==h];assert len(q)==2;q=sorted(q,key=lambda r:r['H'])
   fields.append(dict(L=L,H=h,secant=(q[1]['obs']['m']-q[0]['obs']['m'])/(2*h),chi_H0=base['obs']['chi'],symmetry_residual=q[1]['obs']['m']+q[0]['obs']['m'],positive_m=q[1]['obs']['m'],negative_m=q[0]['obs']['m']))
 dump(S/'SCALING115.json',dict(status='REFERENCE_FSS_ONLY',fits=fs,collapse=collapse,peaks=peaks,field_secants=fields,scope='Reference uniform periodic zero-field Ising only. 64/96 held out, Kc literature fixed, independent estimates from L<=48, four-chain bootstrap and correction sensitivity. Unweighted descriptive RMSE with smooth fixed-width competitor, not evidence for native universality.'))
 print('FITS',fs,flush=True);print('COLLAPSE',[(x['field'],x['RMSE_scaled']) for x in collapse],flush=True);print('PEAKS',peaks,'FIELDS',fields,flush=True)
 return fs,collapse,peaks,fields
def native_groups(rows):
 out=[]
 for L in [13,15,17,19,21]:
  for beta in [0,1,3]:
   for K in [0.,.2,.35,KC,.5,.65]:
    q=[r for r in rows if r['role']=='native' and r['L']==L and r['beta']==beta and r['K']==K];assert len(q)==8
    fields=['m','abs_m','chi','chi_abs','capacity','binder','bond','Sk','S0_over_Sk']
    vals=np.array([[r['obs'][k] for k in fields] for r in q]);out.append(dict(L=L,beta=beta,K=K,fields=fields,mean_ci=ci(vals).tolist(),roots=8))
 dump(S/'NATIVE_FIELD115.json',dict(groups=out,scope='Root-block mean of finite declared Gibbs laws on actual open legal graphs and deterministic native-derived fields. No translationally invariant physical correlation length, no random-field iid or native critical limit assumption.'))
 print('NATIVE Kc',[(x['L'],x['beta'],x['mean_ci'][0][:6]) for x in out if x['K']==KC],flush=True)
if __name__=='__main__':
 rows,e=stats();scaling(rows);native_groups(rows)
