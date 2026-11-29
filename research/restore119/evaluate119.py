from pathlib import Path
import json,gzip,csv,math,hashlib,sys,time,itertools
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent;Q=B/'mqft_restore118_20261129'
sys.path.insert(0,str(Q));import wave118 as W
F=np.float32;beta=10/3
R=json.load(open(S/'REGISTRATION.json'));A=json.load(open(S/'ACQUISITION119.json'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
def load(p):
 with gzip.open(S/p,'rt') as f:return json.load(f)
def soft(z):e=np.exp(z-z.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def tv(p,q):return .5*np.abs(p-q).sum(axis=-1)
def score(n,w,pr,t):
 n=np.asarray(n,dtype=F);w=np.asarray(w,dtype=F);pr=np.asarray(pr,dtype=F)
 q=np.divide(w,n,out=np.zeros_like(w),where=n>0)
 return (q+F(1.4)*pr*np.sqrt(F(t))/(F(1)+n)).astype(float)
def post_profile(n,w,pr,m,t):
 # n,w,prior shape (...,a); m shape (...,a,4); fixed global next clock t+4.
 z=[np.broadcast_to(beta*score(n,w,pr,t+4),m.shape[:-1])];x=w.copy()
 for k in range(1,5):
  x=x+m[...,k-1]
  z.append(beta*score(n+k,x,pr,t+4))
 return np.stack(z,axis=-1)
def rootupdate(n,w,m,k):
 mask=np.arange(4)<k[...,None]
 # Native W uses sequential additions, not vectorized sum.
 w=w.copy()
 for j in range(4):w=w+np.where(mask[...,j],m[...,j],0.)
 return n+k,w
def asstate(z):
 a=np.array(z['a'],int);n=np.array(z['N'],int);w=np.array(z['W'],float);pr=np.array(z['prior'],float);p=np.array(z['p'],float);m=np.array(z['marks'],float);k=np.array(z['counts'],int)
 return a,n,w,pr,p,m,k
def features(z):
 a,n,w,pr,p,m,k=asstate(z);t=z['clock'];z0=post_profile(n,w,pr,m,t)
 # logit profile uses a fixed absolute gauge (same native score units across states).
 f=np.column_stack([p,z0,np.full(len(n),t/128.)])
 h=np.column_stack([f,n/128,w/128,pr,z['lastmark'],np.array(z['lastcount'])/4,np.array(z['age'])/128,np.array(z['hcount'])/32,np.array(z['depths'])/9])
 return f,h
def design(f,k):return np.concatenate([f,np.asarray(k)[...,None]/4],axis=-1)
def fit(X,Y,alpha=10.):
 mu=X.mean(0);sd=X.std(0);sd=np.where(sd<1e-12,1.,sd);X=(X-mu)/sd
 ym=Y.mean(0);C=np.linalg.solve(X.T@X+alpha*np.eye(X.shape[1]),X.T@(Y-ym))
 return dict(mu=mu,sd=sd,ym=ym,C=C)
def predict(f,k,m,model):
 X=design(f,k);return np.clip(m+(X-model['mu'])/model['sd']@model['C']+model['ym'],-1.,1.)
def candidate(z,k,models):
 a,n,w,pr,p,m,_=asstate(z);f,h=features(z)
 if k.ndim==1:k=k[None,:]
 nr=len(k);nact=len(a)
 old=np.broadcast_to(m,(nr,nact,4))
 ff=np.broadcast_to(f,(nr,)+f.shape);hh=np.broadcast_to(h,(nr,)+h.shape)
 shift=np.take_along_axis(old,np.minimum(np.arange(4)[None,None,:]+k[...,None],3),axis=-1)
 pred=[old,shift,predict(ff,k,old,models[z['family'],'T']),predict(hh,k,old,models[z['family'],'M'])]
 return np.stack([np.where(k[...,None]>0,v,old) for v in pred],axis=1)
def blocks(a,b):
 c=np.unique(np.stack([(a//9)//b,(a%9)//b],1),axis=0,return_inverse=True)[1]
 G=(np.arange(c.max()+1)[:,None]==c[None,:]).astype(float)
 return c,G
def tablebatch(p,u,g):
 # p: samples,actions; u: samples,models,actions,k=0..4
 # returns exact conditional block moments for each hypothesis.
 ns,nmod,na,nk=u.shape;nb=int(g.max())+1;ms=np.empty((ns,nmod,nb,5));vs=np.empty_like(ms)
 for b in range(nb):
  ix=g==b;q=p[:,ix];q=q/q.sum(1,keepdims=True);ww=u[:,:,ix,:];D=ww-ww[...,:1];base=ww[...,0].sum(2)
  left=np.maximum(0.,1-q[:,:,None]-q[:,None,:]);off=~np.eye(q.shape[1],dtype=bool)
  for j in range(5):
   bm=np.stack([math.comb(j,k)*q**k*(1-q)**(j-k) for k in range(j+1)],axis=2)
   e=np.einsum('sik,smik->sm',bm,D[...,:j+1])
   r2=np.einsum('sik,smik->sm',bm,D[...,:j+1]**2)
   for k in range(1,j+1):
    for l in range(1,j-k+1):
     c=math.factorial(j)/(math.factorial(k)*math.factorial(l)*math.factorial(j-k-l))
     pair=c*(q[:,:,None]**k)*(q[:,None,:]**l)*left**(j-k-l)*off
     r2+=np.einsum('smi,sij,smj->sm',D[...,k],pair,D[...,l],optimize=True)
   v=r2-e*e;assert np.min(v)>-1e-8*(1+np.max(ww)**2)
   ms[:,:,b,j]=base+e;vs[:,:,b,j]=np.maximum(v,0.)
 return ms,vs
def tables_metric(p1,n1,w1,pr,marks,t,g):
 n1=n1[:,None,:];w1=w1[:,None,:];pr=pr[None,None,:]
 u=np.exp(post_profile(n1,w1,pr,marks,t+4))
 m,v=tablebatch(p1,u,g)
 # m for j=0 common across models; fixed per-sample gauge for variance.
 scale=m[:,0,:,0].sum(1)
 mn=m/m.sum(2,keepdims=True)
 d=.5*abs(mn[:,1:]-mn[:,:1]).sum(2).mean(2)
 dv=np.abs(v[:,1:]-v[:,:1]).mean((2,3))/scale[:,None]**2
 # exact post-branch response table calculation vs R118 for first sample and reference
 e0,c0,pb,m0,v0=W.table(p1[0],u[0,0],g)
 err=max(float(np.max(abs(m[0,0]-m0)))/(1+np.max(abs(m0))),float(np.max(abs(v[0,0]-v0)))/(1+np.max(abs(v0))))
 assert err<1e-11,err
 return d,dv,err
def writecsv(p,rows):
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
 t0=time.monotonic();assert sha(S/'STATES119.json.gz')==A['state_sha'] and sha(S/'COUNTERFACTUAL119.json.gz')==A['counter_sha']
 states=load('STATES119.json.gz');cf=load('COUNTERFACTUAL119.json.gz')
 sm={(z['id'],z['clock']):z for z in states};names=['freeze','shift','table','memory'];models={};training={}
 # Check disjoint split including geometry orbits (raw opening identity).
 def orbit(m):
  b=np.zeros((9,9),np.int8)
  for i,a in enumerate(m):b.flat[a]=1+i%2
  return min(np.rot90(x,k).tobytes() for x in [b,np.fliplr(b)] for k in range(4))
 dev=[z for z in states if z['split']=='dev'];test=[z for z in states if z['split']=='test']
 assert not {z['seed'] for z in dev}&{z['seed'] for z in test}
 assert not {orbit(z['opening']) for z in dev}&{orbit(z['opening']) for z in test}
 for family in (0,1):
  X=[];H=[];Y=[]
  for z in dev:
   if z['family']!=family:continue
   y=sm.get((z['id'],z['clock']+4))
   if y is None:continue
   a,n,w,pr,p,m,k=asstate(z);f,h=features(z);mask=k>0
   X.append(design(f,k)[mask]);H.append(design(h,k)[mask]);Y.append((np.array(y['marks'])-m)[mask])
  X=np.concatenate(X);H=np.concatenate(H);Y=np.concatenate(Y)
  models[family,'T']=fit(X,Y);models[family,'M']=fit(H,Y);training[str(family)]=len(Y)
 dump(S/'MODEL119.json',dict(alpha=10,training=training,models={str(k):{a:v.tolist() for a,v in d.items()} for k,d in models.items()},scope='Dev only, preselected disjoint geometry/seed holdout, predicts rank-mark residual given exact first count.'))
 observed=[];maxp=0.
 for z in test:
  y=sm.get((z['id'],z['clock']+4));y2=sm.get((z['id'],z['clock']+8))
  if y is None:continue
  a,n,w,pr,p,m,k=asstate(z);ref=np.array(y['marks']);yp=candidate(z,k,models)[0];mask=k>0
  n1,w1=rootupdate(n,w,m,k);p1=soft(beta*score(n1,w1,pr,z['clock']+4));d=float(tv(p1,np.array(y['p'])));maxp=max(maxp,d);assert d<1e-12
  row=dict(id=z['id'],family=z['family'],clock=z['clock'],touched=int(mask.sum()))
  for j,name in enumerate(names):
   row[name+'_mark_mae']=float(np.mean(abs(yp[j,mask]-ref[mask])))
   if y2 is not None:
    k2=np.array(y['counts'],int);n2,w2=rootupdate(n1,w1,yp[j],k2);p2=soft(beta*score(n2,w2,pr,z['clock']+8));row[name+'_actual2_tv']=float(tv(p2,np.array(y2['p'])))
   else:row[name+'_actual2_tv']=''
  if y2 is not None:
   n2,w2=rootupdate(n1,w1,ref,np.array(y['counts'],int));assert tv(soft(beta*score(n2,w2,pr,z['clock']+8)),np.array(y2['p']))<1e-12
  observed.append(row)
 writecsv(S/'OBSERVED119.csv',observed)
 rng=np.random.default_rng(R['seed']);mc=[];stateout=[];terr=0.;fibers=[]
 for z in cf:
  b=sm[z['id'],z['clock']];a,n,w,pr,p,m,k=asstate(b);nact=len(a);c=np.array(z['marks'],float)
  # Exact k=0 and realized k table identity tested by acquisition.
  assert np.array_equal(c[:,0],m)
  first=rng.multinomial(4,p,size=256);n1,w1=rootupdate(n[None,:],w[None,:],m[None,:,:],first)
  p1=soft(beta*score(n1,w1,pr[None,:],b['clock']+4));second=np.stack([rng.multinomial(4,pp) for pp in p1])
  real=c[np.arange(nact)[None,:],first];pred=candidate(b,first,models);allm=np.concatenate([real[:,None,:,:],pred],1)
  n2,w2=rootupdate(n1[:,None,:],w1[:,None,:],allm,second[:,None,:]);p2=soft(beta*score(n2,w2,pr[None,None,:],b['clock']+8))
  fine=tv(p2[:,1:],p2[:,:1])
  marks=(np.abs(pred-real[:,None,:,:])*(first[:,None,:,None]>0)).sum((2,3))/(4*np.sum(first>0,axis=1)[:,None])
  for j,name in enumerate(names):
   # Coupling Jensen: exact inequality for sample means, not an error guarantee for unknown population.
   mtv=float(tv(p2[:,j+1].mean(0),p2[:,0].mean(0)));avg=float(fine[:,j].mean());assert mtv<=avg+1e-12
   item=dict(id=b['id'],family=b['family'],core=b['core'],rep=b['rep'],clock=b['clock'],model=name,draws=256,mean_tv=avg,max_tv=float(fine[:,j].max()),marginal_tv=mtv,mc_se=float(fine[:,j].std(ddof=1)/16),mean_mark_mae=float(marks[:,j].mean()))
   for bs in (2,4):
    g,G=blocks(a,bs);xx=p2@G.T;item[f'blocked{bs}_mean_tv']=float(tv(xx[:,j+1],xx[:,0]).mean())
   stateout.append(item)
  for i in range(256):
   for j,name in enumerate(names):mc.append(dict(id=b['id'],family=b['family'],clock=b['clock'],draw=i,model=name,tv=float(fine[i,j]),mark_mae=float(marks[i,j])))
  # Table successor diagnostics, first 32 fixed draws, all models at once.
  tableout=[]
  for bs in (2,4):
   g,G=blocks(a,bs);dm,dv,e=tables_metric(p1[:32],n1[:32],w1[:32],pr,allm[:32],b['clock'],g);terr=max(terr,e)
   for j,name in enumerate(names):
    item=next(x for x in stateout if x['id']==b['id'] and x['clock']==b['clock'] and x['model']==name)
    item[f'table{bs}_mean_tv']=float(dm[:,j].mean());item[f'table{bs}_variance_l1']=float(dv[:,j].mean())
  print('MC',b['id'],b['clock'],np.mean(fine,0).tolist(),flush=True)
 # Conditional fiber diagnostics: matched geometry, clock, action, k across test reps 6/7.
 lookup={(z['family'],sm[z['id'],z['clock']]['core'],z['clock'],sm[z['id'],z['clock']]['rep']):z for z in cf}
 for fam in (0,1):
  for core in range(8,12):
   for t in (16,64):
    x=lookup[fam,core,t,6];y=lookup[fam,core,t,7];b=sm[x['id'],t];d=sm[y['id'],t]
    f,h=features(b);f2,h2=features(d);assert b['a']==d['a']
    for k in range(1,5):
     z1=np.array(x['marks'])[:,k];z2=np.array(y['marks'])[:,k]
     dt=np.sqrt(np.mean(((design(f,np.full(len(f),k))-design(f2,np.full(len(f2),k)))/models[fam,'T']['sd'])**2,axis=1))
     dh=np.sqrt(np.mean(((design(h,np.full(len(h),k))-design(h2,np.full(len(h2),k)))/models[fam,'M']['sd'])**2,axis=1))
     # Exact equality uses all features AND old rank baseline, not rounded.
     same=np.all(f==f2,1)&np.all(np.array(b['marks'])==np.array(d['marks']),1)
     sameh=np.all(h==h2,1)&np.all(np.array(b['marks'])==np.array(d['marks']),1)
     for i,a0 in enumerate(b['a']):fibers.append(dict(family=fam,core=core,clock=t,action=a0,k=k,table_distance=float(dt[i]),history_distance=float(dh[i]),exact_table_collision=bool(same[i]),exact_history_collision=bool(sameh[i]),response_gap=float(np.max(abs(z1[i]-z2[i])))))
 writecsv(S/'MC119.csv',mc);writecsv(S/'STATE_RESULTS119.csv',stateout);writecsv(S/'FIBERS119.csv',fibers)
 groups=[]
 for g,t,name in itertools.product((0,1),(16,64),names):
  rr=[x for x in stateout if (x['family'],x['clock'],x['model'])==(g,t,name)];assert len(rr)==8
  fields=['mean_tv','max_tv','marginal_tv','mean_mark_mae','blocked2_mean_tv','blocked4_mean_tv','table2_mean_tv','table2_variance_l1','table4_mean_tv','table4_variance_l1']
  groups.append(dict(family=g,clock=t,model=name,states=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in fields},worst_tv=max(r['max_tv'] for r in rr),gate=all(r['max_tv']<=.05 for r in rr) and np.mean([r['mean_tv'] for r in rr])<=.01))
 overall=[]
 for name in names:
  rr=[r for r in stateout if r['model']==name];oo=[r for r in observed]
  overall.append(dict(model=name,mean_tv=float(np.mean([r['mean_tv'] for r in rr])),max_tv=max(r['max_tv'] for r in rr),marginal_tv=float(np.mean([r['marginal_tv'] for r in rr])),heldout_observed_mark_mae=float(np.mean([r[name+'_mark_mae'] for r in oo])),heldout_observed_two_wave_tv=float(np.mean([r[name+'_actual2_tv'] for r in oo if r[name+'_actual2_tv']!=''])),gate=all(x['gate'] for x in groups if x['model']==name)))
 fs={}
 for key in ['exact_table_collision','exact_history_collision']:
  rr=[r for r in fibers if r[key]];fs[key]=dict(pairs=len(rr),different=sum(r['response_gap']>0 for r in rr),max_gap=max([r['response_gap'] for r in rr],default=0))
 for key in ['table_distance','history_distance']:
  fs[key]=[{ 'radius':d,'pairs':sum(r[key]<=d for r in fibers),'max_gap':max([r['response_gap'] for r in fibers if r[key]<=d],default=0)} for d in [.1,.5,1.]]
 summary=dict(status='PASS_BOUNDED',training=training,test_histories=16,observed_transitions=len(observed),observed_two_wave=sum(r['freeze_actual2_tv']!='' for r in observed),counterfactual_states=len(cf),mc_two_wave_draws=len(cf)*256,table_draws=len(cf)*32,table_scale_comparisons=len(cf)*32*2,model_comparisons=len(mc),max_actual_post_selector_tv=maxp,max_table_reference_scaled_error=terr,groups=groups,overall=overall,fiber_pairs=len(fibers),fiber=fs,seconds=time.monotonic()-t0)
 dump(S/'SUMMARY119.json',summary);print('RESULT',json.dumps(summary,default=lambda x:x.item()),flush=True)
if __name__=='__main__':main()
