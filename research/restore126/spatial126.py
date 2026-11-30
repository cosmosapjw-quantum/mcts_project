from pathlib import Path
import json,hashlib,csv,math,time,gzip,collections,concurrent.futures as cf
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def write(p,rows):
 with Path(p).open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
R=read(S/'REGISTRATION.json');assert sha(S/'THEORY_REGISTERED126.md')==R['contract_sha']
MODES=R['mode_names'];K=len(MODES)
def coeff(w):
 return np.array([[(-1)**(a+b)*((math.comb(w,a)*math.comb(w-a,b) if a+b<=w else 0)-math.comb(w,a)*math.comb(w,b)) for b in range(1,w+1)] for a in range(1,w+1)],float)
HC={w:coeff(w) for w in [1,2,4]}
def hit(p,w):return -np.expm1(w*np.log1p(-p))
def covproject(p,U,V,w):
 mu=U*hit(p,w);P=U[None,:]*p[None,:]**np.arange(1,w+1)[:,None];H=HC[w]
 hp=H@P;repair=mu*(1-mu)-(P*hp).sum(0);Q=V@P.T
 return (Q@H)@Q.T+(V*repair)@V.T
def dense(p,U,w):
 mu=U*hit(p,w);T=(1-p[:,None])*(1-p[None,:]);d=p[:,None]*p[None,:];frac=np.divide(d,T,out=np.zeros_like(T),where=T>0)
 # diagonal excluded in formula, may have frac>1 formally.
 np.fill_diagonal(frac,0);frac=np.clip(frac,0,1)
 with np.errstate(divide='ignore',invalid='ignore'):C=T**w*np.expm1(w*np.log1p(-frac))
 C*=U[:,None]*U[None,:];np.fill_diagonal(C,mu*(1-mu))
 return C
def modes(L,leg,src):
 y,x=np.divmod(leg,L);sy,sx=divmod(src,L);r=abs(x-sx)+abs(y-sy)
 return np.array([np.ones(len(leg)),np.cos(np.pi*(x+.5)/L),np.cos(np.pi*(y+.5)/L),np.cos(2*np.pi*(x+.5)/L),np.cos(2*np.pi*(y+.5)/L),r==0,(r>=1)&(r<=2),(r>=3)&(r<=4),r>=5],float)
def one(z):
 path=B/z['path'];before=sha(path);assert before==z['sha256'] and path.stat().st_size==z['bytes']
 with gzip.open(path,'rt') as f:header,row,end=map(json.loads,f)
 tr=row['trace'];sp=tr['spec'];rep=tr['replicas'][0];es=sorted(rep['events'],key=lambda e:e['root_selection']['law']['t'])
 L=z['L'];B0=z['budget'];h=z['h'];beta=sp['root_law']['beta_p'][0];src=sp['source_action'];c=np.float32(sp['c_puct'])
 assert len(es)==B0==end['backups'] and sp['seed']==z['seed'] and sp['root_law']['logit_h']==h
 leg=np.flatnonzero(np.asarray(tr['root']['board'])==0);n=len(leg);loc=np.full(L*L,-1,int);loc[leg]=np.arange(n);s=loc[src];assert s>=0
 F=modes(L,leg,src);assert np.all(F[5:].sum(0)==1)
 N=np.zeros(n,int);W=np.zeros(n);pr=np.zeros(n)
 for ed in rep['cuts'][0]['edges']:pr[loc[ed['action']]]=ed['prior']
 assert np.all(pr>0) and abs(pr.sum()-1)<2e-6
 ph=collections.OrderedDict()
 for t,e in enumerate(es):assert e['root_selection']['law']['t']==t;ph.setdefault(e['phase'],[]).append(t)
 assert [len(x) for x in ph.values()]==[1,1,2]+[4]*((B0-4)//4)
 err=collections.defaultdict(float)
 def ck(k,x,y,tol=1e-10):
  d=float(np.max(np.abs(np.asarray(x,float)-np.asarray(y,float)),initial=0));err[k]=max(err[k],d);assert d<=tol,(z['id'],k,d,tol)
 D=np.zeros(K);M=np.zeros(K);A=np.zeros((K,K));J=np.zeros(K);jraw=np.zeros(K);rawM=np.zeros(K);rawA=np.zeros((K,K));mr=np.zeros(K)
 score_s=0.;score_A=0.;lr=np.zeros(2);cc=0;U0=np.ones(n,bool);selected=0;negmax=0.;aud=[];waves=[]
 for wi,ix in enumerate(ph.values()):
  t=ix[0];w=len(ix);assert N.sum()==t and ix==list(range(t,t+w))
  Q=W.astype(np.float32)/np.maximum(N,1).astype(np.float32);SCO=Q+c*pr.astype(np.float32)*np.sqrt(np.float32(t))/(1+N).astype(np.float32)
  logits=beta*SCO.astype(float);logits[s]+=h;logits-=logits.max();p=np.exp(logits);p/=p.sum()
  for j in ix:
   e=es[j];law=e['root_selection']['law'];ii=loc[np.array(law['actions'])];assert len(ii)==n and np.all(ii>=0) and all(law['active']) and law['kind']=='iid' and law['proposal']=='p'
   assert law['logit_h']==h and law['beta_p']==beta and law['actions'][law['picked']]==e['actions'][0]
   ck('score',SCO[ii],law['scores'],1e-6);ck('p',p[ii],law['p']);ck('norm',sum(law['p']),1.)
  if t==0:
   p0=p.copy();r=1-p0;H0=F@hit(p0,B0);C0=F@dense(p0,U0,B0)@F.T
   assert np.linalg.eigvalsh(C0).min()>-1e-9
  U=N==0;a=np.array([loc[es[j]['actions'][0]] for j in ix]);assert np.all(a>=0)
  I=np.zeros(n);I[np.unique(a)]=1;I*=U
  mu=U*hit(p,w);mu0=U*hit(p0,w)
  v=F*r[None,:]**(B0-t-w);d=v@(mu-mu0);m=v@(I-mu);C=covproject(p,U,v,w);Craw=covproject(p,U,F,w)
  g=-np.full(n,p[s]);g[s]+=1;ja=U*w*p*(1-p)**(w-1)*g
  D+=d;M+=m;A+=C;J+=v@ja;jraw+=F@ja;rawM+=F@(I-mu);rawA+=Craw;mr+=m*m-np.diag(C)
  cs=int((a==s).sum());cc+=cs;score_s+=cs-w*p[s];score_A+=w*p[s]*(1-p[s])
  for k,delta in enumerate([-.5,.5]):lr[k]+=delta*cs-w*np.log1p(p[s]*np.expm1(delta))
  assert np.min(np.diag(C))>=-1e-10 and np.max(np.diag(C))<=w*2+1e-10
  # source on unseen sector conditional novelty covariance vs response; frozen law only.
  if U[s]:
   ps=p[s];cs0=hit(np.array([ps]),w)[0]
   var=cs0*(1-cs0);js=w*ps*(1-ps)**w
   negmax=max(negmax,abs(js-var))
  else:var=js=0.
  waves.append([t,w,float(I.sum()),float(mu.sum()),float(Craw[0,0]),float(m[0]),float(C[0,0]),float(var),float(js),float(p[s]),int(U[s])])
  if z['h']==0 and z['core']==0 and z['rep']==0 and L in (13,21) and t in (0,16,64):
   Cd=dense(p,U,w);ck('dense_project',C,v@Cd@v.T);ck('dense_raw',Craw,F@Cd@F.T)
   assert np.linalg.eigvalsh(C).min()>-1e-9
   # direct finite logit difference on novelty expectation, independent of J formula.
   pp=p*np.exp(1e-5*(np.arange(n)==s));pp/=pp.sum();pm=p*np.exp(-1e-5*(np.arange(n)==s));pm/=pm.sum()
   ck('local_response',v@ja,v@(U*(hit(pp,w)-hit(pm,w))/(2e-5)),2e-8)
   aud.append(dict(id=z['id'],L=L,beta_index=z['beta_index'],t=t,w=w,p=p.tolist(),U=U.tolist(),V=v.tolist(),F=F.tolist(),C=C.tolist(),J=(v@ja).tolist()))
  for j in ix:
   e=es[j];a0=loc[e['actions'][0]];m0=e['root_value'];assert m0==(-1)**len(e['actions'])*e['leaf_value'];N[a0]+=1;W[a0]+=m0
  selected+=int(I.sum())
  assert selected==int((N>0).sum())
 Y=(N>0).astype(float);endF=F@Y;ck('endpoint_telescope',endF,H0+D+M,1e-9)
 ck('ring_partition',endF[0],endF[5:].sum());assert np.max(np.diag(A))/B0<=2+1e-10
 if beta==0:ck('uniform_drift',D,np.zeros(K),1e-10);ck('uniform_martingale',M,endF-H0,1e-9)
 for ed in rep['cuts'][-1]['edges']:
  a0=loc[ed['action']];assert N[a0]==ed['n'] and W[a0]==ed['w']
 assert before==sha(path)
 meta=dict(z,n=n,source=src,waves=len(waves),source_count=cc,score=score_s,score_bracket=score_A,lr_minus=math.exp(lr[0]),lr_plus=math.exp(lr[1]),max_source_J_minus_C=negmax)
 return meta,dict(F=endF,H0=H0,D=D,M=M,A=A,C0=C0,J=J,Jraw=jraw,rawM=rawM,rawA=rawA,resid=mr),np.array(waves),aud,dict(err)
def main():
 st=time.monotonic();assert all(sha(B/k)==h for k,h in R['source_hashes'].items())
 meta=[];arrays=collections.defaultdict(list);wave=[];audit=[];checks=collections.defaultdict(float)
 with cf.ProcessPoolExecutor(max_workers=8) as pool:
  for i,(m,a,w,au,ck) in enumerate(pool.map(one,R['raw_receipts'],chunksize=2)):
   meta.append(m)
   for k,v in a.items():arrays[k].append(v)
   wave.append(w);audit+=au
   for k,v in ck.items():checks[k]=max(checks[k],v)
   if (i+1)%80==0:print('PATH',i+1,time.monotonic()-st,flush=True)
 assert len(meta)==560 and sum(x['budget'] for x in meta)==154560
 assert len(audit)==18
 # Registered source subset is 2 sizes*3 betas*3 clocks =18, not24.
 offs=np.r_[0,np.cumsum([len(w) for w in wave])]
 np.savez_compressed(S/'SPATIAL_PATHS126.npz',**{k:np.array(v) for k,v in arrays.items()},wave=np.concatenate(wave),offset=offs)
 dump(S/'PATH_META126.json',meta);dump(S/'DENSE_STATES126.json',audit)
 out=dict(status='PASS_SCOPED',histories=len(meta),events=sum(x['budget'] for x in meta),waves=int(offs[-1]),dense_states=len(audit),checks=dict(checks),files={k:sha(S/k) for k in ['SPATIAL_PATHS126.npz','PATH_META126.json','DENSE_STATES126.json']},seconds=time.monotonic()-st,scope='Historical native wave replay, no new native search; exact endpoint fixed-allocation potential and conditional innovation.')
 dump(S/'SPATIAL126.json',out);print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
