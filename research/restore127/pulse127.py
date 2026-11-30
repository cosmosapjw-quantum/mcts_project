from pathlib import Path
import hashlib,json,csv,math,time,gzip,collections,concurrent.futures as cf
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
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
R=read(S/'REGISTRATION.json');assert sha(S/'THEORY_REGISTERED127.md')==R['contract_sha']
H=R['pulse_h'];T=np.array(R['clocks']);MODES=R['modes'];ARM=['zero74','plus74','minus74']
def hit(p,w):return -np.expm1(w*np.log1p(-p))
def tilt(p,s,h):
 z=p.copy();z[s]*=math.exp(h);return z/z.sum()
def modes(L,leg,src):
 y,x=np.divmod(leg,L);sy,sx=divmod(src,L);r=abs(x-sx)+abs(y-sy)
 return np.array([np.ones(len(leg)),np.cos(np.pi*(x+.5)/L),np.cos(np.pi*(y+.5)/L),np.cos(2*np.pi*(x+.5)/L),np.cos(2*np.pi*(y+.5)/L),r==0,(r>=1)&(r<=2),(r>=3)&(r<=4),r>=5],float)
def refs(p,U,F,s,T,h):
 pp=tilt(p,s,h);q=1-p;mu=U*hit(pp,4);tail=hit(p[None,:],(T-36)[:,None]);imm=F@mu;delay=(U[None,:]*(1-pp)**4*tail)@F.T
 j=U*4*p*(1-p)**3*((np.arange(len(p))==s)-p[s])
 return imm,delay,F@j,(-j[None,:]*tail)@F.T
def one(rc):
 start=time.monotonic();path=B/rc['path'];j=rc['job'];aidx=ARM.index(j['arm']);h=[0.,H,-H][aidx];assert sha(path)==rc['sha256']
 d=read_gzip(path);assert d['input']==j;tr=d['trace'];es=tr['events'];assert len(es)==128
 src=j['sources'][0];g=rc['family'];L=15 if g==2 else 9;nn=L*L;leg=np.array(sorted(set(range(nn))-set(j['moves'])))
 loc=np.full(nn,-1,int);loc[leg]=np.arange(len(leg));s=loc[src];assert s>=0
 n=len(leg);F=modes(L,leg,src);assert np.all(F[5:].sum(0)==1)
 N=np.zeros(n,int);W=np.zeros(n);prior=np.array(tr['cuts'][0]['prior'])[leg];assert np.all(prior>0) and abs(prior.sum()-1)<2e-6
 cuts={c['k']:c for c in tr['cuts']};err=collections.defaultdict(float)
 def ck(k,x,y,tol=1e-10):
  e=float(np.max(abs(np.asarray(x,float)-np.asarray(y,float)),initial=0));err[k]=max(err[k],e);assert e<=tol,(j['id'],k,e)
 prefix=[];Ds=np.zeros((len(T),len(MODES)));Ms=Ds.copy();delays=Ds.copy();prob0=None;post_count=0
 for t in range(0,128,4):
  ev=es[t:t+4];Q=W.astype(np.float32)/np.maximum(N,1).astype(np.float32);score=Q+np.float32(1.4)*prior.astype(np.float32)*np.sqrt(np.float32(t))/(1+N).astype(np.float32)
  logits=(10/3)*score.astype(float);logits-=logits.max();p=np.exp(logits);p/=p.sum();pcur=tilt(p,s,h if t==32 else 0.)
  for k,e in enumerate(ev):
   law=e['root_selection']['law'];a=loc[np.array(law['actions'])];assert len(a)==n and np.all(a>=0) and all(law['active']) and law['kind']=='iid' and law['proposal']=='p'
   assert law['t']==t+k and e['phase']==t//4+1 and law['source']==src and law['logit_h']==(h if t==32 else 0.)
   assert law['beta_p']==10/3 and law['actions'][law['picked']]==e['actions'][0]
   ck('score',score[a],law['scores'],3e-6);ck('p',pcur[a],law['p'],2e-12)
   if t<32:prefix.append([e['actions'],e['root_value'],law['u'],e['leaf_hash']])
  U=N==0;aa=np.array([loc[e['actions'][0]] for e in ev]);I=np.zeros(n);I[np.unique(aa)]=1;I*=U
  if t==32:
   p0=p.copy();U32=U.copy();prefix_digest=hashlib.sha256(json.dumps(prefix,separators=(',',':')).encode()).hexdigest()
   prefN=N.copy();prefW=W.copy();Imm=F@I;U36=U & ~(I>0);ps=p0[s];cs=int((aa==s).sum());S0=cs-4*ps
   lp=np.array([delta*cs-4*np.log1p(ps*np.expm1(delta)) for delta in [H,-H]])
   second=np.array([((1-ps)+ps*math.exp(2*delta))**4/(1+ps*math.expm1(delta))**8 for delta in [H,-H]])
   ri,rd,ji,jd=refs(p0,U32,F,s,T,h)
   rplus_i,rplus_d,_,_=refs(p0,U32,F,s,T,H);rminus_i,rminus_d,_,_=refs(p0,U32,F,s,T,-H)
   RI=(rplus_i-rminus_i)/(2*H);RD=(rplus_d-rminus_d)/(2*H)
   H36=(U36[None,:]*hit(p0[None,:],(T-36)[:,None]))@F.T
   pkey=hashlib.sha256(np.r_[prefN.astype(float),prefW,p0,U32.astype(float)].tobytes()).hexdigest()
  if t>=36:
   ix=np.flatnonzero(T>=t+4);v=F[None,:,:]*(1-p0)[None,None,:]**(T[ix,None,None]-t-4)
   mu=U*hit(p,4);mu0=U*hit(p0,4)
   Ds[ix]+=v@(mu-mu0);Ms[ix]+=v@(I-mu);post_count+=1
  for e,a in zip(ev,aa):N[a]+=1;W[a]+=e['root_value']
  if t+4 in T:
   k=int(np.flatnonzero(T==t+4)[0]);delays[k]=F@(U36.astype(float)-(N==0).astype(float));ck('telescope',delays[k],H36[k]+Ds[k]+Ms[k],1e-9)
  if t+4 in cuts:
   c=cuts[t+4];ck('cut_N',N,np.array(c['n'])[leg],0);ck('cut_W',W,np.array(c['w'])[leg],1e-9)
 assert post_count==23
 ck('ring_partition',delays[:,0],delays[:,5:].sum(1));ck('pulse_ring_partition',Imm[0],Imm[5:].sum());assert sha(path)==rc['sha256']
 meta=dict(family=g,core=j['core'],rep=j['rep'],arm=aidx,seed=j['seed'],source=src,L=L,n=n,id=j['id'],path=rc['path'],sha256=rc['sha256'],prefix_digest=prefix_digest,prefix_state=pkey,source_unseen=bool(U32[s]),unseen=int(U32.sum()))
 return meta,dict(imm=Imm,delay=delays,H36=H36,D=Ds,M=Ms,ref_i=ri,ref_d=rd,ref_sec_i=RI,ref_sec_d=RD,ref_der_i=ji,ref_der_d=jd,score=S0,LR=np.exp(lp),LR2=second,ps=ps,cs=cs),dict(err)
def read_gzip(p):
 with gzip.open(p,'rt') as f:return json.load(f)
def main():
 st=time.monotonic();assert all(sha(B/k)==h for k,h in R['source_hashes'].items())
 meta=[];arrays=collections.defaultdict(list);checks=collections.defaultdict(float)
 with cf.ProcessPoolExecutor(max_workers=8) as pool:
  for i,(m,a,e) in enumerate(pool.map(one,R['raw_receipts'],chunksize=4)):
   meta.append(m)
   for k,v in a.items():arrays[k].append(v)
   for k,v in e.items():checks[k]=max(checks[k],v)
   if (i+1)%384==0:print('PULSE',i+1,time.monotonic()-st,flush=True)
 ix={(z['family'],z['core'],z['rep'],z['arm']):i for i,z in enumerate(meta)};assert len(ix)==2304
 a={k:np.array(v) for k,v in arrays.items()}
 for g in range(3):
  for c in range(16):
   for r in range(16):
    ii=[ix[g,c,r,k] for k in range(3)]
    for k in ['prefix_digest','prefix_state','seed','source','source_unseen','unseen']:assert len({meta[i][k] for i in ii})==1
    for k in ['ref_sec_i','ref_sec_d','ref_der_i','ref_der_d','ps']:assert np.array_equal(a[k][ii[0]],a[k][ii[1]]) and np.array_equal(a[k][ii[0]],a[k][ii[2]])
 np.savez_compressed(S/'PULSE_PATHS127.npz',**a);dump(S/'PULSE_META127.json',meta)
 out=dict(status='PASS_SCOPED',histories=2304,matched_triples=768,events=2304*128,waves=2304*32,postpulse_waves=2304*23,checks=dict(checks),files={f:sha(S/f) for f in ['PULSE_PATHS127.npz','PULSE_META127.json']},seconds=time.monotonic()-st,scope='Historical R74 pulse paths, first-discovery observables new; no new native search.')
 dump(S/'PULSE127.json',out);print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
