from common104 import *
import gzip
R=B/'mqft_restore66_20261126'
def one(r):
 j=r['job'];path=R/'data'/r['tag']/(j['id']+'.json.gz');assert path.stat().st_size==r['bytes'] and sha(path)==r['sha256']
 with gzip.open(path,'rt') as f:d=json.load(f)
 assert d['input']==j;es=d['trace']['events'];assert len(es)==128;arm=int(j['arm']=='counter');e={};L=0.;gain=0.;real=0.;cumH=0.;cumS=0.;v=[];equal=0.;cumconditional=0.
 for t,ev in enumerate(es):
  law=ev['root_selection']['law'];a=np.array(law['actions']);sc=np.array(law['scores']);p=np.array(law['p']);k=law['picked'];assert law['t']==t and law['source']==j['sources'][0] and a[k]==ev['actions'][0]
  h=-.45+.9*(t//4)/31.;z=BETA*sc;pf=soft(z+h*(a==j['sources'][0]));pc=soft(z-h*(a==j['sources'][0]));ps=[pf,pc];ck(e,'native_probability',p,ps[arm])
  w=float(expit(L));m=w*pf+(1-w)*pc;js=float(w*KL(pf,m)+(1-w)*KL(pc,m));eq=float(H((pf+pc)/2)-.5*(H(pf)+H(pc)));assert min(js,eq)>-1e-12
  post=w*pf/m;hb=-xlogy(post,post)-xlogy(1-post,1-post);ck(e,'posterior_entropy_chain',js,float(H(np.array([w,1-w]))-m@hb))
  # conditional martingale given actual schedule; distinct from mixture conditional expectation.
  kl=float(KL(p,m));real+=math.log(p[k]/m[k]);cumconditional+=kl;gain+=js;equal+=eq
  L+=math.log(pf[k]/pc[k]);wn=float(expit(L));logown=math.log(2)-float(np.logaddexp(0.,(-1 if arm==0 else 1)*L));ck(e,'native_path_information_telescoping',real,logown)
  cumH+=float(H(p));cumS-=math.log(p[k])
  v.append([L,wn,logown,math.log(2)-float(H(np.array([wn,1-wn]))),gain,equal,cumconditional,real-cumconditional,cumH,cumS])
 return [j['generation'],j['core'],j['rep'],arm],np.array(v),e,str(path.relative_to(B)),r['sha256']
def main():
 t=time.monotonic();src={};err={};a=read(pin(66,'AUDIT66.json',src));p=pin(66,'NATIVE66.npz',src);assert sha(p)==a['array_sha']
 for n,f in [(66,'FEEDBACK66.json'),(66,'ERASURE66.json'),(66,'THERMAL66.json'),(74,'PETZ74.json'),(103,'SUMMARY103.json')]:pin(n,f,src)
 with cf.ProcessPoolExecutor(max_workers=10) as pool:rs=list(pool.map(one,a['jobs'],chunksize=4))
 M=np.array([r[0] for r in rs]);V=np.array([r[1] for r in rs]);raw={r[3]:r[4] for r in rs};assert V.shape==(3072,128,10) and len(raw)==3072
 for r in rs:
  for k,v in r[2].items():err[k]=max(err.get(k,0.),v)
 with np.load(p) as z:
  lookup={tuple(m):i for i,m in enumerate(z['meta'])};ix=[lookup[tuple(m)] for m in M];ck(err,'R66_log_likelihood',V[:,3::4,0],z['waves'][ix,:,9]);ck(err,'R66_equal_prior_JS',V[:,-1,5],4*z['waves'][ix,:,4].sum(1))
 groups=[]
 for g in [0,3]:
  z=np.stack([V[(M[:,0]==g)&(M[:,1]==c)].mean(0) for c in range(48)]);groups.append(dict(generation=g,roots=48,paths=1536,ci=ci(z[:,3::4]).tolist()))
 np.savez_compressed(S/'NATIVE104.npz',meta=M,values=V)
 dump(S/'NATIVE104.json',dict(status='PASS_SCOPED',paths=len(raw),draws=3072*128,groups=groups,fields=['logPF_PC','posteriorF','pointwise_info','posterior_entropy_reduction','cumulative_posterior_JS','cumulative_equal_prior_JS','cum_conditional_own_KL','info_minus_own_KL','cum_entropy','cum_surprisal'],checks=err,raw_receipts=raw,source_hashes=src,array_sha=sha(S/'NATIVE104.npz'),elapsed_s=time.monotonic()-t,scope='Native schedule identity as latent label under equal prior; same-forward-clock likelihood, not physical feedback/entropy production.'))
 print('NATIVE',err,flush=True)
 for x in groups:print('G',x['generation'],np.array(x['ci'])[0,-1].tolist(),flush=True)
if __name__=='__main__':main()
