from common128 import *
import collections
def canonical(ev):return sorted(ev['nnue_scores'])
def polhash(ev):return hashlib.sha256(json.dumps(canonical(ev),separators=(',',':')).encode()).hexdigest()
def main():
 st=time.monotonic();fr=read(S/'FIELD_RECEIPT128.json');assert fr['registration_sha']==sha(S/'REGISTRATION.json') and not list((S/'data').glob('native*'))
 F=np.full((8,4,159,2),np.nan);prior=np.full((8,4,159),np.nan);rootrec={};childrec={};roots=[];errs=collections.defaultdict(float);counts=collections.Counter();seeds=set()
 for row in fr['rows']:
  g=row['g'];assert sha(S/row['path'])==row['sha256']
  for rc in row['roots']:
   assert sha(S/rc['path'])==rc['sha256'];z=ungz(S/rc['path']);arm=z['job']['arm'];tr=z['trace'];root=z['root'];rep=tr['replicas'][0];ev=next(e for e in rep['evaluations'] if e['id']==0)
   counts['wrapper_evals']+=len(rep['evaluations']);counts['wrapper_samples']+=sum(len(e['samples']) for e in rep['evaluations'])
   ed={e['action']:e['prior'] for e in rep['cuts'][0]['edges']};a=aligned(g,0 if arm==4 else arm);assert set(a)==set(root['legal']) and len(a)==159
   p=np.array([ed[int(k)] for k in a]);assert np.all(p>0) and abs(p.sum()-1)<2e-6
   rootrec[(g,arm)]=dict(root=root,prior=p,policy=canonical(ev),wdl=ev['nnue_wdl'],value=ev['value'])
   if arm<4:prior[g,arm]=p
   counts['root_queries']+=1
  a=rootrec[g,0];b=rootrec[g,4];assert a['root']['board']==b['root']['board'] and a['root']['side']==b['root']['side']
  roots.append(dict(g=g,hash_equal=a['root']['state_hash']==b['root']['state_hash'],policy_equal=a['policy']==b['policy'],wdl_equal=a['wdl']==b['wdl'],prior_max_diff=float(abs(a['prior']-b['prior']).max()),seed_specific_value_delta=b['value']-a['value']))
  with gzip.open(S/row['path'],'rt') as f:
   for line in f:
    z=json.loads(line);j=z['job'];arm=j['arm'];a=j['a'];k=j['rep'];i=int(np.flatnonzero(aligned(g,arm)==a)[0]);key=(g,arm,a)
    assert np.isnan(F[g,arm,i,k]);F[g,arm,i,k]=z['mark'];ch=z['child'];tr=z['trace']
    if tr is not None:
     rep=tr['replicas'][0];ev=next(e for e in rep['evaluations'] if e['id']==0);assert ev['state_hash']==ch['state_hash'] and -ev['value']==z['mark']
     for x,y in zip(['sample_logp','sample_value','sample_mean'],audit_eval(ev)):errs[x]=max(errs[x],y)
     for x in ev['samples']:
      sd=x['seed'];assert sd not in seeds;seeds.add(sd)
     p=polhash(ev);counts['child_wrappers']+=1;counts['field_root_samples']+=len(ev['samples'])
     counts['wrapper_evals']+=len(rep['evaluations']);counts['wrapper_samples']+=sum(len(e['samples']) for e in rep['evaluations'])
    else:
     assert ch['terminal'] and z['mark']==(0 if ch['winner'] is None else ch['winner']);p=None;counts['terminal']+=1
    r=dict(g=g,arm=arm,action=a,state_hash=ch['state_hash'],terminal=ch['terminal'],policy_sha=p)
    assert childrec.get(key,r)==r;childrec[key]=r
    counts['field_queries']+=1
 assert np.isfinite(F).all() and np.isfinite(prior).all() and counts['field_queries']==10176 and len(childrec)==5088
 write(S/'REORDER_CONTROL128.csv',roots);dump(S/'CHILD_IDENTITY128.json',list(childrec.values()))
 # All forecasts, field differences and hybrid attributions are frozen before native acquisition.
 P1=np.empty((8,4,2,159,159));Pzero=np.empty_like(P1);obs=np.empty((8,4,2,319));attrib=np.zeros((8,3,2,3,319));rings=[];fields=[]
 for g in range(8):
  a0=leg(g,0);y,x=np.divmod(a0,13);z=R['cores'][g]
  for arm in range(4):
   for bi,beta in enumerate([10/3,math.log(159)]):
    P1[g,arm,bi]=p1(prior[g,arm],F[g,arm],beta)
    Pzero[g,arm,bi]=p1(prior[g,arm],np.zeros((159,1)),beta)
    obs[g,arm,bi]=observ(P1[g,arm,bi])
  for arm in [1,2,3]:
   dif=F[g,arm]-F[g,0];d2=dif[:,0]*dif[:,1];raw=dif.mean(1)**2
   pair=[z['anchor'],z['near' if arm in [1,3] else 'remote']]
   dist=np.min([abs(y-a//13)+abs(x-a%13) for a in pair],axis=0)
   assert dist.min()>=1
   for name,mask in [('all',np.ones(159,bool)),('r1_2',dist<=2),('r3_4',(dist>=3)&(dist<=4)),('r5plus',dist>=5)]:
    assert mask.any()
    rings.append(dict(g=g,arm=arm,ring=name,sites=int(mask.sum()),cross_energy=float(d2[mask].mean()),naive_energy=float(raw[mask].mean()),noise_correction=float((raw[mask]-d2[mask]).mean()),signed_mean=float(dif.mean(1)[mask].mean()),prior_l1=float(abs(prior[g,arm,mask]-prior[g,0,mask]).sum())))
   for j,a in enumerate(a0):
    fields.append(dict(g=g,arm=arm,action=int(a),dist=int(dist[j]),difference=float(dif[j].mean()),split_product=float(d2[j]),base_mean=float(F[g,0,j].mean()),arm_mean=float(F[g,arm,j].mean()),prior_diff=float(prior[g,arm,j]-prior[g,0,j])))
   for bi,beta in enumerate([10/3,math.log(159)]):
    V00=obs[g,0,bi];V11=obs[g,arm,bi];V10=observ(p1(prior[g,arm],F[g,0],beta));V01=observ(p1(prior[g,0],F[g,arm],beta))
    Cpi=(V10-V00+V11-V01)/2;Cnu=(V01-V00+V11-V10)/2;inter=V11-V10-V01+V00
    assert np.max(abs(Cpi+Cnu-V11+V00))<1e-12
    attrib[g,arm-1,bi]=[Cpi,Cnu,inter]
 assert np.max(abs(P1.sum(-1)-1))<1e-12 and P1.min()>0 and Pzero.min()>0
 # beta0 exact sanity, all geometry effects absent.
 for g in range(8):
  for arm in range(4):assert np.max(abs(p1(prior[g,arm],F[g,arm],0.)-1/159))<1e-15
 np.savez_compressed(S/'FIELD128.npz',marks=F,prior=prior)
 np.savez_compressed(S/'PREDICT128.npz',P1=P1,Pzero=Pzero,obs=obs,attrib=attrib)
 write(S/'FIELD_RINGS128.csv',rings);write(S/'FIELD_SITES128.csv',fields)
 files={f:sha(S/f) for f in ['FIELD128.npz','PREDICT128.npz','FIELD_RINGS128.csv','FIELD_SITES128.csv','REORDER_CONTROL128.csv','CHILD_IDENTITY128.json']}
 out=dict(status='PREDICTIONS_FROZEN_BEFORE_NATIVE',field_receipt_sha=sha(S/'FIELD_RECEIPT128.json'),counts=dict(counts),root_sample_seeds=len(seeds),checks=dict(errs),reorder_controls=roots,files=files,seconds=time.monotonic()-st,scope='Independent field; first-update conditional predictions and hybrid prior/mark attribution before native outcomes. No future state input.')
 dump(S/'PREDICTION128.json',out);print('PREDICTION',json.dumps(out),flush=True)
if __name__=='__main__':main()
