from common128 import *
from scipy.stats import t as student
import collections,concurrent.futures as cf
def polhash(ev):return hashlib.sha256(json.dumps(sorted(ev['nnue_scores']),separators=(',',':')).encode()).hexdigest()
def init():
 global F,pri,pred,zero,identity
 dat=np.load(S/'FIELD128.npz');F=dat['marks'];pri=dat['prior'];d=np.load(S/'PREDICT128.npz');pred=d['P1'];zero=d['Pzero']
 identity={(x['g'],x['arm'],x['action']):x for x in read(S/'CHILD_IDENTITY128.json')}
def one(rc):
 j=rc['job'];g=j['g'];arm=j['arm'];bi=j['beta_index']-1;beta=j['beta'];path=S/rc['path'];assert sha(path)==rc['sha256']
 z=ungz(path);assert z['job']==j and z['moves']==R['cores'][g]['arms'][arm]
 tr=z['trace'];rep=tr['replicas'][0];es=sorted(rep['events'],key=lambda e:e['root_selection']['law']['t'])
 a=aligned(g,arm);n=len(a);loc={int(x):i for i,x in enumerate(a)};assert set(a)==set(tr['root']['legal']) and tr['root']['side']==1 and not tr['root']['terminal']
 pr=np.array([{ed['action']:ed['prior'] for ed in rep['cuts'][0]['edges']}[int(k)] for k in a]);assert np.array_equal(pr,pri[g,arm])
 N=np.zeros(n,np.int32);W=np.zeros(n);D=np.zeros(n);M=np.zeros(n);evs={e['id']:e for e in rep['evaluations']};ph=collections.OrderedDict();seen=set();err=collections.defaultdict(float);mr=[]
 def ck(k,x,y,tol=1e-10):
  v=float(np.max(abs(np.asarray(x,float)-np.asarray(y,float)),initial=0));err[k]=max(err[k],v);assert v<=tol,(j,k,v)
 for i,e in enumerate(es):assert e['root_selection']['law']['t']==i;ph.setdefault(e['phase'],[]).append(e)
 assert [len(v) for v in ph.values()]==[1,1,2]+[4]*19
 q=1-1/n;first=None;pm=None;pc=None;row=None
 for v in ph.values():
  t=int(N.sum());w=len(v);s=score(N,W,pr,t);p=soft(s,beta);U=N==0;I=np.zeros(n)
  for k,e in enumerate(v):
   l=e['root_selection']['law'];ix=[loc[x] for x in l['actions']];assert len(ix)==n and len(set(ix))==n and l['t']==t+k and l['kind']=='iid' and l['proposal']=='p' and all(l['active']) and l['logit_h']==0. and l['beta_p']==beta and l['actions'][l['picked']]==e['actions'][0]
   ck('score',s[ix],l['scores'],1e-6);ck('p',p[ix],l['p']);a0=e['actions'][0];i=loc[a0];m=e['root_value'];I[i]=1
   if a0 not in seen:
    assert len(e['actions'])==1 and U[i]
    info=identity[g,arm,a0]
    if info['terminal']:assert e['terminal'] and m==F[g,arm,i,0]
    else:
     assert not e['terminal'];ev=evs[e['eval_id']];assert ev['state_hash']==info['state_hash'] and polhash(ev)==info['policy_sha'] and m==-ev['value']
     for name,x in zip(['sample_logp','sample_value','sample_mean'],audit_eval(ev)):err[name]=max(err[name],x)
    mu=float(F[g,arm,i].mean());mr.append(dict(g=g,arm=arm,beta_index=bi+1,rep=j['rep'],clock=t,action=int(a0),aligned_action=int(leg(g,0)[i]),actual=m,field_mean=mu,mse=(mu-m)**2,zero_mse=m*m))
    seen.add(a0)
  if t==0:
   assert w==1;first=loc[v[0]['actions'][0]];mark=v[0]['root_value'];uniform=v[0]['root_selection']['law']['u'];ck('initial_uniform',p,np.ones(n)/n)
  if t==1:
   assert w==1;second=loc[v[0]['actions'][0]];pm=pred[g,arm,bi,first];pc=zero[g,arm,bi,first]
   row=dict(g=g,arm=arm,beta_index=bi+1,rep=j['rep'],seed=j['seed'],first=int(first),first_action=int(a[first]),second=int(second),first_mark=mark,uniform=uniform,field_repeat=float(pm[first]),zero_repeat=float(pc[first]),actual_repeat=float(p[first]),repeat_observed=int(second==first),field_L2=float(np.sum((pm-p)**2)),zero_L2=float(np.sum((pc-p)**2)),field_logloss=-math.log(pm[second]),zero_logloss=-math.log(pc[second]),field_TV=float(.5*abs(pm-p).sum()),zero_TV=float(.5*abs(pc-p).sum()))
   p_actual=p.copy();p_pred=pm.copy();p_zero=pc.copy()
  I*=U;mu=U*(-np.expm1(w*np.log1p(-p)));mu0=U*(1-q**w);r=q**(80-t-w);D+=r*(mu-mu0);M+=r*(I-mu)
  for e in v:i=loc[e['actions'][0]];N[i]+=1;W[i]+=e['root_value']
 Y=(N>0).astype(float);h0=1-q**80;ck('endpoint',Y,h0+D+M,1e-9)
 for ed in rep['cuts'][-1]['edges']:
  i=loc[ed['action']];assert N[i]==ed['n'] and W[i]==ed['w']
 assert row is not None;row.update(K=int(Y.sum()),D=float(D.sum()),M=float(M.sum()),H0=float(n*h0),first_ever=len(mr))
 assert row['first_ever']==row['K']
 return row,mr,dict(Y=Y,D=D,M=M,p_actual=p_actual,p_pred=p_pred,p_zero=p_zero),dict(err)
def stat(x):
 x=np.asarray(x,float);return dict(mean=float(x.mean()),se=float(x.std(ddof=1)/np.sqrt(len(x))),blocks=x.tolist())
def main():
 st=time.monotonic();a=read(S/'ACQUISITION128.json');f=read(S/'PREDICTION128.json');assert sha(S/'PREDICTION128.json')==a['prediction_receipt_sha'] and all(sha(S/k)==h for k,h in f['files'].items())
 rows=[];marks=[];arr=collections.defaultdict(list);errs=collections.defaultdict(float)
 with cf.ProcessPoolExecutor(max_workers=8,initializer=init) as p:
  for r,m,d,e in p.map(one,a['native_receipts'],chunksize=4):
   rows.append(r);marks+=m
   for k,v in d.items():arr[k].append(v)
   for k,v in e.items():errs[k]=max(errs[k],v)
 assert len(rows)==256
 ix={(r['g'],r['arm'],r['beta_index'],r['rep']):i for i,r in enumerate(rows)}
 assert len(ix)==256
 matches=[]
 for g in range(8):
  for bi in [1,2]:
   for r in range(4):
    z=[rows[ix[g,a,bi,r]] for a in range(4)]
    assert len({x['seed'] for x in z})==1
    matches.append(dict(g=g,beta_index=bi,rep=r,unrotated_first_action_match=len({x['first_action'] for x in z[:3]})==1,uniform_match=len({x['uniform'] for x in z})==1))
 write(S/'SEED_MATCH128.csv',matches)
 fields=np.load(S/'FIELD128.npz');pdat=np.load(S/'PREDICT128.npz');ob=pdat['obs'];attr=pdat['attrib'];crit=float(student.ppf(.975,7));groups=[];contrast=[]
 for arm in range(4):
  for bi in [1,2]:
   rr=[r for r in rows if r['arm']==arm and r['beta_index']==bi]
   met={k:stat([np.mean([r[k] for r in rr if r['g']==g]) for g in range(8)]) for k in ['field_L2','zero_L2','field_logloss','zero_logloss','field_TV','zero_TV','field_repeat','actual_repeat','zero_repeat','repeat_observed','K']}
   for k in ['L2','logloss']:
    met['delta_'+k]=stat([np.mean([r['field_'+k]-r['zero_'+k] for r in rr if r['g']==g]) for g in range(8)])
   for k in ['mse','zero_mse']:
    met['mark_'+k]=stat([np.mean([m[k] for m in marks if m['g']==g and m['arm']==arm and m['beta_index']==bi]) for g in range(8)])
   pass_f=all(met['delta_'+k]['mean']<0 for k in ['L2','logloss']);pass_r=all(met['delta_'+k]['mean']+crit*met['delta_'+k]['se']<0 for k in ['L2','logloss'])
   groups.append(dict(arm=arm,beta_index=bi,contexts=len(rr),metrics=met,finite_gate=bool(pass_f),robust_gate=bool(pass_r)))
   print('GROUP',arm,bi,'L2',met['delta_L2']['mean'],met['delta_L2']['se'],'log',met['delta_logloss']['mean'],met['delta_logloss']['se'],'mark',met['mark_mse']['mean'],met['mark_zero_mse']['mean'],'gate',pass_f,pass_r,flush=True)
 for arm in [1,2,3]:
  for bi in [1,2]:
   for g in range(8):
    base=[rows[ix[g,0,bi,r]] for r in range(4)];tr=[rows[ix[g,arm,bi,r]] for r in range(4)]
    delta=lambda k:float(np.mean([x[k]-y[k] for x,y in zip(tr,base)]))
    a=attr[g,arm-1,bi-1];v=ob[g,arm,bi-1]-ob[g,0,bi-1]
    assert abs(delta('K')-delta('D')-delta('M'))<1e-9
    contrast.append(dict(g=g,arm=arm,beta_index=bi,prior_tv=float(.5*abs(fields['prior'][g,arm]-fields['prior'][g,0]).sum()),second_tv=float(.5*abs(v[:159]).sum()),prior_component_l1=float(abs(a[0,:159]).sum()),mark_component_l1=float(abs(a[1,:159]).sum()),interaction_l1=float(abs(a[2,:159]).sum()),K2_difference=float(v[-1]),K2_prior=float(a[0,-1]),K2_mark=float(a[1,-1]),K2_interaction=float(a[2,-1]),actual_K2_difference=-delta('repeat_observed'),conditional_repeat_contrast=-delta('actual_repeat'),predicted_conditional_repeat_contrast=-delta('field_repeat'),K80_difference=delta('K'),K80_D=delta('D'),K80_M=delta('M')))
 write(S/'NATIVE_ROWS128.csv',rows);write(S/'FIRST_MARKS128.csv',marks);write(S/'GEOMETRY_CONTRAST128.csv',contrast)
 np.savez_compressed(S/'NATIVE_ARRAYS128.npz',**{k:np.array(v) for k,v in arr.items()})
 with (S/'FIELD_RINGS128.csv').open() as ff:rings=list(csv.DictReader(ff))
 ring_groups=[]
 for arm in [1,2,3]:
  for ring in ['all','r1_2','r3_4','r5plus']:
   rr=[z for z in rings if int(z['arm'])==arm and z['ring']==ring];assert len(rr)==8
   ring_groups.append(dict(arm=arm,ring=ring,metrics={k:stat([float(z[k]) for z in rr]) for k in ['cross_energy','naive_energy','noise_correction','signed_mean','prior_l1']}))
 con_groups=[]
 for arm in [1,2,3]:
  for bi in [1,2]:
   rr=[x for x in contrast if x['arm']==arm and x['beta_index']==bi];assert len(rr)==8
   con_groups.append(dict(arm=arm,beta_index=bi,metrics={k:stat([z[k] for z in rr]) for k in contrast[0] if k not in ['g','arm','beta_index']}))
 out=dict(status='PASS_SCOPED',histories=len(rows),events=20480,waves=256*22,first_marks=len(marks),seed_groups=len(matches),unrotated_first_action_matches=sum(z['unrotated_first_action_match'] for z in matches),all_uniform_matches=sum(z['uniform_match'] for z in matches),primary_finite_pass=sum(z['finite_gate'] for z in groups if z['arm'] in [1,2]),primary_robust_pass=sum(z['robust_gate'] for z in groups if z['arm'] in [1,2]),groups=groups,ring_groups=ring_groups,contrast_groups=con_groups,checks=dict(errs),files={f:sha(S/f) for f in ['NATIVE_ROWS128.csv','FIRST_MARKS128.csv','GEOMETRY_CONTRAST128.csv','NATIVE_ARRAYS128.npz','SEED_MATCH128.csv']},seconds=time.monotonic()-st,scope='Fresh geometry/seed paired cohort; 8 blocks,4 reps per arm/beta, pointwise t7, no full search closure or physical susceptibility.')
 dump(S/'EVALUATION128.json',out);print('EVAL',len(marks),out['primary_finite_pass'],out['primary_robust_pass'],dict(errs),flush=True)
 for z in ring_groups:
  m=z['metrics'];print('RING',z['arm'],z['ring'],m['cross_energy']['mean'],m['cross_energy']['se'],m['naive_energy']['mean'])
 for z in con_groups:
  m=z['metrics'];print('CONTRAST',z['arm'],z['beta_index'],*[m[k]['mean'] for k in ['prior_tv','second_tv','K2_difference','K2_prior','K2_mark','K80_difference','K80_D','K80_M']])
if __name__=='__main__':main()
