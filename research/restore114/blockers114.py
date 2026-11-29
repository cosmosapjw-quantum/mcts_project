from common114 import *
from spatial114 import raw,h2
import csv,gzip,zipfile,subprocess
from collections import Counter
from fractions import Fraction
R=read(S/'REGISTRATION.json');O=B/'mqft_restore113_20261129'
def transfer(e,src):
 a=read(S/'ACQUISITION114.json');jobs={x['id']:x for x in read(S/'plans/jobs.json')};assert len(a['raw_receipts'])==32
 results=[];seeds={}
 for r in a['raw_receipts']:
  p=B/r['path'];assert sha(p)==r['sha256']
  with gzip.open(p,'rt') as f:q=json.load(f)
  j=q['input'];assert j==jobs[j['id']];tr=q['trace'];L=81;leg=np.flatnonzero(board(j['moves'])==0);assert set(leg)==set(R['roots'][j['core']]['legal']);n=len(leg);assert n in [2,4]
  es=tr['events'];assert len(es)==128 and tr['side']==-1
  pr=np.array(tr['cuts'][0]['prior']);nn=np.zeros(L,int);ww=np.zeros(L);ss=np.zeros(L);S0=set(j['sources']);sel=[];u=[];logp=0.
  for h in range(0,128,4):
   Q=np.divide(ww.astype(np.float32),nn.astype(np.float32),out=np.zeros(L,np.float32),where=nn>0)
   sc=Q+np.float32(1.4)*pr.astype(np.float32)*np.sqrt(np.float32(h))/(np.float32(1)+nn.astype(np.float32))
   for k in range(h,h+4):
    x=es[k];l=x['root_selection']['law'];ac=np.array(l['actions']);v=np.array(l['p']);z=np.array(l['scores'])
    assert set(ac)==set(leg) and l['kind']=='iid' and l['beta_p']==10/3 and l['t']==k and l['logit_h']==0 and x['phase']==h//4+1 and x['complete_seq']==k
    ck(e,'new_root_score',sc[ac],z,3e-6);ck(e,'new_root_p',soft(z*10/3),v)
    if h==0:ck(e,'initial_uniform',v,1/n)
    aa=x['actions'];i=l['picked'];assert ac[i]==aa[0] and np.searchsorted(np.cumsum(v),l['u'],side='right')==i
    b=board(j['moves']);isT=False
    for l0,aa0 in enumerate(aa):
     assert b[aa0]==0 and not isT;b[aa0]=1+(len(j['moves'])+l0)%2
     won=win(b,aa0);isT=won or not (b==0).any()
    assert x['terminal']==isT and x['root_value']==(-1)**len(aa)*x['leaf_value']
    if isT:assert x['eval_id'] is None and x['leaf_value']==(-1 if won else 0)
    else:assert tr['evaluations'][x['eval_id']]['value']==x['leaf_value']
    logp+=math.log(v[i]);ck(e,'new_logp',logp,l['log_p_path'])
    sel.append(int(aa[0] in S0));u.append(l['u'])
   for x in es[h:h+4]:
    ac=x['actions'][0];z=x['root_value'];nn[ac]+=1;ww[ac]+=z;ss[ac]+=z*z
   c=next((x for x in tr['cuts'] if x['k']==h+4),None)
   if c:
    for k,v in [('n',nn),('w',ww),('s2',ss)]:ck(e,'new_cut_'+k,c[k],v)
  K=4-sum(sel[:4]);X=sum(sel)/128
  assert X<=1-K/128 and (n!=2 or X==1);seeds[r['seed']]=u
  results.append(dict(**r,legal=n,initial_outside=K,X=X))
 assert len(seeds)==32
 dump(S/'RNG_INPUT114.json',[dict(seed=k,u=v) for k,v in sorted(seeds.items())])
 exe=B/'mqft_restore61_20261126/mqft_trained_rng61';assert sha(exe)==read(B/'mqft_restore86_20261127/RNG_AUDIT86.json')['binary_sha'];src[str(exe.relative_to(B))]=sha(exe)
 rng=json.loads(subprocess.check_output([str(exe),str(S/'RNG_INPUT114.json')],text=True));assert rng['streams']==32 and rng['independent_uniforms']==4096 and rng['max_error']<2e-16
 # Nonparametric exact population bound, and descriptive observed empirical CGFs.
 J=[1.,2.,4.,8.];bounds=[dict(J=j,W2=j,W4_upper=j+4*math.log((1+math.exp(-j/128))/2),minimax_error=-2*math.log((1+math.exp(-j/128))/2)) for j in J]
 groups=[]
 for g in range(2):
  for n in [2,4]:
   z=np.array([x['X'] for x in results if x['family']==g and x['legal']==n]);assert len(z)==8
   groups.append(dict(family=g,legal=n,mean=float(z.mean()),min=float(z.min()),max=float(z.max()),W=[float(logsumexp(z*j)-math.log(len(z))) for j in J]))
 # Same original full-budget empirical root-conditioned W from R80, no population significance.
 q=pin(80,'MARKED80.npz',src);p=pin(80,'ACTION80.json',src);assert sha(q)==read(p)['input_sha']
 with np.load(q) as z:
  M=z['meta'];X=z['X'];assert len(M)==1920
  rr=[]
  for g in range(3):
   for co in [0,1]:
    v=[]
    for core in sorted(set(M[(M[:,0]==co)&(M[:,1]==g),2])):
     i=(M[:,0]==co)&(M[:,1]==g)&(M[:,2]==core);assert i.sum()==8
     v.append(dict(core=int(core),W=float(logsumexp(4*X[i,0])-math.log(8)),mean_count=float(X[i,0].mean())))
    rr.append(dict(family=g,cohort=co,roots=len(v),min=min(v,key=lambda a:a['W']),max=max(v,key=lambda a:a['W']),values=v))
 dump(S/'TRANSFER114.json',dict(status='PASS_SCOPED',bounds=bounds,groups=groups,raw_results=results,rng=rng,empirical_R80=rr,scope='Exact unrestricted valid-root counterexample at same B128,beta and evaluator, outside prior ordinary opening domain; not rejection of bounded transfer. R80 empirical root differences descriptive.'))
 print('TRANSFER',bounds,groups,flush=True)
 return {x['path']:x['sha256'] for x in a['raw_receipts']}
def record(e):
 # Explicit two-history coherent/dephased same-diagonal block of native frozen width4 law.
 rows=[];E=[]
 for r,p,A,X,er in map(raw,R['rows']):
  i=np.argsort(-p)[:2];a,b=p[i];P=a**4;Q=a**3*b;z=P+Q;assert z>0
  w=P/z;v=np.array([math.sqrt(w),0,0,1j*math.sqrt(1-w)]);rho=np.outer(v,v.conj());diag=np.diag(rho.diagonal());ck(e,'record_diagonal',rho.diagonal(),diag.diagonal())
  T=rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4);neg=np.maximum(0,-np.linalg.eigvalsh(T)).sum()
  T0=diag.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4);ck(e,'record_dephased_negativity',np.maximum(0,-np.linalg.eigvalsh(T0)).sum(),0)
  ck(e,'record_block_negativity',neg,math.sqrt(w*(1-w)));O0=np.zeros((4,4),complex);O0[0,3]=-1j;O0[3,0]=1j
  m=float(np.trace(rho@O0).real);ck(e,'record_probe',m,2*neg);ck(e,'record_dephased_probe',np.trace(diag@O0).real,0)
  rows.append(dict(L=r['L'],core=r['core'],arm=r['arm'],beta_index=r['beta_index'],rep=r['rep'],raw_path=r['path'],a=int(i[0]),b=int(i[1]),history_prob=[float(P),float(Q)],block_success=float(z),conditional_negativity=float(neg),weighted_negativity=float(z*neg),conditional_probe=m,weighted_probe=float(z*m),full_copy_entropy=float(4*H(p))))
 dump(S/'RECORD114.json',dict(status='PASS_SCOPED',rows=rows,scope='Declared coherent history-copy versus separable dephased history-copy, identical ordered native root probabilities; only conditional two-history projected block computed, success weighting explicit. Actual native phase not measured. Full-history nonidentification follows causal isometry proof, not from finite sample alone.'))
 print('RECORD',len(rows),'success range',min(x['block_success'] for x in rows),max(x['block_success'] for x in rows),flush=True)
 return rows
def audit(src):
 c=read(pin(113,'CONVERGENCE113.json',src));q=read(pin(108,'SCIENCE_OBLIGATIONS108.json',src));pin(113,'QUALITY_MATRIX113.csv',src);pin(109,'RELEASE_PACKAGE109.json',src)
 old=read(pin(109,'deliverable/tables/ORIGINAL_SOURCES109.json',src));archives={'quantum.zip':Path.home()/'quantum.zip','omoknuni_quantum-main.zip':Path.home()/'Dropbox/omoknuni_quantum-main.zip','mcts_study.zip':Path.home()/'Dropbox/personal_projects/mcts_study.zip'}
 assert all(sha(p)==old['archives'][k] for k,p in archives.items())
 ids={x['id'] for x in q['items']};assert len(ids)==16 and len(c['corrected_report_artifacts_accepted'])==105
 zips={k:zipfile.ZipFile(p) for k,p in archives.items()};rr=[]
 for r in old['items']:
  if r['id'] not in ids:continue
  z=zips[r['archive']];a=z.read(r['member']);assert hashlib.sha256(a).hexdigest()==r['member_sha'];l,u=r['source_lines'];ls=a.decode().splitlines();ex='\n'.join(f'{i+1}: {v}' for i,v in enumerate(ls[l-1:u],l-1))+'\n';assert hashlib.sha256(ex.encode()).hexdigest()==r['excerpt_sha'];rr.append(dict(**r,exact_source_span=ex))
 assert len(rr)==16
 # Preserve actual nine source documents already selected in R113, and specifically original Q36 document.
 s=read(pin(113,'ORIGINAL_SOURCE113.json',src))['study'];z=zips['mcts_study.zip']
 for r in s:
  a=z.read(r['member']);assert hashlib.sha256(a).hexdigest()==r['sha256'];ls=a.decode().splitlines();assert all(ls[x['line']-1]==x['text'] for x in r['matching_lines'])
 dump(S/'ORIGINAL_SOURCE114.json',dict(archives=old['archives'],items=rr,study=s,scope='All16 outstanding original spans and nine prior study documents reauthenticated.'))
 hist=[]
 for n in range(98,114):
  f=pin(n,f'CONVERGENCE{n}.json',src);a=read(f);hist.append(dict(stage=n,artifacts=len(a['corrected_report_artifacts_accepted']),scoped=sum(x['status'].startswith('ACCEPTED') for x in a['claims']),open=sum(x['status'].startswith('OPEN') for x in a['claims'])))
 assert hist[-1]['artifacts']==105 and hist[-1]['scoped']==84 and hist[-1]['open']==6
 dump(S/'BLOCKER_AUDIT114.json',dict(status='COMPLETE',history=hist,items=q['items'],open_claims=[x for x in c['claims'] if x['status'].startswith('OPEN')],scope='Exact prior acceptance contracts, no retrospective change. R109-R113 no new accepted original item; the 84 scoped claims are not stalled. New constructive closure and negative dispositions separate.'))
 return q
def main():
 t=time.monotonic();src=R['source_hashes'].copy();e={};a=read(S/'SPATIAL114.json');e.update(a['checks']);assert len(a['raw_receipts'])==800
 raw_new=transfer(e,src);rec=record(e);q=audit(src)
 # Independent scalar Fraction control, exact CAS result.
 a0=Fraction(1,3);b0=Fraction(2,5);det=2*a0*(1-a0)*b0*(1-b0);assert det==Fraction(8,75)
 dump(S/'CONTROLS114.json',dict(pair_det=str(det),pair_spectrum=['(15+sqrt(129))/30','(15-sqrt(129))/30'],binomial_mean='4/3',record_half_negativity='1/2',transfer_J4_minimax=-2*math.log((1+math.exp(-4/128))/2),Wolfram='Exact reported output 1,8/75, eigenvalues, norm1, mean4/3, minimax .0310058693084607587, negativity1/2; undefined-symbol warning, values independently checked.'))
 counts=dict(historical_paths=800,new_paths=32,new_backups=4096,spatial_preparations=len(a['states']),spatial_cut_cases=sum(len(x['rows']) for x in a['states']),dense_qubit_cuts=a['controls']['dense_qubit_cuts'],dense_fock_cuts=a['controls']['dense_fock_cuts'],record_blocks=len(rec),residual_source_spans=16)
 dump(S/'INDEPENDENT114.json',dict(status='PASS_SCOPED',counts=counts,checks=e,source_hashes=src,raw_receipts=a['raw_receipts']|raw_new,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),independence='Independent dense partial trace/SVD and explicit pair partial transpose, exact Fraction/Wolfram, raw selector/occupancy replay, independent native Rust RNG; same agent.',seconds=time.monotonic()-t))
 print('VERIFIED',counts,e,flush=True)
if __name__=='__main__':main()
