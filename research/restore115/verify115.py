from analyze115 import *
import zipfile,gzip,csv
from scipy.interpolate import interp1d
R=B/'mqft_restore114_20261129';e={};src=read(S/'WAVE115.json')['source_hashes'].copy();reg=read(S/'REGISTRATION.json');assert sha(S/'THEORY_REGISTERED115.md')==reg['contract_sha'] and sha(R/'DAG.json')==reg['parent_dag_sha']
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(B/'mqft_restore69_20261126'/f)==sha(R/f)
for n,f in [(114,'ORIGINAL_SOURCE114.json'),(114,'SCIENCE_OBLIGATIONS114.json'),(114,'CONVERGENCE114.json'),(114,'Q36_ACCEPTANCE114.json'),(106,'THEORY.md'),(99,'FITS99.json'),(87,'CRITICAL87.json'),(76,'THEORY.md')]:pin(n,f,src)
orig=read(R/'ORIGINAL_SOURCE114.json');archives={'quantum.zip':Path.home()/'quantum.zip','omoknuni_quantum-main.zip':Path.home()/'Dropbox/omoknuni_quantum-main.zip','mcts_study.zip':Path.home()/'Dropbox/personal_projects/mcts_study.zip'}
assert all(sha(p)==orig['archives'][k] for k,p in archives.items())
ids={x['id'] for x in read(R/'SCIENCE_OBLIGATIONS114.json')['items']};assert len(ids)==15
zz={k:zipfile.ZipFile(p) for k,p in archives.items()};items=[]
for r in orig['items']:
 if r['id'] not in ids:continue
 a=zz[r['archive']].read(r['member']);assert hashlib.sha256(a).hexdigest()==r['member_sha'];l,u=r['source_lines'];ls=a.decode().splitlines();assert '\n'.join(f'{i+1}: {v}' for i,v in enumerate(ls[l-1:u],l-1))+'\n'==r['exact_source_span'];items.append(r)
assert len(items)==15
for r in orig['study']:
 a=zz['mcts_study.zip'].read(r['member']);assert hashlib.sha256(a).hexdigest()==r['sha256'];ls=a.decode().splitlines();assert all(ls[x['line']-1]==x['text'] for x in r['matching_lines'])
dump(S/'ORIGINAL_SOURCE115.json',dict(archives=orig['archives'],items=items,study=orig['study'],scope='All15 outstanding original spans and nine study documents reauthenticated.'))
wave=read(S/'WAVE115.json');e.update(wave['checks']);assert len(wave['raw_receipts'])==800
run=read(S/'MC_RUN115.json');assert sha(S/'MC_PLAN115.json')==run['plan_sha'] and sha(S/'cluster115')==run['binary_sha'] and sha(S/'MC_BLOCKS115.npz')==run['block_array_sha'] and sha(S/'MC_BLOCKS115.txt')==run['text_sha']
assert len(P['groups'])==run['groups']==804 and len(P['chains'])==run['chains']==3216 and len({x['seed'] for x in P['chains']})==3216
a=np.loadtxt(S/'MC_BLOCKS115.txt');ck(e,'independent_block_bytes_numeric',a[:,2:].reshape(Z.shape),Z,1e-15)
assert P['fields_sha']==sha(S/'FIELDS115.json') and P['contract_sha']==sha(S/'THEORY_REGISTERED115.md')
m=read(S/'MC_STATS115.json');e.update(m['checks']);rows=m['rows'];sc=read(S/'SCALING115.json');ng=read(S/'NATIVE_FIELD115.json')
# Exact uniform finite-width large-L diagnostic: distinct size sequence, no native acquisition.
uniform=[]
for L in [8,16,32,64,128,256]:
 _,G=graph(L);p=np.full(L*L,1/(L*L));c=np.arange(L*L)%L<L//2;b=pmf(G,p,c,e);q,w,mu,v=tilt(b,1.,0.)
 t=24*(1-1/L)/L**2;ck(e,'uniform_contact_mean',np.arange(5)@b.sum(1),t)
 rare=1-b[0].sum();tv=.5*abs(q-b).sum();uniform.append(dict(L=L,rare=float(rare),TV=float(tv),mean=float(mu[0]),variance=float(v[0,0]),scaled_rare=rare*L*L,scaled_TV=tv*L*L,leading_scaled_TV=24*math.expm1(1.)))
# Native field K0 product law Jensen bias, exact formula, independent pair-field moment check.
fmap={x['raw_path']:x for x in read(S/'FIELDS115.json')['fields']};bias=[]
for x in fmap.values():
 p=np.array(x['p']);p=p[p>0];n=len(p);lam=n*math.log(2)*p;r=-np.expm1(-lam);h=np.array(x['field']);ck(e,'poisson_field_inverse',expit(2*h),r);assert (2*r-1).mean()<=1e-13
 bias.append(dict(L=x['L'],core=x['core'],beta=x['beta'],n=n,pmax=float(p.max()),mean_m_K0=float((2*r-1).mean()),mean_occ_K0=float(r.mean()),h_min=float(h.min()),h_max=float(h.max()),mean_h=float(h.mean())))
# Alternative equal-complexity fixed-width smooth competitor. Seven knots determined by training K range only;
# linear interpolation hat basis plus 1/L interaction =14 params (critical:7 x values *2).
uni=[r for r in rows if r['role']=='uniform'];alt=[]
for c0 in sc['collapse']:
 f=c0['field'];power=c0['power'];tr=[r for r in uni if r['L']<=48 and r['obs'][f] is not None];te=c0['heldout'];knots=np.linspace(min(x['K'] for x in tr),max(x['K'] for x in tr),7)
 def design(rr):
  X=np.array([np.interp([r['K']],knots,np.eye(7)[j])[0] for r in rr for j in range(7)]).reshape(-1,7);u=np.array([1/r['L'] for r in rr]);return np.c_[X,u[:,None]*X]
 X=design(tr);Y=np.array([r['obs'][f] for r in tr]);log=f in ['chi','abs_m'];coef=np.linalg.lstsq(X,np.log(Y) if log else Y,rcond=None)[0];p=design(te)@coef;p=np.exp(p) if log else p
 er=(p/np.array([r['L'] for r in te])**power-np.array([r['scaled_observed'] for r in te]));alt.append(dict(field=f,parameters=14,rank=int(np.linalg.matrix_rank(X)),RMSE_scaled=float(np.sqrt(np.mean(er*er))),critical_RMSE_scaled=c0['RMSE_scaled']['critical'],prediction=p.tolist()))
# The stronger smooth model may or may not win; preserve all results.
# Extra finite native score bound check on raw: no new data or universal diffuse premise assumed.
def raw_prior(r):
 f=B/r['path'];assert sha(f)==r['sha256']
 with gzip.open(f,'rt') as z:_,row,_=map(json.loads,z)
 tr=row['trace'];rep=tr['replicas'][0];pr=np.array([x['prior'] for x in rep['cuts'][0]['edges']]);n=len(pr);b=tr['spec']['root_law']['beta_p'][0];cp=tr['spec']['c_puct'];es=sorted(rep['events'],key=lambda v:v['root_selection']['clock']);l=es[32]['root_selection']['law'];scores=np.array(l['scores']);p=np.array(l['p']);D=2+cp*math.sqrt(32)*pr.max()
 assert len(p)==n and np.ptp(scores)<=D+2e-6
 # use actual score spread for stable conditional bound as well as prior bound; cap at1.
 bound=min(1.,math.exp(b*D)/n);actual=min(1.,math.exp(b*np.ptp(scores))/n);assert p.max()<=min(bound,actual)+2e-6
 return dict(L=r['L'],beta=r['beta_index'],core=r['core'],arm=r['arm'],rep=r['rep'],n=n,prior_max=float(pr.max()),scaled_prior_max=float(n*pr.max()),pmax=float(p.max()),score_span=float(np.ptp(scores)),prior_bound=bound,span_bound=actual)
with cf.ProcessPoolExecutor(max_workers=8) as pool:prior=list(pool.map(raw_prior,reg['rows'],chunksize=8))
# Independent small exact source derivative from finite Gibbs partition, not MC estimates.
for q in m['exact_controls']:
 g=P['groups'][q['group']];eps=1e-5;pp=dict(g,H=g['H']+eps);mm=dict(g,H=g['H']-eps);o1,w1=exact(pp);o0,w0=exact(mm);o,w=exact(g)
 ck(e,'Gibbs_field_response',(o1['m']-o0['m'])/(2*eps),o['chi'],1e-6)
 ck(e,'Gibbs_logZ_field',(w1-w0)/(2*eps)/g['n'],o['m'] if g['H']!=0 or any(g['field']) else 0.,1e-6)
gstats=[]
for L in [13,15,17,19,21]:
 for beta in [0,1,3]:
  q=[r for r in wave['rows'] if r['L']==L and r['beta']==beta];v=[next(z for z in r['results'] if z['K']==1 and z['H']==0) for r in q];root=np.array([[np.mean([x[k] for x,r in zip(v,q) if r['core']==c]) for k in ['TV','rare']] for c in range(8)])
  b0=[x for x in bias if x['L']==L and x['beta']==beta];gstats.append(dict(L=L,beta=beta,TV_rare_ci=ci(root).tolist(),mean_pmax=float(np.mean([r['pmax'] for r in q])),mean_native_field_m0=float(np.mean([x['mean_m_K0'] for x in b0]))))
k0=m['K0_product_controls'];exact0=m['exact_controls'];counts=dict(historical_paths=800,new_native_paths=0,new_native_backups=0,exact_wave_source_cases=800*18,field_contexts=120,MC_groups=804,MC_chains=3216,MC_measurements=run['measurements'],MC_thermalization=run['thermalization'],MC_blocks=3216*8,exact_small_states=4*65536,exact_control_count=4)
summary=dict(status='PASS_SCOPED',counts=counts,wave_groups=gstats,uniform_wave=uniform,field_bias=bias,prior_bounds=prior,alternative_fixed_width=alt,scaling_fits=sc['fits'],collapse=sc['collapse'],peaks=sc['peaks'],field_secants=sc['field_secants'],K0_coverage={k:sum(x['inside95'][k] for x in k0) for k in ['m','chi','bond']},K0_max_abs={k:max(abs(x['errors'][k]) for x in k0) for k in ['m','chi','bond']},exact_control_coverage=sum(sum(x['inside95'].values()) for x in exact0),split_excludes_zero=sum(x['half_diff_CI'][1]>0 or x['half_diff_CI'][2]<0 for x in m['split']),scope='Fixed-width actual native-conditioned tilt and separate extensive declared Gibbs reference. Actual native critical limit and physical temperature remain unresolved. No universal replacement universality.')
dump(S/'SUMMARY115.json',summary);dump(S/'INDEPENDENT115.json',dict(status='PASS_SCOPED',counts=counts,checks=e,raw_receipts=wave['raw_receipts'],source_hashes=src,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0]),independence='Independent ordered vector enumeration, exact small spin enumeration and 16-state SW transition matrix, scalar Poisson/product and raw prior checks; same-agent. MC uncertainty and failures retained.'))
print('VERIFY',counts,e,flush=True);print('UNIFORM',uniform,'ALT',alt,flush=True);print('BIAS',[(r['L'],r['beta'],r['mean_native_field_m0']) for r in gstats],flush=True);print('SPLIT',summary['split_excludes_zero'],'K0',summary['K0_coverage'],'exact',summary['exact_control_coverage'],flush=True)
