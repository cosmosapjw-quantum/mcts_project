from analyze115 import *
g=read(S/'COMMON_GRID115.json');p=read(S/'COMMON_GRID_PLAN115.json');a=np.load(S/'COMMON_GRID_BLOCKS115.npz')['blocks'];assert sha(S/'COMMON_GRID_PLAN115.json')==g['plan_sha'] and sha(S/'COMMON_GRID_BLOCKS115.npz')==g['blocks_sha'] and sha(S/'COMMON_GRID_INPUT115.txt')==g['input_sha'] and sha(S/'COMMON_GRID_BLOCKS115.txt')==g['text_sha']
assert p['contract_sha']==sha(S/'COMMON_GRID_CONTRACT115.md') and p['binary_sha']==sha(S/'cluster115') and p['main_plan_sha']==sha(S/'MC_PLAN115.json')
assert a.shape==(32,4,8,20) and len({x['seed'] for x in p['chains']+P['chains']})==3344
e={};ck(e,'common_grid_block_numeric',np.loadtxt(S/'COMMON_GRID_BLOCKS115.txt')[:,2:].reshape(a.shape),a,1e-15)
rng=np.random.default_rng(1150005);q=[]
# Independently resample four chains at each K,L. Count existence within the preregistered central interval.
for lo,hi in [(12,24),(24,48),(48,96)]:
 for f in ['binder','xiL']:
  rr=[next(x for x in p['groups'] if x['L']==L and x['K']==K) for L in [lo,hi] for K in [.435,.445]]
  samples=[]
  for _ in range(2000):
   v=[obs(a[x['group']][rng.integers(0,4,4)].mean((0,1)),x)[f] for x in rr]
   z0=v[0]-v[2];z1=v[1]-v[3]
   if z0*z1<0:samples.append(.435-.01*z0/(z1-z0))
  q.append(dict(L=lo,L2=hi,observable=f,central_bracket_fraction=len(samples)/2000,conditional_crossing_CI=np.quantile(samples,[.025,.5,.975]).tolist() if samples else None))
dump(S/'COMMON_GRID_CHECK115.json',dict(status='PASS_SCOPED',checks=e,bootstrap=q,scope='Independent chain bootstrap, central bracket conditional quantiles; bracket failure retained, not rigorous critical-point confidence interval.'))
v=read(S/'INDEPENDENT115.json');s=read(S/'SUMMARY115.json');v['checks'].update(e)
for x in (v,s):
 c=x['counts'];c.update(MC_main_groups=c['MC_groups'],MC_main_chains=c['MC_chains'],MC_common_grid_groups=32,MC_common_grid_chains=128,MC_groups=836,MC_chains=3344,MC_measurements=3997696,MC_thermalization=1351680,MC_blocks=26752)
s['common_grid']=dict(crossings=g['crossings'],peaks=g['peaks'],bootstrap=q)
dump(S/'SUMMARY115.json',s);dump(S/'INDEPENDENT115.json',v)
print('COMMON VERIFY',q,flush=True)
