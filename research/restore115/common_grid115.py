from analyze115 import *
import subprocess
def main():
 rng=np.random.default_rng(1150004);spec=[];jobs=[]
 for L in [12,24,48,96]:
  E,_=graph(L,periodic=True)
  for K in [.38,.41,.425,.435,.445,.455,.47,.50]:
   gid=len(spec);g=dict(group=gid,role='uniform',L=L,K=K,H=0.,n=L*L,field=[0.]*(L*L),site=list(range(L*L)),edges=E.tolist(),burn=512,samples=2048,blocks=8)
   spec.append(g)
   for c in range(4):jobs.append(dict(id=len(jobs),group=gid,chain=c,seed=int(rng.integers(0,2**63))))
 assert len(set(j['seed'] for j in jobs)|set(j['seed'] for j in P['chains']))==len(jobs)+len(P['chains'])
 dump(S/'COMMON_GRID_PLAN115.json',dict(groups=spec,chains=jobs,binary_sha=sha(S/'cluster115'),contract_sha=sha(S/'COMMON_GRID_CONTRACT115.md'),main_plan_sha=sha(S/'MC_PLAN115.json')))
 with (S/'COMMON_GRID_INPUT115.txt').open('w') as f:
  print(len(jobs),file=f)
  for j in jobs:
   g=spec[j['group']];print(j['id'],g['L'],g['n'],len(g['edges']),512,2048,8,j['chain'],g['K'],0,j['seed'],file=f)
   for a,h in zip(g['site'],g['field']):print(a,h,file=f)
   for a,b in g['edges']:print(a,b,file=f)
 t=time.monotonic();subprocess.run([str(S/'cluster115'),str(S/'COMMON_GRID_INPUT115.txt'),str(S/'COMMON_GRID_BLOCKS115.txt')],check=True)
 z=np.loadtxt(S/'COMMON_GRID_BLOCKS115.txt');assert z.shape==(len(jobs)*8,22) and np.array_equal(z[:,0].astype(int),np.repeat(np.arange(len(jobs)),8)) and np.array_equal(z[:,1].astype(int),np.tile(np.arange(8),len(jobs)))
 a=z[:,2:].reshape(len(spec),4,8,20);np.savez_compressed(S/'COMMON_GRID_BLOCKS115.npz',blocks=a)
 rows=[]
 for g,v in zip(spec,a):
  rows.append(dict(group=g['group'],L=g['L'],K=g['K'],obs=obs(v.mean((0,1)),g),ci=jack(v,g)))
 crosses=[]
 for L,l in [(12,24),(24,48),(48,96)]:
  a0=[r for r in rows if r['L']==L];a1=[r for r in rows if r['L']==l]
  for f in ['binder','xiL']:
   x=np.array([r['K'] for r in a0]);y=np.array([r['obs'][f]-s['obs'][f] for r,s in zip(a0,a1)])
   cs=[]
   for i in range(len(x)-1):
    if y[i]*y[i+1]<=0:
     v=float(x[i]-(x[i+1]-x[i])*y[i]/(y[i+1]-y[i])) if y[i+1]!=y[i] else None
     cs.append(dict(bracket=[float(x[i]),float(x[i+1])],linear=v))
   crosses.append(dict(L=L,L2=l,observable=f,crossings=cs))
 peaks=[]
 for L in [12,24,48,96]:
  q=[r for r in rows if r['L']==L];peaks.append(dict(L=L,capacity=max(q,key=lambda r:r['obs']['capacity'])['K'],chi_abs=max(q,key=lambda r:r['obs']['chi_abs'])['K']))
 dump(S/'COMMON_GRID115.json',dict(status='COMPLETE_SCOPED',groups=len(spec),chains=len(jobs),measurements=len(jobs)*2048,thermalization=len(jobs)*512,rows=rows,crossings=crosses,peaks=peaks,plan_sha=sha(S/'COMMON_GRID_PLAN115.json'),input_sha=sha(S/'COMMON_GRID_INPUT115.txt'),blocks_sha=sha(S/'COMMON_GRID_BLOCKS115.npz'),text_sha=sha(S/'COMMON_GRID_BLOCKS115.txt'),seconds=time.monotonic()-t,scope='Distinct independent seeds and common K grid excluding Kc, reference only. Linear crossing interpolation and finite MC uncertainty; no native critical claim.'))
 print('COMMON GRID',crosses,peaks,flush=True)
if __name__=='__main__':main()
