from wave115 import *
import subprocess
KC=math.log(1+math.sqrt(2))/2
COLS=['m','abs_m','m2','m4','b','b2','mb','m2b','m4b','x_re','x_im','y_re','y_im','x2','y2','f','f2','bf','mf','m3']
def jobs():
 out=[];spec=[];rng=np.random.default_rng(1150002)
 def add(role,L,K,H,site,field,E,**kw):
  site=list(map(int,site));field=list(map(float,field));ix={a:i for i,a in enumerate(site)};E=[[ix[a],ix[b]] for a,b in E]
  gid=len(spec);burn,samples=(384,1024) if role=='native' else (512,2048)
  if role=='exact_control':burn,samples=1024,8192
  spec.append(dict(group=gid,role=role,L=L,K=K,H=H,site=site,field=field,edges=E,n=len(site),burn=burn,samples=samples,blocks=8,**kw))
  for j in range(4):out.append(dict(id=len(out),group=gid,chain=j,seed=int(rng.integers(0,2**63))))
 for L in [8,12,16,24,32,48,64,96]:
  E,_=graph(L,periodic=True)
  for x in [-3,-1.5,-.75,0,.75,1.5,3]:add('uniform',L,KC+x/L,0.,range(L*L),[0.]*(L*L),E.tolist(),x=x)
 for L in [16,32]:
  E,_=graph(L,periodic=True)
  for K in [.35,KC,.52]:
   for H0 in [-.02,-.005,.005,.02]:add('field_control',L,K,H0,range(L*L),[0.]*(L*L),E.tolist())
 for r in read(S/'FIELDS115.json')['fields']:
  for K in [0.,.2,.35,KC,.5,.65]:add('native',r['L'],K,0.,r['legal'],r['field'],r['E'],core=r['core'],beta=r['beta'],raw_path=r['raw_path'])
 E,_=graph(4,periodic=True)
 for K,H0 in [(0.,.13),(.35,-.12),(KC,0.),(.6,.03)]:add('exact_control',4,K,H0,range(16),[.17*math.sin(i) for i in range(16)] if H0!=0 else [0.]*16,E.tolist())
 dump(S/'MC_PLAN115.json',dict(groups=spec,chains=out,columns=COLS,seed=1150002,KC=KC,contract_sha=sha(S/'THEORY_REGISTERED115.md'),fields_sha=sha(S/'FIELDS115.json'),binary_sha=sha(S/'cluster115')))
 with (S/'MC_INPUT115.txt').open('w') as f:
  print(len(out),file=f)
  for j in out:
   g=spec[j['group']];print(j['id'],g['L'],g['n'],len(g['edges']),g['burn'],g['samples'],g['blocks'],j['chain'],g['K'],g['H'],j['seed'],file=f)
   for a,h in zip(g['site'],g['field']):print(a,h,file=f)
   for a,b in g['edges']:print(a,b,file=f)
 print('MC REGISTERED',len(spec),len(out),flush=True)
def main():
 jobs();t=time.monotonic()
 subprocess.run([str(S/'cluster115'),str(S/'MC_INPUT115.txt'),str(S/'MC_BLOCKS115.txt')],check=True)
 plan=read(S/'MC_PLAN115.json');a=np.loadtxt(S/'MC_BLOCKS115.txt');n=len(plan['chains'])
 assert a.shape==(n*8,22) and np.array_equal(a[:,0].astype(int),np.repeat(np.arange(n),8)) and np.array_equal(a[:,1].astype(int),np.tile(np.arange(8),n))
 z=a[:,2:].reshape(len(plan['groups']),4,8,20);np.savez_compressed(S/'MC_BLOCKS115.npz',blocks=z)
 dump(S/'MC_RUN115.json',dict(status='COMPLETE',groups=len(plan['groups']),chains=n,measurements=sum(x['samples']*4 for x in plan['groups']),thermalization=sum(x['burn']*4 for x in plan['groups']),plan_sha=sha(S/'MC_PLAN115.json'),binary_sha=sha(S/'cluster115'),block_array_sha=sha(S/'MC_BLOCKS115.npz'),text_sha=sha(S/'MC_BLOCKS115.txt'),seconds=time.monotonic()-t))
 print('MC DONE',read(S/'MC_RUN115.json'),flush=True)
if __name__=='__main__':main()
