from extract110 import *
import gzip
from collections import Counter
def main():
 a=read(S/'FRESH_RECEIPTS110.json');b=read(S/'COMPAT_RECEIPTS110.json');reg=read(S/'REGISTRATION.json');fr=read(S/'MODEL_FREEZE110.json')
 assert len(a)==1152 and len(b)==12 and sha(S/'MODELS110.npz')==fr['model_sha']
 for tag,v in reg['plans'].items():
  p=S/'plans'/f'{tag}.json';assert sha(p)==v['sha256'];jobs=read(p)
  ix=[r for r in a if r['path'].split('/')[-2]==tag];assert len(ix)==192
  for j,r in zip(jobs,ix):
   with gzip.open(B/r['path'],'rt') as f:q=__import__('json').load(f)
   assert q['input']==j
   assert r['seed']==j['seed']
 # paired seed across g0/g3; independent budgets and Rapfi, unique actual root orbit
 seen=set();sd={}
 for r in a:
  k=(r['core'],r['budget'],r['rep'],r['family']==2)
  assert r['seed'] not in sd or sd[r['seed']]==k;sd[r['seed']]=k
 assert len(sd)==768 and len({r['path'] for r in a})==1152 and len({r['orbit'] for r in reg['cores']})==24
 # Compatibility replay vs R86 record, not independent histories. Compare semantic records, not byte identity.
 checks=[];err={}
 for j,r in zip(read(S/'plans/compat.json'),b):
  assert sha(B/j['old_path'])==j['old_sha'] and sha(B/r['path'])==r['sha256']
  with gzip.open(B/j['old_path'],'rt') as f:x=__import__('json').load(f)['trace']
  with gzip.open(B/r['path'],'rt') as f:y=__import__('json').load(f)['trace']
  assert r['seed']==j['seed'] and len(x['events'])==len(y['events'])==128
  c=Counter();delta={}
  for v,w in zip(x['events'],y['events']):
   l=v['root_selection']['law'];m=w['root_selection']['law'];a0=np.argsort(l['actions']);b0=np.argsort(m['actions'])
   assert np.array_equal(np.array(l['actions'])[a0],np.array(m['actions'])[b0])
   c['path_mismatch']+=int(v['actions']!=w['actions']);c['mark_mismatch']+=int(v['root_value']!=w['root_value']);c['uniform_mismatch']+=int(l['u']!=m['u'])
   for k,z in [('probability',abs(np.array(l['p'])[a0]-np.array(m['p'])[b0]).max()),('score',abs(np.array(l['scores'])[a0]-np.array(m['scores'])[b0]).max())]:delta[k]=max(delta.get(k,0.),float(z))
  checks.append(dict(family=r['family'],core=r['core'],path=r['path'],old_path=j['old_path'],mismatch=dict(c),max_diff=delta))
 print('COMPAT',checks,flush=True)
 dump(S/'COMPAT110.json',dict(replays=checks,scope='Same old root/seed B128; semantic comparison across entry points, not new independent observations.'))
 reduce(b,'COMPAT110');reduce(a,'FRESH110')
if __name__=='__main__':main()
