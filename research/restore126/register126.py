from pathlib import Path
import json,hashlib,subprocess
s=Path.cwd();b=s.parent;o=b/'mqft_restore125_20261130';a=b/'mqft_restore69_20261126';q=b/'mqft_restore116_20261129';p=b/'mqft_restore122_20261130'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
git=lambda *x:subprocess.check_output(['git','-C',str(b/'mqft_restore39_20261125/repo'),*x],text=True).strip()
assert git('rev-parse','HEAD')=='f496545c52b31ca349a5c64fb5a7855176d198f4' and not git('status','--porcelain')
r=json.load(open(o/'REGISTRATION.json'));auth=r['authority_hashes'];assert all(sha(a/f)==sha(o/f)==sha(s/f)==h for f,h in auth.items())
src={}
def add(f):src[str(f.relative_to(b))]=sha(f)
for f in ['DAG.json','REGISTRATION.json','CLOSEOUT125.json','NEXT_DYNAMICS.md','CONVERGENCE125.json','PROGRESS125.json','SCIENCE_OBLIGATIONS125.json','PLOT_INVENTORY125.csv']:add(o/f)
for d in [b/'mqft_restore76_20261127',b/'mqft_restore87_20261128',q,p,b/'mqft_restore124_20261130']:add(d/'THEORY.md')
add(b/'mqft_restore79_20261127/ITEM_ACCEPTANCE79.json');add(p/'REGISTRATION.json')
base=json.load(open(p/'REGISTRATION.json'))['raw_receipts'];assert len(base)==240
manifest=json.load(open(q/'RUN_MANIFEST116.json'));add(q/'RUN_MANIFEST116.json');raw=manifest['raw_receipts']
rows=[dict(z) for z in base]
for L in [13,15,17,19,21]:
 plan=q/'plans'/f'L{L}_source.json';assert sha(plan)==manifest['files'][str(plan.relative_to(q))];add(plan)
 jobs={j['id']:j for j in json.load(open(plan))['jobs']}
 d=q/'data'/f'L{L}'/'source';rep=d/'report.json';add(rep);rr=json.load(open(rep))['completed'];assert len(rr)==64
 for x in rr:
  j=jobs[x['job_id']];sp=j['spec'];path=d/x['file'];n=int(j['position_id'][1:3]);be=sp['root_law']['beta_p'][0]
  rows.append(dict(L=L,beta_index=1 if abs(be-10/3)<1e-12 else 2,budget=sp['budget'],bytes=x['bytes'],core=n,h=sp['root_law']['logit_h'],id=j['id'],path=str(path.relative_to(b)),rep=j['replicate'],seed=sp['seed'],sha256=x['sha256']))
assert len(rows)==560 and len({z['id'] for z in rows})==560
for z in rows:
 path=b/z['path'];assert path.stat().st_size==z['bytes'] and sha(path)==z['sha256']
 assert raw[z['path']]==z['sha256']
keys={(z['L'],z['core'],z['rep'],z['beta_index'],z['h']):z for z in rows};assert len(keys)==560
for z in rows:
 if z['h']:assert keys[z['L'],z['core'],z['rep'],z['beta_index'],0.]['seed']==z['seed']
rr=dict(stage=126,authority='RESTORE69',parent=git('rev-parse','HEAD'),parent_dag_sha=sha(o/'DAG.json'),contract_sha=sha(s/'THEORY_REGISTERED126.md'),authority_hashes=auth,source_hashes=src,original_source_sha=sha(s/'ORIGINAL_SOURCE126.json'),raw_receipts=rows,mode_names=['total','x1','y1','x2','y2','source','r1_2','r3_4','r5plus'],native_subagent='NOT_RUN',new_native_histories=0,registration_repair='Initial manifest lookup used path relative to R116 instead of research root; corrected prior to registration and science run. No data/gate change.')
(s/'REGISTRATION.json').write_text(json.dumps(rr,indent=2,sort_keys=True)+'\n')
v=(o/'verify_prior125.py').read_text().replace('MQFT_RESTORE124_COMPLETE_20261130','MQFT_RESTORE125_COMPLETE_20261130').replace('0241f2fbb8021f54bf49c48ea892e73887cabae614f86311339cb69dc44a956f','66af1ced5480eea141ca99b301dcb85c8cdbf365667503d819437dfeed003e9e').replace('PRIOR_SNAPSHOT_VERIFY125','PRIOR_SNAPSHOT_VERIFY126')
(s/'verify_prior126.py').write_text(v)
print('REGISTERED',len(rows),sum(z['budget'] for z in rows),rr['contract_sha'])
