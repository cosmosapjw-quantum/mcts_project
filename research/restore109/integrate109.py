from common109 import *
import csv,zipfile,shutil,html,re,subprocess,collections,sys
from PIL import Image
O=B/'mqft_restore108_20261129';P=B/'mqft_restore39_20261125/repo';D=S/'deliverable'
PARENT='847f622d7d65dba3a492897f7ae15831f132b112'
def cr(p):return list(csv.DictReader(open(p,newline='')))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
def st(n):
 p=list(B.glob(f'mqft_restore{n}_20*'));assert len(p)==1,(n,p);return p[0]
def stage_num(p):return int(p.name.split('restore')[1].split('_')[0])
def safe(p):assert p.is_file() and not p.is_symlink();return p
def copy(p,dst):
 dst=D/dst;dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.exists():assert sha(dst)==sha(p)
 else:shutil.copy2(safe(p),dst)
 return dst.relative_to(D).as_posix()
def write(p,s):q=D/p;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(s)
def dumpD(p,v):q=D/p;q.parent.mkdir(parents=True,exist_ok=True);dump(q,v)
def esc(s):return html.escape(str(s),quote=True)
def link(p,label=None):return f'<a href="{esc(p)}">{esc(label or p)}</a>'
def md(s):return str(s).replace('|','\\|').replace('\n',' ')
def check_pair(r):
 p=B/r['stage']/r['plot'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 assert a.stat().st_size==int(r['png_bytes']) and b.stat().st_size==int(r['pdf_bytes']) and sha(a)==r['png_sha'] and sha(b)==r['pdf_sha'],str(p)
 with Image.open(a) as im:im.verify()
 with b.open('rb') as f:assert f.read(5)==b'%PDF-'
 return str(a.relative_to(B)),str(b.relative_to(B))
def refs(m):
 out={}
 for k in ['raw_receipts','prior_raw_receipts','diagnostic_receipts']:
  v=m.get(k) or []
  if isinstance(v,dict):it=v.items()
  else:it=((x['path'],x['sha256']) for x in v if 'path' in x and 'sha256' in x)
  for p,h in it:
   assert not p.startswith('/') and (p not in out or out[p]==h),(k,p)
   out[p]=h
 return out
def main():
 start=time.monotonic();src={};assert git('rev-parse','HEAD')==PARENT and not git('status','--porcelain')
 # The package is intentionally rebuilt only from authenticated source.
 assert not any(D.iterdir()),'deliverable must start empty'
 q=read(O/'CONVERGENCE108.json');qm={r['id']:r for r in cr(O/'QUALITY_MATRIX108.csv')};cat=cr(S/'ORIGINAL_TARGET_CATALOG.csv');cw0={r['id']:r for r in cr(S/'PLOT_GROUP_CROSSWALK.csv')};accepted=set(q['corrected_report_artifacts_accepted']);res=read(O/'SCIENCE_OBLIGATIONS108.json');un={x['id']:x for x in res['items']}
 assert len(cat)==len(qm)==len(cw0)==121 and len(accepted)==105 and len(un)==16 and accepted|set(un)==set(qm) and not accepted&set(un)
 for f in ['CONVERGENCE108.json','QUALITY_MATRIX108.csv','ORIGINAL_OUTPUT_PROGRESS108.csv','SCIENCE_OBLIGATIONS108.json','PLOT_INVENTORY108.csv','PROGRESS108.json','DAG.json']:pin(108,f,src)
 for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:
  assert sha(S/f)==sha(st(69)/f);copy(S/f,'authority/'+f)
 for f in ['CONVERGENCE108.json','QUALITY_MATRIX108.csv','ORIGINAL_OUTPUT_PROGRESS108.csv','SCIENCE_OBLIGATIONS108.json','PLOT_INVENTORY108.csv']:copy(O/f,'tables/'+f)
 inv=cr(O/'PLOT_INVENTORY108.csv');assert len(inv)==len({r['png_sha'] for r in inv})==829
 with cf.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(check_pair,inv))
 print('INVENTORY ALL',len(inv),flush=True)
 # Exact ZIP source spans and study corpus inventory. Source filenames from original locked catalog.
 paths={'quantum.zip':Path.home()/'quantum.zip','omoknuni_quantum-main.zip':Path.home()/'Dropbox/omoknuni_quantum-main.zip','mcts_study.zip':Path.home()/'Dropbox/personal_projects/mcts_study.zip'}
 original=read(O/'ORIGINAL_SOURCE108.json')['archives'];assert all(sha(p)==original[k] for k,p in paths.items())
 archives={k:zipfile.ZipFile(p) for k,p in paths.items()}
 guides=['omoknuni_quantum-main/docs/quantum_physics/STATISTICAL_MECHANICS_ANALYSIS_GUIDE.md','omoknuni_quantum-main/docs/quantum_physics/QUANTUM_PHENOMENA_ANALYSIS_GUIDE.md']
 origrows=[]
 for c in cat:
  k=c['id'];r=qm[k];assert r['owner']==cw0[k]['primary_node'];ar=c['archive'];member=c['member']
  if ar=='guide_only':
   ar='omoknuni_quantum-main.zip';hit=[]
   for g in guides:
    b=archives[ar].read(g);ls=b.decode().splitlines()
    hit.extend((g,b,ls,i+1) for i,l in enumerate(ls) if member in l and re.search(r'(?<![A-Za-z0-9_])'+re.escape(member)+r'(?![A-Za-z0-9_.])',l))
   # prior quality matrix pins exact guide member SHA and source line.
   hit=[(g,b,ls,l) for g,b,ls,l in hit if hashlib.sha256(b).hexdigest()==r['source_sha'] and str(l)==r['source_span']]
   assert len(hit)==1,(k,[(g,l) for g,b,ls,l in hit]);g,b,ls,l=hit[0];member0=g;lo=hi=l
  else:
   member0=member;b=archives[ar].read(member);ls=b.decode().splitlines();lo,hi=int(c['start']),int(c['end']);assert c['function'] in ls[lo-1] and hashlib.sha256(b).hexdigest()==c['member_sha256']==r['source_sha'] and r['source_span']==f'{lo}-{hi}',k
  h=hashlib.sha256(b).hexdigest();excerpt='\n'.join(f'{i+1}: {v}' for i,v in enumerate(ls[lo-1:hi],lo-1))+'\n';write('original_spans/'+k+'.txt',excerpt)
  origrows.append(dict(id=k,archive=ar,archive_sha=original[ar],member=member0,member_sha=h,source_lines=[lo,hi],source_kind='GUIDE_LABEL_ONLY' if c['archive']=='guide_only' else 'EXACT_FUNCTION_SPAN',label=c['member'] if c['archive']=='guide_only' else c['function'],excerpt_path='original_spans/'+k+'.txt',excerpt_sha=sha(D/'original_spans'/f'{k}.txt')))
 assert sum(x['source_kind']=='EXACT_FUNCTION_SPAN' for x in origrows)==94
 print('ORIGINAL SPANS',len(origrows),flush=True)
 # Study corpus: all archive members inventoried; core documents explicitly mapped by source section.
 prior9={r['member']:r['sha256'] for r in read(O/'ORIGINAL_SOURCE108.json')['study_selected']}
 topic_map={
 'v3.0/qft-mcts-foundations.md':'1;2;3','v3.0/qft-mcts-decoherence.md':'5','v3.0/qft-mcts-statistical.md':'2;3;4','v3.0/quantum-mcts-validation-plan.md':'1;2;3;4;5;7',
 'effective-action-mcts.md':'1','classical-limit-consistency.md':'1;5','quantum-info-mcts.md':'4;5','qft-mcts-math-foundations.md':'1;2;3',
 'v2.0/quantum-theory-foundations-v2.md':'1;5','v2.0/qft-mcts-math-foundations-v2.md':'1;3;5','v4.0/classical_action_correction.md':'1','v4.0/consistent_quantum_corrections.md':'1;5','v4.0/corrected_hbar_eff_derivation.md':'5','v4.0/exact_hbar_eff_derivation.md':'5','v4.0/quantum-mcts-refined.md':'1;2;3;5','v4.0/quantum_mcts.md':'1;2;3;5','v4.0/quantum_mcts_engineering.md':'1;2;3;5;7','v4.0/quantum-mcts-engineering.md':'1;2;3;5;7','v5.0/implementation_changes.md':'1;5;7','v5.0/quantum_mcts_corrected.md':'1;3;4;5','v5.0/new_quantum_mcts.md':'1;2;3;5','v5.0/COMPREHENSIVE_PLOT_DOCUMENTATION.md':'1;2;3;4;5;6;7','v6.0/quantum_mcts_foundation.md':'1;2;3;4;5','v6.0/quantum_mcts_validation.md':'1;2;3;4;5;7'}
 studies=[];z=archives['mcts_study.zip'];assert z.testzip() is None
 for i in z.infolist():
  if i.is_dir():continue
  b=z.read(i.filename);h=hashlib.sha256(b).hexdigest();short=i.filename.removeprefix('mcts_study/');mapped=topic_map.get(short,'');heads=[];title=''
  if i.filename in prior9:assert h==prior9[i.filename]
  if i.filename.endswith('.md'):
   ls=b.decode().splitlines();heads=[dict(line=j+1,text=v.strip()) for j,v in enumerate(ls) if re.match(r'^#{1,2} +\S',v)]
   title=next((v['text'].lstrip('# ') for v in heads if v['text'].startswith('# ')),short)
   if mapped:
    # Read the actual text; retain exact heading and adjacent nonempty source sentence, not a guessed section title.
    sections=[]
    for a in heads:
     j=a['line'];v=next(((t+1,s) for t,s in enumerate(ls[j:j+12],j) if s.strip() and not s.startswith(('#','```','---'))),None)
     sections.append(dict(**a,adjacent_line=v[0] if v else None,adjacent_source=v[1] if v else None))
    dumpD('study/source_sections/'+short.replace('/','__')+'.json',dict(member=i.filename,sha256=h,sections=sections))
  studies.append(dict(member=i.filename,bytes=len(b),sha256=h,title=title,headings=len(heads),review_status='CORE_TEXT_SECTION_CROSSWALK' if mapped else 'ORIGINAL_MEMBER_INVENTORIED_NOT_REWRITTEN',synthesis_sections=mapped))
 assert set(topic_map)=={x['member'].removeprefix('mcts_study/') for x in studies if x['synthesis_sections']}
 cw(D/'study/STUDY_CORPUS.csv',studies);copy(S/'STUDY_SYNTHESIS109.md','study/REVISED_MQFT_STUDY.md')
 dumpD('tables/ORIGINAL_SOURCES109.json',dict(archives=original,items=origrows,study_members=studies,scope='Original function/guide bytes and exact spans, all study member hashes; mapped core text headings and source lines, other members inventory only.'))
 for z0 in archives.values():z0.close()
 print('STUDY',len(studies),'core',len(topic_map),flush=True)
 # Load authoritative historical stage manifests and publication receipts.
 stages={};claims=q['claims'];needed=set(range(79,109));release_evidence={};local_raw={};cleanup=read(B/'MQFT_EXECUTION_CLEANUP_20261129'/'ARCHIVE_ONLY_INDEX.json');archive_index=cleanup['entries']
 def track(p,h=None):
  key=str(p.relative_to(B));got=sha(safe(p))
  if h is not None:assert got==h,(key,got,h)
  if key in src:assert src[key]==got
  src[key]=got;return got
 def efile(n,f,embed=True):
  stg=st(n);m=stages[n]['manifest'];p=stg/f;h=track(p,m['files'][f]);key=str(p.relative_to(B));dst=None
  if embed and p.stat().st_size<=2*1024**2 and p.suffix not in ('.bin','.pt','.bundle'):
   dst=copy(p,f'evidence/R{n}/'+f)
  # retain even when not included as full content
  v=dict(path=key,sha256=h,bytes=p.stat().st_size,embedded=dst,stage=n,commit=stages[n]['commit'],git_url=f'https://github.com/cosmosapjw-quantum/mcts_project/blob/{stages[n]["commit"]}/research/restore{n}/{f}')
  if key in release_evidence and release_evidence[key]['embedded'] is not None:v['embedded']=release_evidence[key]['embedded']
  release_evidence[key]=v;return v
 for n in sorted(needed):
  p=st(n);mp=p/f'RUN_MANIFEST{n}.json';pub=read(p/'PUBLICATION_RECEIPT.json');track(mp,pub['run_manifest_sha256']);track(p/'PUBLICATION_RECEIPT.json')
  subprocess.run(['git','-C',str(P),'merge-base','--is-ancestor',pub['commit'],PARENT],check=True)
  # Read the exact committed manifest and ensure it matches the historical local manifest.
  blob=subprocess.check_output(['git','-C',str(P),'show',f'{pub["commit"]}:research/restore{n}/RUN_MANIFEST{n}.json']);assert hashlib.sha256(blob).hexdigest()==sha(mp)
  m=read(mp);stages[n]=dict(manifest=m,commit=pub['commit'],path=p.name,command=m.get('command',m.get('command_contract')),manifest_sha256=sha(mp),raw=refs(m))
  copy(mp,f'evidence/R{n}/RUN_MANIFEST{n}.json');copy(p/'PUBLICATION_RECEIPT.json',f'evidence/R{n}/PUBLICATION_RECEIPT.json')
  for f in ['THEORY.md','RESULTS_KO.md','DRIFT_WATCHDOG.md',f'PLOT_MANIFEST{n}.json',f'ORIGINAL_OUTPUT_EVIDENCE{n}.csv',f'ITEM_RECONSTRUCTION{n}.json',f'ORIGINAL_SOURCE{n}.json',f'SUMMARY{n}.json',f'execute{n}.sh']:
   if f in m['files']:efile(n,f,True)
  for f in m['files']:
   if f.endswith('.py') or f.endswith('.sh'):
    if '/' not in f:efile(n,f,True)
  for k,h in stages[n]['raw'].items():
   assert k not in local_raw or local_raw[k]==h,k;local_raw[k]=h
 print('STAGES',len(stages),flush=True)
 # Raw availability is not a fresh rehash of every old history. Archive-only entries
 # require exact original byte identity from cleanup index, others must exist.
 rstat=[]
 for k,h in sorted(local_raw.items()):
  p=B/k
  if p.is_file():state='LOCAL_PRESENT_NOT_REHASHED_IN_R109'
  elif k in archive_index and archive_index[k]['sha256']==h:state='ARCHIVE_ONLY_VERIFIED_AT_CLEANUP'
  else:state='MISSING_OR_UNRESOLVED'
  rstat.append(dict(path=k,sha256=h,availability=state))
 cw(D/'tables/RAW_AVAILABILITY109.csv',rstat)
 av={r['path']:r['availability'] for r in rstat}
 stage_rows=[]
 for n,s0 in stages.items():
  c=collections.Counter(av[k] for k in s0['raw'])
  stage_rows.append(dict(stage=n,path=s0['path'],commit=s0['commit'],manifest_sha=s0['manifest_sha256'],historical_command=str(s0['command']),raw_local=c['LOCAL_PRESENT_NOT_REHASHED_IN_R109'],raw_archive_only=c['ARCHIVE_ONLY_VERIFIED_AT_CLEANUP'],raw_missing=c['MISSING_OR_UNRESOLVED'],rerun_status='NOT_RUN_R109',historical_inputs=len(s0['manifest'].get('inputs',{}))))
 cw(D/'tables/REPRODUCTION109.csv',stage_rows)
 # Every claim evidence path validated; resolve legacy relative refs only against declared owning stage.
 claim_index=[];relfix=[]
 for c in claims:
  ev=[]
  for f in c['evidence']:
   if '/' not in f:
    n=c['stage'];relfix.append(dict(claim=c['id'],original=f,resolved=st(n).name+'/'+f))
   else:
    p=Path(f);n=stage_num(B/p.parts[0]);f=Path(*p.parts[1:]).as_posix()
   ev.append(efile(n,f,True))
  claim_index.append(dict(**c,canonical_evidence=ev))
 assert len(claim_index)==76
 # Canonical plot selection exactly matches latest authoritative item list; include
 # R102 L44 empirical panels in addition to R108 constructed counterexample.
 selected={};animations={};items=[];orig={r['id']:r for r in origrows}
 inv0={(r['stage'],Path(r['plot']).name):r for r in inv}
 def fig(n,f):
  key=(n,f['figure'])
  if key in selected:return selected[key]
  p=st(n);r=inv0[(p.name,f['figure'])];assert r['png_sha']==f['png_sha'] and r['pdf_sha']==f['pdf_sha']
  a=p/(r['plot']+'.png');b=p/(r['plot']+'.pdf')
  efile(n,str(a.relative_to(p)),False);efile(n,str(b.relative_to(p)),False)
  subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
  v=dict(stage=n,name=f['figure'],ids=f['ids'],png=copy(a,f'figures/R{n}/{f["figure"]}.png'),pdf=copy(b,f'figures/R{n}/{f["figure"]}.pdf'),png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],scope=f.get('scope',''))
  selected[key]=v;return v
 def anim(n,a):
  p=st(n);f=p/a['path'];key=(n,a['path'])
  if key in animations:return animations[key]
  efile(n,a['path'],False);assert sha(f)==a['sha256']
  with Image.open(f) as im:
   assert im.n_frames==a['frames'];hs=[]
   for i in range(im.n_frames):im.seek(i);hs.append(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest())
   assert hs==a['frame_rgb_sha256'] and len(set(hs))==len(hs)
  v=dict(stage=n,id=a['id'],path=copy(f,f'figures/R{n}/'+Path(a['path']).name),sha256=a['sha256'],frames=a['frames'],frame_rgb_sha256=hs)
  animations[key]=v;return v
 for c in cat:
  k=c['id'];r=qm[k];n=int(r['latest_stage']);p=st(n);pm=read(p/f'PLOT_MANIFEST{n}.json');ff=[f for f in pm['figures'] if k in f['ids']];assert ff,k
  if n==79:
   assert k=='L31';v=next(x for x in cr(p/'ORIGINAL_OUTPUT_EVIDENCE79.csv') if x['id']==k);assert v['current_evidence']=='CORRECTED_REPORT_ARTIFACT_ACCEPTED' and k in accepted
   assert set(v['evidence_figures'].split(';'))=={f['figure'] for f in ff}
   receipt=efile(79,'ORIGINAL_OUTPUT_EVIDENCE79.csv');method=v['scope'];result='R79 original nine-panel summary accepted as a report; original scientific hypotheses remain uncertified.'
  else:
   v=next(x for x in read(p/f'ITEM_RECONSTRUCTION{n}.json')['items'] if x['id']==k)
   assert set(v.get('figures',[v.get('figure')]))=={f['figure'] for f in ff},k
   assert v['decision'].startswith('ACCEPTED')==(k in accepted) and v['original_science']=='NOT_CERTIFIED',k
   receipt=efile(n,f'ITEM_RECONSTRUCTION{n}.json');method=v['method'];result=v.get('result',r['latest_scope'])
  pics=[fig(n,f) for f in ff];supp=[]
  if k=='L44':
   p0=st(102);pm0=read(p0/'PLOT_MANIFEST102.json');supp.extend(fig(102,f) for f in pm0['figures'] if k in f['ids'])
  # add R109 bridge only as new supplementary result, not latest acceptance evidence
  for f in read(S/'PLOT_MANIFEST109.json')['figures']:
   if k not in f['ids']:continue
   v0=dict(stage=109,name=f['figure'],ids=f['ids'],png=copy(S/'plots'/(f['figure']+'.png'),f'figures/R109/{f["figure"]}.png'),pdf=copy(S/'plots'/(f['figure']+'.pdf'),f'figures/R109/{f["figure"]}.pdf'),png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],scope=f['scope'])
   supp.append(v0);selected[(109,f['figure'])]=v0
  ans=[anim(n,a) for a in pm.get('animations',[]) if a['id']==k]
  item=dict(id=k,owner=r['owner'],route=r['route'],label=c['function'] or c['member'],status='CORRECTED_SCOPED_ARTIFACT' if k in accepted else 'PARTIAL_PHYSICAL_OBLIGATION',legacy_corrected_state=r['corrected_output_state'],final_science='NOT_CERTIFIED',stage=n,source=orig[k],acceptance=r['final_acceptance'],scope=r['latest_scope'],method=method,result=result,receipt=receipt,figures=pics,supplementary=supp,animations=ans,claims=[x['id'] for x in claim_index if k in x['items']],residual=un.get(k),theory=release_evidence[str((p/'THEORY.md').relative_to(B))],results=release_evidence[str((p/'RESULTS_KO.md').relative_to(B))],historical_command=stages[n]['command'])
  items.append(item)
 assert len(items)==121 and all(x['figures'] for x in items)
 assert len(animations)==9 and {x['id'] for x in animations.values()}=={'Q04','Q12','Q17','Q22','Q27','Q33','Q39','Q44'}
 # New finite bridge data and summary included directly.
 for f in ['THEORY.md','STUDY_SYNTHESIS109.md','BRIDGE109.json','BRIDGE109.npz','PLOT_MANIFEST109.json','bridge109.py','plot109.py','THEORY_REGISTERED109.md','REGISTRATION.json']:
  copy(S/f,'evidence/R109/'+f)
 for f in ['BRIDGE109.json','BRIDGE109.npz']:
  a=read(S/'BRIDGE109.json');assert sha(S/'BRIDGE109.npz')==a['array_sha']
 # Later R109 claims explicitly not substituted for historical item acceptance.
 new=[dict(id='Q-COHERENCE-BUDGET-47',stage=109,items=['Q35','G23','Q40'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Fixed product-basis MI loss equals joint minus marginal relative entropy coherence; nonnegative. 19008 full cuts in5760 declared states,16537 positive above1e-10, max1.726179 nat. Conditional success weighting retained.',limit='Declared finite state and fixed basis, not optimized discord or native physical quantum coherence.',evidence=['evidence/R109/THEORY.md','evidence/R109/BRIDGE109.json','evidence/R109/BRIDGE109.npz']),
 dict(id='Q-CMI-CONDITIONING-48',stage=109,items=['Q37','Q40','G23'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Conditioning-only dephasing CMI change may have either sign, bounded by C_B(ABC)-C_B(B); endpoint dephasing cannot increase CMI at fixed B. 36288 declared tripartitions:7550 increase,16108 decrease,12630 near zero; exact GHZ and orthogonal-X conditioning controls, independent block CMI checks.',limit='Declared finite state and fixed basis; no identification of native Markov closure or physical quantum record.',evidence=['evidence/R109/THEORY.md','evidence/R109/BRIDGE109.json','evidence/R109/BRIDGE109.npz'])]
 for x in items:x['supplementary_claims']=[c['id'] for c in new if x['id'] in c['items']]
 dumpD('tables/CLAIMS109.json',dict(historical_claims=claim_index,new_claims=new,relative_reference_resolutions=relfix,open_count=6))
 dumpD('tables/ITEMS109.json',dict(items=items,scope='105 scoped corrected;16 partial;0 original science certified; new supplements do not change acceptance'))
 cw(D/'tables/ITEMS109.csv',[dict(id=x['id'],owner=x['owner'],route=x['route'],label=x['label'],status=x['status'],stage=x['stage'],source_archive=x['source']['archive'],source_member=x['source']['member'],source_span='-'.join(map(str,x['source']['source_lines'])),scope=x['scope'],figures=';'.join(f['png'] for f in x['figures']),supplementary=';'.join(f['png'] for f in x['supplementary']),animations=';'.join(a['path'] for a in x['animations']),remaining=x['residual']['resume'] if x['residual'] else 'Physical claims not automatically certified') for x in items])
 dumpD('tables/EVIDENCE_REGISTRY109.json',dict(files=release_evidence,scope='All referenced historical evidence checked against published stage manifest; files <=2MiB embedded where selected, larger files external pinned. R109 source hashes separate.'))
 dumpD('tables/PLOT_SELECTION109.json',dict(figures=list(selected.values()),animations=list(animations.values()),rule='All latest per-item declared figures, L44 empirical supplement, R109 coherence supplement. Shared images stored once; no new plot count for copies.'))
 counts=dict(original_items=len(items),corrected=len(accepted),partial=len(un),open_science=6,original_science_certified=0,static_prior_pairs=len(inv),selected_pairs=len(selected),selected_animations=len(animations),historical_claims=len(claim_index),new_claims=len(new),claim_reference_resolutions=len(relfix),original_functions=94,original_guide_labels=27,study_members=len(studies),study_core_documents=len(topic_map),stage_manifests=len(stages),raw_unique_references=len(rstat),raw_availability=dict(collections.Counter(x['availability'] for x in rstat)),evidence_files=len(release_evidence),embedded_evidence=sum(v['embedded'] is not None for v in release_evidence.values()),new_pairs=2)
 dump(S/'INTEGRATION109.json',dict(status='PASS_SCOPED',counts=counts,source_hashes=src,archive_hashes=original,stages=stage_rows,relative_reference_resolutions=relfix,scope='Offline report reconstruction, not a full historical simulation rerun; no changed scientific acceptance.',elapsed_s=time.monotonic()-start))
 print('INTEGRATED',counts,flush=True)
if __name__=='__main__':main()
