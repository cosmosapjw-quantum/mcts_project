#!/usr/bin/env python3
"""Canonical atlas construction from immutable accepted evidence, RESTORE134."""
from pathlib import Path
import csv,hashlib,html,json,re,shutil,sys
from urllib.parse import unquote,urlsplit
from collections import Counter
B=Path('/home/cosmosapjw/quantum/research/reboot_20261120')
S=B/'mqft_restore134_20261130';D=S/'deliverable';P=B/'mqft_restore39_20261125/repo'
PARENT='036ab1b08c86f2a204c5550b5272e243c83777cf'
BASE=next(B.glob('mqft_restore109_*'))/'deliverable'
def stage(n):
    ps=list(B.glob(f'mqft_restore{n}_*'));assert len(ps)==1,(n,ps)
    return ps[0]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
def esc(v):return html.escape(str(v),quote=True)
def commit(n):
    f=stage(n)/'PUBLICATION_RECEIPT.json'
    return read(f).get('commit',PARENT) if f.exists() else PARENT
sources={}
def record_source(src,role,items=(),expected=None):
    assert src.is_file(),str(src)
    key=str(src.relative_to(B));sh=sha(src)
    if expected:assert sh==expected,(key,sh,expected)
    z=sources.setdefault(key,{'source_relative_B':key,'sha256':sh,'bytes':src.stat().st_size,'roles':[],'items':[]})
    assert z['sha256']==sh
    if role not in z['roles']:z['roles'].append(role)
    z['items']=sorted(set(z['items'])|set(items))
    return sh
def cp(src,dest,role,items=(),expected=None):
    sh=record_source(src,role,items,expected);target=D/dest
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target);assert sha(target)==sh
    return str(dest)
def evidence(n,name,role='scientific_evidence',items=(),force=False,expected=None):
    src=stage(n)/name;assert src.is_file(),str(src)
    sh=record_source(src,role,items,expected);gitpath=f'research/restore{n}/{name}';tracked=(P/gitpath).is_file()
    entry={'stage':n,'source_relative_B':str(src.relative_to(B)),'sha256':sh,'bytes':src.stat().st_size,
           'source_commit':commit(n),'repo_path':gitpath if tracked else None,
           'git_url':f'https://github.com/cosmosapjw-quantum/mcts_project/blob/{commit(n)}/{gitpath}' if tracked else None,'embedded':None}
    if force or src.stat().st_size<=4*1024**2:entry['embedded']=cp(src,f'evidence/R{n}/{name}',role,items,sh)
    else:entry['embedding_scope']='Large raw evidence kept at exact source; not embedded.'
    return entry
def link_closure(n,names):
    pending=list(names);seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        seen.add(name);src=stage(n)/name;evidence(n,name,'canonical_report_link_dependency',force=True)
        if src.suffix not in ['.html','.md','.css']:continue
        t=src.read_text();urls=re.findall(r'(?:href|src)=["\']([^"\']+)["\']',t)
        if src.suffix=='.md':urls+=re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',t)
        for url in urls:
            u=urlsplit(url)
            if u.scheme or u.netloc or not u.path:continue
            target=(src.parent/unquote(u.path)).resolve()
            assert target.is_relative_to(stage(n)),(str(src),url)
            assert target.is_file(),(str(src),url)
            pending.append(str(target.relative_to(stage(n))))
    return seen
D.mkdir(exist_ok=True);reg=read(S/'REGISTRATION.json');assert sha(S/'THEORY.md')==reg['contract_sha'];assert reg['parent']==PARENT
base_manifest=read(BASE/'RELEASE_MANIFEST.json')
for name,desc in base_manifest['files'].items():cp(BASE/name,f'historical/R109/{name}','immutable_historical_atlas',expected=desc['sha256'])
cp(BASE/'RELEASE_MANIFEST.json','historical/R109/RELEASE_MANIFEST.json','historical_release_manifest')
base=read(BASE/'tables/ITEMS109.json');original={x['id']:x for x in read(stage(79)/'ITEM_ACCEPTANCE79.json')['items']}
rawsources={x['id']:x for x in read(stage(79)/'ORIGINAL_SOURCE79.json')['spans']}
catalog=list(csv.DictReader((stage(69)/'ORIGINAL_TARGET_CATALOG.csv').open()))
current=read(stage(133)/'CONVERGENCE133.json');obligations=read(stage(133)/'SCIENCE_OBLIGATIONS133.json');obmap={x['id']:x for x in obligations['items']}
for n,names in [(69,list(reg['authority_hashes'])),(79,['ITEM_ACCEPTANCE79.json','ORIGINAL_SOURCE79.json']),(130,['HARNESS_CORRECTION.md']),(133,['CONVERGENCE133.json','SCIENCE_OBLIGATIONS133.json','PROGRESS133.json','PLOT_INVENTORY133.csv'])]:
    for name in names:evidence(n,name,'authority_or_current_ledger',force=True)
overrides={}
for n,ids in [(114,['Q36']),(115,['Q02','Q30']),(117,['L44'])]:
    dec=read(stage(n)/f'ATLAS_SUPPLEMENT{n}.json')['acceptance']
    for ident in ids:
        v=dec if dec.get('id')==ident else dec[ident];assert v['decision'].startswith('ACCEPTED_');overrides[ident]=(n,v)
for n in [130,131,132,133]:
    for v in read(stage(n)/f'ITEM_REPORTS{n}.json')['items']:
        assert v['decision'].startswith('ACCEPTED_') and v['id'] not in overrides
        assert all(q['met'] for q in v['criteria']);overrides[v['id']]=(n,v)
assert len(overrides)==16
assert set(overrides)=={x['id'] for x in base['items'] if x['status']!='CORRECTED_SCOPED_ARTIFACT'}
items=[]
for old in base['items']:
    ident=old['id'];src=dict(old['source']);record_source(BASE/src['excerpt_path'],'canonical_original_source',[ident],src['excerpt_sha']);src['excerpt_path']='historical/R109/'+src['excerpt_path']
    src['display_excerpt_sha256']=src.pop('excerpt_sha');src['original_source_record']=rawsources[ident]
    src['identity_note']='Line-numbered display excerpt and raw source span are different byte representations.'
    item={'id':ident,'owner':old['owner'],'route':old['route'],'label':old['label'],'original_source':src,
      'original_acceptance':original[ident]['final_acceptance'],'original_disposition':original[ident]['claim_disposition'],
      'original_science':'NOT_CERTIFIED','corrected_status':'ACCEPTED_CORRECTED_SCOPED_ARTIFACT',
      'historical_page':f'historical/R109/items/{ident}.html','physical_priority_obligation':ident in obmap,
      'physical_obligation':obmap.get(ident),'claim_ids':[c['id'] for c in current['claims'] if ident in c.get('items',[])],'figures':[],'animations':[]}
    if ident not in overrides:
        record_source(BASE/f'items/{ident}.html','canonical_report',[ident])
        for key in ['receipt','theory','results']:
            if old[key].get('embedded'):record_source(BASE/old[key]['embedded'],'canonical_'+key,[ident],old[key]['sha256'])
        for fig in old['figures']:
            for ext in ['png','pdf']:record_source(BASE/fig[ext],'canonical_figure',[ident],fig[ext+'_sha'])
        for anim in old['animations']:record_source(BASE/anim['path'],'canonical_animation',[ident],anim['sha256'])
        item.update(canonical_stage=old['stage'],canonical_decision=old['legacy_corrected_state'],scope=old['scope'],
          result=old['result'],method=old['method'],canonical_report={'embedded':item['historical_page'],'sha256':sha(BASE/f'items/{ident}.html'),
          'source_commit':commit(109),'source_relative_B':str((BASE/f'items/{ident}.html').relative_to(B))},
          canonical_receipt={**old['receipt'],'embedded':'historical/R109/'+old['receipt']['embedded']},
          theory={**old['theory'],'embedded':'historical/R109/'+old['theory']['embedded'] if old['theory'].get('embedded') else None},
          results={**old['results'],'embedded':'historical/R109/'+old['results']['embedded'] if old['results'].get('embedded') else None},
          historical_command=old['historical_command'],remaining=old.get('residual') or old['scope'])
        item['figures']=[{**f,'png':'historical/R109/'+f['png'],'pdf':'historical/R109/'+f['pdf']} for f in old['figures']]
        item['animations']=[{**a,'path':'historical/R109/'+a['path']} for a in old['animations']]
    else:
        n,v=overrides[ident];report=v.get('canonical_page') or v['report'];receipt=f'ATLAS_SUPPLEMENT{n}.json' if n<130 else f'ITEM_REPORTS{n}.json'
        item.update(canonical_stage=n,canonical_decision=v['decision'],scope=v.get('scope') or 'Declared-model reconstruction and native boundary; see canonical report.',
          result=v.get('scope') or v['title'],method=v.get('title') or v.get('scope'),
          canonical_report=evidence(n,report,'canonical_report',[ident],True,v.get('report_sha')),
          canonical_receipt=evidence(n,receipt,'canonical_acceptance_receipt',[ident],True),
          theory=evidence(n,'THEORY.md','canonical_theory',[ident],True),results=evidence(n,'RESULTS_KO.md','canonical_results',[ident],True),
          remaining=v.get('remaining') or v.get('physical_remaining'),criteria=v['criteria'])
        item['historical_command']=read(stage(n)/f'RUN_MANIFEST{n}.json').get('commands',[])
        figs=v.get('figures') or [v['figure_hashes']]+v.get('supplemental_figures',[])
        for f in figs:
            name=f['figure'];rec={'name':name,'stage':n,'ids':f.get('ids') or f.get('items') or [ident],'scope':f.get('scope') or item['scope']}
            for ext in ['png','pdf']:
                rec[ext]=cp(stage(n)/f'plots/{name}.{ext}',f'evidence/R{n}/plots/{name}.{ext}','canonical_figure',[ident],f[f'{ext}_sha']);rec[f'{ext}_sha']=f[f'{ext}_sha']
            item['figures'].append(rec)
        for a in v.get('animations',[]):item['animations'].append({**a,'path':cp(stage(n)/a['file'],f"evidence/R{n}/{a['file']}",'canonical_animation',[ident],a['sha256']),'stage':n})
        link_closure(n,[report])
    assert item['figures'],ident;items.append(item)
assert len(items)==121 and len({i['id'] for i in items})==121
assert set(i['id'] for i in items)==set(x['id'] for x in catalog)==set(current['corrected_report_artifacts_accepted'])
claims=[];resolved_bare=[]
for c in current['claims']:
    row=dict(c);refs=[]
    for original_ref in c.get('evidence',[]):
        if '/' not in original_ref:
            n=c['stage'];rel=original_ref;resolved_bare.append({'claim':c['id'],'original':original_ref,'resolved':str((stage(n)/rel).relative_to(B))})
        else:
            m=re.fullmatch(r'mqft_restore(\d+)_\d+/(.+)',original_ref)
            if not m:
                actual=(B/original_ref).resolve();assert actual.is_relative_to(B) and actual.is_file(),original_ref
                sh=record_source(actual,'sidecar_claim_evidence',c.get('items',[]))
                e={'stage':c['stage'],'source_relative_B':original_ref,'sha256':sh,'bytes':actual.stat().st_size,
                   'source_commit':None,'repo_path':None,'git_url':None,'embedded':cp(actual,'evidence/sidecars/'+original_ref,'sidecar_claim_evidence',c.get('items',[]),sh),
                   'identity_note':'Historical sidecar path preserved; no invented Git binding.'}
                e['original_reference']=original_ref;refs.append(e);continue
            n=int(m.group(1));rel=m.group(2)
        e=evidence(n,rel,'claim_evidence',c.get('items',[]));e['original_reference']=original_ref;refs.append(e)
    row['resolved_evidence']=refs;claims.append(row)
assert len(claims)==144 and len({c['id'] for c in claims})==144
stats={'items':len(items),'base_accepted':len(items)-len(overrides),'explicit_accepted_overrides':len(overrides),
 'source_kinds':dict(Counter(i['original_source']['source_kind'] for i in items)),
 'scoped_claims':sum(c['status'].startswith('ACCEPTED') for c in claims),'open_claims':sum(c['status'].startswith('OPEN') for c in claims),
 'negative_dispositions':sum(c['status'].startswith('REFUTED') for c in claims),'physical_priority_obligations':len(obmap),
 'original_scientific_certifications':0,'canonical_figure_pairs':len({(f['png_sha'],f['pdf_sha']) for i in items for f in i['figures']}),
 'canonical_gif_files':len({a['sha256'] for i in items for a in i['animations']}),
 'cumulative_generated_plot_pairs':reg['baseline']['plot_pairs'],'new_generated_plot_pairs':0,'new_claims':0,
 'bare_claim_references_resolved':len(resolved_bare),'historical_manifest_files':len(base_manifest['files']),
 'study_members':len(list(csv.DictReader((BASE/'study/STUDY_CORPUS.csv').open()))),'study_core_texts':len(list((BASE/'study/source_sections').glob('*.json')))}
dump(D/'tables/ITEMS134.json',{'selection':'105 accepted R109 items plus16 explicit accepted overrides; never newest timestamp.','items':items,'counts':stats})
dump(D/'tables/CLAIMS134.json',{'claims':claims,'bare_reference_resolutions':resolved_bare})
dump(D/'tables/PHYSICAL_OBLIGATIONS134.json',obligations)
with (D/'tables/ITEMS134.csv').open('w',newline='') as f:
    keys=['id','owner','route','canonical_stage','canonical_decision','original_science','physical_priority_obligation','scope','remaining']
    w=csv.DictWriter(f,keys);w.writeheader()
    for i in items:w.writerow({k:i.get(k) for k in keys})
dump(S/'atlas_sources134.json',{'schema':'mqft_canonical_atlas_sources134_v1','parent':PARENT,'files':list(sources.values()),'counts':stats,
 'scope':'Original immutable inputs/copied evidence and unembedded large claim sources with explicit hashes.'})
dump(S/'atlas_data134.json',{'counts':stats,'canonical_override_ids':sorted(overrides),'status':'DATA_COLLECTED_PAGES_PENDING',
 'skill_context_used':'PhysMath1.3.0 SKILL/POLICY_INTEGRATION/THEORY_LOOP/CODING_LOOP actually read','command':'python3 atlas134.py'})
print('ATLAS_DATA_READY',json.dumps(stats),flush=True)
