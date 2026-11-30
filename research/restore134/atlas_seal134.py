#!/usr/bin/env python3
"""Seal the generated atlas and execute its offline verification."""
from pathlib import Path
import datetime,hashlib,json,platform,subprocess,sys
S=Path(__file__).resolve().parent;D=S/'deliverable'
def h(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
read=lambda p:json.loads(p.read_text())
files={}
for p in sorted(D.rglob('*')):
    if not p.is_file() or (p.name=='RELEASE_MANIFEST.json' and p.parent==D) or '__pycache__' in p.parts:continue
    files[str(p.relative_to(D))]={'bytes':p.stat().st_size,'sha256':h(p)}
data=read(S/'atlas_data134.json');reg=read(S/'REGISTRATION.json')
assert h(S/'THEORY.md')==reg['contract_sha']
manifest={'schema':'mqft_canonical_atlas134_v1','parent':reg['parent'],'counts':data['counts'],'files':files,
          'scope':'Portable canonical viewing and selected evidence; no new scientific admission.'}
(D/'RELEASE_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
r=subprocess.run([sys.executable,str(D/'verify_atlas.py')],capture_output=True,text=True)
(S/'atlas_verify134.log').write_text(r.stdout+r.stderr)
assert r.returncode==0,(r.returncode,r.stdout[-2000:],r.stderr)
result=json.loads(r.stdout);assert result['status']=='PASS_SCOPED'
src=read(S/'atlas_sources134.json')
report_ids={i for r in src['files'] if 'canonical_report' in r['roles'] for i in r['items']}
assert report_ids==set(result['checks']['item_ids']), 'canonical report association coverage'
report={**result,'counts':data['counts'],'source_manifest_sha256':h(S/'atlas_sources134.json'),
        'source_files':len(src['files']),'canonical_report_source_ids':sorted(report_ids),'canonical_report_source_id_count':len(report_ids),'source_bytes':sum(f['bytes'] for f in src['files']),
        'release_manifest_sha256':h(D/'RELEASE_MANIFEST.json'),'release_payload_bytes':sum(v['bytes'] for v in files.values()),
        'atlas_index_sha256':h(D/'index.html'),'item_table_sha256':h(D/'tables/ITEMS134.json'),
        'claims_table_sha256':h(D/'tables/CLAIMS134.json'),'contract_sha256':h(S/'THEORY.md'),'registration_sha256':h(S/'REGISTRATION.json'),
        'commands':['python3 atlas134.py','python3 atlas_render134.py','python3 atlas_seal134.py'],
        'verification_command':[sys.executable,str(D/'verify_atlas.py')],'verification_exit_code':r.returncode,
        'software':{'python':sys.version,'platform':platform.platform()},
        'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'actual_native_agent':'/root/canonical_atlas','skill_context_used':data['skill_context_used'],
        'failures_and_repairs':[{'type':'implementation schema assumption','file':'atlas134_failure_initial.log',
                               'repair':'4 R116 historical sidecar files explicitly resolved by original path; no invented commit binding'}, {'type':'metadata association omission','repair':'Canonical report/source/figure IDs explicitly bound for all121 items, including six IDs without incidental claim associations; file set and bytes unchanged.'}],
        'visual_check':'Parent independently rendered five desktop/mobile views and executed12 realChrome DOM/filter assertions; see UI_VALIDATION134.json','current_page_count':125,'selected_ids':result['checks']['item_ids']}
(S/'atlas_validation134.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
data['status']='PASS_SCOPED_DATA_LINK_BYTE_IMAGE_CHECKS'
(S/'atlas_data134.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
print(json.dumps({'status':report['status'],'release_manifest_sha256':report['release_manifest_sha256'],
                  'validation_sha256':h(S/'atlas_validation134.json'),'payload_files':len(files),'payload_bytes':report['release_payload_bytes']}))
