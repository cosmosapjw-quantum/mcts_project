#!/usr/bin/env python3
"""Verify the immutable contents and scoped closure of a released RESTORE134."""
from pathlib import Path
import argparse,csv,hashlib,json,sys,time
S=Path(__file__).resolve().parent
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--json-out',type=Path,help='Optional receipt outside the sealed release')
    args=ap.parse_args()
    start=time.monotonic()
    m=json.loads((S/'RUN_MANIFEST134.json').read_text())
    failures=[]
    for rel,h in m['files'].items():
        p=S/rel
        if not p.is_file() or p.is_symlink() or S not in p.resolve().parents:
            failures.append({'path':rel,'error':'missing, symlink, or outside release'})
        elif sha(p)!=h:failures.append({'path':rel,'error':'SHA256 mismatch'})
    reg=json.loads((S/'REGISTRATION.json').read_text())
    for rel,h in reg['authority_hashes'].items():
        if sha(S/rel)!=h:failures.append({'path':rel,'error':'authority mismatch'})
    if sha(S/'HARNESS_CORRECTION.md')!=reg['harness_sha']:
        failures.append({'path':'HARNESS_CORRECTION.md','error':'harness mismatch'})
    if sha(S/'THEORY.md')!=reg['contract_sha']:
        failures.append({'path':'THEORY.md','error':'registered theory mismatch'})
    d=json.loads((S/'DAG.json').read_text())
    c=json.loads((S/'CONVERGENCE134.json').read_text())
    with (S/'ORIGINAL_TARGET_CATALOG.csv').open() as f:catalog=list(csv.DictReader(f))
    ids=[r['id'] for r in catalog]
    accepted=c['corrected_report_artifacts_accepted']
    assertions={
        'catalog_unique':len(ids)==len(set(ids)),
        'accepted_exact_catalog':set(accepted)==set(ids) and len(accepted)==len(ids),
        'claim_ids_unique':len(c['claims'])==len({x['id'] for x in c['claims']}),
        'artifact_phase_closed':d.get('artifact_phase_closed') is True,
        'physics_goal_open':d.get('physics_goal_closed') is False,
        'automatic_next_stage_absent':d.get('entry') is None and d.get('next_stage_id') is None,
        'no_physical_certification_promotion':c['final_original_item_certifications']==0
    }
    failures.extend({'assertion':k,'error':'false'} for k,v in assertions.items() if not v)
    result={'schema':'mqft_release_verify134_v1','status':'PASS' if not failures else 'FAIL',
            'release_root':str(S),'manifest_sha256':sha(S/'RUN_MANIFEST134.json'),
            'files_hashed':len(m['files']),'catalog_count':len(ids),
            'assertions':assertions,'failures':failures,'elapsed_seconds':time.monotonic()-start,
            'scope':'Sealed release byte identity and explicit closure state. Does not re-run all historical science.'}
    if args.json_out:
        out=args.json_out.resolve()
        if S==out or S in out.parents:raise SystemExit('Receipt must be outside the sealed release.')
        out.write_text(json.dumps(result,indent=2,ensure_ascii=False,sort_keys=True)+'\n')
    print(json.dumps(result,ensure_ascii=False,sort_keys=True))
    return 0 if not failures else 1
if __name__=='__main__':sys.exit(main())
