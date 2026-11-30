"""Build the final scope ledger from immutable preceding science; no new claim admission."""
from pathlib import Path
import csv,json,hashlib,copy
B=Path('/home/cosmosapjw/quantum/research/reboot_20261120');S=B/'mqft_restore134_20261130';O=B/'mqft_restore133_20261130'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
def csvread(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def csvwrite(p,rows):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
reg=read(S/'REGISTRATION.json');old=read(O/'CONVERGENCE133.json');claims=old['claims']
catalog=csvread(S/'ORIGINAL_TARGET_CATALOG.csv');ids={x['id'] for x in catalog}
accepted=set(old['corrected_report_artifacts_accepted'])
assert len(ids)==len(catalog)==121 and accepted==ids
naccepted=sum(x['status'].startswith('ACCEPTED_') for x in claims)
openclaims=[x['id'] for x in claims if x['status'].startswith('OPEN')]
negative=[x['id'] for x in claims if x['status'].startswith('REFUTED')]
assert len({x['id'] for x in claims})==len(claims)==144 and naccepted==138 and len(openclaims)==4 and len(negative)==2
conv=copy.deepcopy(old)
conv.update(status='SCOPED_ARTIFACT_PHASE_CLOSED_PENDING_RELEASE_VALIDATION',new_accepted_subclaims=0,new_corrected_artifacts=0,scope='Canonical closure of all corrected original outputs; existing scientific claims and physical criteria retained without promotion.',parent_convergence_sha256=sha(O/'CONVERGENCE133.json'))
assert conv['claims']==old['claims'] and conv['corrected_report_artifacts_accepted']==old['corrected_report_artifacts_accepted']
dump(S/'CONVERGENCE134.json',conv)
ob=read(O/'SCIENCE_OBLIGATIONS133.json')
ob.update(status='PHYSICAL_ROUTES_OPEN_ARTIFACT_PHASE_CLOSURE',closed_corrected_items=[],parent_sha256=sha(O/'SCIENCE_OBLIGATIONS133.json'))
assert len(ob['items'])==12 and ob['remaining_artifact_ids']==[]
dump(S/'SCIENCE_OBLIGATIONS134.json',ob)
for a,b in [('PLOT_INVENTORY133.csv','PLOT_INVENTORY134.csv'),('QUALITY_MATRIX133.csv','QUALITY_MATRIX134.csv'),('ORIGINAL_OUTPUT_EVIDENCE133.csv','ORIGINAL_OUTPUT_EVIDENCE134.csv')]:
 (S/b).write_bytes((O/a).read_bytes())
rows=csvread(O/'ORIGINAL_OUTPUT_PROGRESS133.csv')
for row in rows:
 row['R134_canonical_item']='deliverable/items/'+row['id']+'.html'
 row['R134_scope_status']='CANONICAL_INTEGRATION_NO_NEW_SCIENTIFIC_ACCEPTANCE'
csvwrite(S/'ORIGINAL_OUTPUT_PROGRESS134.csv',rows)
d=read(O/'DAG.json')
oldnode_status={x['id']:x['execution_status'] for x in d['nodes']}
oldedges=copy.deepcopy(d['edges'])
d['previous_entry']=d['entry']
d['entry']=None
d['next_stage_id']=None
d['revision']='RESTORE134_20261130'
d['research_phase']='SCOPED_ARTIFACT_CLOSURE'
d['active_scope']='ORIGINAL_OUTPUT_REPRODUCTION_CLOSURE'
d['artifact_phase_closed']=True
d['physics_goal_closed']=False
d['release_validation_status']='PENDING_ATLAS_AND_RESTORATION'
d['execution_update']='RESTORE134: canonical original-output atlas and backup-only restoration. Scientific node statuses retained.'
d['scope']='All121 corrected scoped reports canonically integrated;12 original physical obligations,4 OPEN and2 scoped negative dispositions retained;0 final physical certifications.'
d['status_scope']='Artifact-phase closure is separate from node scientific statuses and physical-goal completion.'
d['current_atlas_overlay']='mqft_restore134_20261130/deliverable/index.html'
d['current_canonical_atlas']='mqft_restore134_20261130/deliverable/index.html'
d['convergence_ledger']='CONVERGENCE134.json'
d['quality_matrix']='QUALITY_MATRIX134.csv'
d['current_original_physical_obligations']={'artifact':'mqft_restore134_20261130/SCIENCE_OBLIGATIONS134.json','count':len(ob['items']),'sha256':sha(S/'SCIENCE_OBLIGATIONS134.json')}
d['current_remaining_artifact_ids']=[]
d['supersedes_next']='MQFT-RESTORE134-CANONICAL-ATLAS-AND-RESTORE-DRILL'
d['reopen_policy']={'automatic_next_cycle':False,'criteria_file':'SCIENCE_OBLIGATIONS134.json','open_claims':openclaims,'original_physical_obligation_ids':[x['id'] for x in ob['items']],'reason':'New independent inputs required by preserved criteria, or a demonstrated material error in current artifacts.'}
for node in d['nodes']:
 owned=[x['id'] for x in rows if x['owner']==node['id']]
 node['current_canonical_items']=owned
 node['current_canonical_item_pages']={i:'mqft_restore134_20261130/deliverable/items/'+i+'.html' for i in owned}
 node['restore134_closure']={'phase':'artifact integration','scientific_status_changed':False,'prior_node_status_retained':node['execution_status'],'residual_registry':'mqft_restore134_20261130/SCIENCE_OBLIGATIONS134.json'}
assert {x['id']:x['execution_status'] for x in d['nodes']}==oldnode_status and d['edges']==oldedges
assert sum(len(x['current_canonical_items']) for x in d['nodes'])==121
dump(S/'DAG.json',d)
p=read(O/'PROGRESS133.json')
p.update(current_pairs=0,prior_pairs=p['figure_pairs'],current_animations=0,animation_scope='No new scientific figures or animations; existing canonical figures/GIFs copied with byte identity. QA screenshots excluded.',inventory_sha256=sha(S/'PLOT_INVENTORY134.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS134.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE134.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX134.csv'),artifact_phase_closed=True,physics_goal_closed=False,automatic_next_stage=None,release_validation_status='PENDING_ATLAS_AND_RESTORATION')
p['R134_closure']={'new_scientific_claims':0,'new_plot_pairs':0,'new_native_histories':0,'canonical_artifacts':len(ids),'accepted_scoped_claims':naccepted,'remaining_artifact_ids':[],'original_physical_obligations':len(ob['items']),'open_claims':openclaims,'negative_dispositions':negative,'prior_scientific_evidence_reused':True,'native_subagent_dispatches':3}
dump(S/'PROGRESS134.json',p)
print(json.dumps({'status':'CANDIDATE_LEDGERS_WRITTEN','nodes':len(d['nodes']),'edges':len(d['edges']),'canonical_items':len(ids),'claims_retained':len(claims),'scientific_status_changes':0,'release_checks':'pending'},ensure_ascii=False))
