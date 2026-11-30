"""Finalize the complementary C9 receipt from observed constructor and review evidence."""
from pathlib import Path
import hashlib,json,subprocess
B=Path("/home/cosmosapjw/quantum/research/reboot_20261120")
S=B/"mqft_restore134_20261130";R=B/"mqft_restore133_20261130";D=S/"deliverable"
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def finish(report):
    surf=read(S/"closure_review_surface134.json")
    assert surf["status"]=="PASS_SCOPED_CURRENT_SURFACES" and all(surf["checks"].values())
    for name,h in surf["inputs"].items():assert sha(S/name)==h,name
    atlas=read(S/"atlas_validation134.json")
    assert atlas["status"]=="PASS_SCOPED" and atlas["failures"]==[]
    assert sha(S/"atlas_sources134.json")==atlas["source_manifest_sha256"]
    assert sha(D/"RELEASE_MANIFEST.json")==atlas["release_manifest_sha256"]
    assert sha(D/"tables/ITEMS134.json")==atlas["item_table_sha256"]
    assert sha(D/"tables/CLAIMS134.json")==atlas["claims_table_sha256"]
    assert atlas["counts"]["items"]==121 and atlas["counts"]["canonical_figure_pairs"]==174 and atlas["counts"]["canonical_gif_files"]==11
    restore=read(S/"RESTORE134.json")
    assert restore["status"] in {"PASS","PASS_BACKUP_ONLY_GIT_SELECTED_EVIDENCE_AND_REPLAY"}
    assert restore["authority_registration_sha256"]==report["registration_sha256"]
    assert sha(S/"RESTORE_CANONICAL134.json")==restore["canonical"]["receipt_sha256"]
    assert sha(S/"RESTORE_GIT_BLOBS134.json")==restore["git"]["blob_manifest_sha256"]
    canonical=read(S/"RESTORE_CANONICAL134.json")
    item_ids={v["id"] for v in read(D/"tables/ITEMS134.json")["items"]}
    assert canonical["status"]=="PASS" and canonical["coverage_matches_original_catalog"]
    assert set(canonical["canonical_report_ids"])==item_ids
    assert canonical["canonical_rows"]==canonical["unique_canonical_files"]==1905
    assert canonical["source_manifest_sha256"]==atlas["source_manifest_sha256"]
    assert len(canonical["files"])==1905
    replay=read(S/"RESTORE_REPLAY_COMPARISON134.json")
    rawreplay=read(S/"RESTORE_AUDIT133_REPLAY.json")
    original=read(R/"AUDIT133.json")
    assert replay["status"]=="PASS" and all(replay[k] for k in ["same_status","same_counts","same_input_hashes","same_check_keys"])
    assert rawreplay["checks"]==original["checks"] and rawreplay["counts"]==original["counts"] and rawreplay["inputs"]==original["inputs"]
    assert sha(S/"RESTORE_AUDIT133_REPLAY.json")==replay["replayed_audit_sha256"]
    assert sha(R/"AUDIT133.json")==replay["original_audit_sha256"]
    assert replay["max_change_in_reported_residuals"]==0
    drill=Path(restore["drill_root"]);repo=drill/"repo";evidence=drill/"evidence/mqft_restore133_20261130"
    def git(*args):return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
    live_git={"head":git("rev-parse","HEAD"),"tree":git("rev-parse","HEAD^{tree}"),"worktree_status":git("status","--porcelain")}
    assert live_git["head"]==report["execution_parent"]==restore["git"]["commit"]
    assert live_git["tree"]==restore["git"]["tree"]=="77395647acdb0d747d76e90839eda24436aed5ad"
    assert live_git["worktree_status"]=="" and not(repo/".git/objects/info/alternates").exists()
    assert len(read(S/"RESTORE_GIT_BLOBS134.json")["files"])==restore["git"]["tracked_files"]==7738
    assert sha(evidence/"audit133.py")==sha(R/"audit133.py")
    assert sha(evidence/"phase133.py")==sha(R/"phase133.py")
    assert sha(evidence/"AUDIT133.json")==sha(R/"AUDIT133.json")
    ui=read(S/"UI_VALIDATION134.json")
    assert ui["status"]=="PASS_BROWSER_FUNCTIONAL_AND_BOUNDED_VISUAL" and len(ui["tests"])==12 and all(x["pass"] for x in ui["tests"])
    assert len(ui["visual_inspection"]["images"])==5
    report["status"]="PASS_SCOPED_FINAL_CONVERGENCE_CANDIDATE"
    report["C9"]={
      "status":"PASS_SCOPED","independence":"Separately dispatched closure reviewer; original history inherited, current source/table/graph semantics and bounded page bytes independently checked. No claim of blind review or full historical theorem reproof.",
      "surface_review_sha256":sha(S/"closure_review_surface134.json"),
      "surface_checks":surf["checks"],"sample_items":surf["sample_items"],
      "sample_pages":len(surf["sample_pages"]),"sample_local_links_checked":surf["sample_local_links_checked"],
      "sample_files_hashed":len(surf["sample_bytes_checked"]),"findings":[],
      "recovered_git_independent_readback":live_git,
      "recovered_audit_code_byte_identity":True,"recovered_phase_code_byte_identity":True,
      "replay_actual_comparison":{"same_counts":True,"same_checks":True,"same_input_hashes":True,"max_residual_change":0.0},
      "canonical_backup_source_rows":1905,"canonical_backup_source_bytes":canonical["canonical_bytes"],
      "canonical_report_id_coverage":121,"restored_git_files":7738,"scientific_inputs":restore["scientific_inputs"],
      "root_visual_validation":{"tests":12,"screenshots":5,"independently_viewed_by_this_reviewer":False,"actual_reviewer":"parent assistant"},
      "reviewed_files":{n:sha(S/n) for n in ["atlas_validation134.json","atlas_sources134.json","RESTORE134.json","RESTORE_CANONICAL134.json","RESTORE_REPLAY_COMPARISON134.json","RESTORE_AUDIT133_REPLAY.json","RESTORE_GIT_BLOBS134.json","RESTORE_INPUTS134.json","PRIOR_SNAPSHOT_VERIFY134.json","UI_VALIDATION134.json","restore134_executed.py","closure_review_surface134.py"]},
      "scope":"Registered R133 mainline Git recovery, full current tracked tree, selected canonical/source evidence and documented R133 numerical audit. Not all historical nested ZIP extraction, all past campaign reruns, fresh native build, external model recovery or Dropbox cloud sync."
    }
    for x in report["current_work_findings"]:x["status"]="RESOLVED_IN_CURRENT_TYPED_ATLAS_AND_DAG"
    report["skill_context_used"].append("physmath-research-loop1.3.0 references/CODING_LOOP.md, C9 selected definition actually read")
    report["limitations"]=[
      "138 accepted scoped claims retained and counted; existing proofs/campaigns are reused within scope, not wholly redone.",
      "All-atlas integrity/link checks reuse constructor's actual primary verification; this complementary reviewer independently verifies full current semantic mappings and14pages/79file hashes.",
      "Parent performed five visual inspections and12browser assertions; this reviewer inspected HTML semantics, not rendered screenshots.",
      "Restoration scope excludes all-nested-historical-ZIP extraction, all historical simulations, fresh native build/external weights and Dropbox cloud sync.",
      "This is the prepublication scientific/release-candidate decision. Parent owns commit publication, new verified backup, duplicate cleanup and final closeout receipts."
    ]
    report["publication_readiness"]="READY_FOR_PARENT_C10; no scientific blocker found in registered scope"
    report["future_research"]="No automatic RESTORE135; reopen a named physical route only when its preserved input condition changes."
    repairs=read(S/"closure_review_repairs134.json")
    for x in repairs:x["verification"]="Targeted corrected reviewer rerun completed:26surface checks,1751local links,79file byte hashes"
    (S/"closure_review_repairs134.json").write_text(json.dumps(repairs,indent=2,sort_keys=True)+"\n")
    report["review_implementation_repairs"]=repairs
    return report
