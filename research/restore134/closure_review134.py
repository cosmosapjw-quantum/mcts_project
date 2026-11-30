#!/usr/bin/env python3
"""R134 complementary semantic review. No historical science is recomputed."""
from pathlib import Path
import argparse, collections, csv, graphlib, hashlib, json
import numpy as np

B = Path("/home/cosmosapjw/quantum/research/reboot_20261120")
S = B / "mqft_restore134_20261130"
R = B / "mqft_restore133_20261130"
BASE = "036ab1b08c86f2a204c5550b5272e243c83777cf"
EXPECTED_REG = "6a956436bb6e6497a75971e8cb253d140f34d1daf138454e2e13cfdee7ea099e"
EXPECTED_THEORY = "0dcd0df1ef1941a89cafeecee9c0bf58f12cdb6e5816856d599336cc91bcad11"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for v in iter(lambda:f.read(1024*1024),b""): h.update(v)
    return h.hexdigest()
def read(p): return json.loads(p.read_text())
def rows(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--final",action="store_true")
    args=ap.parse_args()
    assert sha(S/"REGISTRATION.json")==EXPECTED_REG
    assert sha(S/"THEORY.md")==EXPECTED_THEORY
    reg=read(S/"REGISTRATION.json")
    inputs={}
    for n,h in reg["authority_hashes"].items():
        p=B/"mqft_restore69_20261126"/n
        assert sha(p)==h, str(p)
        inputs[str(p.relative_to(B))]=h
    for n,h in reg["source_hashes"].items():
        assert sha(B/n)==h,n
        inputs[n]=h
    p=B/"mqft_restore130_20261130/HARNESS_CORRECTION.md"
    assert sha(p)==reg["harness_sha"]
    inputs[str(p.relative_to(B))]=sha(p)
    cat=rows(B/"mqft_restore69_20261126/ORIGINAL_TARGET_CATALOG.csv")
    progress=rows(R/"ORIGINAL_OUTPUT_PROGRESS133.csv")
    conv=read(R/"CONVERGENCE133.json")
    obs=read(R/"SCIENCE_OBLIGATIONS133.json")
    dag=read(R/"DAG.json")
    original=read(B/"mqft_restore79_20261127/ITEM_ACCEPTANCE79.json")
    amap={v["id"]:v for v in original["items"]}
    ids={v["id"] for v in cat}
    accepted={v["id"] for v in progress if v["corrected_scoped_report_accepted"]=="YES"}
    claim_ids=[v["id"] for v in conv["claims"]]
    claimed=collections.Counter(v["status"] for v in conv["claims"])
    residual_ids=[v["id"] for v in obs["items"]]
    open_ids=[v["id"] for v in conv["claims"] if v["status"].startswith("OPEN")]
    accepted_claims=[v for v in conv["claims"] if v["status"].startswith("ACCEPTED")]
    negative_ids=[v["id"] for v in conv["claims"] if v["status"].startswith("REFUTED")]
    original_final=[v["final_completion"] for v in progress]
    claim_refs=[]
    missing=[]
    for v in conv["claims"]:
        assert set(v["items"])<=ids
        for ref in v["evidence"]:
            p=B/ref
            rule="explicit_project_relative_path"
            if not p.is_file():
                matches=list(B.glob("mqft_restore"+str(v["stage"])+"_*"))
                p=matches[0]/ref if len(matches)==1 else Path("/MISSING")
                rule="claim_stage_relative_filename"
            if not p.is_file():missing.append([v["id"],ref])
            else:claim_refs.append({"claim":v["id"],"original_reference":ref,"resolved":str(p.relative_to(B)),"resolution":rule})
    nodes={v["id"]:v for v in dag["nodes"]}
    edges={(v["from"],v["to"]) for v in dag["edges"]}
    topology=list(graphlib.TopologicalSorter({i:[a for a,z in edges if z==i] for i in nodes}).static_order())
    inventory=rows(R/"PLOT_INVENTORY133.csv")
    missing_plots=[str(B/v["stage"]/(v["plot"]+ext)) for v in inventory for ext in [".png",".pdf"] if not (B/v["stage"]/(v["plot"]+ext)).is_file()]
    checks={
        "catalog_unique_complete":len(cat)==len(ids)==121,
        "progress_ids_unique_complete":len(progress)==len({v["id"] for v in progress})==121,
        "accepted_ids_equal_catalog":accepted==ids==set(conv["corrected_report_artifacts_accepted"]),
        "all_original_physical_statuses_not_certified":set(original_final)=={"NOT_CERTIFIED"},
        "claims_unique":len(claim_ids)==len(set(claim_ids))==144,
        "residual_original_criteria_preserved":all(v["original_acceptance"]==amap[v["id"]]["final_acceptance"] for v in obs["items"]),
        "residual_original_ids_unique":len(residual_ids)==len(set(residual_ids))==12,
        "open_claim_ids_preserved":set(open_ids)==set(obs["open_claims"]),
        "negative_ids_preserved":set(negative_ids)==set(obs["negative_dispositions"]),
        "all_claim_references_resolve":not missing,
        "graph_acyclic":len(topology)==len(nodes)==13,
        "graph_edges_unique_valid":len(edges)==len(dag["edges"])==13 and all(a in nodes and z in nodes for a,z in edges),
        "graph_declared_dependencies_match_edges":all(set(v["depends_on"])=={a for a,z in edges if z==i} for i,v in nodes.items()),
        "plot_inventory_unique":len(inventory)==len({(v["stage"],v["plot"]) for v in inventory})==len({v["png_sha"] for v in inventory})==932,
        "plot_inventory_paths_exist":not missing_plots,
    }
    assert all(checks.values()),checks
    rho_c=np.ones((2,2))/2
    rho_d=np.eye(2)/2
    action=np.array([-4.,-1.,0.,1.,4.])
    hbar=.73
    factor=7.25
    residual=float(np.max(np.abs(np.exp(1j*action/hbar)-np.exp(1j*(factor*action)/(factor*hbar)))))
    finite={"same_diagonal":bool(np.array_equal(np.diag(rho_c),np.diag(rho_d))),
        "coherent_spectrum":np.linalg.eigvalsh(rho_c).tolist(),"diagonal_spectrum":np.linalg.eigvalsh(rho_d).tolist(),
        "coherent_trace":float(np.trace(rho_c)),"diagonal_trace":float(np.trace(rho_d)),
        "plus_readout_coherent":float(np.trace(rho_c@rho_c)),"plus_readout_diagonal":float(np.trace(rho_c@rho_d)),
        "scale_gauge_residual":residual,"scope":"Finite explanatory example; no new strong no-go or physical identification."}
    assert finite["same_diagonal"] and finite["plus_readout_coherent"]==1 and finite["plus_readout_diagonal"]==.5 and residual<1e-14
    report={
        "schema":"mqft_semantic_closure_review134_v1","reviewer":"/root/closure_review",
        "review_type":"Actual separately dispatched native agent; independent execution of bounded semantic census and examples, not a blind full historical theorem review.",
        "execution_parent":BASE,"status":"SEMANTIC_BASELINE_VERIFIED_C9_PENDING",
        "input_hashes":inputs,"registration_sha256":EXPECTED_REG,"contract_sha256":EXPECTED_THEORY,
        "checks":checks,"finite_examples":finite,
        "counts_derived":{"original_items":len(ids),"corrected_report_artifacts":len(accepted),"claim_records":len(claim_ids),
            "accepted_scoped_claims":len(accepted_claims),"open_claims":len(open_ids),"negative_dispositions":len(negative_ids),
            "original_physical_obligations":len(residual_ids),"original_final_physical_certifications":sum(v!="NOT_CERTIFIED" for v in original_final),
            "nodes":len(nodes),"edges":len(edges),"plot_pairs":len(inventory),"paired_file_paths_present":2*len(inventory),
            "claim_reference_occurrences":len(claim_refs),"unique_resolved_claim_files":len({v["resolved"] for v in claim_refs}),
            "stage_relative_reference_occurrences":sum(v["resolution"]=="claim_stage_relative_filename" for v in claim_refs)},
        "claim_status_counts":dict(claimed),"node_status_counts":dict(collections.Counter(v["execution_status"].split("_")[0] for v in dag["nodes"])),
        "node_statuses":{v["id"]:v["execution_status"] for v in dag["nodes"]},
        "coverage_predicate":"dom(C)=I, unique canonical ID per original slot, accepted-set equality, actual source/report/data/figure validity, original criteria and residual statuses preserved.",
        "nonimplication":"Artifact closure and actual restoration do not imply the original physical final criteria. The explicit equal-diagonal and action-scale examples witness distinct identification obligations.",
        "claim_references":claim_refs,
        "physical_obligations":[{k:v[k] for k in ["id","status","gap","resume","original_acceptance","open_claims_current","corrected_scoped_report_accepted"]} for v in obs["items"]],
        "open_claims":[v for v in conv["claims"] if v["id"] in open_ids],"negative_dispositions":obs["negative_dispositions"],
        "current_work_findings":[
            {"object":"R133 DAG.entry/execution_update","observed":"REPLAN-04.C / RESTORE39 remain in active summary fields","impact":"Current final consolidation scope is misrepresented","correction":"Preserve historical fields; new active entry null and explicit scoped closure, node statuses and edges unchanged","status":"PARENT_REPAIR_PENDING"},
            {"object":"Two R90 claims","observed":"Six evidence occurrences use bare filenames","impact":"Naive project-root resolution fails","correction":"Preserve original references and resolve by unique claim.stage90","status":"RESOLVED_EXPLICITLY; canonical atlas must use resolver"}
        ],
        "interpretive_guards":["138 retained scoped claims are counted, not wholly reproved in R134.",
            "The 12 physical obligations and four OPEN claims overlap and must not be summed.",
            "Two negative dispositions retain their original restricted quantifiers.",
            "All121 original final status fields remain NOT_CERTIFIED.",
            "No new scientific claims, native histories or scientific plots arise from consolidation."],
        "skill_context_used":[
            "physmath-research-loop1.3.0 SKILL.md, references/POLICY_INTEGRATION.md, references/THEORY_LOOP.md",
            "mathbox research-program references/program-closeout.md",
            "my-writing-style-research references/WRITING_PROTOCOL_V4.md; Korean scientific conditions preserved, no English metrics"],
        "limitations":["Old physics campaigns and all historical proofs are reused within unchanged scope, not rerun by this reviewer.",
            "Plot existence/count census here does not independently hash all1864 historical files.",
            "Canonical atlas and actual backup restoration await the single complementary C9 pass.",
            "No cloud sync or all-nested-history extraction claim is made."]
    }
    if args.final:
        from closure_review_finish134 import finish
        report=finish(report)
    dump(S/"REVIEW134.json",report)
    print(json.dumps({"status":report["status"],"counts":report["counts_derived"],"sha256":sha(S/"REVIEW134.json")}))
if __name__=="__main__":main()
