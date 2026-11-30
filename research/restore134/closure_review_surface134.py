#!/usr/bin/env python3
"""One complementary C9 review of current semantic surfaces; historical science is reused."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
import collections,csv,hashlib,json
B=Path("/home/cosmosapjw/quantum/research/reboot_20261120")
S=B/"mqft_restore134_20261130"
D=S/"deliverable"
R=B/"mqft_restore133_20261130"
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def rows(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
class H(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.ids=set();self.text=[];self.skip=0
    def handle_starttag(self,t,a):
        a=dict(a)
        if "id" in a:self.ids.add(a["id"])
        for k in ["href","src"]:
            if k in a:self.links.append(a[k])
        if t in ["script","style"]:self.skip+=1
    def handle_endtag(self,t):
        if t in ["script","style"]:self.skip-=1
    def handle_data(self,d):
        if not self.skip and d.strip():self.text.append(d.strip())
def parsed(p):
    h=H();h.feed(p.read_text());return h
def main():
    items=read(D/"tables/ITEMS134.json")["items"]
    mp={v["id"]:v for v in items}
    old=read(R/"CONVERGENCE133.json")
    claims=read(D/"tables/CLAIMS134.json")["claims"]
    cm={v["id"]:v for v in claims}
    cat={v["id"]:v for v in rows(B/"mqft_restore69_20261126/ORIGINAL_TARGET_CATALOG.csv")}
    accept={v["id"]:v for v in read(B/"mqft_restore79_20261127/ITEM_ACCEPTANCE79.json")["items"]}
    rawsource={v["id"]:v for v in read(B/"mqft_restore79_20261127/ORIGINAL_SOURCE79.json")["spans"]}
    archive_hashes={v["archive"]:v["archive_sha256"] for v in cat.values() if v["archive"]!="guide_only"}
    function_ids={i for i,v in cat.items() if v["archive"]!="guide_only"}
    guide_ids=set(cat)-function_ids
    base={v["id"]:v for v in read(D/"historical/R109/tables/ITEMS109.json")["items"]}
    overrides={"Q36":114,"Q02":115,"Q30":115,"L44":117,"L07":130,"L17":130,"L28":130,
        "Q14":130,"Q15":130,"Q31":130,"L37":131,"Q10":131,"Q06":132,"Q19":132,"Q20":132,"Q43":133}
    dg=read(S/"DAG.json");prior=read(R/"DAG.json")
    owner={v["id"]:v["owner"] for v in rows(R/"ORIGINAL_OUTPUT_PROGRESS133.csv")}
    nodes={v["id"]:v for v in dg["nodes"]}
    priornodes={v["id"]:v for v in prior["nodes"]}
    physical=read(R/"SCIENCE_OBLIGATIONS133.json")
    manifest=read(D/"RELEASE_MANIFEST.json")["files"]
    def declared_file(path,h):
        return path in manifest and manifest[path]["sha256"]==h and (D/path).is_file()
    checks={
      "unique_full_catalog":len(items)==len(mp)==len(cat)==121 and set(mp)==set(cat),
      "all_original_criteria_exact":all(v["original_acceptance"]==accept[i]["final_acceptance"] for i,v in mp.items()),
      "all_original_dispositions_exact":all(v["original_disposition"]==accept[i]["claim_disposition"] for i,v in mp.items()),
      "all_original_science_not_certified":all(v["original_science"]=="NOT_CERTIFIED" for v in items),
      "all_corrected_statuses_accepted":all(v["corrected_status"]=="ACCEPTED_CORRECTED_SCOPED_ARTIFACT" for v in items),
      "base105_override16_exact":{i for i,v in base.items() if v["status"]!="CORRECTED_SCOPED_ARTIFACT"}==set(overrides) and len(base)-len(overrides)==105,
      "canonical_stage_selection_exact":all(v["canonical_stage"]==(overrides[i] if i in overrides else base[i]["stage"]) for i,v in mp.items()),
      "typed_source_partition_exact":len(function_ids)==94 and len(guide_ids)==27,
      "function_member_bindings_exact":all(mp[i]["original_source"]["source_kind"]=="EXACT_FUNCTION_SPAN" and mp[i]["original_source"]["member"]==cat[i]["member"] and mp[i]["original_source"]["member_sha"]==cat[i]["member_sha256"] for i in function_ids),
      "function_archive_bindings_exact":all(mp[i]["original_source"]["archive_sha"]==cat[i]["archive_sha256"] for i in function_ids),
      "guide_labels_and_authenticated_members_exact":all(mp[i]["original_source"]["source_kind"]=="GUIDE_LABEL_ONLY" and mp[i]["original_source"]["label"]==cat[i]["member"] and mp[i]["original_source"]["member"]==rawsource[i]["guide_source_member"] and mp[i]["original_source"]["member_sha"]==rawsource[i]["guide_source_sha"] and mp[i]["original_source"]["archive_sha"]==archive_hashes[mp[i]["original_source"]["archive"]] for i in guide_ids),
      "all_original_source_records_unchanged":all(mp[i]["original_source"]["original_source_record"]==rawsource[i] for i in mp),
      "all_source_excerpt_bindings":all(declared_file(v["original_source"]["excerpt_path"],v["original_source"]["display_excerpt_sha256"]) for v in items),
      "claims_all_fields_preserved":len(claims)==144 and all(all(cm[v["id"]].get(k)==a for k,a in v.items()) for v in old["claims"]),
      "current_claims_ledger_unchanged":read(S/"CONVERGENCE134.json")["claims"]==old["claims"],
      "all121_claim_associations_exact":all(v["claim_ids"]==[c["id"] for c in old["claims"] if i in c.get("items",[])] for i,v in mp.items()),
      "physical_registry_semantics_preserved":read(D/"tables/PHYSICAL_OBLIGATIONS134.json")==physical and read(S/"SCIENCE_OBLIGATIONS134.json")["items"]==physical["items"],
      "priority12_exact":{v["id"] for v in items if v["physical_priority_obligation"]}=={v["id"] for v in physical["items"]},
      "all_reports_receipts_manifest_bound":all(declared_file(v[k]["embedded"],v[k]["sha256"]) for v in items for k in ["canonical_report","canonical_receipt"]),
      "all_figures_manifest_bound":all(declared_file(f[ext],f[ext+"_sha"]) for v in items for f in v["figures"] for ext in ["png","pdf"]),
      "dag_node_statuses_unchanged":set(nodes)==set(priornodes) and all(nodes[i]["execution_status"]==priornodes[i]["execution_status"] for i in nodes),
      "dag_edges_unchanged":dg["edges"]==prior["edges"],
      "dag_current_entry_retired":dg["entry"] is None and dg["next_stage_id"] is None and dg["previous_entry"]==prior["entry"],
      "dag_physical_goal_not_closed":dg["physics_goal_closed"] is False,
      "node_ownership_exact":all(set(v["current_canonical_items"])=={i for i,o in owner.items() if o==n} for n,v in nodes.items()),
      "node_item_pages_resolve":all((B/p).is_file() for v in nodes.values() for p in v["current_canonical_item_pages"].values()),
    }
    assert all(checks.values()),{k:v for k,v in checks.items() if not v}
    samples=["G01","L31","Q36","Q02","Q30","L44","L07","L37","Q06","Q43"]
    paths=[D/"items"/(i+".html") for i in samples]+[D/n for n in ["index.html","study.html","claims.html","reproduce.html"]]
    checked_links=0;external=0
    page_records=[]
    for p in paths:
        h=parsed(p);body="\n".join(h.text)
        for link in h.links:
            u=urlsplit(link)
            if u.scheme or u.netloc:external+=1;continue
            dest=(p.parent/unquote(u.path)).resolve() if u.path else p
            assert dest.is_relative_to(D) and dest.is_file(),(str(p),link)
            if u.fragment:assert unquote(u.fragment) in parsed(dest).ids,(str(p),link)
            checked_links+=1
        if p.parent.name=="items":
            assert "NOT_CERTIFIED" in body and "교정 범위 산출물 승인" in body
            assert mp[p.stem]["original_acceptance"] in body
        page_records.append({"path":str(p.relative_to(S)),"sha256":sha(p),"local_links":sum(not(urlsplit(l).scheme or urlsplit(l).netloc) for l in h.links)})
    hashed={}
    for i in samples:
        v=mp[i]
        for k in ["canonical_report","canonical_receipt","theory","results"]:
            z=v[k]
            if z.get("embedded"):
                p=D/z["embedded"];assert sha(p)==z["sha256"];hashed[z["embedded"]]=z["sha256"]
        for f in v["figures"]:
            for ext in ["png","pdf"]:
                p=D/f[ext];assert sha(p)==f[ext+"_sha"];hashed[f[ext]]=f[ext+"_sha"]
        z=v["original_source"];p=D/z["excerpt_path"]
        assert sha(p)==z["display_excerpt_sha256"];hashed[z["excerpt_path"]]=z["display_excerpt_sha256"]
    observations={
      "G01":"Guide label preserved; actual signed score energy explicitly distinguished from physical calibrated energy.",
      "L31":"Nine-panel report acceptance; legacy DATA_READY name backed by R79 CSV CORRECTED_REPORT_ARTIFACT_ACCEPTED.",
      "Q36":"Explicit declared spatial state entanglement and same-diagonal/probe controls; native coherence remains unidentified.",
      "Q02":"Native frozen-wave bridge and declared Gibbs reference criticality separated.",
      "Q30":"Held-out collapse belongs to declared uniform Gibbs special case; native critical collapse not promoted.",
      "L44":"Executed controller/reset clocks distinguished from intrinsic native or physical relaxation.",
      "L07":"Reference exponents/corrections and native critical gate failures retained.",
      "L37":"Exact reference transfer-operator RG with scoped closure obstruction; native autonomous RG remains open.",
      "Q06":"Finite declared Otto/Carnot-type reference, two reference GIFs, native calibration and ideal/native comparison boundary retained.",
      "Q43":"Two canonical figures, independently calibrated software ratio and finite readout; absolute physical action remains open."
    }
    out={"schema":"mqft_complementary_surface_review134_v1","reviewer":"/root/closure_review",
      "status":"PASS_SCOPED_CURRENT_SURFACES","checks":checks,
      "inputs":{n:sha(S/n) for n in ["DAG.json","CONVERGENCE134.json","SCIENCE_OBLIGATIONS134.json","deliverable/tables/ITEMS134.json","deliverable/tables/CLAIMS134.json","deliverable/RELEASE_MANIFEST.json"]},
      "counts":{"items":len(items),"claims":len(claims),"canonical_pairs":len({(f["png_sha"],f["pdf_sha"]) for v in items for f in v["figures"]})},
      "sample_items":samples,"sample_pages":page_records,"sample_local_links_checked":checked_links,"sample_external_links_not_network_checked":external,
      "sample_bytes_checked":hashed,"manual_scientific_scope_observations":observations,
      "findings":[],"limitations":["Full historical theorem proofs not re-audited.","All-atlas hashes/link checks reuse constructor validation; this reviewer independently checks full current table semantics and a stratified14-page crosssection.",
      "Final restoration receipt and publication/backup remain parent integration obligations."]}
    (S/"closure_review_surface134.json").write_text(json.dumps(out,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
    print(json.dumps({"status":out["status"],"checks":len(checks),"sample_links":checked_links,"sample_files_hashed":len(hashed),"sha256":sha(S/"closure_review_surface134.json")}))
if __name__=="__main__":main()
