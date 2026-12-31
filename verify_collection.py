"""Validate the collection manifest and optionally every graph and task view."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from fermi_sg.account_model import model_digest
from fermi_sg.task_views import derive_views,VIEW_FIELDS
from run import jsonfile
from run_experiments import SCENARIOS,validate_design,configuration,matching_digest,digest
from validate_release import verify,readcsv,readjson,normalize_manifest,check

MANIFEST="collection_manifest.json"
STATUS="INTERNAL_REVIEW"
INDEX_FIELDS=("graph_id","size","seed","scenario","posts","edges","accounts","observed_accounts","cascades",
              "files_verified","matched_input_sha256","configuration_sha256","graph_manifest_sha256",
              "graph_path","task_view_path","benchmark_path")

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def inventory(root):
    root=Path(root)
    check(root.is_dir() and not root.is_symlink(),"Collection must be a regular directory")
    result={}
    for p in sorted(root.rglob("*")):
        check(not p.is_symlink(),f"Symlink not permitted: {p.relative_to(root)}")
        if p.is_file() and p!=root/MANIFEST:
            result[p.relative_to(root).as_posix()]=sha256(p)
    return result

def graph_key(size,seed,scenario):
    return f"{size}/{seed}/{scenario}"

def task_data(folder):
    return tuple(readcsv(folder/f) for f in ("synthetic_post_truth.csv","edges.csv","edge_roles.csv","synthetic_accounts.csv"))

def compare_views(folder,viewdir,cutoff,top):
    meta,tables=derive_views(*task_data(folder),cutoff,top)
    check(meta==readjson(viewdir/"task_view_metadata.json"),"Task view metadata mismatch")
    actual={p.relative_to(viewdir).as_posix() for p in viewdir.rglob("*") if p.is_file()}
    check(actual==set(VIEW_FIELDS)|{"task_view_metadata.json"},"Task view file inventory mismatch")
    for path,rows in tables.items():
        check(readcsv(viewdir/path)==[{k:str(v) for k,v in r.items()} for r in rows],f"Task view mismatch: {path}")
    return meta

def verify_collection(root,deep=True):
    root=Path(root)
    manifest=normalize_manifest(readjson(root/MANIFEST))
    actual=inventory(root)
    check(manifest==actual,"Collection manifest inventory or checksum mismatch")
    protocol=readjson(root/"collection_protocol.json")
    design=protocol["design"];validate_design(design)
    check(protocol["release_status"]==STATUS and protocol["publication_approved"] is False,"Unexpected release status")
    check(protocol["population_mode"] in ("aggregate-informed","illustrative"),"Unknown population mode")
    design_sizes={s["name"]:s for s in design["sizes"]}
    expected={(s,seed,sc) for s in design_sizes for seed in design["seeds"] for sc in SCENARIOS}
    rows=readjson(root/"collection_index.json")
    by={(r["size"],r["seed"],r["scenario"]):r for r in rows}
    check(len(rows)==len(by)==len(expected) and set(by)==expected,"Collection index does not match design")
    check(readcsv(root/"collection_index.csv")==[{k:str(v) for k,v in r.items()} for r in rows],"Collection index CSV mismatch")
    blocks=defaultdict(set)
    totals=defaultdict(int)
    for row in rows:
        key=graph_key(row["size"],row["seed"],row["scenario"])
        check(row["graph_id"]==key and row["graph_path"]=="graphs/"+key
              and row["task_view_path"]=="task_views/"+key and row["benchmark_path"]=="baselines/"+key,
              f"Invalid graph or task path: {key}")
        folder=root/row["graph_path"];view=root/row["task_view_path"];baseline=root/row["benchmark_path"]
        config=readjson(folder/"config.json")
        check(digest(config)==row["configuration_sha256"],f"Configuration digest mismatch: {key}")
        expected_config=configuration(protocol["scenario_presets"][row["scenario"]],design_sizes[row["size"]],row["seed"])
        if protocol["population_mode"]=="aggregate-informed":
            m=readjson(folder/"account_model.json")
            check(model_digest(m)==protocol["population_model_sha256"],f"Model digest mismatch: {key}")
            expected_config["population_model"]={"kind":m["kind"],"sha256":model_digest(m)}
        else:
            check(not (folder/"account_model.json").exists(),f"Unexpected fitted model: {key}")
        check(config==expected_config,f"Saved configuration does not match collection protocol: {key}")
        gm=readjson(folder/"graph_metrics.json")
        check((row["posts"],row["edges"],row["observed_accounts"],row["accounts"],row["cascades"])==
              (gm["posts"],gm["edges"],gm["account_projection"]["observed_accounts"],config["n_accounts"],config["n_cascades"]),
              f"Graph index counts mismatch: {key}")
        b=readjson(baseline/"benchmark.json")
        check(b["validation"]=="PASS" and b["matched_input_sha256"]==row["matched_input_sha256"]
              and b["config_sha256"]==row["configuration_sha256"]
              and b["release_manifest_sha256"]==row["graph_manifest_sha256"]
              and b["files_verified"]==row["files_verified"],f"Benchmark provenance mismatch: {key}")
        check(digest(readjson(folder/"sha256_manifest.json"))==row["graph_manifest_sha256"],f"Graph manifest mismatch: {key}")
        if deep:
            v=verify(folder)
            check(v["status"]=="PASS" and v["files_verified"]==row["files_verified"],f"Graph verification failed: {key}")
            check(matching_digest(folder)==row["matched_input_sha256"],f"Matched input digest mismatch: {key}")
            meta=compare_views(folder,view,protocol["cutoff_fraction"],protocol["top_fraction"])
        else:
            meta=readjson(view/"task_view_metadata.json")
        check(meta["community_eligible_accounts"]==b["tasks"]["community_detection"]["eligible_accounts"]
              and meta["scored_parent_queries"]==b["tasks"]["temporal_parent_prediction"]["scored_queries"]
              and meta["future_reach_candidates"]==b["tasks"]["future_primary_reach"]["historical_posts"],
              f"Task benchmark coverage mismatch: {key}")
        blocks[row["size"],row["seed"]].add(row["matched_input_sha256"])
        for f in ("posts","edges","accounts","cascades"):totals[f]+=row[f]
    check(all(len(x)==1 for x in blocks.values()),"Matched block input inconsistency")
    sr=readjson(root/"collection_summary.json")
    check(sr["status"]=="PASS" and sr["release_status"]==STATUS
          and sr["graph_datasets"]==len(rows) and sr["matched_blocks"]==len(blocks)
          and sr["total_post_records"]==totals["posts"] and sr["total_edge_records"]==totals["edges"]
          and sr["total_account_records"]==totals["accounts"] and sr["total_cascade_records"]==totals["cascades"]
          and sr["benchmark_tasks_evaluated"]==3*len(rows),"Collection summary inconsistent")
    check(protocol["code_files"]==sorted(p.relative_to(root/"code").as_posix() for p in (root/"code").rglob("*") if p.is_file()),
          "Source snapshot inventory differs")
    for name in protocol["code_files"]:
        if name.startswith("metadata/"):
            check((root/name).read_bytes()==(root/"code"/name).read_bytes(),f"Metadata copy mismatch: {name}")
    return {"status":"PASS","release_status":STATUS,"publication_approved":False,
            "graph_datasets":len(rows),"matched_blocks":len(blocks),"post_records":totals["posts"],
            "edge_records":totals["edges"],"account_records":totals["accounts"],"cascade_records":totals["cascades"],
            "collection_files_verified":len(manifest),"collection_manifest_sha256":sha256(root/MANIFEST),
            "deep_graph_and_task_views_verified":deep,"graph_datasets_deep_verified":len(rows) if deep else 0,
            "task_view_sets_recomputed":len(rows) if deep else 0,
            "scope":"File integrity and structural/task-view consistency; does not establish real-world fidelity or publication rights."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--manifest-only",action="store_true",help="Verify all file hashes, indexes and recorded provenance; skip deep graph and view recomputation")
    p.add_argument("--report",type=Path,help="Write verification report outside the collection")
    a=p.parse_args()
    if a.report and (a.report.resolve().is_relative_to(a.directory.resolve()) or a.report.exists()):
        p.error("Report must be a new file outside the collection")
    result=verify_collection(a.directory,not a.manifest_only)
    if a.report:jsonfile(a.report,result)
    print(json.dumps(result,indent=2))
