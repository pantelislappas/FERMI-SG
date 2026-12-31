"""Verify the independently published FERMI-SG data/software packages."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from fermi_sg.account_model import model_digest
from run_experiments import SCENARIOS, configuration, digest, matching_digest, validate_design
from validate_release import check, normalize_manifest, readcsv, readjson, verify
from verify_collection import compare_views, graph_key, sha256

DATA_MANIFEST="dataset_manifest.json"
CODE_MANIFEST="code_manifest.json"
DATA_PREFIXES=("graphs/","task_views/","baselines/","benchmark_aggregates/","metadata/")
DATA_FILES=("collection_index.json","collection_index.csv")

def public_inventory(root, manifest_name, code=False):
    """Hash regular files only; exclude the manifest itself and Git internals."""
    root=Path(root)
    check(root.is_dir() and not root.is_symlink(),"Bundle must be a regular directory")
    result={}
    for path in sorted(root.rglob("*")):
        rel=path.relative_to(root)
        if code and rel.parts[0]==".git":continue
        check(not path.is_symlink(),f"Symlink not permitted: {rel}")
        if path.is_file() and rel.as_posix()!=manifest_name:
            result[rel.as_posix()]=sha256(path)
    return result

def verify_manifest(root,name,code=False):
    m=normalize_manifest(readjson(root/name))
    check(m==public_inventory(root,name,code),"Public package inventory or checksum mismatch")
    return m

def verify_code(root):
    root=Path(root)
    m=verify_manifest(root,CODE_MANIFEST,True)
    meta=readjson(root/"software_metadata.json")
    check(meta["package_status"] in ("PUBLICATION_READY","PREVIEW_ONLY"),"Invalid software package status")
    for path,sha in meta["source_code_sha256"].items():
        check(m.get(path)==sha,f"Frozen generator source mismatch: {path}")
    if meta["population_mode"]=="aggregate-informed":
        check(model_digest(readjson(root/"models/account_model.json"))==meta["population_model_sha256"],
              "Default model digest mismatch")
    else:
        check(not (root/"models/account_model.json").exists(),"Unexpected fitted model")
    return {"status":"PASS","package_status":meta["package_status"],"files_verified":len(m),
            "code_manifest_sha256":sha256(root/CODE_MANIFEST),
            "population_model_sha256":meta["population_model_sha256"],"version":meta["version"]}

def verify_dataset(root,deep=True,code_dir=None):
    root=Path(root)
    m=verify_manifest(root,DATA_MANIFEST)
    meta=readjson(root/"dataset_metadata.json")
    check(meta["package_status"] in ("PUBLICATION_READY","PREVIEW_ONLY"),"Invalid dataset package status")
    prov=root/"provenance"
    original=normalize_manifest(readjson(prov/"source_collection_manifest.json"))
    check(sha256(prov/"source_collection_manifest.json")==meta["source_collection_manifest_sha256"],
          "Source collection manifest digest mismatch")
    selected={k:v for k,v in original.items() if k.startswith(DATA_PREFIXES) or k in DATA_FILES}
    public_data={k:v for k,v in m.items() if k.startswith(DATA_PREFIXES) or k in DATA_FILES}
    check(selected==public_data,"Published graph/task/benchmark files differ from original verified collection")
    report=readjson(prov/"source_collection_verification.json")
    check(report["status"]=="PASS" and report["deep_graph_and_task_views_verified"] is True and
          report["collection_manifest_sha256"]==meta["source_collection_manifest_sha256"],
          "Source deep verification receipt mismatch")
    protocol=readjson(prov/"source_collection_protocol.json")
    summary=readjson(prov/"source_collection_summary.json")
    design=protocol["design"];validate_design(design)
    sizes={s["name"]:s for s in design["sizes"]}
    expected={(s,seed,sc) for s in sizes for seed in design["seeds"] for sc in SCENARIOS}
    rows=readjson(root/"collection_index.json")
    indexed={(r["size"],r["seed"],r["scenario"]):r for r in rows}
    check(len(indexed)==len(rows)==len(expected) and set(indexed)==expected,"Graph index/design mismatch")
    check(readcsv(root/"collection_index.csv")==[{k:str(v) for k,v in r.items()} for r in rows],"Index CSV mismatch")
    check(meta["population_model_sha256"]==protocol["population_model_sha256"]==summary["population_model_sha256"],
          "Population model provenance mismatch")
    check(meta["population_mode"]==protocol["population_mode"],"Population mode mismatch")
    fields={"total_post_records":"posts","total_edge_records":"edges","total_account_records":"accounts",
            "total_cascade_records":"cascades"}
    for field,col in fields.items():
        check(meta[field]==summary[field]==sum(r[col] for r in rows),f"Count mismatch: {field}")
    check(meta["graph_datasets"]==summary["graph_datasets"]==report["graph_datasets"]==
          report["graph_datasets_deep_verified"]==report["task_view_sets_recomputed"]==len(rows),"Graph count mismatch")
    check(meta["benchmark_tasks_evaluated"]==summary["benchmark_tasks_evaluated"]==3*len(rows),"Task count mismatch")
    if meta["population_mode"]=="aggregate-informed":
        check(model_digest(readjson(root/"models/account_model.json"))==meta["population_model_sha256"],"Default model mismatch")
    blocks=defaultdict(set)
    for row in rows:
        key=graph_key(row["size"],row["seed"],row["scenario"])
        check(row["graph_id"]==key and row["graph_path"]=="graphs/"+key
              and row["task_view_path"]=="task_views/"+key and row["benchmark_path"]=="baselines/"+key,
              f"Invalid graph path: {key}")
        folder=root/row["graph_path"];views=root/row["task_view_path"];baseline=root/row["benchmark_path"]
        config=readjson(folder/"config.json")
        check(digest(config)==row["configuration_sha256"],f"Configuration digest mismatch: {key}")
        expected_config=configuration(protocol["scenario_presets"][row["scenario"]],sizes[row["size"]],row["seed"])
        if meta["population_mode"]=="aggregate-informed":
            model=readjson(folder/"account_model.json")
            check(model_digest(model)==meta["population_model_sha256"],f"Graph model digest mismatch: {key}")
            expected_config["population_model"]={"kind":model["kind"],"sha256":model_digest(model)}
        else:
            check(not (folder/"account_model.json").exists(),f"Unexpected fitted model: {key}")
        check(config==expected_config,f"Graph configuration differs from source protocol: {key}")
        check(digest(readjson(folder/"sha256_manifest.json"))==row["graph_manifest_sha256"],f"Graph manifest linkage differs: {key}")
        gm=readjson(folder/"graph_metrics.json")
        check((row["posts"],row["edges"],row["accounts"],row["cascades"],row["observed_accounts"])==
              (gm["posts"],gm["edges"],config["n_accounts"],config["n_cascades"],gm["account_projection"]["observed_accounts"]),
              f"Graph count mismatch: {key}")
        b=readjson(baseline/"benchmark.json")
        check(b["validation"]=="PASS" and b["config_sha256"]==row["configuration_sha256"]
              and b["release_manifest_sha256"]==row["graph_manifest_sha256"]
              and b["matched_input_sha256"]==row["matched_input_sha256"],f"Baseline provenance mismatch: {key}")
        if deep:
            v=verify(folder)
            check(v["status"]=="PASS" and v["files_verified"]==row["files_verified"],f"Graph validation failure: {key}")
            check(matching_digest(folder)==row["matched_input_sha256"],f"Matched input mismatch: {key}")
            t=compare_views(folder,views,protocol["cutoff_fraction"],protocol["top_fraction"])
        else:t=readjson(views/"task_view_metadata.json")
        check(t["community_eligible_accounts"]==b["tasks"]["community_detection"]["eligible_accounts"]
              and t["scored_parent_queries"]==b["tasks"]["temporal_parent_prediction"]["scored_queries"]
              and t["future_reach_candidates"]==b["tasks"]["future_primary_reach"]["historical_posts"],
              f"Task coverage mismatch: {key}")
        blocks[row["size"],row["seed"]].add(row["matched_input_sha256"])
    check(all(len(x)==1 for x in blocks.values()) and len(blocks)==meta["matched_blocks"]==summary["matched_blocks"],
          "Matched input block mismatch")
    paired=False
    if code_dir is not None:
        c=verify_code(code_dir)
        check(c["code_manifest_sha256"]==meta["code_manifest_sha256"] and c["version"]==meta["version"] and
              c["population_model_sha256"]==meta["population_model_sha256"],"Dataset and code release do not match")
        paired=True
    return {"status":"PASS","package_status":meta["package_status"],"graph_datasets":len(rows),
            "matched_blocks":len(blocks),"post_records":meta["total_post_records"],"edge_records":meta["total_edge_records"],
            "files_verified":len(m),"dataset_manifest_sha256":sha256(root/DATA_MANIFEST),
            "deep_graph_and_task_views_verified":deep,"graph_datasets_deep_verified":len(rows) if deep else 0,
            "task_view_sets_recomputed":len(rows) if deep else 0,"paired_code_verified":paired,
            "scope":"Byte integrity, provenance and structural/task-view validation; not evidence of real-world fidelity."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path);p.add_argument("--code",type=Path)
    p.add_argument("--manifest-only",action="store_true")
    a=p.parse_args()
    if not(a.dataset or a.code):p.error("Provide --dataset and/or --code")
    result=verify_dataset(a.dataset,not a.manifest_only,a.code) if a.dataset else verify_code(a.code)
    print(json.dumps(result,indent=2))
