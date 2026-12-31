"""Assemble an INTERNAL FERMI-SG dataset collection with separated task views.

No network use, repository upload, or license assignment is performed.
"""
import argparse
import json
from pathlib import Path
import shutil
import zipfile
from fermi_sg import __version__
from fermi_sg.account_model import model_digest,validate_account_model
from fermi_sg.task_views import derive_views,VIEW_FIELDS
from run import run,jsonfile,csvfile
from run_experiments import ROOT,SCENARIOS,validate_design,configuration
from run_benchmarks import evaluate_release,write_results,benchmark_environment,check_fractions
from validate_release import readjson
from verify_collection import (STATUS,MANIFEST,INDEX_FIELDS,graph_key,inventory,task_data,verify_collection)

# Deliberate source allowlist. Never copy a user's entire development folder,
# arbitrary Python files, raw data, reference profiles, old examples or cache.
SCRIPTS=("run.py","validate_release.py","run_scenarios.py","run_experiments.py","run_benchmarks.py",
         "profile_reference.py","fit_population.py","build_dataset.py","verify_collection.py",
         "requirements.txt","README.md")
MODULES=("__init__.py","generator.py","graph_model.py","enrichment.py","analysis.py","validation.py",
         "account_model.py","reference_profile.py","benchmarks.py","task_views.py")
TESTS=("test_pipeline.py","test_release_portability.py","test_reference_profile.py","test_account_model.py",
       "test_graph_model.py","test_experiments.py","test_benchmarks.py","test_collection.py")
METADATA=("graph_schema.json","data_dictionary.csv","scenario_dictionary.csv","experiment_dictionary.csv",
          "benchmark_dictionary.csv","task_view_dictionary.csv")

def copy_source(root):
    names=sorted([*SCRIPTS,*("fermi_sg/"+n for n in MODULES),*("tests/"+n for n in TESTS),
                  *("metadata/"+n for n in METADATA),"config/default.json","config/experiment_design.json",
                  *("config/scenarios/"+s+".json" for s in SCENARIOS),"release/collection_readme.md"])
    for name in names:
        source=ROOT/name;dest=root/"code"/name
        if not source.is_file() or source.is_symlink():raise ValueError(f"Missing regular source file: {name}")
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,dest)
        if name.startswith("metadata/"):
            meta=root/name;meta.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,meta)
    return names

def create_task_views(folder,out,cutoff_fraction,top_fraction):
    meta,tables=derive_views(*task_data(folder),cutoff_fraction,top_fraction)
    for name,rows in tables.items():
        dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True)
        csvfile(dest,rows,VIEW_FIELDS[name])
    jsonfile(out/"task_view_metadata.json",meta)
    return meta

def build_collection(out,design,account_model=None,cutoff_fraction=.7,top_fraction=.1,make_figures=True):
    validate_design(design);check_fractions(cutoff_fraction,top_fraction)
    if account_model is not None:validate_account_model(account_model)
    out=Path(out)
    presets={s:readjson(ROOT/"config/scenarios"/f"{s}.json") for s in SCENARIOS}
    for size in design["sizes"]:
        for s in SCENARIOS:configuration(presets[s],size,design["seeds"][0])
    if out.exists() and any(out.iterdir()):raise ValueError("Output directory is not empty")
    out.mkdir(parents=True,exist_ok=True)
    names=copy_source(out)
    protocol={"collection_version":"0.1.0-rc1","generator_version":__version__,"release_status":STATUS,
              "publication_approved":False,"license_status":"UNASSIGNED; owner/consortium approval required",
              "design":design,"scenario_presets":presets,"cutoff_fraction":cutoff_fraction,"top_fraction":top_fraction,
              "population_mode":"aggregate-informed" if account_model is not None else "illustrative",
              "population_model_sha256":model_digest(account_model) if account_model is not None else None,
              "environment":benchmark_environment(),"code_files":names,
              "scope":"Synthetic only; aggregate-informed fitted parameters retained in each informed graph for verification; do not distribute before review."}
    jsonfile(out/"collection_protocol.json",protocol)
    shutil.copyfile(ROOT/"release/collection_readme.md",out/"README.md")
    total=len(design["seeds"])*len(design["sizes"])*len(SCENARIOS)
    rows=[];benchmark_records=[]
    for size in design["sizes"]:
        for seed in design["seeds"]:
            matched=None
            for scenario in SCENARIOS:
                key=graph_key(size["name"],seed,scenario)
                print(f"[{len(rows)+1}/{total}] {key}",flush=True)
                folder=out/"graphs"/key;baseline=out/"baselines"/key;views=out/"task_views"/key
                c=configuration(presets[scenario],size,seed)
                run(c,folder,False,account_model=account_model)
                b=evaluate_release(folder,baseline,cutoff_fraction,top_fraction)
                meta=create_task_views(folder,views,cutoff_fraction,top_fraction)
                if matched is None:matched=b["matched_input_sha256"]
                elif matched!=b["matched_input_sha256"]:raise RuntimeError("Matched inputs disagree")
                if (meta["community_eligible_accounts"]!=b["tasks"]["community_detection"]["eligible_accounts"]
                    or meta["scored_parent_queries"]!=b["tasks"]["temporal_parent_prediction"]["scored_queries"]
                    or meta["future_reach_candidates"]!=b["tasks"]["future_primary_reach"]["historical_posts"]):
                    raise RuntimeError("Benchmark and task view coverage differs")
                gm=readjson(folder/"graph_metrics.json")
                row={"graph_id":key,"size":size["name"],"seed":seed,"scenario":scenario,"posts":gm["posts"],
                     "edges":gm["edges"],"accounts":size["n_accounts"],"observed_accounts":gm["account_projection"]["observed_accounts"],
                     "cascades":size["n_cascades"],"files_verified":b["files_verified"],
                     "matched_input_sha256":b["matched_input_sha256"],"configuration_sha256":b["config_sha256"],
                     "graph_manifest_sha256":b["release_manifest_sha256"],
                     "graph_path":"graphs/"+key,"task_view_path":"task_views/"+key,"benchmark_path":"baselines/"+key}
                rows.append(row);benchmark_records.append({"size":size["name"],**b})
                with (out/"collection_progress.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps(row,allow_nan=False)+"\n")
    blocks=len(design["sizes"])*len(design["seeds"])
    aggregates=out/"benchmark_aggregates";aggregates.mkdir()
    write_results(aggregates,protocol,benchmark_records,blocks,make_figures)
    jsonfile(out/"collection_index.json",rows)
    csvfile(out/"collection_index.csv",rows,INDEX_FIELDS)
    size_summary=[]
    for size in design["sizes"]:
        group=[r for r in rows if r["size"]==size["name"]]
        size_summary.append({"size":size["name"],"graphs":len(group),"posts_per_graph":size["n_posts"],
                             "total_post_records":sum(r["posts"] for r in group),
                             "total_edge_records":sum(r["edges"] for r in group)})
    summary={"status":"PASS","release_status":STATUS,"publication_approved":False,
             "collection_version":protocol["collection_version"],"population_mode":protocol["population_mode"],
             "population_model_sha256":protocol["population_model_sha256"],"graph_datasets":len(rows),
             "matched_blocks":blocks,"seeds":design["seeds"],"sizes":size_summary,"scenarios":list(SCENARIOS),
             "total_post_records":sum(r["posts"] for r in rows),"total_edge_records":sum(r["edges"] for r in rows),
             "total_account_records":sum(r["accounts"] for r in rows),"total_cascade_records":sum(r["cascades"] for r in rows),
             "benchmark_tasks_evaluated":3*len(rows),"task_view_sets":len(rows),
             "graph_datasets_validated":len(rows),"source_files":len(names),
             "scope":"Counts include repeated matched scenario records; not unique real people/posts. Internal release candidate."}
    jsonfile(out/"collection_summary.json",summary)
    jsonfile(out/MANIFEST,inventory(out))
    # Each graph was already independently verified during benchmark evaluation.
    # The final pass verifies the whole file inventory and the cross-index references.
    result=verify_collection(out,deep=False)
    return summary,result

def archive_collection(out,archive):
    out=Path(out);archive=Path(archive)
    if archive.resolve().is_relative_to(out.resolve()) or archive.exists():
        raise ValueError("Archive must be a new file outside the collection")
    expected=set(inventory(out))|{MANIFEST}
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for name in sorted(expected):z.write(out/name,name)
    with zipfile.ZipFile(archive) as z:
        if set(z.namelist())!=expected or z.testzip() is not None:raise RuntimeError("Archive CRC or inventory failed")
    return archive

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("fermi_sg_release_candidate"))
    p.add_argument("--design",type=Path,default=ROOT/"config/experiment_design.json")
    model=p.add_mutually_exclusive_group(required=True)
    model.add_argument("--account-model",type=Path,help="Existing aggregate-informed model, internal review only")
    model.add_argument("--illustrative",action="store_true",help="Use original illustrative population instead of fitted parameters")
    p.add_argument("--size",action="append",help="Repeat to choose sizes; default all sizes")
    p.add_argument("--quick",action="store_true",help="Use first seed; selected sizes or first size if none selected")
    p.add_argument("--cutoff-fraction",type=float,default=.7)
    p.add_argument("--top-fraction",type=float,default=.1)
    p.add_argument("--no-figures",action="store_true")
    p.add_argument("--archive",type=Path,help="Optional ZIP path outside collection; no upload")
    a=p.parse_args()
    d=readjson(a.design);validate_design(d)
    if a.size:
        if len(set(a.size))!=len(a.size) or not set(a.size)<={s["name"] for s in d["sizes"]}:p.error("Invalid or repeated --size")
        d["sizes"]=[s for s in d["sizes"] if s["name"] in a.size]
    if a.quick:
        d["seeds"]=d["seeds"][:1]
        if not a.size:d["sizes"]=d["sizes"][:1]
    if a.archive and (a.archive.exists() or a.archive.resolve().is_relative_to(a.out.resolve())):
        p.error("Archive must be a new file outside collection")
    m=readjson(a.account_model) if a.account_model else None
    summary,result=build_collection(a.out,d,m,a.cutoff_fraction,a.top_fraction,not a.no_figures)
    if a.archive:archive_collection(a.out,a.archive)
    print(json.dumps(result,indent=2))
    print(f"INTERNAL REVIEW candidate: {a.out/'collection_summary.json'}; do not publish without approval.")
