"""Generate or load verified FERMI-SG releases and execute three benchmark tasks."""
import argparse
from collections import defaultdict
import json
import math
import platform
import scipy
import sklearn
from pathlib import Path
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fermi_sg.benchmarks import input_graph,community_detection,parent_prediction,future_reach
from fermi_sg.account_model import model_digest
from run import run,jsonfile,csvfile
from run_experiments import ROOT,SCENARIOS,configuration,validate_design,matching_digest,describe,digest
from validate_release import verify,readcsv,readjson

TASK_METRICS=(("community_detection","adjusted_rand_index","Community recovery (ARI)"),
              ("temporal_parent_prediction","mrr","Temporal parent ranking (MRR)"),
              ("future_primary_reach","ndcg_at_k","Future primary reach (NDCG@k)"))
PARENT_RANK_FIELDS=("event_index","post_id","method","mrr","hits_at_1","hits_at_5","rank_min","rank_max")

def benchmark_environment():
    return {"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,
            "scikit-learn":sklearn.__version__,"matplotlib":matplotlib.__version__,"platform":platform.platform()}

def check_fractions(cutoff_fraction,top_fraction):
    if not (math.isfinite(cutoff_fraction) and 0<cutoff_fraction<1 and math.isfinite(top_fraction) and 0<top_fraction<=1):
        raise ValueError("Cutoff fraction must be in (0,1); top fraction in (0,1]")

def evaluate_release(folder, artifacts, cutoff_fraction=.7, top_fraction=.1):
    """Evaluate one independently verified scenario release and save task records."""
    check_fractions(cutoff_fraction,top_fraction)
    folder=Path(folder);artifacts=Path(artifacts)
    config=readjson(folder/"config.json")
    if "graph_model" not in config:
        raise ValueError("Benchmarks require an Update 004 or later scenario release")
    verification=verify(folder)
    if verification["status"]!="PASS":raise RuntimeError("Input release failed verification")
    graph=input_graph(readcsv(folder/"synthetic_post_truth.csv"),readcsv(folder/"edges.csv"),
                      readcsv(folder/"edge_roles.csv"),readcsv(folder/"synthetic_accounts.csv"))
    n=len(graph["events"]);cutoff=int(math.floor(n*cutoff_fraction))
    if not 2<=cutoff<n:raise ValueError("Need at least two historical posts and one future post")
    cmeta,cm,cp=community_detection(graph,config["graph_model"]["community_count"],config["seed"])
    pmeta,pm,pq,pr=parent_prediction(graph,config,cutoff)
    fmeta,fm,fr=future_reach(graph,cutoff,top_fraction)
    if artifacts.exists() and any(artifacts.iterdir()):raise ValueError("Task output directory not empty")
    artifacts.mkdir(parents=True,exist_ok=True)
    split={"event_index_definition":"zero-based; ordered from oldest to newest",
           "historical_event_index_stop_exclusive":cutoff,"test_event_index_start_inclusive":cutoff,
           "event_count":n,"cutoff_fraction":cutoff_fraction,"top_fraction":top_fraction,
           "community_detection_scope":"full graph; no temporal split"}
    jsonfile(artifacts/"benchmark_split.json",split)
    csvfile(artifacts/"community_predictions.csv",cp,list(cp[0]))
    csvfile(artifacts/"parent_queries.csv",pq,list(pq[0]))
    csvfile(artifacts/"parent_rankings.csv",pr,PARENT_RANK_FIELDS)
    csvfile(artifacts/"future_reach.csv",fr,list(fr[0]))
    result={"validation":"PASS","files_verified":verification["files_verified"],"scenario":config["graph_model"]["name"],
            "seed":config["seed"],"posts":n,"matched_input_sha256":matching_digest(folder),
            "config_sha256":digest(config),"release_manifest_sha256":digest(readjson(folder/"sha256_manifest.json")),
            "split":split,"tasks":{"community_detection":cmeta,"temporal_parent_prediction":pmeta,"future_primary_reach":fmeta},
            "metrics":cm+pm+fm}
    jsonfile(artifacts/"benchmark.json",result)
    return result

def summarize(records):
    groups=defaultdict(list)
    for r in records:
        for m in r["metrics"]:
            key=(r["size"],r["posts"],r["scenario"],m["task"],m["method"],m["metric"])
            groups[key].append(m["value"])
    return [{"size":k[0],"posts":k[1],"scenario":k[2],"task":k[3],"method":k[4],"metric":k[5],
             **describe(v)} for k,v in sorted(groups.items())]

def figure(out,summary):
    # Plot each size separately to retain readable axes and avoid mixing sizes.
    for size in sorted({r["size"] for r in summary}):
        rows=[r for r in summary if r["size"]==size]
        scenarios=[s for s in SCENARIOS if any(r["scenario"]==s for r in rows)]
        if not scenarios:scenarios=sorted({r["scenario"] for r in rows})
        fig,axes=plt.subplots(1,3,figsize=(15,5.5))
        for ax,(task,metric,title) in zip(axes,TASK_METRICS):
            methods=sorted({r["method"] for r in rows if r["task"]==task and r["metric"]==metric})
            x=np.arange(len(methods));width=.8/max(1,len(scenarios))
            for j,s in enumerate(scenarios):
                values={(r["method"]):r for r in rows if r["scenario"]==s and r["task"]==task and r["metric"]==metric}
                means=[values[m]["mean"] if values[m]["mean"] is not None else np.nan for m in methods]
                sd=[values[m]["sd"] or 0 for m in methods]
                ax.bar(x+(j-(len(scenarios)-1)/2)*width,means,width,yerr=sd,capsize=2,label=s.replace("_"," "))
            ax.set_title(title);ax.set_xticks(x,[m.replace("_"," ") for m in methods],rotation=37,ha="right",fontsize=8)
            ax.grid(axis="y",alpha=.22);ax.set_axisbelow(True)
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,ncol=min(4,len(labels)),loc="upper center",bbox_to_anchor=(.5,.94))
        fig.suptitle(f"FERMI-SG {size} benchmark: mean ± sample SD across seed replicates")
        fig.tight_layout(rect=(0,0,1,.87))
        fig.savefig(out/f"benchmark_summary_{size}.png",dpi=180)
        plt.close(fig)

def write_results(out,protocol,records,matched_blocks,make_figure):
    summary=summarize(records)
    result={"status":"PASS","runs_completed":len(records),"matched_blocks":matched_blocks,
            "protocol":protocol,"runs":records,"summary":summary}
    flat=[{"size":r["size"],"posts":r["posts"],"scenario":r["scenario"],"seed":r["seed"],**m}
          for r in records for m in r["metrics"]]
    csvfile(out/"benchmark_metrics.csv",flat,list(flat[0]))
    csvfile(out/"benchmark_summary.csv",summary,list(summary[0]))
    if make_figure:figure(out,summary)
    jsonfile(out/"benchmark_results.json",result)
    return result

def run_benchmarks(out,design,account_model=None,keep_releases=False,cutoff_fraction=.7,top_fraction=.1,make_figure=True):
    validate_design(design);check_fractions(cutoff_fraction,top_fraction)
    out=Path(out)
    presets={s:readjson(ROOT/"config/scenarios"/f"{s}.json") for s in SCENARIOS}
    for size in design["sizes"]:
        for s in SCENARIOS:configuration(presets[s],size,design["seeds"][0])
    if out.exists() and any(out.iterdir()):raise ValueError("Output directory is not empty")
    out.mkdir(parents=True,exist_ok=True)
    protocol={"design":design,"scenario_presets":presets,"cutoff_fraction":cutoff_fraction,"top_fraction":top_fraction,
              "population_model_sha256":model_digest(account_model) if account_model is not None else None,
              "population_mode":"aggregate-informed" if account_model is not None else "illustrative",
              "keep_releases":keep_releases,"mode":"generated","environment":benchmark_environment()}
    jsonfile(out/"benchmark_protocol.json",protocol)
    total=len(design["seeds"])*len(design["sizes"])*len(SCENARIOS);records=[]
    for size in design["sizes"]:
        for seed in design["seeds"]:
            matched=None
            for scenario in SCENARIOS:
                print(f"[{len(records)+1}/{total}] {size['name']} | seed {seed} | {scenario}",flush=True)
                name=Path(size["name"])/str(seed)/scenario
                c=configuration(presets[scenario],size,seed)
                artifacts=out/"tasks"/name
                if keep_releases:
                    folder=out/"releases"/name
                    run(c,folder,False,account_model=account_model)
                    r=evaluate_release(folder,artifacts,cutoff_fraction,top_fraction)
                else:
                    with tempfile.TemporaryDirectory(prefix="fermi_benchmark_",dir=out) as d:
                        run(c,Path(d),False,account_model=account_model)
                        r=evaluate_release(Path(d),artifacts,cutoff_fraction,top_fraction)
                if matched is None:matched=r["matched_input_sha256"]
                elif matched!=r["matched_input_sha256"]:raise RuntimeError("Matched inputs disagree")
                records.append({"size":size["name"],**r})
                with (out/"benchmark_progress.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps(records[-1],allow_nan=False)+"\n")
    return write_results(out,protocol,records,len(design["sizes"])*len(design["seeds"]),make_figure)

def run_existing(folder,out,cutoff_fraction=.7,top_fraction=.1,make_figure=True):
    out=Path(out);folder=Path(folder)
    if out.resolve().is_relative_to(folder.resolve()):raise ValueError("Choose an output outside the verified release")
    if out.exists() and any(out.iterdir()):raise ValueError("Output directory is not empty")
    out.mkdir(parents=True,exist_ok=True)
    r=evaluate_release(folder,out/"tasks"/"existing",cutoff_fraction,top_fraction)
    protocol={"mode":"existing_release","config":readjson(folder/"config.json"),
              "cutoff_fraction":cutoff_fraction,"top_fraction":top_fraction,"keep_releases":False,"environment":benchmark_environment()}
    jsonfile(out/"benchmark_protocol.json",protocol)
    return write_results(out,protocol,[{"size":"existing",**r}],0,make_figure)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="graph_benchmarks")
    p.add_argument("--design",type=Path,default=ROOT/"config/experiment_design.json")
    p.add_argument("--size",action="append",help="Repeat to choose multiple sizes; default first size in design")
    p.add_argument("--account-model",type=Path)
    p.add_argument("--release",type=Path,help="Evaluate an already generated scenario instead")
    p.add_argument("--keep-releases",action="store_true")
    p.add_argument("--quick",action="store_true",help="First two seed replicates only")
    p.add_argument("--cutoff-fraction",type=float,default=.7)
    p.add_argument("--top-fraction",type=float,default=.1)
    p.add_argument("--no-figure",action="store_true")
    a=p.parse_args()
    if a.release:
        if a.account_model or a.size or a.quick or a.keep_releases:p.error("--release is incompatible with generation options")
        result=run_existing(a.release,a.out,a.cutoff_fraction,a.top_fraction,not a.no_figure)
    else:
        d=readjson(a.design);validate_design(d)
        selected=a.size or [d["sizes"][0]["name"]]
        if len(set(selected))!=len(selected) or not set(selected)<={s["name"] for s in d["sizes"]}:p.error("Invalid or repeated --size")
        d={**d,"sizes":[s for s in d["sizes"] if s["name"] in selected]}
        if a.quick:d["seeds"]=d["seeds"][:2]
        model=readjson(a.account_model) if a.account_model else None
        result=run_benchmarks(a.out,d,model,a.keep_releases,a.cutoff_fraction,a.top_fraction,not a.no_figure)
    print(f"PASS: {result['runs_completed']} verified benchmark datasets; {result['matched_blocks']} matched generated blocks. Results: {Path(a.out)/'benchmark_results.json'}")
