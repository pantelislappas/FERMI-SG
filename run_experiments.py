"""Generate, independently verify and compare matched graph scenarios over sizes and seeds.

The default protocol consists of 15 independent seed/size blocks, each with
four paired scenarios. Only aggregate outputs are retained unless requested.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
import statistics
import tempfile
import time
import numpy as np
import scipy
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fermi_sg import __version__
from fermi_sg.account_model import model_digest
from fermi_sg.graph_model import validate_graph_config
from fermi_sg.generator import validate_config
from run import run, jsonfile, csvfile
from run_scenarios import SCENARIOS
from validate_release import verify, readcsv, readjson

ROOT = Path(__file__).resolve().parent
SCALE_FIELDS = ("n_posts", "n_accounts", "n_cascades", "recency_scale_posts")
MATCH_FIELDS = ("post_id", "account_id", "cascade_id", "event_index",
                "elapsed_minutes", "community_id", "true_sentiment_class")
CONTRASTS = (("branching", "star"), ("branching_dag", "branching"),
             ("community_dag", "branching_dag"))
METRICS = (
    "edges", "primary_edges", "secondary_edges", "cross_cascade_edges",
    "edges_per_post", "secondary_per_nonroot", "cross_per_secondary",
    "post_weak_components", "largest_weak_component_fraction",
    "maximum_primary_depth", "mean_primary_depth", "max_in_degree",
    "root_in_degree_share", "within_community_edge_fraction",
    "community_endpoint_baseline", "community_assortativity",
    "max_cascade_size", "directed_density", "observed_accounts",
    "observed_account_fraction", "typed_account_pairs",
    "account_self_interaction_fraction", "generation_seconds",
    "verification_seconds", "release_bytes"
)
CONTRAST_METRICS = (
    "edges_per_post", "largest_weak_component_fraction", "maximum_primary_depth",
    "mean_primary_depth", "root_in_degree_share", "within_community_edge_fraction",
    "community_assortativity"
)

def digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def validate_design(design):
    if design.get("design_version") != 1:
        raise ValueError("Expected design_version 1")
    seeds = design.get("seeds", [])
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("Seeds must be nonempty unsigned 32-bit integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seeds")
    sizes = design.get("sizes", [])
    if not isinstance(sizes, list) or not sizes:
        raise ValueError("At least one size is required")
    names = set()
    for size in sizes:
        name = size["name"]
        if not isinstance(name, str) or not name or not all(c.isascii() and (c.isalnum() or c in "_-") for c in name) or name in names:
            raise ValueError("Size names must be distinct safe ASCII identifiers")
        names.add(name)
        for k in SCALE_FIELDS[:-1]:
            if type(size[k]) is not int or size[k] < 1:
                raise ValueError(f"{k} must be a positive integer")
        if size["n_posts"] <= size["n_cascades"] or size["n_accounts"] < 4:
            raise ValueError("Need non-root posts and at least four accounts")
        tau = size["recency_scale_posts"]
        if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not math.isfinite(tau) or tau <= 0:
            raise ValueError("Recency scale must be finite and positive")

def configuration(preset, size, seed):
    c = {**preset, **{k: size[k] for k in SCALE_FIELDS}, "seed": seed}
    validate_config(c)
    validate_graph_config(c)
    return c

def matching_digest(folder):
    # CSV readers normalise Windows/Linux line endings. Including the
    # whole generated account table checks both the population and annotations.
    truth = readcsv(folder/"synthetic_post_truth.csv")
    accounts = readcsv(folder/"synthetic_accounts.csv")
    return digest({"accounts": accounts, "events": [[r[k] for k in MATCH_FIELDS] for r in truth]})

def largest_component(ids, edges):
    parents = {v: v for v in ids}
    sizes = dict.fromkeys(ids, 1)
    def root(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x
    for e in edges:
        a, b = root(e["start_id"]), root(e["end_id"])
        if a != b:
            if sizes[a] < sizes[b]:
                a, b = b, a
            parents[b] = a
            sizes[a] += sizes[b]
            del sizes[b]
    return max(sizes.values()) if sizes else 0

def extra_metrics(truth, nodes, edges):
    """Additional interpretable, size-normalised topology measures."""
    communities = {t["post_id"]: t["community_id"] for t in truth}
    starts = Counter(communities[e["start_id"]] for e in edges)
    ends = Counter(communities[e["end_id"]] for e in edges)
    n = len(edges)
    baseline = sum(starts[k]*ends[k] for k in starts)/n**2 if n else 0.0
    observed = sum(communities[e["start_id"]]==communities[e["end_id"]] for e in edges)/n if n else 0.0
    # Same-label mixing beyond the chance value from the actual directed
    # edge-endpoint marginals. Undefined if the denominator is zero.
    assortativity = (observed-baseline)/(1-baseline) if n and baseline < 1 else None
    return {
        "largest_weak_component_fraction": largest_component(list(communities), edges)/len(truth),
        "mean_primary_depth": statistics.mean(int(p["depth"]) for p in nodes),
        "community_endpoint_baseline": baseline,
        "community_assortativity": assortativity
    }

def describe(values):
    xs = [x for x in values if x is not None]
    return {"n": len(xs), "mean": statistics.mean(xs) if xs else None,
            "sd": statistics.stdev(xs) if len(xs)>1 else None,
            "min": min(xs) if xs else None, "max": max(xs) if xs else None}

def summarize_runs(records, design):
    summaries, paired = [], []
    for size in design["sizes"]:
        name = size["name"]
        by = {(r["scenario"],r["seed"]):r for r in records if r["size"]==name}
        for scenario in SCENARIOS:
            rows = [by[scenario, s] for s in design["seeds"]]
            for metric in METRICS:
                summaries.append({"size":name, "posts":size["n_posts"], "scenario":scenario,
                                  "metric":metric, **describe([r[metric] for r in rows])})
        for a,b in CONTRASTS:
            for metric in CONTRAST_METRICS:
                differences = []
                for seed in design["seeds"]:
                    x, y = by[a,seed][metric], by[b,seed][metric]
                    differences.append(x-y if x is not None and y is not None else None)
                paired.append({"size":name, "posts":size["n_posts"], "scenario":a,
                               "comparison":b, "metric":metric, **describe(differences)})
    return summaries, paired

def scale_figure(out, summaries, design):
    metrics = (("maximum_primary_depth","Maximum primary depth"),
               ("largest_weak_component_fraction","Largest weak component (fraction)"),
               ("within_community_edge_fraction","Within-community edge fraction"),
               ("generation_seconds","Full generation time (seconds)"))
    colors = ("#527F9D","#74A2B6","#D99B43","#279784")
    lookup = {(r["size"],r["scenario"],r["metric"]):r for r in summaries}
    sizes = sorted(design["sizes"],key=lambda s:s["n_posts"])
    fig, axes = plt.subplots(2,2,figsize=(11,6.6))
    for ax, (metric, label) in zip(axes.flat, metrics):
        for scenario, color in zip(SCENARIOS, colors):
            rows = [lookup[s["name"],scenario,metric] for s in sizes]
            ax.errorbar([s["n_posts"] for s in sizes], [r["mean"] for r in rows],
                        yerr=[r["sd"] or 0 for r in rows], marker="o", capsize=3,
                        color=color, label=scenario.replace("_"," "))
        ax.set(xlabel="Synthetic posts", ylabel=label)
        ax.grid(alpha=.22)
        ax.set_xticks(sorted({s["n_posts"] for s in sizes}))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc="upper center",bbox_to_anchor=(.5,.965))
    fig.suptitle("Graph scenario robustness and scale (mean ± sample SD)",y=.995)
    fig.tight_layout(rect=(0,0,1,.91))
    fig.savefig(out/"experiment_summary.png",dpi=180)
    plt.close(fig)

def measure(folder, size, seed, scenario, account_model, preset):
    config = configuration(preset,size,seed)
    t = time.perf_counter()
    run(config,folder,False,account_model=account_model)
    generation = time.perf_counter()-t
    t = time.perf_counter()
    verification = verify(folder)
    verification_seconds = time.perf_counter()-t
    if verification["status"] != "PASS":
        raise RuntimeError(f"Release validation failed: {folder}")
    m = readjson(folder/"graph_metrics.json")
    projection = m["account_projection"]
    n, e, p, x, cross = (m[k] for k in ("posts","edges","primary_edges","secondary_edges","cross_cascade_edges"))
    record = {
        "size":size["name"], "seed":seed, "scenario":scenario, "posts":n,
        "accounts":size["n_accounts"], "cascades":size["n_cascades"],
        "recency_scale_posts":size["recency_scale_posts"], "validation":"PASS",
        "files_verified":verification["files_verified"],
        "matched_input_sha256":matching_digest(folder),
        "config_sha256":digest(readjson(folder/"config.json")),
        "manifest_sha256":digest(readjson(folder/"sha256_manifest.json")),
        **{k:m[k] for k in ("edges","primary_edges","secondary_edges","cross_cascade_edges",
                            "post_weak_components","maximum_primary_depth","max_in_degree",
                            "root_in_degree_share","within_community_edge_fraction","max_cascade_size","directed_density")},
        "edges_per_post":e/n, "secondary_per_nonroot":x/p if p else None,
        "cross_per_secondary":cross/x if x else None,
        "observed_accounts":projection["observed_accounts"],
        "observed_account_fraction":projection["observed_accounts"]/size["n_accounts"],
        "typed_account_pairs":projection["typed_pairs"],
        "account_self_interaction_fraction":projection["self_interaction_count"]/e if e else None,
        "generation_seconds":generation, "verification_seconds":verification_seconds,
        "release_bytes":sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()),
        **extra_metrics(readcsv(folder/"synthetic_post_truth.csv"),readcsv(folder/"nodes.csv"),readcsv(folder/"edges.csv"))
    }
    return record

def run_experiments(out, design, account_model=None, keep_releases=False, make_figure=True):
    validate_design(design)
    out = Path(out)
    presets = {s:readjson(ROOT/"config/scenarios"/f"{s}.json") for s in SCENARIOS}
    # Check every configuration before creating an output directory.
    for size in design["sizes"]:
        for s in SCENARIOS:
            configuration(presets[s],size,design["seeds"][0])
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory is not empty")
    out.mkdir(parents=True,exist_ok=True)
    protocol = {
        "design":design, "scenario_presets":presets, "prototype_version":__version__,
        "population_model_sha256":model_digest(account_model) if account_model is not None else None,
        "population_mode":"aggregate-informed" if account_model is not None else "illustrative",
        "environment":{"python":platform.python_version(),"numpy":np.__version__,
                       "scipy":scipy.__version__,"scikit-learn":sklearn.__version__,
                       "matplotlib":matplotlib.__version__,"platform":platform.platform()},
        "timing_scope":"generation includes population, MLP, graph, enrichment, export and internal validation; verification includes rereading/checksums; excludes experiment metrics and per-release figures",
        "keep_releases":keep_releases
    }
    jsonfile(out/"experiment_protocol.json",protocol)
    total = len(design["seeds"])*len(design["sizes"])*len(SCENARIOS)
    records = []
    for size in design["sizes"]:
        for seed in design["seeds"]:
            matched = None
            for scenario in SCENARIOS:
                print(f"[{len(records)+1}/{total}] {size['name']} | seed {seed} | {scenario}",flush=True)
                if keep_releases:
                    folder = out/"releases"/size["name"]/str(seed)/scenario
                    r = measure(folder,size,seed,scenario,account_model,presets[scenario])
                else:
                    with tempfile.TemporaryDirectory(prefix="fermi_run_",dir=out) as d:
                        r = measure(Path(d),size,seed,scenario,account_model,presets[scenario])
                if matched is None:
                    matched = r["matched_input_sha256"]
                elif r["matched_input_sha256"] != matched:
                    raise RuntimeError(f"Matched population/event check failed: {size['name']} seed {seed} {scenario}")
                records.append(r)
                with (out/"experiment_progress.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps(r,allow_nan=False)+"\n")
    summaries, paired = summarize_runs(records,design)
    result = {"status":"PASS","runs_completed":len(records),
              "matched_blocks":len(design["sizes"])*len(design["seeds"]),
              "protocol":protocol,"runs":records,"summary":summaries,"paired_contrasts":paired}
    csvfile(out/"experiment_runs.csv",records,list(records[0]))
    csvfile(out/"experiment_summary.csv",summaries,list(summaries[0]))
    csvfile(out/"paired_contrasts.csv",paired,list(paired[0]))
    if make_figure:
        scale_figure(out,summaries,design)
    jsonfile(out/"experiment_results.json",result)
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="graph_experiments")
    p.add_argument("--design",type=Path,default=ROOT/"config/experiment_design.json")
    p.add_argument("--account-model",type=Path)
    p.add_argument("--keep-releases",action="store_true",help="Retain every full generated dataset (may use substantial disk space)")
    p.add_argument("--quick",action="store_true",help="Use only the first size and first two seeds for a smoke test")
    p.add_argument("--no-figure",action="store_true",help="Skip the aggregate summary figure")
    args = p.parse_args()
    design = readjson(args.design)
    validate_design(design)
    if args.quick:
        design = {**design,"sizes":design["sizes"][:1],"seeds":design["seeds"][:2]}
    model = readjson(args.account_model) if args.account_model else None
    result = run_experiments(args.out,design,model,args.keep_releases,not args.no_figure)
    print(f"PASS: {result['runs_completed']} runs, {result['matched_blocks']} matched blocks. Results: {Path(args.out)/'experiment_results.json'}")
