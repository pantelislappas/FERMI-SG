"""Fit an experimental account model from approved aggregate reference data."""
import argparse,csv,json,platform
from pathlib import Path
import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fermi_sg.account_model import fit_account_model,informed_population,compare_population,model_digest
from fermi_sg.generator import population

METRICS=("mean_abs_log1p_quantile_error","mean_abs_zero_fraction_error",
         "mean_abs_log1p_correlation_error","mean_abs_binary_rate_error")

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def fit_and_compare(profile,c,out,n=20000,repetitions=3,seed=2026,fit_samples=20000):
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError("Output directory is not empty")
    if n<200 or repetitions<1:raise ValueError("Use at least 200 accounts and one evaluation repetition")
    model=fit_account_model(profile,seed,fit_samples)
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"account_model.json",model)
    results=[];summaries=[]
    # Shared random stream seed first draws identical class assignments for each pair.
    for i in range(repetitions):
        rseed=seed+i+1
        for label in ("baseline","data_informed"):
            rng=np.random.default_rng(rseed)
            rows=population(n,rng,c,"eval") if label=="baseline" else informed_population(n,rng,c,"eval",model)
            comparison=compare_population(rows,profile)
            results.append({"model":label,"seed":rseed,"groups":comparison})
            for group,data in comparison.items():
                summaries.append({"model":label,"seed":rseed,"group":group,"n":data["n"],**{k:data[k] for k in METRICS}})
    averages={}
    for label in ("baseline","data_informed"):
        averages[label]={}
        for group in ("human","bot"):
            selected=[d for d in summaries if d["model"]==label and d["group"]==group]
            averages[label][group]={k:float(np.mean([d[k] for d in selected])) for k in METRICS}
    report={"scope":"in-sample aggregate fidelity; not independently validated on real accounts",
            "model_sha256":model_digest(model),"population_per_repetition":n,"repetitions":repetitions,
            "bot_prevalence":c["bot_prevalence"],"evaluation_seed_start":seed+1,
            "quantile_order":["p05","p25","p50","p75","p95","p99"],
            "software":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__},
            "mean_metrics":averages,"runs":results}
    write_json(out/"population_comparison.json",report)
    with (out/"population_comparison.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=("model","seed","group","n",*METRICS));writer.writeheader()
        writer.writerows(summaries)
    fig,ax=plt.subplots(2,2,figsize=(10,6))
    names=("Log-quantile error","Zero-mass error","Correlation error","Binary-rate error")
    for a,metric,title in zip(ax.flat,METRICS,names):
        for j,(label,colour) in enumerate([("baseline","#527F9D"),("data_informed","#279784")]):
            bars=a.bar(np.arange(2)+(j-.5)*.34,[averages[label][g][metric] for g in ("human","bot")],
                  width=.34,label=label.replace("_"," ").title(),color=colour)
            a.bar_label(bars,fmt=lambda value: f"{value:.3g}",padding=3,fontsize=8)
        a.set_ylim(0,1.15*max(averages[label][g][metric] for label in averages for g in ("human","bot")))
        a.set_xticks([0,1],["Human","Bot"]);a.set_title(title);a.set_ylabel("Mean absolute error")
        a.grid(axis="y",alpha=.2);a.set_axisbelow(True)
    handles,labels=ax[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc="upper center",bbox_to_anchor=(.5,.94))
    fig.suptitle("Aggregate fidelity of the two synthetic account models")
    fig.tight_layout(rect=(0,0,1,.87));fig.savefig(out/"population_fidelity.png",dpi=180);plt.close(fig)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-profile",required=True)
    p.add_argument("--config",default=str(Path(__file__).parent/"config/default.json"))
    p.add_argument("--out",default="population_model")
    p.add_argument("--sample-size",type=int,default=20000)
    p.add_argument("--repetitions",type=int,default=3)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--fit-samples",type=int,default=20000)
    a=p.parse_args()
    report=fit_and_compare(json.loads(Path(a.reference_profile).read_text(encoding="utf-8")),
                           json.loads(Path(a.config).read_text(encoding="utf-8")),a.out,
                           a.sample_size,a.repetitions,a.seed,a.fit_samples)
    print(json.dumps({"mean_metrics":report["mean_metrics"],"output":a.out},indent=2))
