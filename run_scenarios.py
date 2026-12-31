"""Generate and validate the four matched pilot graph scenarios."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run import run
from validate_release import verify

SCENARIOS=("star","branching","branching_dag","community_dag")
def compare(out,account_model=None,make_figures=True):
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError("Output directory is not empty")
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    for name in SCENARIOS:
        c=json.loads((Path(__file__).parent/"config/scenarios"/f"{name}.json").read_text())
        folder=out/name
        run(c,folder,make_figures,account_model=account_model)
        result=verify(folder)
        m=json.loads((folder/"graph_metrics.json").read_text())
        records.append({"scenario":name,"posts":m["posts"],"edges":m["edges"],"primary_edges":m["primary_edges"],
                        "secondary_edges":m["secondary_edges"],"cross_cascade_edges":m["cross_cascade_edges"],
                        "post_weak_components":m["post_weak_components"],"maximum_primary_depth":m["maximum_primary_depth"],
                        "root_in_degree_share":m["root_in_degree_share"],"within_community_edge_fraction":m["within_community_edge_fraction"],
                        "observed_accounts":m["account_projection"]["observed_accounts"],"typed_account_pairs":m["account_projection"]["typed_pairs"],
                        "files_verified":result["files_verified"],"validation":result["status"]})
    (out/"scenario_comparison.json").write_text(json.dumps(records,indent=2)+"\n",encoding="utf-8")
    with (out/"scenario_comparison.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    fig,ax=plt.subplots(2,2,figsize=(10,6))
    for a,key,title in zip(ax.flat,("maximum_primary_depth","secondary_edges","root_in_degree_share","within_community_edge_fraction"),
                            ("Primary depth","Additional references","Root incoming-edge share","Within-community edge fraction")):
        bars=a.bar(range(4),[r[key] for r in records],color=["#527F9D","#74A2B6","#D99B43","#279784"])
        a.set_xticks(range(4),["Star","Branching","Branching DAG","Community DAG"],rotation=18,ha="right")
        a.set_title(title);a.bar_label(bars,fmt=lambda x:f"{x:.3g}",padding=2,fontsize=8)
        a.set_ylim(0,1.18*max(1e-8,max(r[key] for r in records)));a.grid(axis="y",alpha=.2);a.set_axisbelow(True)
    fig.suptitle("Controlled synthetic graph scenarios: same population, cascade sizes and event times")
    fig.tight_layout();fig.savefig(out/"scenario_comparison.png",dpi=180);plt.close(fig)
    return records

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",default="graph_scenarios")
    p.add_argument("--account-model");p.add_argument("--no-figures",action="store_true")
    args=p.parse_args()
    model=json.loads(Path(args.account_model).read_text(encoding="utf-8")) if args.account_model else None
    print(json.dumps(compare(args.out,model,not args.no_figures),indent=2))
