"""Compile aggregate reference statistics; no source rows are exported."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fermi_sg.reference_profile import profile_reference

def csvfile(path,rows,fields):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def export_report(report,out):
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError("Output directory is not empty")
    out.mkdir(parents=True,exist_ok=True)
    (out/"reference_profile.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    fields=["population","group","feature","n","valid","missing","invalid","zero_fraction","mean",
            "std_population","log1p_mean","log1p_std_population","p05","p25","p50","p75","p95","p99"]
    rows=[]; rates=[]
    for src,profiles in [("account_row_weighted",report["account_reference"]["row_weighted"]),
                         ("account_singleton",report["account_reference"]["singleton_sensitivity"]),
                         ("post_row_weighted",report["post_reference"]["row_weighted"])]:
        for group,data in profiles.items():
            for feature,item in data["numeric"].items():
                row={k:v for k,v in item.items() if k in fields}
                rows.append({"population":src,"group":group,"feature":feature,**row,**item.get("quantiles",{})})
            for feature,item in data["binary"].items():
                rates.append({"population":src,"group":group,"feature":feature,**item})
    csvfile(out/"numeric_summary.csv",rows,fields)
    csvfile(out/"binary_summary.csv",rates,["population","group","feature","n","valid","missing","invalid","positive_fraction"])
    graph_fields=["sample","notebook","cell_index","also_seen_count","nodes","unique_node_ids","edges","valid_edges",
                  "dangling_edges","self_loops","parallel_or_duplicate_directed_pairs","weak_components","largest_component",
                  "isolates","max_in_degree","max_out_degree","directed_simple_density","directed_acyclic","underlying_simple_tree",
                  "nodes_with_sentiment_label_field","relationship_counts"]
    graphs=[]
    for g in report["graph_reference"]["graphs"]:
        row={k:g[k] for k in graph_fields if k in g and k!="relationship_counts"}
        row.update(notebook=g["source"]["notebook"],cell_index=g["source"]["cell_index"],
                   also_seen_count=len(g["also_seen_in"]),relationship_counts=json.dumps(g["relationship_counts"],sort_keys=True))
        graphs.append(row)
    csvfile(out/"graph_summary.csv",graphs,graph_fields)
    graph_profile=report["graph_reference"]["graphs"]
    accounts=report["account_reference"]["singleton_sensitivity"]
    fig,ax=plt.subplots(2,2,figsize=(10,6))
    for a,feature in zip(ax.flat,("followers_count","following_count","average_posts_per_day","account_age_days")):
        upper=1.0
        for i,(group,col) in enumerate([("human","#3A789C"),("bot","#D88B52")]):
            q=accounts[group]["numeric"][feature].get("quantiles")
            if q:
                upper=max(upper,q["p95"])
                a.plot([q["p05"],q["p95"]],[i,i],color=col,lw=2)
                a.plot([q["p25"],q["p75"]],[i,i],color=col,lw=8,alpha=.6)
                a.scatter([q["p50"]],[i],c=col,edgecolor="white",s=65,zorder=3)
        a.set_yticks([0,1],["Human-labelled","Bot-labelled"])
        a.set_title(feature.replace("_"," ").title())
        if feature!="account_age_days":a.set_xscale("symlog",linthresh=1)
        a.set_xlim(0,upper*1.18);a.set_ylim(-.45,1.45)
        a.grid(axis="x",alpha=.2);a.set_xlabel("Source units" if feature=="account_age_days" else "Source units (symlog)")
    fig.suptitle("Reference account distribution: singleton identifiers only\n5th–95th percentiles; thick bar = IQR; dot = median")
    fig.tight_layout();fig.savefig(out/"account_quantiles.png",dpi=180);plt.close(fig)
    if graph_profile:
        fig,ax=plt.subplots(figsize=(8,4))
        ax.bar([g["sample"] for g in graph_profile],[g["nodes"] for g in graph_profile],color="#3A789C")
        ax.set(ylabel="Nodes",title="Saved development graph sizes (not representative)")
        fig.tight_layout();fig.savefig(out/"graph_sizes.png",dpi=180);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir",required=True,help="Extracted FERMI reference folder (search recursively)")
    p.add_argument("--out",default="reference_profile")
    args=p.parse_args()
    report=profile_reference(args.source_dir)
    export_report(report,args.out)
    a=report["account_reference"];g=report["graph_reference"]
    print(json.dumps({"account_rows":a["total_rows"],"post_rows":report["post_reference"]["total_rows"],
                      "repeated_account_id_groups":a["id_quality"]["repeated_identifier_groups"],
                      "conflicting_account_label_groups":a["id_quality"]["conflicting_valid_label_groups"],
                      "unique_graph_examples":g["unique_observed_examples"],"output":args.out},indent=2))
