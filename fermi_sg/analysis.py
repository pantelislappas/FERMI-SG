"""Descriptive statistics and figures; all derived from generated records."""
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix

def summarize(nodes, edges, truth, accounts):
    a={r["account_id"]:r for r in accounts}
    ps=[n["properties"] for n in nodes]
    actual_bot=[a[t["account_id"]]["true_bot"] for t in truth]
    pred_bot=[1-p["botClassify"] for p in ps]
    actual_sent=[t["true_sentiment_class"] for t in truth]
    pred_sent=[p["prediction_class"] for p in ps]
    desc={}
    for key in ["like_count","retweet_count","reply_count","quote_count","impression_count","depth","influenceScore"]:
        x=np.array([p[key] for p in ps])
        desc[key]={"min":float(x.min()),"median":float(np.median(x)),"mean":float(x.mean()),
                   "max":float(x.max()),"missing":0}
    return {"dataset_type":"synthetic","posts":len(nodes),"edges":len(edges),
            "accounts_in_population":len(accounts),"accounts_observed":len(set(t["account_id"] for t in truth)),
            "relationship_counts":dict(Counter(e["label"] for e in edges)),
            "language_counts":dict(Counter(p["lang"] for p in ps)),
            "sentiment_prediction_counts":dict(Counter(p["prediction_label"] for p in ps)),
            "simulated_graph_bot_agreement":float(accuracy_score(actual_bot,pred_bot)),
            "simulated_sentiment_agreement":float(accuracy_score(actual_sent,pred_sent)),
            "sentiment_confusion_order":[0,1,2],
            "sentiment_confusion":confusion_matrix(actual_sent,pred_sent,labels=[0,1,2]).tolist(),
            "descriptive_statistics":desc}

def figures(out,nodes,edges,stats):
    out.mkdir(exist_ok=True,parents=True)
    ps=[n["properties"] for n in nodes]
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    labels=list(stats["relationship_counts"])
    ax[0].bar(labels,[stats["relationship_counts"][k] for k in labels],color="#397f9a")
    ax[0].set_ylabel("Observed edges"); ax[0].set_title("Relationship composition")
    ax[0].tick_params(axis="x",rotation=20)
    depth=Counter(p["depth"] for p in ps)
    ax[1].bar(sorted(depth),[depth[d] for d in sorted(depth)],color="#558d75")
    ax[1].set(xlabel="Depth from seed",ylabel="Posts",title="Cascade depth")
    fig.suptitle("Synthetic graph structure"); fig.tight_layout()
    fig.savefig(out/"network_structure.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    cols=["like_count","retweet_count","quote_count","reply_count"]
    ax[0].boxplot([np.log1p([p[k] for p in ps]) for k in cols],tick_labels=["Likes","Retweets","Quotes","Replies"])
    ax[0].set_ylabel("ln(1 + count)"); ax[0].set_title("Engagement")
    ax[1].scatter([p["influenceScore"] for p in ps],np.log1p([p["impression_count"] for p in ps]),s=10,alpha=.5)
    ax[1].set(xlabel="Likes-adjusted normalised PageRank",ylabel="ln(1 + impressions)",title="Influence and visibility")
    fig.suptitle("Synthetic engagement (descriptive, not causal)"); fig.tight_layout()
    fig.savefig(out/"engagement.png",dpi=180); plt.close(fig)
