"""Explicit validation checks; fail early rather than silently repairing."""
from collections import Counter
import math
from .generator import CLASSES, EDGES

FIELDS = ("influenceScore","like_count","user_created_at","botClassify","reply_count",
"retweet_count","impression_count","tweet_count","tweet_created_at","depth",
"edit_history_count","lang","quote_count","country","prediction_class",
"prediction_label","prediction_probability")
COUNTS = ("like_count","reply_count","retweet_count","impression_count","tweet_count",
          "depth","edit_history_count","quote_count")

def check(condition, message):
    if not condition: raise ValueError(message)

def validate(nodes, edges, truth, accounts, diagnostics, c, edge_roles=None):
    check(len(nodes)==c["n_posts"],"Unexpected post count")
    ids={n["id"]:n for n in nodes}
    check(len(ids)==len(nodes),"Duplicate node IDs")
    check(len({e["id"] for e in edges})==len(edges),"Duplicate edge IDs")
    account_ids={a["account_id"] for a in accounts}
    check(len(accounts)==len(account_ids)==c["n_accounts"],"Account ID uniqueness/count")
    truth_map={t["post_id"]:t for t in truth}
    check(len(truth_map)==len(truth)==len(nodes) and set(ids)==set(truth_map),"Truth coverage")
    check(all(t["account_id"] in account_ids for t in truth),"Invalid account references")
    scenario="graph_model" in c
    if scenario:
        from .graph_model import validate_graph_config
        validate_graph_config(c)
        check(edge_roles is not None,"Scenario edge-role records are required")
        rolemap={r["edge_id"]:r for r in edge_roles}
        check(len(rolemap)==len(edge_roles)==len(edges) and set(rolemap)=={e["id"] for e in edges},
              "Edge role coverage")
        check(sorted(t["event_index"] for t in truth)==list(range(len(nodes))),"Event index coverage")
        account_communities={a["account_id"]:a["community_id"] for a in accounts}
        check(len(set(account_communities.values()))==c["graph_model"]["community_count"],"Community count")
        check(all(t["community_id"]==account_communities[t["account_id"]] for t in truth),"Post-author community mismatch")
        check(len({(e["start_id"],e["end_id"]) for e in edges})==len(edges),"Duplicate directed pair")
        check(sum(r["role"]=="primary" for r in edge_roles)==len(nodes)-c["n_cascades"],"Invalid primary edge count")
    else:
        check(len(edges)==len(nodes)-c["n_cascades"],"Expected forest edge count")
    outgoing=Counter()
    secondary=Counter()
    received=Counter()
    for e in edges:
        s,t=e["start_id"],e["end_id"]
        check(s in ids and t in ids and s!=t,"Invalid edge endpoints")
        check(e["label"] in EDGES,"Invalid edge label")
        received[t,e["label"]]+=1
        same=truth_map[s]["cascade_id"]==truth_map[t]["cascade_id"]
        check(truth_map[s]["elapsed_minutes"]>=truth_map[t]["elapsed_minutes"],"Temporal order")
        if scenario:
            role=rolemap[e["id"]]
            check(role["scope"]==("within_cascade" if same else "cross_cascade"),"Edge scope mismatch")
            check(truth_map[s]["event_index"]>truth_map[t]["event_index"],"Event ordering")
            check(role["role"] in ("primary","secondary"),"Invalid role value")
            if role["role"]=="secondary":
                check(e["label"] in ("QUOTES","REPLIES"),"Invalid secondary relationship type")
                check(c["graph_model"]["secondary_probability"]>0,"Secondary edges disabled")
                check(same or c["graph_model"]["secondary_cross_cascade_probability"]>0,"Cross-cascade edges disabled")
                check(same==False or c["graph_model"]["secondary_cross_cascade_probability"]<1,"Within-cascade secondary edges disabled")
                secondary[s]+=1
                continue
            check(truth_map[s]["primary_parent_id"]==t,"Primary parent truth mismatch")
            if c["graph_model"]["topology"]=="star":
                check(ids[t]["properties"]["depth"]==0,"Star parent is not its root")
        outgoing[s]+=1
        check(same,"Cross-cascade primary relationship")
        check(ids[s]["properties"]["depth"]==ids[t]["properties"]["depth"]+1,"Depth inconsistency")
    roots=[]
    for n in nodes:
        p=n["properties"]
        check(set(p)==set(FIELDS),"Unexpected or missing node field")
        check(n["labels"]==["Tweet"],"Unexpected node labels")
        check(all(type(p[k]) is int and p[k]>=0 for k in COUNTS),"Negative/noninteger count")
        check(p["impression_count"]>=p["like_count"],"Impressions below likes")
        check(p["botClassify"] in [0,1],"Invalid bot classification")
        check(p["prediction_class"] in [0,1,2],"Invalid sentiment class")
        check(p["prediction_label"]==CLASSES[p["prediction_class"]],"Sentiment label mismatch")
        check(0<=p["prediction_probability"]<=1 and 0<=p["influenceScore"]<=1,"Invalid score")
        check(outgoing[n["id"]]==(0 if p["depth"]==0 else 1),"Parent count inconsistent")
        if scenario:
            check(secondary[n["id"]] <= (0 if p["depth"]==0 else 1),"Secondary parent count inconsistent")
            check(bool(truth_map[n["id"]]["primary_parent_id"])==(p["depth"]>0),"Root truth inconsistent")
        if p["depth"]==0: roots.append(truth_map[n["id"]]["cascade_id"])
        for rel,key in zip(EDGES,("retweet_count","quote_count","reply_count")):
            check(p[key]==received[n["id"],rel],"Engagement-edge count mismatch")
    check(len(roots)==len(set(roots))==c["n_cascades"],"Cascade roots inconsistent")
    check(len(diagnostics)==len(nodes) and {d["post_id"] for d in diagnostics}==set(ids),"Rank coverage")
    check(math.isclose(sum(d["pagerank"] for d in diagnostics),1,abs_tol=1e-8),"PageRank sum")
    checks=["unique identifiers","referential integrity","field coverage and domains",
            "truth and account links","within-cascade chronological order",
            "depth and parent consistency","relationship-count consistency","PageRank mass"]
    if scenario:
        checks[4]="strict temporal DAG; within-cascade primary edges"
        checks+=["complete primary/secondary edge roles","post-author community consistency"]
    return {"status":"PASS","nodes":len(nodes),"edges":len(edges),"roots":len(roots),"checks":checks}
