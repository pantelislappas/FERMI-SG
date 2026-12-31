"""Explicit benchmark inputs and labels, derived from verified scenario releases.

The files separate features from supervision, but the complete synthetic graph
also remains available. Users must obey each chronological evaluation protocol.
"""
from collections import Counter
import math
from pathlib import Path
import numpy as np
from .benchmarks import input_graph, descendant_counts

EVENT_FIELDS=("post_id","event_index","elapsed_minutes","account_id","cascade_id")
VIEW_FIELDS={
    "community/features/accounts.csv":("account_id",),
    "community/features/undirected_edges.csv":("account_id_a","account_id_b","interaction_count"),
    "community/labels/communities.csv":("account_id","true_community"),
    "temporal_parent/features/initial_events.csv":EVENT_FIELDS,
    "temporal_parent/features/initial_primary_edges.csv":("start_id","end_id"),
    "temporal_parent/features/test_event_stream.csv":EVENT_FIELDS,
    "temporal_parent/labels/test_primary_parents.csv":("post_id","event_index","true_parent_id","candidate_count","status"),
    "future_reach/features/historical_events.csv":EVENT_FIELDS,
    "future_reach/features/historical_edges.csv":("start_id","end_id","label","role"),
    "future_reach/labels/future_descendants.csv":("post_id","future_primary_descendants")
}

def derive_views(truth,edges,roles,accounts,cutoff_fraction=.7,top_fraction=.1):
    """Pure derivation, with the same task definitions as Update 006."""
    if not (math.isfinite(cutoff_fraction) and 0<cutoff_fraction<1 and math.isfinite(top_fraction) and 0<top_fraction<=1):
        raise ValueError("Invalid benchmark fractions")
    graph=input_graph(truth,edges,roles,accounts)
    events=graph["events"];parent=graph["parent"];n=len(events)
    cutoff=math.floor(cutoff_fraction*n)
    if not 2<=cutoff<n:raise ValueError("Invalid historical cutoff")
    rolemap={r["edge_id"]:r["role"] for r in roles}
    index={t["post_id"]:i for i,t in enumerate(events)}
    counts=Counter()
    for s,t,_ in graph["pairs"]:
        a,b=events[s]["account_id"],events[t]["account_id"]
        if a!=b:counts[tuple(sorted((a,b)))]+=1
    active=sorted({a for pair in counts for a in pair})
    historical=[{k:t[k] for k in EVENT_FIELDS} for t in events[:cutoff]]
    test=[{k:t[k] for k in EVENT_FIELDS} for t in events[cutoff:]]
    histedges=[{"start_id":e["start_id"],"end_id":e["end_id"],"label":e["label"],"role":rolemap[e["id"]]}
               for e in edges if index[e["start_id"]]<cutoff]
    initial=[{"start_id":e["start_id"],"end_id":e["end_id"]} for e in histedges if e["role"]=="primary"]
    labels=[]
    seen=Counter(t["cascade_id"] for t in events[:cutoff])
    for i,t in enumerate(events[cutoff:],cutoff):
        prior=seen[t["cascade_id"]];p=int(parent[i])
        status="root" if p<0 else "forced" if prior==1 else "scored"
        labels.append({"post_id":t["post_id"],"event_index":t["event_index"],
                       "true_parent_id":events[p]["post_id"] if p>=0 else "",
                       "candidate_count":prior,"status":status})
        seen[t["cascade_id"]]+=1
    target=descendant_counts(parent)[:cutoff]-descendant_counts(parent,cutoff)
    tables={
        "community/features/accounts.csv":[{"account_id":a} for a in active],
        "community/features/undirected_edges.csv":[{"account_id_a":a,"account_id_b":b,"interaction_count":v}
                                                    for (a,b),v in sorted(counts.items())],
        "community/labels/communities.csv":[{"account_id":a,"true_community":graph["accounts"][a]} for a in active],
        "temporal_parent/features/initial_events.csv":historical,
        "temporal_parent/features/initial_primary_edges.csv":initial,
        "temporal_parent/features/test_event_stream.csv":test,
        "temporal_parent/labels/test_primary_parents.csv":labels,
        "future_reach/features/historical_events.csv":historical,
        "future_reach/features/historical_edges.csv":histedges,
        "future_reach/labels/future_descendants.csv":[{"post_id":events[i]["post_id"],"future_primary_descendants":int(v)}
                                                     for i,v in enumerate(target)]
    }
    meta={"event_count":n,"cutoff_event_index":cutoff,"cutoff_fraction":cutoff_fraction,
          "top_fraction":top_fraction,"top_k":math.ceil(top_fraction*cutoff),
          "community_eligible_accounts":len(active),
          "community_undirected_pairs":len(counts),
          "initial_events":len(historical),"test_events":len(test),
          "scored_parent_queries":sum(r["status"]=="scored" for r in labels),
          "root_queries":sum(r["status"]=="root" for r in labels),
          "forced_queries":sum(r["status"]=="forced" for r in labels),
          "future_reach_candidates":cutoff,"future_reach_positive":int(np.count_nonzero(target)),
          "scope":"Separated feature/label views, not a blinded evaluation dataset",
          "chronology":"Only use prefix and already-revealed test events/labels; no future rows or full-graph enrichment."}
    return meta,tables
