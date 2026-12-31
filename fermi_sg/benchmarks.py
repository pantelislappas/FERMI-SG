"""Reproducible, leakage-aware baseline tasks for scenario releases.

Community detection is retrospective; the two prediction tasks use the
event index, not full-graph enrichment features. No external graph package.
"""
from collections import Counter, defaultdict
import math
import warnings
import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, ndcg_score
from threadpoolctl import threadpool_limits

def input_graph(truth, edges, roles, accounts):
    """Build event-indexed arrays from a verified scenario release."""
    ordered=sorted(truth,key=lambda t:int(t["event_index"]))
    n=len(ordered)
    if [int(t["event_index"]) for t in ordered]!=list(range(n)):
        raise ValueError("Invalid event-index sequence")
    ix={t["post_id"]:i for i,t in enumerate(ordered)}
    parent=np.array([ix[t["primary_parent_id"]] if t["primary_parent_id"] else -1 for t in ordered],dtype=int)
    if np.any(parent>=np.arange(n)):
        raise ValueError("Primary parent must precede its source")
    rolemap={r["edge_id"]:r["role"] for r in roles}
    pairs=[(ix[e["start_id"]],ix[e["end_id"]],rolemap[e["id"]]) for e in edges]
    if any(s<=t for s,t,_ in pairs):
        raise ValueError("Nonchronological edge")
    return {"events":ordered,"parent":parent,"pairs":pairs,
            "accounts":{a["account_id"]:a["community_id"] for a in accounts}}

def metric(task,method,name,value,n):
    value=None if value is None else float(value)
    if value is not None and not math.isfinite(value):
        raise ValueError("Non-finite metric")
    return {"task":task,"method":method,"metric":name,"value":value,"n":int(n)}

def community_detection(graph, k, seed):
    """Cluster the weighted undirected, non-isolated account projection."""
    events=graph["events"]
    observed=sorted({t["account_id"] for t in events})
    ix={a:i for i,a in enumerate(observed)}
    counts=Counter()
    for s,t,_ in graph["pairs"]:
        a,b=ix[events[s]["account_id"]],ix[events[t]["account_id"]]
        if a!=b:
            counts[a,b]+=1
            counts[b,a]+=1
    rows=[a for a,b in counts];cols=[b for a,b in counts]
    matrix=sparse.csr_matrix((list(counts.values()),(rows,cols)),shape=(len(observed),len(observed)),dtype=float)
    active=np.flatnonzero(np.asarray(matrix.sum(axis=1)).ravel()>0)
    active_ids=[observed[i] for i in active]
    n=len(active_ids)
    if n<=k:
        raise ValueError("Community benchmark requires more non-isolated accounts than clusters")
    weighted=matrix[active][:,active].tocsr()
    unweighted=weighted.copy()
    unweighted.data[:]=1.
    labels=[graph["accounts"][a] for a in active_ids]
    rng=np.random.default_rng(seed)
    pred={"random_balanced":rng.permutation(np.arange(n)%k)}
    for name,m in (("spectral_unweighted",unweighted),("spectral_weighted",weighted)):
        # Disconnection is an input property, not an algorithm failure. Report
        # component count explicitly; allow clustering without hiding other errors.
        with warnings.catch_warnings(),threadpool_limits(limits=1):
            warnings.filterwarnings("ignore",message="Graph is not fully connected, spectral embedding may not work as expected.",category=UserWarning)
            pred[name]=SpectralClustering(n_clusters=k,affinity="precomputed",random_state=seed,
                    n_init=10,eigen_solver="arpack",assign_labels="kmeans").fit_predict(m)
    result=[]
    for name,y in pred.items():
        result.extend([metric("community_detection",name,"adjusted_rand_index",adjusted_rand_score(labels,y),n),
                       metric("community_detection",name,"normalized_mutual_information",normalized_mutual_info_score(labels,y),n)])
    active_ix={a:i for i,a in enumerate(active_ids)}
    predictions=[{"account_id":a,"true_community":graph["accounts"][a],
                  "eligible":int(a in active_ix),**{m:int(y[active_ix[a]]) if a in active_ix else "" for m,y in pred.items()}}
                 for a in observed]
    meta={"observed_accounts":len(observed),"eligible_accounts":n,"excluded_isolated_accounts":len(observed)-n,
          "coverage":n/len(observed),"known_cluster_count":k,
          "active_weak_components":int(sparse.csgraph.connected_components(weighted,directed=False,return_labels=False)),
          "scope":"retrospective; all post edges; undirected weighted account projection, self-interactions removed"}
    return meta,result,predictions

def tied_rank_metrics(scores, target, k=5):
    """Expected MRR and hit rates under uniform tie-breaking (exact)."""
    scores=np.asarray(scores)
    value=scores[target]
    above=int(np.count_nonzero(scores>value))
    tied=int(np.count_nonzero(scores==value))
    ranks=np.arange(above+1,above+tied+1,dtype=float)
    return {"mrr":float(np.mean(1/ranks)),
            "hits_at_1":float(np.mean(ranks<=1)),
            f"hits_at_{k}":float(np.mean(ranks<=k)),
            "rank_min":above+1,"rank_max":above+tied}

def parent_prediction(graph, config, cutoff):
    """Rank the primary parent from older posts in the known cascade.

    Test begins at cutoff. Each event's true edge is revealed only after all
    of its methods are scored. Roots and forced one-candidate queries are
    tracked but excluded from the primary evaluation.
    """
    events=graph["events"];parent=graph["parent"];g=config["graph_model"]
    histories=defaultdict(list);children=np.zeros(len(events),dtype=int)
    communities=[t["community_id"] for t in events]
    methods=("uniform","most_recent","historical_children","cascade_root","attachment_rule","generator_oracle")
    scores_by=defaultdict(list)
    queries=[];ranks=[]
    excluded_root=excluded_single=0
    for i,t in enumerate(events):
        prior=histories[t["cascade_id"]]
        p=int(parent[i])
        if i>=cutoff:
            if p<0:
                excluded_root+=1
                status="root"
            elif len(prior)==1:
                excluded_single+=1
                status="forced"
            else:
                status="scored"
            queries.append({"event_index":i,"post_id":t["post_id"],"cascade_id":t["cascade_id"],
                            "true_parent_id":events[p]["post_id"] if p>=0 else "",
                            "candidate_count":len(prior),"status":status})
            if status=="scored":
                cand=np.asarray(prior,dtype=int)
                target=int(np.flatnonzero(cand==p)[0])
                # Log-weight of the actual preferential attachment and recency rule.
                # This uses known simulation parameters, not estimated weights.
                w=config["attachment_exponent"]*np.log1p(children[cand])-(i-cand)/config["recency_scale_posts"]
                root=(cand==prior[0]).astype(float)
                oracle= root if g["topology"]=="star" else w.copy()
                if g["topology"]=="community":
                    oracle+=math.log(g["community_affinity"])*np.array([communities[j]==communities[i] for j in cand])
                methods_scores=(np.zeros(len(cand)),cand,children[cand],root,w,oracle)
                for name,sc in zip(methods,methods_scores):
                    r=tied_rank_metrics(sc,target)
                    scores_by[name].append(r)
                    ranks.append({"event_index":i,"post_id":t["post_id"],"method":name,**r})
        if p>=0:
            if p not in prior:
                raise ValueError("Parent not in chronological cascade candidate set")
            children[p]+=1
        prior.append(i)
    result=[]
    n=sum(q["status"]=="scored" for q in queries)
    for name in methods:
        for m in ("mrr","hits_at_1","hits_at_5"):
            vals=[r[m] for r in scores_by[name]]
            result.append(metric("temporal_parent_prediction",name,m,np.mean(vals) if vals else None,n))
    meta={"warmup_events":cutoff,"test_events":len(events)-cutoff,"roots_excluded":excluded_root,
          "forced_queries_excluded":excluded_single,"scored_queries":n,
          "coverage_of_test_events":n/(len(events)-cutoff),
          "mean_candidates_scored":float(np.mean([q["candidate_count"] for q in queries if q["status"]=="scored"])) if n else None,
          "scope":"online chronological primary-parent ranking; known source cascade; all earlier same-cascade posts; no sampled negatives"}
    return meta,result,queries,ranks

def descendant_counts(parent, cutoff=None):
    """Count strict primary descendants, optionally in a historical prefix."""
    size=len(parent) if cutoff is None else cutoff
    counts=np.zeros(size,dtype=int)
    for i in range(size-1,-1,-1):
        p=int(parent[i])
        if p>=0:
            counts[p]+=1+counts[i]
    return counts

def prefix_pagerank(pairs,n,damping=.85,tolerance=1e-12):
    """PageRank on observed posts and edges with source strictly in prefix."""
    within=[(s,t) for s,t,_ in pairs if s<n]
    src=np.array([s for s,t in within],dtype=int);dst=np.array([t for s,t in within],dtype=int)
    deg=np.bincount(src,minlength=n)
    rank=np.full(n,1/n)
    for _ in range(1000):
        incoming=np.bincount(dst,weights=rank[src]/deg[src],minlength=n)
        nxt=(1-damping)/n+damping*(incoming+rank[deg==0].sum()/n)
        error=float(np.abs(nxt-rank).sum());rank=nxt
        if error<tolerance:return rank
    raise RuntimeError("Historical PageRank failed to converge")

def future_reach(graph, cutoff, top_fraction):
    """Rank historical posts using only the prefix; label future descendants."""
    parent=graph["parent"];events=graph["events"]
    historical=descendant_counts(parent,cutoff)
    target=descendant_counts(parent)[:cutoff]-historical
    children=np.bincount(parent[:cutoff][parent[:cutoff]>=0],minlength=cutoff)
    # No released likes, final PageRank, or other full-graph features are inputs.
    methods={"uniform":np.zeros(cutoff),
             "historical_primary_children":children,
             "historical_primary_descendants":historical,
             "historical_pagerank":prefix_pagerank(graph["pairs"],cutoff),
             "most_recent":np.arange(cutoff)}
    k=max(1,math.ceil(top_fraction*cutoff))
    result=[]
    for name,scores in methods.items():
        val=(float(spearmanr(target,scores).statistic) if np.ptp(target)>0 and np.ptp(scores)>0 else None)
        ndcg=float(ndcg_score(target.reshape(1,-1),np.asarray(scores).reshape(1,-1),k=k,ignore_ties=False)) if np.any(target>0) and cutoff>1 else None
        result.extend([metric("future_primary_reach",name,"spearman_rho",val,cutoff),
                       metric("future_primary_reach",name,"ndcg_at_k",ndcg,cutoff)])
    meta={"historical_posts":cutoff,"future_posts":len(events)-cutoff,"top_k":k,
          "top_fraction":top_fraction,"posts_with_positive_future_reach":int(np.count_nonzero(target)),
          "max_future_primary_descendants":int(target.max()),
          "scope":"fixed chronological cutoff; target counts strictly future primary descendants, not causal influence"}
    records=[{"post_id":events[i]["post_id"],"event_index":i,"future_primary_descendants":int(target[i]),
              **{name:float(scores[i]) for name,scores in methods.items()}} for i in range(cutoff)]
    return meta,result,records
