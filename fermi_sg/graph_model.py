"""Experimental graph scenarios: temporal cascade backbone and typed extra references.

Post edges are referencing-post -> referenced-post. Secondary synthetic references
are generic graph interactions, not a reconstruction of X API semantics.
"""
from collections import Counter, defaultdict
import math
import numpy as np
from .generator import CLASSES, EDGES

ROLE_FIELDS=("edge_id","role","scope")
PROJECTION_FIELDS=("start_account_id","end_account_id","label","interaction_count")
CASCADE_FIELDS=("cascade_id","root_id","posts","primary_edges","secondary_edges",
                "cross_cascade_edges","maximum_depth","duration_minutes")

def require(condition,message):
    if not condition:raise ValueError(message)

def validate_graph_config(c):
    g=c["graph_model"]
    require(g["topology"] in ("star","branching","community"),"Unknown topology")
    require(g["cascade_size_mode"] in ("balanced","dirichlet"),"Unknown cascade size mode")
    require(math.isfinite(g["size_concentration"]) and g["size_concentration"]>0,
            "Invalid size concentration")
    require(type(g["community_count"]) is int and 1<=g["community_count"]<=c["n_accounts"],
            "Invalid number of communities")
    require(math.isfinite(g["community_affinity"]) and g["community_affinity"]>=1,
            "Community affinity must be >=1")
    for key in ("secondary_probability","secondary_cross_cascade_probability"):
        require(math.isfinite(g[key]) and 0<=g[key]<=1,f"Invalid {key}")
    require(isinstance(g["name"],str) and bool(g["name"].strip()),"Graph scenario needs a name")

def cascade_schedule(n,k,g,rng):
    if g["cascade_size_mode"]=="balanced":
        sizes=np.array([n//k+(i<n%k) for i in range(k)])
    else:
        shares=rng.dirichlet(np.full(k,g["size_concentration"]))
        sizes=1+rng.multinomial(n-k,shares)
    event_cascades=np.repeat(np.arange(k),sizes)
    rng.shuffle(event_cascades)
    return event_cascades

def pick_parent(candidates,i,child_counts,communities,author_community,c,g,rng):
    cand=np.asarray(candidates,dtype=int)
    logw=c["attachment_exponent"]*np.log1p(child_counts[cand])-(i-cand)/c["recency_scale_posts"]
    if g["topology"]=="community":
        logw+=math.log(g["community_affinity"])*(communities[cand]==author_community)
    w=np.exp(logw-logw.max());return int(rng.choice(cand,p=w/w.sum()))

def generate_scenario(c,rng,accounts):
    validate_graph_config(c);g=c["graph_model"];n=c["n_posts"];k=c["n_cascades"]
    # Independent streams keep account assignment, cascade sizes, labels and clock
    # matched across scenarios with equal configs and seed.
    seeds=np.random.SeedSequence(rng.integers(0,2**32,size=8,dtype=np.uint32)).spawn(8)
    schedule_rng,author_rng,time_rng,parent_rng,secondary_rng,label_rng,meta_rng,engage_rng=[np.random.default_rng(s) for s in seeds]
    schedule=cascade_schedule(n,k,g,schedule_rng)
    acommunity=np.empty(len(accounts),dtype=int);order=author_rng.permutation(len(accounts))
    acommunity[order]=np.arange(len(accounts))%g["community_count"]
    for i,a in enumerate(accounts):a["community_id"]=f"m{acommunity[i]:04d}"
    aw=np.array([a["average_posts_per_day"]**.35 for a in accounts],dtype=float)
    aw=aw/aw.sum() if aw.sum()>0 else np.full(len(accounts),1/len(accounts))
    authors=author_rng.choice(len(accounts),size=n,p=aw)
    communities=acommunity[authors]
    times=np.cumsum(np.r_[0.,time_rng.exponential(10,size=n-1)])
    primary_children=np.zeros(n,dtype=int);received=np.zeros(n,dtype=int)
    history=[[] for _ in range(k)]
    nodes=[];edges=[];truth=[];roles=[]
    types=[c["interaction_probabilities"][e] for e in EDGES]
    def add_edge(i,parent,label,role):
        eid=f"e{len(edges):06d}"
        edges.append({"id":eid,"label":label,"start_id":f"p{i:06d}","end_id":f"p{parent:06d}"})
        roles.append({"edge_id":eid,"role":role,
                      "scope":"within_cascade" if schedule[i]==schedule[parent] else "cross_cascade"})
        received[parent]+=1
    for i,ci in enumerate(schedule):
        ci=int(ci);prior=history[ci];a=accounts[int(authors[i])];depth=0;parent=None
        if prior:
            parent=prior[0] if g["topology"]=="star" else pick_parent(prior,i,primary_children,communities,communities[i],c,g,parent_rng)
            depth=nodes[parent]["properties"]["depth"]+1
            label=str(label_rng.choice(EDGES,p=types));add_edge(i,parent,label,"primary")
            primary_children[parent]+=1
            if secondary_rng.random()<g["secondary_probability"]:
                cross=secondary_rng.random()<g["secondary_cross_cascade_probability"]
                candidates=[j for j in range(i) if schedule[j]!=ci] if cross else [j for j in prior if j!=parent]
                # If requested scope is unavailable, skip rather than silently substitute.
                if candidates:
                    other=pick_parent(candidates,i,primary_children,communities,communities[i],c,g,secondary_rng)
                    # Additional generic post references, not extra native retweets.
                    rel=str(secondary_rng.choice(("QUOTES","REPLIES")))
                    add_edge(i,other,rel,"secondary")
        sentiment=int(meta_rng.choice(3,p=c["sentiment_probabilities"]))
        props={"influenceScore":None,"like_count":0,"user_created_at":a["user_created_at"],"botClassify":None,
               "reply_count":0,"retweet_count":0,"impression_count":0,"tweet_count":a["tweet_count"],
               "tweet_created_at":str(c["year"]),"depth":depth,"edit_history_count":1+int(meta_rng.random()<.04),
               "lang":str(meta_rng.choice(("en","es","fr","de","other"),p=[.88,.04,.03,.03,.02])),
               "quote_count":0,"country":str(meta_rng.choice(("","GB","US","FR","DE","ES","GR","ZA"),
                                                           p=[.55,.10,.12,.06,.05,.05,.04,.03])),
               "prediction_class":None,"prediction_label":None,"prediction_probability":None}
        pid=f"p{i:06d}";nodes.append({"id":pid,"labels":["Tweet"],"properties":props})
        truth.append({"post_id":pid,"account_id":a["account_id"],"cascade_id":f"c{ci:04d}",
                      "elapsed_minutes":round(float(times[i]),6),"true_sentiment_class":sentiment,
                      "true_sentiment_label":CLASSES[sentiment],"event_index":i,"community_id":a["community_id"],
                      "primary_parent_id":"" if parent is None else f"p{parent:06d}"})
        prior.append(i)
    byid={p["id"]:p["properties"] for p in nodes}
    keys=dict(RETWEETS="retweet_count",QUOTES="quote_count",REPLIES="reply_count")
    for e in edges:byid[e["end_id"]][keys[e["label"]]]+=1
    for i,node in enumerate(nodes):
        p=node["properties"];pop=float(engage_rng.lognormal(1.7+.28*np.log1p(received[i]),1.2))
        likes=int(engage_rng.poisson(pop));p["like_count"]=likes
        p["impression_count"]=likes+int(received[i])+int(engage_rng.poisson(25*pop))
    return nodes,edges,truth,roles

def account_projection(edges,truth):
    mapping={t["post_id"]:t["account_id"] for t in truth}
    counts=Counter((mapping[e["start_id"]],mapping[e["end_id"]],e["label"]) for e in edges)
    return [{"start_account_id":a,"end_account_id":b,"label":lab,"interaction_count":n}
            for (a,b,lab),n in sorted(counts.items())]

def components(ids,pairs):
    parent={v:v for v in ids}
    def find(v):
        while parent[v]!=v:
            parent[v]=parent[parent[v]];v=parent[v]
        return v
    for a,b in pairs:
        ra,rb=find(a),find(b)
        if ra!=rb:parent[rb]=ra
    return len({find(v) for v in parent})

def scenario_analysis(c,nodes,edges,truth,roles,accounts):
    tm={t["post_id"]:t for t in truth};pm={n["id"]:n["properties"] for n in nodes}
    rm={r["edge_id"]:r for r in roles};groups=defaultdict(list)
    for t in truth:groups[t["cascade_id"]].append(t)
    ec=defaultdict(Counter)
    for e in edges:
        r=rm[e["id"]];ci=tm[e["start_id"]]["cascade_id"];ec[ci][r["role"]]+=1
        if r["scope"]=="cross_cascade":ec[ci]["cross"]+=1
    rows=[]
    for cid,ts in sorted(groups.items()):
        root=next(t for t in ts if not t["primary_parent_id"])
        rows.append({"cascade_id":cid,"root_id":root["post_id"],"posts":len(ts),
                     "primary_edges":ec[cid]["primary"],"secondary_edges":ec[cid]["secondary"],
                     "cross_cascade_edges":ec[cid]["cross"],"maximum_depth":max(pm[t["post_id"]]["depth"] for t in ts),
                     "duration_minutes":round(max(t["elapsed_minutes"] for t in ts)-root["elapsed_minutes"],6)})
    pairs=[(e["start_id"],e["end_id"]) for e in edges];indegree=Counter(b for a,b in pairs)
    projection=account_projection(edges,truth);observed={t["account_id"] for t in truth}
    within=sum(tm[a]["community_id"]==tm[b]["community_id"] for a,b in pairs)
    rootposts={r["root_id"] for r in rows};sizes=[r["posts"] for r in rows]
    metrics={"scenario":c["graph_model"]["name"],"posts":len(nodes),"edges":len(edges),
             "roots":len(rows),"primary_edges":sum(r["role"]=="primary" for r in roles),
             "secondary_edges":sum(r["role"]=="secondary" for r in roles),
             "cross_cascade_edges":sum(r["scope"]=="cross_cascade" for r in roles),
             "post_weak_components":components(tm,pairs),"maximum_primary_depth":max(p["depth"] for p in pm.values()),
             "max_in_degree":max(indegree.values(),default=0),
             "root_in_degree_share":sum(indegree[p] for p in rootposts)/len(edges) if edges else 0.,
             "within_community_edge_fraction":within/len(edges) if edges else 0.,
             "min_cascade_size":min(sizes),"max_cascade_size":max(sizes),
             "median_cascade_size":float(np.median(sizes)),
             "directed_density":len(edges)/(len(nodes)*(len(nodes)-1)) if len(nodes)>1 else 0.,
             "account_projection":{"observed_accounts":len(observed),"typed_pairs":len(projection),
                    "total_interaction_count":sum(p["interaction_count"] for p in projection),
                    "self_interaction_count":sum(p["interaction_count"] for p in projection if p["start_account_id"]==p["end_account_id"]),
                    "weak_components":components(observed,[(p["start_account_id"],p["end_account_id"]) for p in projection])}}
    return metrics,rows,projection
