"""Aggregate-only characterisation of authorised FERMI reference material.

No notebooks are executed. No raw text, identifiers, per-record features,
locations, handles or record samples are written to generated reports.
Reference profiles are descriptive, not calibrated simulation parameters.
"""
from collections import Counter, defaultdict, deque
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

MISSING = {"", "unknown", "none", "null", "nan", "n/a", "na"}
QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
ACCOUNT_NUM = {"followers_count":"followers_count", "following_count":"friends_count",
               "average_posts_per_day":"average_tweets_per_day", "account_age_days":"account_age_days"}
ACCOUNT_PRESENCE = {"description_present":"description", "language_present":"lang",
                    "location_present":"location"}
POST_NUM = {"retweet_count":"Retweet Count", "mention_count":"Mention Count",
            "follower_count":"Follower Count"}
ACCOUNT_FILE = "twitter_human_bots_dataset.csv"
POST_FILE = "bot_detection_data.csv"
NOTEBOOK_FILES = (
    "extract graph-neo4j-development-mastodon.ipynb", "extract graph-neo4j-development.ipynb",
    "extract graph-neo4j-weighted pagerank.ipynb", "extract graph.ipynb",
    "pagerank_query.ipynb", "pagerank_query-mastodon.ipynb",
)

def missing(value):
    return value is None or str(value).strip().lower() in MISSING

def binary(value):
    if missing(value): return None
    s=str(value).strip().lower()
    if s in ("true", "1"): return 1
    if s in ("false", "0"): return 0
    return None

def nonnegative_number(value):
    if missing(value): return None, "missing"
    try: x=float(value)
    except (ValueError,TypeError): return None, "invalid"
    if not math.isfinite(x) or x<0: return None, "invalid"
    return x,"valid"

def numeric_summary(rows, field):
    values=[]; counts=Counter()
    for r in rows:
        number,status=nonnegative_number(r.get(field))
        counts[status]+=1
        if status=="valid": values.append(number)
    result={"n":len(rows),"valid":len(values),"missing":counts["missing"],"invalid":counts["invalid"]}
    if len(values)>=20:
        a=np.array(values,dtype=float); z=np.log1p(a)
        result.update(zero_fraction=float(np.mean(a==0)),
                      mean=float(np.mean(a)), std_population=float(np.std(a)),
                      log1p_mean=float(np.mean(z)), log1p_std_population=float(np.std(z)),
                      quantiles={f"p{int(q*100):02d}":float(v) for q,v in zip(QUANTILES,np.quantile(a,QUANTILES))})
    else:
        result["suppressed_reason"]="Fewer than 20 valid values; detailed distribution omitted"
    return result

def rate_summary(rows, field, presence=False):
    if presence:
        # Missing text/language/location represents absence of information.
        valid=len(rows); positives=sum(not missing(r.get(field)) for r in rows)
        missing_count=0; invalid=0
    else:
        vals=[binary(r.get(field)) for r in rows]
        valid=sum(v is not None for v in vals); positives=sum(v==1 for v in vals)
        missing_count=sum(missing(r.get(field)) for r in rows)
        invalid=len(rows)-valid-missing_count
    return {"n":len(rows),"valid":valid,"missing":missing_count,"invalid":invalid,
            "positive_fraction":positives/valid if valid>=20 else None}

def correlations(rows, mapping):
    keys=list(mapping)
    complete=[]
    for row in rows:
        vals=[nonnegative_number(row.get(mapping[k]))[0] for k in keys]
        if all(v is not None for v in vals): complete.append(vals)
    result={"features":keys,"complete_cases":len(complete),"transform":"log1p"}
    if len(complete)>=20:
        a=np.log1p(np.asarray(complete,dtype=float))
        corr=[]
        for i in range(len(keys)):
            line=[]
            for j in range(len(keys)):
                if np.std(a[:,i])==0 or np.std(a[:,j])==0: line.append(None)
                else: line.append(float(np.clip(np.corrcoef(a[:,i],a[:,j])[0,1],-1,1)))
            corr.append(line)
        result["pearson_matrix"]=corr
    else: result["pearson_matrix"]=None
    return result

def id_quality(rows,id_field,label_field,labels):
    by_id=defaultdict(list); missing_ids=0
    for row in rows:
        value=row.get(id_field)
        if missing(value): missing_ids+=1
        else: by_id[str(value).strip()].append(str(row.get(label_field,"")).strip().lower())
    uniq={k for k,v in by_id.items() if len(v)==1}
    repeated=[v for v in by_id.values() if len(v)>1]
    result={"nonmissing_identifiers":len(by_id),"missing_identifier_rows":missing_ids,
            "repeated_identifier_groups":len(repeated),
            "rows_in_repeated_groups":sum(map(len,repeated)),
            "duplicate_surplus":sum(len(v)-1 for v in repeated),
            "conflicting_valid_label_groups":sum(len(set(v)&set(labels))>1 for v in repeated)}
    return result,[row for row in rows if str(row.get(id_field,"")).strip() in uniq]

def group_profile(rows,label_field,labels,numeric,presence=(),boolean=()):
    recognized=[r for r in rows if str(r.get(label_field,"")).strip().lower() in labels]
    groups={"all_labeled":recognized}
    groups.update({label:[r for r in recognized if str(r.get(label_field,"")).strip().lower()==label]
                   for label in labels})
    report={}
    for group,rr in groups.items():
        report[group]={"rows":len(rr),
                       "numeric":{k:numeric_summary(rr,v) for k,v in numeric.items()},
                       "binary":{**{k:rate_summary(rr,v,True) for k,v in dict(presence).items()},
                                 **{k:rate_summary(rr,v) for k,v in dict(boolean).items()}},
                       "numeric_correlations":correlations(rr,numeric)}
    return report

def account_profile(rows):
    q,singletons=id_quality(rows,"id","account_type",("human","bot"))
    counts=Counter(str(r.get("account_type","")).strip().lower() for r in rows)
    # Unknown or missing label values are pooled, never reproduced.
    return {"source":ACCOUNT_FILE,"total_rows":len(rows),
            "label_counts":{"human":counts["human"],"bot":counts["bot"],
                            "missing_or_other":len(rows)-counts["human"]-counts["bot"]},
            "id_quality":q,"singleton_rows":len(singletons),
            "row_weighted":group_profile(rows,"account_type",("human","bot"),ACCOUNT_NUM,
                                         ACCOUNT_PRESENCE,{"geo_enabled":"geo_enabled"}),
            "singleton_sensitivity":group_profile(singletons,"account_type",("human","bot"),ACCOUNT_NUM,
                                                 ACCOUNT_PRESENCE,{"geo_enabled":"geo_enabled"}),
            "notes":["Rows are not necessarily unique accounts; singleton analysis excludes all repeated identifiers.",
                     "Presence variables treat blank and common unknown placeholders as absent.",
                     "Labels are supplied source labels, not independently verified truth."]}

def post_profile(rows):
    q,singletons=id_quality(rows,"User ID","Bot Label",("0","1"))
    counts=Counter(str(r.get("Bot Label","")).strip() for r in rows)
    return {"source":POST_FILE,"total_rows":len(rows),
            "label_code_counts":{"0":counts["0"],"1":counts["1"],
                                 "missing_or_other":len(rows)-counts["0"]-counts["1"]},
            "id_quality":q,"singleton_rows":len(singletons),
            "row_weighted":group_profile(rows,"Bot Label",("0","1"),POST_NUM,boolean={"verified":"Verified"}),
            "notes":["Numeric label meanings and corpus provenance need verification.",
                     "Do not pool this tweet-oriented corpus with the account corpus or assume natural prevalence."]}

def load_columns(path, fields):
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        required=set(fields)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}: missing columns {sorted(required-set(reader.fieldnames or []))}")
        # Only selected fields; no tweet text, handles, exact locations, profile URLs or descriptions are exported.
        return [{k:r.get(k) for k in fields} for r in reader]

def graph_fingerprint(graph):
    # Used only in memory to recognise repeated notebook outputs; no ID is written.
    nodes=graph["nodes"]; rels=graph.get("rels",graph.get("relationships",[]))
    mapping={str(n.get("id")):str(n.get("properties",{}).get("tweetId") or n.get("properties",{}).get("id") or n.get("id"))
             for n in nodes}
    def endpoint(e,side):
        value=e.get(side,e.get(side+"_id"))
        return str(value.get("id")) if isinstance(value,dict) else str(value)
    node_ids=sorted(mapping.values())
    relationships=sorted((mapping.get(endpoint(e,"start"),endpoint(e,"start")), str(e.get("label","")),
                          mapping.get(endpoint(e,"end"),endpoint(e,"end"))) for e in rels)
    return hashlib.sha256(json.dumps([node_ids,relationships],ensure_ascii=True).encode()).hexdigest()

def graph_summary(graph):
    nodes=graph["nodes"]; rels=graph.get("rels",graph.get("relationships",[]))
    ids={str(n.get("id")) for n in nodes}; n=len(ids)
    outgoing=Counter(); incoming=Counter(); labels=Counter(); undirected=defaultdict(set)
    valid=[]; dangling=0; loops=0
    for e in rels:
        def endpoint(side):
            v=e.get(side,e.get(side+"_id"))
            return str(v.get("id")) if isinstance(v,dict) else str(v)
        a,b=endpoint("start"),endpoint("end")
        label=str(e.get("label","UNKNOWN")).upper()
        if label not in ("RETWEETS","RETWEET","REPLIES","REPLY","QUOTES","QUOTED","QUOTE","REBLOG","REBLOGS"):
            label="OTHER"
        labels[label]+=1
        if a not in ids or b not in ids: dangling+=1; continue
        loops+=int(a==b); valid.append((a,b)); outgoing[a]+=1; incoming[b]+=1
        undirected[a].add(b); undirected[b].add(a)
    visited=set(); sizes=[]
    for root in sorted(ids):
        if root in visited:continue
        queue=deque([root]);visited.add(root);size=0
        while queue:
            u=queue.popleft();size+=1
            for v in undirected[u]:
                if v not in visited:visited.add(v);queue.append(v)
        sizes.append(size)
    # Kahn's algorithm counts all vertices of an acyclic directed graph.
    deg={v:incoming[v] for v in ids}; neighbours=defaultdict(list)
    for a,b in valid:neighbours[a].append(b)
    todo=deque(v for v in ids if deg[v]==0); removed=0
    while todo:
        a=todo.popleft();removed+=1
        for b in neighbours[a]:
            deg[b]-=1
            if deg[b]==0:todo.append(b)
    simple_pairs={tuple(sorted((a,b))) for a,b in valid if a!=b}
    direction_pairs={(a,b) for a,b in valid if a!=b}
    total_edges=len(rels)
    return {"nodes":len(nodes),"unique_node_ids":n,"edges":total_edges,
            "valid_edges":len(valid),"dangling_edges":dangling,"self_loops":loops,
            "parallel_or_duplicate_directed_pairs":len(valid)-len(set(valid)),
            "relationship_counts":dict(sorted(labels.items())),
            "weak_components":len(sizes),"largest_component":max(sizes,default=0),
            "isolates":sum(incoming[v]+outgoing[v]==0 for v in ids),
            "max_in_degree":max(incoming.values(),default=0),"max_out_degree":max(outgoing.values(),default=0),
            "directed_simple_density":len(direction_pairs)/(n*(n-1)) if n>1 else 0,
            "directed_acyclic":removed==n,
            "underlying_simple_tree":n>0 and len(sizes)==1 and len(simple_pairs)==n-1,
            "nodes_with_sentiment_label_field":sum("prediction_label" in x.get("properties",{}) for x in nodes)}

def notebook_graphs(path):
    notebook=json.loads(path.read_text(encoding="utf-8-sig"))
    for i,cell in enumerate(notebook.get("cells",[])):
        for j,out in enumerate(cell.get("outputs",[])):
            raw=out.get("data",{}).get("text/plain",[])
            text="".join(raw) if isinstance(raw,list) else str(raw)
            if len(text)<100 or len(text)>12_000_000 or "nodes" not in text:continue
            try:
                try: data=json.loads(text)
                except (ValueError,TypeError):data=ast.literal_eval(text)
                if isinstance(data,str): data=json.loads(data)
            except (ValueError,SyntaxError,TypeError,MemoryError,RecursionError):continue
            if not isinstance(data,dict):continue
            graph=data.get("node_graph",data)
            if isinstance(graph,dict) and isinstance(graph.get("nodes"),list) and isinstance(graph.get("rels",graph.get("relationships")),list):
                yield i,j,graph

def profile_graphs(paths):
    results=[]; seen={}
    for path in paths:
        for i,j,graph in notebook_graphs(path):
            fingerprint=graph_fingerprint(graph)
            source={"notebook":path.name,"cell_index":i,"output_index":j}
            if fingerprint in seen:
                results[seen[fingerprint]]["also_seen_in"].append(source);continue
            seen[fingerprint]=len(results)
            results.append({"sample":f"graph_{len(results)+1:02d}","source":source,
                            "also_seen_in":[],**graph_summary(graph)})
    return {"unique_observed_examples":len(results),
            "notebooks_scanned":len(paths),"graphs":results,
            "notes":["Saved development outputs were parsed, never executed.",
                     "Exact repeated topology with post identifiers is collapsed; overlapping samples may remain.",
                     "Examples are not a representative sample, are not the missing final export, and must not be used to infer population topology."]}

def find_one(root,name,required=True):
    matches=sorted(p for p in root.rglob(name) if p.is_file())
    if not matches and not required:return None
    if len(matches)!=1:raise ValueError(f"Expected one {name}; found {len(matches)}")
    return matches[0]

def profile_reference(root):
    root=Path(root)
    if not root.is_dir():raise ValueError("Reference directory does not exist")
    a=find_one(root,ACCOUNT_FILE);b=find_one(root,POST_FILE)
    notebooks=[p for name in NOTEBOOK_FILES if (p:=find_one(root,name,required=False))]
    account_rows=load_columns(a,["id","account_type",*ACCOUNT_NUM.values(),*ACCOUNT_PRESENCE.values(),"geo_enabled"])
    post_rows=load_columns(b,["User ID","Bot Label",*POST_NUM.values(),"Verified"])
    return {"profile_version":"0.1.0","purpose":"internal aggregate-only reference characterisation; not final calibration",
            "source_files":[{"name":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in [a,b,*notebooks]],
            "account_reference":account_profile(account_rows),"post_reference":post_profile(post_rows),
            "graph_reference":profile_graphs(notebooks)}
