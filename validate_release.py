"""Independently verify an existing generated release without retraining."""
import argparse,csv,hashlib,json
from pathlib import Path
import jsonschema
from fermi_sg.validation import validate,check,FIELDS
from fermi_sg.analysis import summarize
from fermi_sg.account_model import model_digest,validate_account_model
from fermi_sg.graph_model import scenario_analysis

def readjson(p): return json.loads(p.read_text(encoding="utf-8"))
def readcsv(p):
    with p.open(encoding="utf-8",newline="") as f: return list(csv.DictReader(f))

def normalize_manifest(manifest):
    """Normalise legacy Windows separators to portable relative POSIX paths."""
    check(isinstance(manifest, dict), "Expected a manifest object")
    normalized={}
    for path,sha in manifest.items():
        key=path.replace("\\", "/")
        parts=key.split("/")
        check(all(part not in ("", ".", "..") and ":" not in part for part in parts),
              f"Invalid relative manifest path: {path}")
        check(key not in normalized, f"Duplicate manifest path: {key}")
        normalized[key]=sha
    return normalized

def verify(out):
    out=Path(out)
    manifest=normalize_manifest(readjson(out/"sha256_manifest.json"))
    actual_paths={p.relative_to(out).as_posix() for p in out.rglob("*")
                  if p.is_file() and p!=out/"sha256_manifest.json"}
    check(set(manifest)==actual_paths,"Manifest file inventory mismatch")
    for path,sha in manifest.items():
        check(hashlib.sha256((out/path).read_bytes()).hexdigest()==sha,f"Checksum mismatch: {path}")
    graph=readjson(out/"graph.json")
    schema=readjson(Path(__file__).parent/"metadata/graph_schema.json")
    jsonschema.Draft202012Validator(schema).validate(graph)
    nodes=graph["node_graph"]["nodes"]; edges=graph["node_graph"]["rels"]
    cn=readcsv(out/"nodes.csv"); ce=readcsv(out/"edges.csv")
    check(cn==[{"id":n["id"],**{k:str(n["properties"][k]) for k in FIELDS}} for n in nodes],
          "CSV node records differ from canonical JSON")
    check(ce==edges,"CSV edge records differ from canonical JSON")
    truth=readcsv(out/"synthetic_post_truth.csv")
    for t in truth:
        t["elapsed_minutes"]=float(t["elapsed_minutes"])
        t["true_sentiment_class"]=int(t["true_sentiment_class"])
    accounts=readcsv(out/"synthetic_accounts.csv")
    for a in accounts:
        for field in ("true_bot","predicted_bot"): a[field]=int(a[field])
    diag=readcsv(out/"influence_diagnostics.csv")
    for record in diag:
        for field in ("pagerank","likes_adjusted_score","influenceScore"):
            record[field]=float(record[field])
    config=readjson(out/"config.json")
    scenario="graph_model" in config
    roles=None
    if scenario:
        for t in truth:t["event_index"]=int(t["event_index"])
        roles=readcsv(out/"edge_roles.csv")
    result=validate(nodes,edges,truth,accounts,diag,config,edge_roles=roles)
    if scenario:
        metrics,cascades,projection=scenario_analysis(config,nodes,edges,truth,roles,accounts)
        check(metrics==readjson(out/"graph_metrics.json"),"Recomputed graph metrics differ")
        for filename,records in (("cascade_summary.csv",cascades),("account_interactions.csv",projection)):
            check(readcsv(out/filename)==[{k:str(v) for k,v in r.items()} for r in records],
                  f"Recomputed {filename} differs")
        result["checks"].append("recomputed graph metrics, cascades and account projection")
    if "population_model" in config:
        model=readjson(out/"account_model.json")
        validate_account_model(model)
        check(config["population_model"]=={"kind":model["kind"],"sha256":model_digest(model)},
              "Saved account model does not match generation configuration")
        result["checks"].append("account model provenance and parameters")
    check(summarize(nodes,edges,truth,accounts)==readjson(out/"statistics.json"),
          "Recomputed statistics differ")
    return {**result,"checks":result["checks"]+["file checksums","formal JSON Schema",
             "CSV/JSON equivalence","recomputed statistics"],"files_verified":len(manifest)}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",help="Path to previously generated output")
    print(json.dumps(verify(p.parse_args().directory),indent=2))
