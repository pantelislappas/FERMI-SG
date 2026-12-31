"""Generate, enrich, validate and export the complete synthetic dataset."""
import argparse, csv, hashlib, json, platform
from pathlib import Path
import numpy as np
import sklearn, matplotlib, jsonschema
from threadpoolctl import threadpool_limits
from fermi_sg import __version__
from fermi_sg.generator import validate_config,population,generate
from fermi_sg.enrichment import bot_model,sentiment,influence
from fermi_sg.validation import validate,FIELDS
from fermi_sg.analysis import summarize,figures
from fermi_sg.account_model import informed_population,model_digest,validate_account_model
from fermi_sg.graph_model import generate_scenario,validate_graph_config,scenario_analysis,ROLE_FIELDS,PROJECTION_FIELDS,CASCADE_FIELDS

def jsonfile(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def csvfile(path,rows,fields):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)

def run(c,out,make_figures=True,account_model=None):
    c=dict(c)
    validate_config(c)
    scenario="graph_model" in c
    if scenario:validate_graph_config(c)
    if account_model is None:
        if c.get("population_model"):
            raise ValueError("This config requires --account-model with matching parameters")
        population_factory=population
    else:
        validate_account_model(account_model)
        record={"kind":account_model["kind"],"sha256":model_digest(account_model)}
        if c.get("population_model") and c["population_model"]!=record:
            raise ValueError("Account model does not match the saved config")
        c["population_model"]=record
        def population_factory(n,rng,config,prefix):
            return informed_population(n,rng,config,prefix,account_model)
    out=Path(out)
    if out.exists() and any(out.iterdir()): raise ValueError("Output directory is not empty")
    out.mkdir(parents=True,exist_ok=True)
    rngs=[np.random.default_rng(s) for s in np.random.SeedSequence(c["seed"]).spawn(4)]
    accounts=population_factory(c["n_accounts"],rngs[0],c,"a")
    if scenario:nodes,edges,truth,edge_roles=generate_scenario(c,rngs[1],accounts)
    else:nodes,edges,truth=generate(c,rngs[1],accounts);edge_roles=None
    with threadpool_limits(limits=1):
        model=bot_model(c,rngs[2],accounts,nodes,truth,population_factory=population_factory)
    sentiment(c,rngs[3],nodes,truth)
    diagnostics,pr=influence(c,nodes,edges)
    checks=validate(nodes,edges,truth,accounts,diagnostics,c,edge_roles=edge_roles)
    stats=summarize(nodes,edges,truth,accounts)
    graph={"metadata":{"dataset_type":"synthetic","version":__version__,"seed":c["seed"],
                      "edge_direction":"referencing post -> referenced parent",
                      "annotation_provenance":"synthetic account MLP; simulated sentiment; computed PageRank"},
           "node_graph":{"nodes":nodes,"rels":edges}}
    if scenario:graph["metadata"]["edge_direction"]="referencing post -> referenced post"
    schema=json.loads((Path(__file__).parent/"metadata/graph_schema.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(graph)
    checks["checks"].append("formal JSON Schema validation")
    jsonfile(out/"graph.json",graph)
    csvfile(out/"nodes.csv",[{"id":n["id"],**n["properties"]} for n in nodes],("id",)+FIELDS)
    csvfile(out/"edges.csv",edges,("id","label","start_id","end_id"))
    csvfile(out/"synthetic_accounts.csv",accounts,list(accounts[0]))
    csvfile(out/"synthetic_post_truth.csv",truth,list(truth[0]))
    csvfile(out/"influence_diagnostics.csv",diagnostics,list(diagnostics[0]))
    jsonfile(out/"config.json",c)
    if account_model is not None:
        jsonfile(out/"account_model.json",account_model)
    if scenario:
        metrics,cascades,projection=scenario_analysis(c,nodes,edges,truth,edge_roles,accounts)
        csvfile(out/"edge_roles.csv",edge_roles,ROLE_FIELDS)
        csvfile(out/"cascade_summary.csv",cascades,CASCADE_FIELDS)
        csvfile(out/"account_interactions.csv",projection,PROJECTION_FIELDS)
        jsonfile(out/"graph_metrics.json",metrics)
    jsonfile(out/"statistics.json",stats)
    jsonfile(out/"model_validation.json",model)
    jsonfile(out/"graph_validation.json",{**checks,"pagerank":pr})
    environment={"python":platform.python_version(),"numpy":np.__version__,
                 "scikit-learn":sklearn.__version__,"matplotlib":matplotlib.__version__}
    if account_model is not None:
        import scipy
        environment["scipy"]=scipy.__version__
    jsonfile(out/"environment.json",environment)
    if make_figures: figures(out/"figures",nodes,edges,stats)
    manifest={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(out.rglob("*")) if p.is_file()}
    jsonfile(out/"sha256_manifest.json",manifest)
    return stats

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default=str(Path(__file__).parent/"config/default.json"))
    p.add_argument("--out",default="output")
    p.add_argument("--no-figures",action="store_true")
    p.add_argument("--account-model",help="Optional aggregate-informed account_model.json")
    args=p.parse_args()
    parameters=json.loads(Path(args.account_model).read_text(encoding="utf-8")) if args.account_model else None
    stats=run(json.loads(Path(args.config).read_text()),args.out,not args.no_figures,account_model=parameters)
    print(json.dumps({k:stats[k] for k in ("dataset_type","posts","edges","accounts_observed","relationship_counts")},indent=2))
