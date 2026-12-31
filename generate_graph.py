"""Convenient CLI for creating new synthetic graphs using editable defaults."""
import argparse
import copy
import json
from pathlib import Path
from run import run
from validate_release import verify,readjson
from fermi_sg.generator import validate_config
from fermi_sg.graph_model import validate_graph_config
from run_scenarios import SCENARIOS

ROOT=Path(__file__).resolve().parent
def configure(scenario,overrides):
    c=copy.deepcopy(readjson(ROOT/"config/scenarios"/f"{scenario}.json"))
    for name,value in overrides.items():
        if value is None:continue
        if name in c:c[name]=value
        elif name in c["graph_model"]:c["graph_model"][name]=value
        else:raise ValueError("Unknown override: "+name)
    if type(c["seed"]) is not int or not 0<=c["seed"]<2**32:raise ValueError("Invalid seed")
    validate_config(c);validate_graph_config(c)
    return c

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario",choices=SCENARIOS,default="community_dag")
    p.add_argument("--out",type=Path,required=True)
    for opt in ("n-posts","n-accounts","n-cascades","seed","community-count"):
        p.add_argument("--"+opt,type=int)
    for opt in ("community-affinity","secondary-probability","secondary-cross-cascade-probability",
                "recency-scale-posts","bot-prevalence","attachment-exponent","size-concentration"):
        p.add_argument("--"+opt,type=float)
    m=p.add_mutually_exclusive_group()
    m.add_argument("--account-model",type=Path);m.add_argument("--illustrative",action="store_true")
    p.add_argument("--no-figures",action="store_true")
    a=p.parse_args()
    exclude={"scenario","out","account_model","illustrative","no_figures"}
    c=configure(a.scenario,{k:v for k,v in vars(a).items() if k not in exclude})
    model_file=a.account_model or ROOT/"models/account_model.json"
    if not a.illustrative and not model_file.is_file():
        p.error("Default model not found; supply --account-model or explicitly use --illustrative")
    model=None if a.illustrative else readjson(model_file)
    run(c,a.out,not a.no_figures,account_model=model)
    result=verify(a.out)
    print(json.dumps({"status":result["status"],"nodes":result["nodes"],"edges":result["edges"],
                      "files_verified":result["files_verified"],"output":str(a.out)},indent=2))
