"""Regression tests for the optional experimental graph model."""
import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from fermi_sg.generator import population
from fermi_sg.graph_model import generate_scenario,scenario_analysis,validate_graph_config
from fermi_sg.enrichment import influence
from fermi_sg.validation import validate
from run import run
from validate_release import verify

BASE=json.loads((Path(__file__).resolve().parents[1]/"config/scenarios/branching_dag.json").read_text())

def config(topology="branching",secondary=.8,cross=.5):
    return {**BASE,"n_posts":90,"n_accounts":45,"n_cascades":5,"model_training_accounts":500,
            "graph_model":{**BASE["graph_model"],"topology":topology,"secondary_probability":secondary,
                           "secondary_cross_cascade_probability":cross}}

def generate(c):
    a=population(c["n_accounts"],np.random.default_rng(42),c,"a")
    nodes,edges,truth,roles=generate_scenario(c,np.random.default_rng(56),a)
    return nodes,edges,truth,roles,a

class GraphModelTests(unittest.TestCase):
    def test_matched_scenarios(self):
        star=generate(config("star",0,0));branch=generate(config("branching",0,0))
        fields=("post_id","account_id","cascade_id","elapsed_minutes","community_id","event_index")
        self.assertEqual([[t[k] for k in fields] for t in star[2]],[[t[k] for k in fields] for t in branch[2]])
        self.assertEqual(max(n["properties"]["depth"] for n in star[0]),1)
        self.assertEqual(len(star[1]),85)
        self.assertEqual(len(branch[1]),85)
    def test_dag_edges_and_projection(self):
        c=config();nodes,edges,truth,roles,a=generate(c)
        metrics,cascades,projection=scenario_analysis(c,nodes,edges,truth,roles,a)
        self.assertEqual(metrics["primary_edges"],85)
        self.assertGreater(metrics["secondary_edges"],0)
        self.assertGreater(metrics["cross_cascade_edges"],0)
        self.assertEqual(sum(r["interaction_count"] for r in projection),len(edges))
        self.assertEqual(sum(r["posts"] for r in cascades),90)
        self.assertEqual(len(cascades),5)
    def test_reject_bad_config(self):
        c=config();c["graph_model"]["secondary_probability"]=1.1
        with self.assertRaises(ValueError):validate_graph_config(c)
    def test_full_release_and_validation(self):
        c=config("community")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"out"
            run(c,root,False)
            self.assertEqual(verify(root)["status"],"PASS")
            graph=json.loads((root/"graph.json").read_text())["node_graph"]
            self.assertGreater(len(graph["rels"]),85)
    def test_reject_corrupted_edge_roles(self):
        c=config();nodes,edges,truth,roles,accounts=generate(c)
        for node in nodes:
            node["properties"].update(botClassify=0,prediction_class=1,prediction_label="neutral",prediction_probability=.6)
        diagnostics,_=influence(c,nodes,edges)
        validate(nodes,edges,truth,accounts,diagnostics,c,roles)
        bad=copy.deepcopy(roles);bad[0]["scope"]="cross_cascade" if bad[0]["scope"]=="within_cascade" else "within_cascade"
        with self.assertRaisesRegex(ValueError,"Edge scope mismatch"):
            validate(nodes,edges,truth,accounts,diagnostics,c,bad)
    def test_repeatable(self):
        self.assertEqual(generate(config()),generate(config()))

if __name__=="__main__":unittest.main()
