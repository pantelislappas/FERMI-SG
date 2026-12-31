import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from run import run
from fermi_sg.generator import generate,population,validate_config
from fermi_sg.validation import validate
from fermi_sg.enrichment import influence
from fermi_sg.generator import CLASSES

CONFIG=json.loads((Path(__file__).resolve().parents[1]/"config/default.json").read_text())

class PipelineTests(unittest.TestCase):
    def config(self):
        return {**CONFIG,"n_posts":48,"n_accounts":28,"n_cascades":3,"model_training_accounts":500}
    def test_full_workflow_and_determinism(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=run(self.config(),root/"a",make_figures=False)
            b=run(self.config(),root/"b",make_figures=False)
            self.assertEqual(a,b)
            for name in ("graph.json","nodes.csv","edges.csv","synthetic_accounts.csv",
                         "synthetic_post_truth.csv","influence_diagnostics.csv","model_validation.json"):
                self.assertEqual((root/"a"/name).read_bytes(),(root/"b"/name).read_bytes(),name)
            self.assertEqual(a["edges"],45)
            self.assertEqual(json.loads((root/"a"/"graph_validation.json").read_text())["status"],"PASS")
    def test_invalid_probability_configuration(self):
        c=self.config(); c["interaction_probabilities"]={"RETWEETS":.1,"QUOTES":.1,"REPLIES":.1}
        with self.assertRaises(ValueError): validate_config(c)
    def test_dangling_edge_is_rejected(self):
        c=self.config(); rng=np.random.default_rng(42)
        accounts=population(c["n_accounts"],rng,c,"a")
        nodes,edges,truth=generate(c,rng,accounts)
        for n,t in zip(nodes,truth):
            n["properties"].update(botClassify=1,prediction_class=t["true_sentiment_class"],
                 prediction_label=CLASSES[t["true_sentiment_class"]],prediction_probability=.6)
        diagnostics,_=influence(c,nodes,edges)
        validate(nodes,edges,truth,accounts,diagnostics,c)
        broken=copy.deepcopy(edges); broken[0]["end_id"]="nonexistent"
        with self.assertRaisesRegex(ValueError,"Invalid edge endpoints"):
            validate(nodes,broken,truth,accounts,diagnostics,c)
    def test_pagerank_uniform_for_disconnected_singletons(self):
        c=self.config()
        nodes=[{"id":x,"properties":{"like_count":1}} for x in ["a","b"]]
        diag,summary=influence(c,nodes,[])
        self.assertAlmostEqual(summary["pagerank_sum"],1)
        self.assertEqual([x["influenceScore"] for x in diag],[0,0])
        self.assertEqual([x["pagerank"] for x in diag],[.5,.5])

if __name__=="__main__":unittest.main()
