"""Regression tests for the multi-seed matched experiment protocol."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from run_experiments import (ROOT, SCENARIOS, METRICS, CONTRAST_METRICS,
    validate_design, configuration, extra_metrics, largest_component,
    run_experiments, describe, summarize_runs)
from validate_release import verify

DESIGN = {"design_version":1,"seeds":[2026,2027],"sizes":[
    {"name":"tiny","n_posts":40,"n_accounts":25,"n_cascades":4,"recency_scale_posts":10.0}
]}

class ExperimentTests(unittest.TestCase):
    def test_design_and_configs(self):
        default=json.loads((ROOT/"config/experiment_design.json").read_text())
        validate_design(default)
        self.assertEqual(len(default["seeds"])*len(default["sizes"])*len(SCENARIOS),60)
        for size in default["sizes"]:
            for name in SCENARIOS:
                preset=json.loads((ROOT/"config/scenarios"/f"{name}.json").read_text())
                c=configuration(preset,size,2030)
                self.assertEqual(c["seed"],2030)
                self.assertEqual(c["n_posts"],size["n_posts"])
                self.assertEqual(c["graph_model"]["name"],name)

    def test_invalid_design(self):
        for mutate in (
            lambda d:d.update(seeds=[1,1]),
            lambda d:d.update(seeds=[-1]),
            lambda d:d["sizes"][0].update(name="../bad"),
            lambda d:d["sizes"][0].update(n_posts=3),
            lambda d:d["sizes"][0].update(recency_scale_posts=float("inf"))
        ):
            design=copy.deepcopy(DESIGN)
            mutate(design)
            with self.assertRaises(ValueError):
                validate_design(design)

    def test_component_and_mixing(self):
        truth=[{"post_id":p,"community_id":c} for p,c in zip("abcd","xxyy")]
        nodes=[{"depth":d} for d in (0,1,0,1)]
        edges=[{"start_id":"b","end_id":"a"},{"start_id":"d","end_id":"c"}]
        self.assertEqual(largest_component(list("abcd"),edges),2)
        m=extra_metrics(truth,nodes,edges)
        self.assertEqual(m["largest_weak_component_fraction"],.5)
        self.assertEqual(m["mean_primary_depth"],.5)
        self.assertEqual(m["community_endpoint_baseline"],.5)
        self.assertEqual(m["community_assortativity"],1)
        self.assertIsNone(extra_metrics(truth,nodes,edges[:1])["community_assortativity"])

    def test_summary_statistics_and_paired_differences(self):
        self.assertEqual(describe([1,3]),{"n":2,"mean":2,"sd":2**.5,"min":1,"max":3})
        self.assertIsNone(describe([1,None])["sd"])
        self.assertEqual(describe([None])["n"],0)
        records=[]
        for seed in DESIGN["seeds"]:
            for i,scenario in enumerate(SCENARIOS):
                records.append({"size":"tiny","seed":seed,"scenario":scenario,
                                **{k:seed+i for k in METRICS}})
        rows, contrasts=summarize_runs(records,DESIGN)
        self.assertEqual(len(rows),4*len(METRICS))
        self.assertEqual(len(contrasts),3*len(CONTRAST_METRICS))
        self.assertTrue(all(r["mean"]==1 and r["sd"]==0 for r in contrasts))

    def test_end_to_end_and_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"experiment"
            design={**DESIGN,"seeds":[2026]}
            result=run_experiments(out,design,make_figure=False)
            self.assertEqual(result["status"],"PASS")
            self.assertEqual(result["runs_completed"],4)
            self.assertEqual(result["matched_blocks"],1)
            self.assertEqual(len({r["matched_input_sha256"] for r in result["runs"]}),1)
            self.assertTrue(all(r["validation"]=="PASS" for r in result["runs"]))
            self.assertTrue(all(not p.is_dir() for p in out.iterdir()))
            self.assertEqual(json.loads((out/"experiment_results.json").read_text()),result)
            self.assertEqual(len((out/"experiment_progress.jsonl").read_text().splitlines()),4)
            with self.assertRaises(ValueError):
                run_experiments(out,design,make_figure=False)

    def test_keep_releases(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"experiment"
            result=run_experiments(out,{**DESIGN,"seeds":[2027]},keep_releases=True,make_figure=False)
            self.assertEqual(result["runs_completed"],4)
            self.assertEqual(verify(out/"releases/tiny/2027/community_dag")["status"],"PASS")

if __name__=="__main__":
    unittest.main()
