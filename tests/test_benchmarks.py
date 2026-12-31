"""Regression tests for benchmark mathematics, causality and full workflow."""
import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from fermi_sg.benchmarks import (input_graph,community_detection,tied_rank_metrics,
    parent_prediction,descendant_counts,prefix_pagerank,future_reach)
from run_benchmarks import ROOT,check_fractions,run_benchmarks,run_existing
from run import run

def toy(parent):
    events=[]
    for i,p in enumerate(parent):
        events.append({"post_id":f"p{i}","event_index":str(i),"cascade_id":"c0",
                       "primary_parent_id":f"p{p}" if p>=0 else "", "community_id":"m0" if i%2==0 else "m1",
                       "account_id":f"a{i}"})
    edges=[{"id":f"e{i}","start_id":f"p{i}","end_id":f"p{p}"} for i,p in enumerate(parent) if p>=0]
    roles=[{"edge_id":e["id"],"role":"primary"} for e in edges]
    accounts=[{"account_id":e["account_id"],"community_id":e["community_id"]} for e in events]
    return input_graph(events,edges,roles,accounts)

def preset(name="branching"):
    return json.loads((ROOT/"config/scenarios"/f"{name}.json").read_text())

class BenchmarkTests(unittest.TestCase):
    def test_tied_ranking(self):
        r=tied_rank_metrics([1,1,1],1)
        self.assertAlmostEqual(r["mrr"],(1+1/2+1/3)/3)
        self.assertAlmostEqual(r["hits_at_1"],1/3)
        self.assertEqual((r["rank_min"],r["rank_max"],r["hits_at_5"]),(1,3,1))
        r=tied_rank_metrics([9,8,8,7],1)
        self.assertEqual((r["rank_min"],r["rank_max"]),(2,3))
        self.assertAlmostEqual(r["mrr"],(1/2+1/3)/2)
        self.assertEqual(r["hits_at_1"],0)

    def test_parent_online_history_and_oracle(self):
        g=toy([-1,0,0,1,0])
        m,rows,queries,ranks=parent_prediction(g,preset(),2)
        self.assertEqual(m["scored_queries"],3)
        self.assertEqual([q["candidate_count"] for q in queries],[2,3,4])
        first=next(r for r in ranks if r["event_index"]==2 and r["method"]=="historical_children")
        self.assertEqual((first["rank_min"],first["rank_max"]),(1,1))
        # Future topology changes cannot affect an unchanged earlier query.
        alternate=toy([-1,0,0,2,3])
        _,_,_,other=parent_prediction(alternate,preset(),2)
        self.assertEqual([r for r in ranks if r["event_index"]==2],[r for r in other if r["event_index"]==2])
        star=toy([-1,0,0,0,0])
        _,r,_,_=parent_prediction(star,preset("star"),1)
        self.assertEqual(next(x["value"] for x in r if x["method"]=="generator_oracle" and x["metric"]=="mrr"),1)

    def test_reach_prefix_invariance(self):
        a=toy([-1,0,1,2,0]);b=toy([-1,0,1,0,0])
        self.assertEqual(descendant_counts(a["parent"]).tolist(),[4,2,1,0,0])
        self.assertEqual(descendant_counts(a["parent"],3).tolist(),[2,1,0])
        _,_,ra=future_reach(a,3,.5)
        _,_,rb=future_reach(b,3,.5)
        self.assertEqual([r["future_primary_descendants"] for r in ra],[2,1,1])
        self.assertEqual([r["future_primary_descendants"] for r in rb],[2,0,0])
        self.assertEqual([{k:v for k,v in r.items() if k!="future_primary_descendants"} for r in ra],
                         [{k:v for k,v in r.items() if k!="future_primary_descendants"} for r in rb])
        self.assertAlmostEqual(prefix_pagerank(a["pairs"],3).sum(),1)

    def test_community_recovery_and_excluded_isolate(self):
        events=[{"account_id":f"a{i}"} for i in range(9)]
        pairs=[(i,j,"primary") for grp in (range(4),range(4,8)) for i in grp for j in grp if i>j]
        pairs.append((8,8,"primary"))  # synthetic unit fixture: account self-loop
        graph={"events":events,"pairs":pairs,"accounts":{f"a{i}":str(i//4) for i in range(9)}}
        meta,metrics,records=community_detection(graph,2,2026)
        self.assertEqual(meta["eligible_accounts"],8)
        self.assertEqual(meta["excluded_isolated_accounts"],1)
        self.assertEqual(meta["active_weak_components"],2)
        self.assertEqual(next(x["value"] for x in metrics if x["method"]=="spectral_weighted" and x["metric"]=="adjusted_rand_index"),1)
        self.assertEqual(records[-1]["eligible"],0)

    def test_invalid_fractions_and_temporal_order(self):
        for a,b in ((0,.1),(1,.1),(.7,0),(.7,1.1),(float("nan"),.1)):
            with self.assertRaises(ValueError):check_fractions(a,b)
        with self.assertRaises(ValueError):toy([-1,2,0])

    def test_full_workflow(self):
        design={"design_version":1,"seeds":[2026],"sizes":[{"name":"tiny","n_posts":80,
                   "n_accounts":45,"n_cascades":4,"recency_scale_posts":10.0}]}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"out"
            result=run_benchmarks(root,design,keep_releases=True,make_figure=False)
            self.assertEqual(result["runs_completed"],4)
            self.assertEqual(result["matched_blocks"],1)
            self.assertEqual(len({r["matched_input_sha256"] for r in result["runs"]}),1)
            for r in result["runs"]:
                self.assertEqual(len(r["metrics"]),34)
                self.assertEqual(r["validation"],"PASS")
            existing=root/"releases/tiny/2026/community_dag"
            r=run_existing(existing,Path(d)/"existing",make_figure=False)
            self.assertEqual(r["runs_completed"],1)
            self.assertEqual(r["runs"][0]["metrics"],result["runs"][-1]["metrics"])
            with self.assertRaises(ValueError):run_existing(existing,existing/"unsafe",make_figure=False)

if __name__=="__main__":unittest.main()
