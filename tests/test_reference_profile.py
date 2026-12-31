"""Regression tests use only fabricated records."""
import json
from pathlib import Path
import tempfile
import unittest
from fermi_sg.reference_profile import (
    account_profile,graph_summary,profile_graphs,numeric_summary,rate_summary
)

class ReferenceProfileTests(unittest.TestCase):
    def row(self,identifier,label):
        return {"id":identifier,"account_type":label,"followers_count":"20",
                "friends_count":"10","average_tweets_per_day":"2.2",
                "account_age_days":"365","description":"PRIVATE_MARKER",
                "lang":"en","location":"PRIVATE_PLACE","geo_enabled":"true"}

    def test_duplicates_conflicting_and_singletons(self):
        rows=[self.row(f"private_{i}","human") for i in range(25)]
        rows += [self.row("repeat","bot"),self.row("repeat","human")]
        profile=account_profile(rows)
        self.assertEqual(profile["id_quality"]["repeated_identifier_groups"],1)
        self.assertEqual(profile["id_quality"]["conflicting_valid_label_groups"],1)
        self.assertEqual(profile["singleton_rows"],25)
        self.assertEqual(profile["singleton_sensitivity"]["human"]["numeric"]["followers_count"]["quantiles"]["p50"],20)
        rendered=json.dumps(profile)
        for marker in ("PRIVATE_MARKER","PRIVATE_PLACE","private_0"):self.assertNotIn(marker,rendered)

    def test_missing_invalid_suppression(self):
        s=numeric_summary([{"x":"-1"},{"x":"3"},{"x":""},{"x":"bad"}],"x")
        self.assertEqual((s["valid"],s["missing"],s["invalid"]),(1,1,2))
        self.assertNotIn("quantiles",s)
        r=rate_summary([{"x":"true"}]*20+[{"x":"nope"}],"x")
        self.assertEqual(r["invalid"],1);self.assertEqual(r["positive_fraction"],1)

    def fixture(self):
        return {"nodes":[{"id":"private-a","properties":{}},{"id":"private-b","properties":{}}],
                "rels":[{"label":"RETWEETS","start":{"id":"private-b"},"end":{"id":"private-a"}}]}

    def test_graph_topology(self):
        g=graph_summary(self.fixture())
        self.assertEqual(g["weak_components"],1)
        self.assertEqual(g["max_in_degree"],1)
        self.assertTrue(g["underlying_simple_tree"])
        self.assertTrue(g["directed_acyclic"])
        self.assertNotIn("private-a",json.dumps(g))

    def test_notebook_duplicate_nonexecution(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[]
            for name in ("one.ipynb","two.ipynb"):
                p=Path(d)/name
                p.write_text(json.dumps({"cells":[{"source":["raise RuntimeError('must not execute')"],"outputs":[
                    {"data":{"text/plain":[repr(self.fixture())]}}]}]}))
                paths.append(p)
            r=profile_graphs(paths)
            self.assertEqual(r["unique_observed_examples"],1)
            self.assertEqual(len(r["graphs"][0]["also_seen_in"]),1)

if __name__=="__main__": unittest.main()
