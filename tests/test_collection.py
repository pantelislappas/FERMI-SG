"""Release-candidate packaging, task feature isolation and integrity tests."""
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import subprocess
import sys
from fermi_sg.task_views import derive_views,VIEW_FIELDS
from build_dataset import build_collection,archive_collection
from verify_collection import verify_collection,inventory,MANIFEST,compare_views
from run import jsonfile

def fixture(parents):
    truth=[];edges=[];roles=[];accounts=[]
    for i,p in enumerate(parents):
        a=f"a{i%4}"
        truth.append({"post_id":f"p{i}","event_index":str(i),"elapsed_minutes":str(i*.5),
                      "account_id":a,"cascade_id":"c0","community_id":str(i%2),
                      "primary_parent_id":f"p{p}" if p>=0 else "","full_graph_influence":"999"})
        if p>=0:
            e=f"e{i}";edges.append({"id":e,"start_id":f"p{i}","end_id":f"p{p}","label":"RETWEETS"})
            roles.append({"edge_id":e,"role":"primary"})
    for i in range(4):accounts.append({"account_id":f"a{i}","community_id":str(i%2),"true_bot":"1"})
    return truth,edges,roles,accounts

class CollectionTests(unittest.TestCase):
    def test_feature_label_separation(self):
        meta,t=derive_views(*fixture([-1,0,1,2,0,4]),.5,.1)
        self.assertEqual(set(t),set(VIEW_FIELDS))
        self.assertEqual(meta["cutoff_event_index"],3)
        self.assertEqual(meta["scored_parent_queries"],3)
        for path,rows in t.items():
            for r in rows:
                self.assertEqual(set(r),set(VIEW_FIELDS[path]))
                if "/features/" in path:
                    self.assertFalse({"true_bot","true_community","true_parent_id","future_primary_descendants",
                                      "full_graph_influence"} & set(r))
        self.assertEqual([x["future_primary_descendants"] for x in t["future_reach/labels/future_descendants.csv"]],[3,1,1])

    def test_historical_feature_invariance(self):
        _,a=derive_views(*fixture([-1,0,1,2,0,4]),.5,.1)
        _,b=derive_views(*fixture([-1,0,1,0,0,0]),.5,.1)
        for path in a:
            if path.startswith("future_reach/features/") or path.startswith("temporal_parent/features/"):
                self.assertEqual(a[path],b[path])
        self.assertNotEqual(a["future_reach/labels/future_descendants.csv"],b["future_reach/labels/future_descendants.csv"])

    def test_temporal_query_statuses(self):
        truth,edges,roles,accounts=fixture([-1,0,1,2,-1,4,4])
        for i in (4,5,6):truth[i]["cascade_id"]="c1"
        meta,t=derive_views(truth,edges,roles,accounts,4/7,.1)
        self.assertEqual([r["status"] for r in t["temporal_parent/labels/test_primary_parents.csv"]],["root","forced","scored"])
        self.assertEqual([r["candidate_count"] for r in t["temporal_parent/labels/test_primary_parents.csv"]],[0,1,2])
        self.assertEqual(meta["root_queries"],1)

    def test_invalid_fractions(self):
        for a,b in ((0,.1),(1,.1),(.5,0),(.5,1.1)):
            with self.assertRaises(ValueError):derive_views(*fixture([-1,0,1,2]),a,b)

    def test_inventory_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"a").write_text("data")
            try:(root/"b").symlink_to(root/"a")
            except (OSError,NotImplementedError):self.skipTest("Symlink creation unavailable")
            with self.assertRaises(ValueError):inventory(root)

    def test_end_to_end_and_tamper(self):
        design={"design_version":1,"seeds":[2026],"sizes":[{"name":"tiny","n_posts":80,
                   "n_accounts":45,"n_cascades":4,"recency_scale_posts":10.0}]}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"collection"
            summary,report=build_collection(root,design,make_figures=False)
            self.assertEqual(summary["graph_datasets"],4)
            self.assertEqual(summary["benchmark_tasks_evaluated"],12)
            self.assertFalse(summary["publication_approved"])
            self.assertEqual(report["status"],"PASS")
            deep=verify_collection(root)
            self.assertEqual(deep["graph_datasets_deep_verified"],4)
            self.assertEqual(deep["task_view_sets_recomputed"],4)
            self.assertTrue((root/"code/verify_collection.py").exists())
            self.assertFalse((root/"code/reference_profile_example").exists())
            self.assertFalse(list(root.rglob("account_model.json")))
            # Verify with the shipped source snapshot without mutating the collection.
            check=subprocess.run([sys.executable,"-B",str(root/"code/verify_collection.py"),str(root),
                                  "--manifest-only"],capture_output=True,text=True,check=True)
            self.assertEqual(json.loads(check.stdout)["status"],"PASS")
            z=archive_collection(root,Path(d)/"candidate.zip")
            with zipfile.ZipFile(z) as f:self.assertIsNone(f.testzip())
            with self.assertRaises(ValueError):archive_collection(root,z)
            corrupt=root/"task_views/tiny/2026/star/future_reach/labels/future_descendants.csv"
            corrupt.write_text(corrupt.read_text()+"p_fake,999\n")
            with self.assertRaisesRegex(ValueError,"manifest"):verify_collection(root)
            # Even with a rebuilt outer manifest, derived task data must agree.
            jsonfile(root/MANIFEST,inventory(root))
            with self.assertRaisesRegex(ValueError,"Task view mismatch"):verify_collection(root)

if __name__=="__main__":unittest.main()
