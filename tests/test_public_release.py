"""Public packaging, provenance, source preservation and CLI regression tests."""
import copy
from pathlib import Path
import tempfile
import unittest
import zipfile
from build_dataset import build_collection
from generate_graph import configure
from prepare_public_release import build_public_release,validate_metadata
from run import jsonfile
from validate_release import readjson
from verify_collection import verify_collection,sha256
from verify_public_release import DATA_MANIFEST,public_inventory,verify_dataset

ROOT=Path(__file__).resolve().parents[1]
def metadata():
    path=ROOT/"publication_metadata.json"
    if not path.exists():path=ROOT/"PUBLICATION_METADATA.json"
    m=readjson(path)
    m.update(creators=[],copyright_holder="",publication_metadata_confirmed=False,
             dataset_doi="",software_doi="",github_repository_url="")
    return m

class PublicReleaseTests(unittest.TestCase):
    def test_metadata(self):
        m=metadata()
        validate_metadata(m,True)
        with self.assertRaises(ValueError):validate_metadata(m)
        m.update(creators=[{"given_names":"Test","family_names":"Author"}],
                 copyright_holder="Test Author",publication_metadata_confirmed=True)
        validate_metadata(m)
        m["software_license"]="CC-BY-4.0"
        with self.assertRaises(ValueError):validate_metadata(m)

    def test_invalid_identifier(self):
        m=metadata();m["dataset_doi"]="https://example.com/invalid"
        with self.assertRaises(ValueError):validate_metadata(m,True)

    def test_configuration_overrides(self):
        c=configure("community_dag",{"n_posts":80,"n_accounts":45,"n_cascades":4,
                                    "seed":42,"community_affinity":5.0})
        self.assertEqual(c["n_posts"],80)
        self.assertEqual(c["graph_model"]["community_affinity"],5.0)
        with self.assertRaises(ValueError):configure("community_dag",{"seed":-1})

    def test_preview_package_end_to_end_and_tamper(self):
        design={"design_version":1,"seeds":[2026],"sizes":[{"name":"tiny","n_posts":80,
                   "n_accounts":45,"n_cascades":4,"recency_scale_posts":10.0}]}
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);source=base/"collection"
            build_collection(source,design,make_figures=False)
            report=verify_collection(source)
            receipt_path=base/"receipt.json";jsonfile(receipt_path,report)
            out=base/"public";m=metadata()
            final=copy.deepcopy(m);final.update(creators=[{"given_names":"Test","family_names":"Author"}],
                copyright_holder="Test Author",publication_metadata_confirmed=True)
            with self.assertRaisesRegex(ValueError,"60-graph"):
                build_public_release(source,base/"final",final,receipt_path)
            receipt=build_public_release(source,out,m,receipt_path,preview=True)
            self.assertEqual(receipt["package_status"],"PREVIEW_ONLY")
            code=out/"FERMI-SG-code";data=out/"FERMI-SG-dataset"
            self.assertEqual(verify_collection(source,deep=False)["collection_manifest_sha256"],
                             report["collection_manifest_sha256"])
            self.assertEqual(verify_dataset(data,True,code)["task_view_sets_recomputed"],4)
            self.assertFalse((data/"code").exists())
            self.assertFalse((code/"models/account_model.json").exists())
            for a in receipt["archives"].values():
                self.assertEqual(sha256(out/a["name"]),a["sha256"])
                with zipfile.ZipFile(out/a["name"]) as z:self.assertIsNone(z.testzip())
            corrupt=data/"graphs/tiny/2026/star/nodes.csv"
            with corrupt.open("a",encoding="utf-8") as f:f.write("not original\n")
            with self.assertRaisesRegex(ValueError,"checksum"):verify_dataset(data,False,code)
            jsonfile(data/DATA_MANIFEST,public_inventory(data,DATA_MANIFEST))
            with self.assertRaisesRegex(ValueError,"differ from original"):verify_dataset(data,False,code)

if __name__=="__main__":unittest.main()
