"""Regression tests for portable SHA-256 manifest paths."""
import unittest
from validate_release import normalize_manifest


class ManifestPortabilityTests(unittest.TestCase):
    def test_legacy_windows_manifest(self):
        manifest={"nodes.csv": "first-hash",
                  r"figures\engagement.png": "second-hash"}
        self.assertEqual(normalize_manifest(manifest),
                         {"nodes.csv": "first-hash",
                          "figures/engagement.png": "second-hash"})

    def test_portable_manifest(self):
        manifest={"figures/engagement.png": "hash"}
        self.assertEqual(normalize_manifest(manifest),manifest)

    def test_duplicate_normalized_path(self):
        with self.assertRaisesRegex(ValueError,"Duplicate manifest path"):
            normalize_manifest({r"figures\engagement.png":"a",
                                "figures/engagement.png":"b"})

    def test_reject_unsafe_paths(self):
        for path in ("../outside.txt",r"..\outside.txt",
                     "/absolute.txt",r"C:\absolute.txt", "a//b.txt"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError,"Invalid relative manifest path"):
                    normalize_manifest({path:"hash"})


if __name__=="__main__":
    unittest.main()
