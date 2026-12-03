"""Contract test: the viewer loads a real spim-blind-unmixing output.

The fixture in ``tests/fixtures/spim_blind_unmixing`` is written by the
package (``scripts/make_viewer_fixture.py``: a ``run`` on synthetic tiles
with a known mixing). It holds only the files the viewer loads; its
``FIXTURE.json`` records the package commit and the schemas. When the
package output changes, regenerate the fixture: a change that breaks the
viewer then fails here.
"""

import json
import os
import unittest

from fastapi.testclient import TestClient

from see_spot import pipeline_view as pv
from see_spot.app import app

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "spim_blind_unmixing")


def fixture_info():
    """The fixture's ``FIXTURE.json``."""
    with open(os.path.join(FIX, "FIXTURE.json")) as fh:
        return json.load(fh)


ROOT = os.path.join(FIX, fixture_info()["root"])


class TestPackageContract(unittest.TestCase):
    """Every file and field the page reads is in the package output."""

    @classmethod
    def setUpClass(cls):
        """Load the fixture once."""
        cls.info = fixture_info()
        cls.res = pv.load_result(ROOT)
        cls.man = cls.res["manifest"]

    def test_files_and_schemas(self):
        """All listed viewer inputs exist; both schemas are supported."""
        for rel in self.info["files"]:
            self.assertTrue(os.path.exists(os.path.join(ROOT, rel)), rel)
        self.assertTrue(self.info["viewer_schema"].startswith(pv.VIEWER_SCHEMA))
        self.assertTrue(
            self.info["unmixing_schema"].startswith(pv.UNMIXING_SCHEMA)
        )
        self.assertIn(os.path.normpath(ROOT), map(os.path.normpath, pv.find_outputs(FIX)))

    def test_result(self):
        """Dataset, method, config, comparison and unmixing fields."""
        res = self.res
        self.assertEqual(res["dataset"], "synth")
        self.assertEqual(list(res["methods"]), ["lean"])
        self.assertTrue(res["has_points"])
        self.assertEqual(res["zones"], {"lean": "zones_lean.parquet"})
        for k in ("level", "block", "input", "channels"):
            self.assertIn(k, res["config"])
        self.assertIsInstance(res["comparison"], dict)
        u = res["methods"]["lean"]
        for k in ("alpha", "ci", "flags", "abstained", "channels", "selection",
                  "bootstrap", "known_leaks", "M"):
            self.assertIn(k, u)
        for k in ("colocalization", "coloc_known", "insufficient"):
            self.assertIn(k, u["flags"])
        for k in ("n_tiles", "n_blocks"):
            self.assertIn(k, u["selection"])
        ci = u["ci"]["594->561"]
        self.assertLessEqual(ci["lo"], ci["hi"])
        # a real output: the known synthetic leak is recovered
        for pair, true in self.info["true_alpha"].items():
            self.assertAlmostEqual(u["alpha"][pair], true, delta=0.05)

    def test_manifest_blocks(self):
        """Block fields the page uses (tile, band, zarr, median, std, bins)."""
        self.assertEqual(self.man["channels"], self.res["methods"]["lean"]["channels"])
        for b in self.man["blocks"]:
            for k in ("block_id", "tile", "band", "level", "origin_l0", "zarr",
                      "median", "std", "lims", "bins"):
                self.assertIn(k, b)
            self.assertEqual(sorted(b["zarr"]), sorted(self.man["channels"]))
            self.assertEqual(len(b["bins"]["counts"]), len(pv.BIN_EDGES))
            self.assertEqual(tuple(b["bins"]["edges"]), pv.BIN_EDGES)

    def test_points(self):
        """Columns per channel, row count, block ids from the manifest."""
        pts = pv.load_points(ROOT)
        cols = pts["columns"]
        self.assertEqual(pts["n"], self.man["n_points"])
        for k in ["block", "z", "y", "x", "bright", "bin"] + [
            f"{p}_{c}" for c in self.man["channels"] for p in ("v", "r")
        ]:
            self.assertEqual(len(cols[k]), pts["n"], k)
        ids = {b["block_id"] for b in self.man["blocks"]}
        self.assertLessEqual(set(cols["block"]), ids)

    def test_zones(self):
        """Sampled zones with arms and a support index per dye."""
        z = pv.load_zones(ROOT, "lean")
        self.assertGreater(z["n"], 0)
        for c in self.man["channels"]:
            self.assertEqual(len(z["columns"][f"a_{c}"]), z["n"])
        n = len(self.man["channels"])
        self.assertTrue(all(-1 <= s < n for s in z["columns"]["support"]))

    def test_endpoints(self):
        """The page's three requests succeed on the package output."""
        client = TestClient(app)
        api = "/api/bleedthrough/pipeline"
        r = client.get(api, params={"path": ROOT})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["dataset"], "synth")
        r = client.get(api + "/points", params={"path": ROOT})
        self.assertEqual(r.json()["n"], self.man["n_points"])
        r = client.get(api + "/zones", params={"path": ROOT, "method": "lean"})
        self.assertEqual(r.status_code, 200)


if __name__ == "__main__":
    unittest.main()
