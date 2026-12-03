"""Tests for the spim-blind-unmixing viewer endpoints (no network).

A small output folder is written to a temporary directory with the
layout the package's ``viewer-export`` step produces; fused-volume reads
are replaced by in-memory blocks.
"""

import gzip
import json
import os
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import polars as pl
from fastapi.testclient import TestClient

from see_spot import bleedthrough_api as bt_api
from see_spot import pipeline_view as pv
from see_spot.app import app

CH = ["488", "561", "594"]
PNG = b"\x89PNG\r\n\x1a\nfake"


def write_output(root, dataset="ds", methods=("lean",), schema=None):
    """Write a minimal package output folder; return its path."""
    out = os.path.join(root, dataset, pv.ROOT_NAME)
    os.makedirs(os.path.join(out, "viewer"))
    os.makedirs(os.path.join(out, "selection"))
    frame = pl.DataFrame(
        {
            "block": np.array([0, 0, 1], np.int32),
            "z": np.array([10, 11, 300], np.int32),
            "y": np.array([5, 6, 7], np.int32),
            "x": np.array([1, 2, 3], np.int32),
            "v_488": np.array([1.234, -2.0, 3.0], np.float32),
            "v_561": np.array([0.5, 0.25, 9.0], np.float32),
            "v_594": np.array([0.0, 1.0, 2.0], np.float32),
            "bright": np.array([1, 2, 5], np.uint8),
        }
    )
    frame.write_parquet(os.path.join(out, "viewer", "points.parquet"))
    man = {
        "schema": schema or "spim-blind-unmixing-viewer/1.0",
        "channels": CH,
        "points": "points.parquet",
        "blocks": [{"block_id": 0, "tile": "t0"}, {"block_id": 1}],
        "files": {
            "coverage": "selection/coverage.png",
            "alpha_summary": "alpha_summary.png",
        },
    }
    with open(os.path.join(out, "viewer", "manifest.json"), "w") as fh:
        json.dump(man, fh)
    with open(os.path.join(out, "selection", "coverage.png"), "wb") as fh:
        fh.write(PNG)
    for m in methods:
        os.makedirs(os.path.join(out, m, "qc"))
        rec = {"schema": "spim-blind-unmixing/1.0", "alpha": {"561->488": 0}}
        with open(os.path.join(out, m, "unmixing.json"), "w") as fh:
            json.dump(rec, fh)
    with open(os.path.join(out, "comparison.json"), "w") as fh:
        json.dump({"dataset": dataset}, fh)
    return out


class TestOutputFolder(unittest.TestCase):
    """Finding and reading an output folder."""

    def setUp(self):
        """Temporary output root with one dataset."""
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.out = write_output(self.root)
        pv._points_cache.clear()

    def tearDown(self):
        """Remove the temporary folder."""
        self.tmp.cleanup()

    def test_resolve_root_forms(self):
        """Folder, dataset folder and output root all resolve."""
        ds = os.path.join(self.root, "ds")
        for p in (self.out, ds, self.root, self.root + "/"):
            self.assertEqual(pv.resolve_root(p), self.out)
        with self.assertRaisesRegex(ValueError, "required"):
            pv.resolve_root("  ")
        with self.assertRaisesRegex(ValueError, "no unmixing.json"):
            pv.resolve_root(os.path.join(self.root, "nothing"))
        write_output(self.root, dataset="ds2")
        with self.assertRaisesRegex(ValueError, "several"):
            pv.resolve_root(self.root)

    def test_find_outputs_and_datasets_endpoint(self):
        """Several datasets under one root are listed, sorted."""
        two = write_output(self.root, dataset="a_first")
        self.assertEqual(pv.find_outputs(self.root), [two, self.out])
        self.assertEqual(pv.find_outputs(self.out), [self.out])
        self.assertEqual(pv.find_outputs(os.path.join(self.root, "zz")), [])
        client = TestClient(app)
        api = "/api/bleedthrough/pipeline/datasets"
        r = client.get(api, params={"path": self.root}).json()
        self.assertEqual(
            [o["dataset"] for o in r["outputs"]], ["a_first", "ds"]
        )
        bad = client.get(api, params={"path": os.path.join(self.root, "zz")})
        self.assertEqual(bad.status_code, 422)
        self.assertEqual(
            client.get(api, params={"path": " "}).status_code, 422
        )

    def test_s3_access_mode(self):
        """Env var decides; otherwise credentials present -> signed."""
        pv._s3_anon.cache_clear()
        self.addCleanup(pv._s3_anon.cache_clear)
        for val, anon in (("1", True), ("0", False), ("no", False)):
            with mock.patch.dict(os.environ, {"SEESPOT_S3_ANON": val}):
                pv._s3_anon.cache_clear()
                self.assertIs(pv._s3_anon(), anon)
        env = {k: v for k, v in os.environ.items() if k != "SEESPOT_S3_ANON"}
        for creds, anon in ((None, True), (object(), False)):
            session = mock.Mock()
            session.get_credentials.return_value = creds
            with (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch("boto3.Session", return_value=session),
            ):
                pv._s3_anon.cache_clear()
                self.assertIs(pv._s3_anon(), anon)
        with mock.patch.dict(os.environ, {"SEESPOT_S3_ANON": "1"}):
            pv._s3_anon.cache_clear()
            fs, bare = pv._fs("s3://some-bucket/prefix/")
            self.assertEqual(bare, "some-bucket/prefix")

    def test_load_result(self):
        """Manifest, methods, comparison and qc."""
        res = pv.load_result(self.root)
        self.assertEqual(res["root"], self.out)
        self.assertEqual(list(res["methods"]), ["lean"])
        self.assertEqual(res["comparison"], {"dataset": "ds"})
        self.assertEqual(res["qc"], {"lean": None})

    def test_matrix_only_forms(self):
        """A result file, its folder, or an output without viewer/."""
        lean = os.path.join(self.out, "lean")
        js = os.path.join(lean, "unmixing.json")
        self.assertEqual(pv.locate(js), (self.out, "lean"))
        self.assertEqual(pv.locate(lean + "/"), (self.out, "lean"))
        self.assertEqual(pv.locate(self.out), (self.out, None))
        self.assertEqual(pv.find_outputs(js), [js])
        os.rename(
            os.path.join(self.out, "viewer"),
            os.path.join(self.root, "viewer_aside"),
        )
        self.assertEqual(pv.find_outputs(self.root), [self.out])
        res = pv.load_result(js)
        self.assertIsNone(res["manifest"])
        self.assertFalse(res["has_points"])
        self.assertEqual(list(res["methods"]), ["lean"])
        self.assertIsNone(res["config"])
        with self.assertRaisesRegex(FileNotFoundError, "no viewer export"):
            pv.load_points(self.out)
        client = TestClient(app)
        api = "/api/bleedthrough/pipeline"
        r = client.get(api + "/points", params={"path": js})
        self.assertEqual(r.status_code, 404)
        r = client.get(api + "/datasets", params={"path": js}).json()
        self.assertEqual(r["outputs"], [{"dataset": "ds (lean)", "root": js}])
        big = os.path.join(self.root, "big")
        os.makedirs(big)
        for k in range(pv._MAX_SCAN + 1):
            os.makedirs(os.path.join(big, f"d{k}"))
        self.assertFalse(pv._is_output(big))
        self.assertFalse(pv._is_output(js))

    def test_read_config(self):
        """Block geometry from config.yaml; other keys are dropped."""
        with open(os.path.join(self.out, "config.yaml"), "w") as fh:
            fh.write(
                "name: ds\ninput: s3://b/raw\nlevel: 1\nblock: 256\n"
                "seed: 3\n"
            )
        cfg = pv.load_result(self.out)["config"]
        self.assertEqual(
            cfg,
            {"name": "ds", "input": "s3://b/raw", "level": 1, "block": 256},
        )
        with open(os.path.join(self.out, "config.yaml"), "w") as fh:
            fh.write("")
        self.assertEqual(pv.read_config(self.out), {})

    def test_bad_schemas(self):
        """A foreign manifest or no valid result is an error."""
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        write_output(other.name, schema="something/2")
        with self.assertRaisesRegex(ValueError, "viewer schema"):
            pv.load_result(other.name)
        with open(os.path.join(self.out, "lean", "unmixing.json"), "w") as fh:
            json.dump({"schema": "old/0"}, fh)
        with self.assertRaisesRegex(ValueError, "unmixing.json"):
            pv.load_result(self.out)

    def test_points_and_cache(self):
        """Columns, rounding, and the cache follows the file version."""
        p = pv.load_points(self.out)
        self.assertEqual(p["n"], 3)
        self.assertEqual(p["channels"], CH)
        self.assertEqual(p["columns"]["v_488"], [1.23, -2.0, 3.0])
        self.assertEqual(p["columns"]["z"], [10, 11, 300])
        self.assertIs(pv.load_points(self.out), p)
        body = pv.points_body(self.out)
        self.assertEqual(json.loads(body)["n"], 3)
        self.assertIs(pv.points_body(self.out), body)
        time.sleep(0.01)
        path = os.path.join(self.out, "viewer", "points.parquet")
        pl.read_parquet(path).head(2).write_parquet(path)
        self.assertEqual(pv.load_points(self.out)["n"], 2)
        for k in range(pv._POINTS_LIMIT + 1):
            pv.load_points(write_output(self.root, dataset=f"more{k}"))
        self.assertEqual(len(pv._points_cache), pv._POINTS_LIMIT)


class TestEndpoints(unittest.TestCase):
    """HTTP layer."""

    def setUp(self):
        """Client and output folder."""
        self.tmp = tempfile.TemporaryDirectory()
        self.out = write_output(self.tmp.name)
        self.client = TestClient(app)

    def tearDown(self):
        """Remove the temporary folder."""
        self.tmp.cleanup()

    def test_get_result_and_points(self):
        """GET endpoints answer, and errors come back as 4xx JSON."""
        api = "/api/bleedthrough/pipeline"
        r = self.client.get(api, params={"path": self.tmp.name})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["root"], self.out)
        r = self.client.get(api + "/points", params={"path": self.out})
        self.assertEqual(r.json()["n"], 3)
        missing = os.path.join(self.tmp.name, "zz")
        self.assertEqual(
            self.client.get(api, params={"path": missing}).status_code, 422
        )
        r = self.client.get(api + "/points", params={"path": missing})
        self.assertEqual(r.status_code, 422)

    def test_points_gzip(self):
        """Points are gzipped when accepted, compressed once, same JSON."""
        api = "/api/bleedthrough/pipeline/points"
        plain = self.client.get(
            api,
            params={"path": self.out},
            headers={"Accept-Encoding": "identity"},
        )
        self.assertNotIn("content-encoding", plain.headers)
        r = self.client.get(
            api, params={"path": self.out}, headers={"Accept-Encoding": "gzip"}
        )
        self.assertEqual(r.headers["content-encoding"], "gzip")
        self.assertEqual(r.headers["vary"], "Accept-Encoding")
        self.assertEqual(r.json(), plain.json())
        self.assertEqual(
            gzip.decompress(pv.points_gzip(self.out)),
            pv.points_body(self.out),
        )
        self.assertIs(pv.points_gzip(self.out), pv.points_gzip(self.out))

    def test_slab_gzip(self):
        """A slab is gzipped when accepted; headers and bytes unchanged."""
        data = np.arange(2 * 3 * 4, dtype=np.uint16).reshape(2, 3, 4)
        url = "/api/bleedthrough/slab"
        q = {"zarr_path": "s3://b/x.zarr", "count": 2}
        with mock.patch.object(
            bt_api.zarr_reader,
            "read_slab",
            return_value=(data, 1, (8, 3, 4), 1),
        ):
            plain = self.client.get(
                url, params=q, headers={"Accept-Encoding": "identity"}
            )
            r = self.client.get(
                url, params=q, headers={"Accept-Encoding": "gzip"}
            )
        self.assertNotIn("content-encoding", plain.headers)
        self.assertEqual(r.headers["content-encoding"], "gzip")
        self.assertEqual(r.headers["x-slab-shape"], "2,3,4")
        self.assertEqual(r.content, plain.content)
        self.assertEqual(r.content, data.astype("<u2").tobytes())

    def test_removed_routes(self):
        """Region sampling, diagnostics, zones and file routes are gone."""
        for method, url in (
            ("post", "/api/bleedthrough/run"),
            ("get", "/api/bleedthrough/run-status"),
            ("post", "/api/bleedthrough/grid"),
            ("post", "/api/bleedthrough/composite"),
            ("get", "/api/bleedthrough/plane"),
            ("get", "/api/bleedthrough/dataset-paths"),
            ("post", "/api/bleedthrough/pipeline/sample"),
            ("get", "/api/bleedthrough/pipeline/zones"),
            ("get", "/api/bleedthrough/pipeline/file"),
        ):
            r = getattr(self.client, method)(url)
            self.assertIn(r.status_code, (404, 405), url)


if __name__ == "__main__":
    unittest.main()
