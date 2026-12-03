"""Tests for the spim-blind-unmixing viewer endpoints (no network).

A small output folder is written to a temporary directory with the
layout the package's ``viewer-export`` step produces; fused-volume reads
are replaced by in-memory blocks.
"""

import json
import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import polars as pl
from fastapi.testclient import TestClient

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


class TestRule(unittest.TestCase):
    """The point rule matches the package's rule."""

    def test_rank_is_exact_percentile(self):
        """rank >= k exactly where the value is above percentile(k/10)."""
        rng = np.random.default_rng(2)
        flat = rng.gamma(2.0, 50.0, (2, 5000)).astype(np.float32)
        flat[1, :300] = 7.0  # ties
        rank = pv.rank_tenths(flat)
        for c in range(2):
            for k in (1, 500, 950, 999, 1000):
                thr = np.percentile(flat[c], k / 10)
                np.testing.assert_array_equal(rank[c] >= k, flat[c] > thr)

    def test_sample_block_rule(self):
        """Strata by max rank, true counts, p95 bits, raw - median, seed."""
        rng = np.random.default_rng(1)
        arr = rng.gamma(2.0, 50.0, (3, 16, 16, 16)).astype(np.float32)
        block = {c: arr[k] for k, c in enumerate(CH)}
        flat = arr.reshape(3, -1)
        rank = pv.rank_tenths(flat)
        top = rank.max(0)
        edges = list(pv.BIN_EDGES) + [10**6]
        counts = [
            int(((top >= lo) & (top < hi)).sum())
            for lo, hi in zip(edges[:-1], edges[1:])
        ]
        full = pv.sample_block(block, CH, cap=10**6)
        self.assertEqual(full["counts"], counts)
        self.assertEqual(full["sampled"], counts)
        np.testing.assert_array_equal(np.sort(full["idx"]), np.arange(4096))
        thr = np.percentile(flat, 95, axis=1)
        for c in range(3):
            bit = (full["bright"] >> c) & 1
            exp = (flat[c, full["idx"]] > thr[c]).astype(np.uint8)
            np.testing.assert_array_equal(bit, exp)
            np.testing.assert_allclose(
                full["v"][c],
                flat[c, full["idx"]] - np.median(flat[c]),
                atol=1e-4,
            )
        np.testing.assert_array_equal(full["rank"], rank[:, full["idx"]])
        small = pv.sample_block(block, CH, cap=70, seed=3)
        self.assertEqual(small["sampled"], [min(10, n) for n in counts])
        self.assertEqual(small["counts"], counts)
        np.testing.assert_array_equal(
            small["bin"], np.repeat(np.arange(7), small["sampled"])
        )
        again = pv.sample_block(block, CH, cap=70, seed=3)
        np.testing.assert_array_equal(small["idx"], again["idx"])
        with self.assertRaises(ValueError):
            pv.sample_block(
                {str(i): arr[0] for i in range(9)}, [str(i) for i in range(9)]
            )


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
        """Manifest, methods, comparison, qc and existing files."""
        res = pv.load_result(self.root)
        self.assertEqual(res["root"], self.out)
        self.assertEqual(list(res["methods"]), ["lean"])
        self.assertEqual(res["comparison"], {"dataset": "ds"})
        self.assertEqual(res["qc"], {"lean": None})
        self.assertEqual(res["files"], {"coverage": "selection/coverage.png"})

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
        self.assertEqual(res["zones"], {})
        self.assertEqual(list(res["methods"]), ["lean"])
        self.assertEqual(res["files"], {"coverage": "selection/coverage.png"})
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

    def test_zones(self):
        """Zones of a method from the manifest; cache; missing -> error."""
        frame = pl.DataFrame(
            {
                "block": np.array([0, 1, 1], np.int32),
                "z": np.array([4, 5, 6], np.int32),
                "y": np.array([6, 7, 8], np.int32),
                "x": np.array([8, 9, 10], np.int32),
                "support": np.array([1, -1, -1], np.int8),
                "sampled": np.array([1, 1, 0], np.uint8),
                "a_488": np.array([0.5, 1.23456, 7.0], np.float32),
                "a_561": np.array([10.0, 2.0, 7.0], np.float32),
                "a_594": np.array([0.0, 0.1, 7.0], np.float32),
            }
        )
        frame.write_parquet(
            os.path.join(self.out, "viewer", "zones_lean.parquet")
        )
        mp = os.path.join(self.out, "viewer", "manifest.json")
        with open(mp) as fh:
            man = json.load(fh)
        man["zones"] = {"lean": "zones_lean.parquet", "other": "x.parquet"}
        with open(mp, "w") as fh:
            json.dump(man, fh)
        self.assertEqual(
            pv.load_result(self.out)["zones"], {"lean": "zones_lean.parquet"}
        )
        pv._zones_cache.clear()
        z = pv.load_zones(self.out, "lean")
        self.assertEqual(z["n"], 2)
        self.assertEqual(z["columns"]["support"], [1, -1])
        self.assertEqual(z["columns"]["a_488"], [0.5, 1.235])
        self.assertIs(pv.load_zones(self.out, "lean"), z)
        with self.assertRaisesRegex(FileNotFoundError, "no zones"):
            pv.load_zones(self.out, "rspa")
        client = TestClient(app)
        api = "/api/bleedthrough/pipeline/zones"
        r = client.get(api, params={"path": self.out, "method": "lean"})
        self.assertEqual(r.json()["n"], 2)
        r = client.get(api, params={"path": self.out, "method": "rspa"})
        self.assertEqual(r.status_code, 404)
        r = client.get(api, params={"path": "  ", "method": "lean"})
        self.assertEqual(r.status_code, 422)
        for k in range(pv._ZONES_LIMIT + 1):
            frame.write_parquet(
                os.path.join(self.out, "viewer", f"z{k}.parquet")
            )
            man["zones"][f"m{k}"] = f"z{k}.parquet"
        with open(mp, "w") as fh:
            json.dump(man, fh)
        for k in range(pv._ZONES_LIMIT + 1):
            pv.load_zones(self.out, f"m{k}")
        self.assertEqual(len(pv._zones_cache), pv._ZONES_LIMIT)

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

    def test_get_result_points_and_files(self):
        """GET endpoints answer, and errors come back as 4xx JSON."""
        api = "/api/bleedthrough/pipeline"
        r = self.client.get(api, params={"path": self.tmp.name})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["root"], self.out)
        r = self.client.get(api + "/points", params={"path": self.out})
        self.assertEqual(r.json()["n"], 3)
        r = self.client.get(
            api + "/file",
            params={"path": self.out, "rel": "selection/coverage.png"},
        )
        self.assertEqual((r.status_code, r.content), (200, PNG))
        r = self.client.get(
            api + "/file", params={"path": self.out, "rel": "comparison.json"}
        )
        self.assertEqual(r.headers["content-type"], "application/json")
        for bad in ("../x.png", "a/../b.png", "x.txt", "/etc/passwd"):
            r = self.client.get(
                api + "/file", params={"path": self.out, "rel": bad}
            )
            self.assertEqual(r.status_code, 400, bad)
        r = self.client.get(
            api + "/file", params={"path": self.out, "rel": "no.png"}
        )
        self.assertEqual(r.status_code, 404)
        missing = os.path.join(self.tmp.name, "zz")
        self.assertEqual(
            self.client.get(api, params={"path": missing}).status_code, 422
        )
        r = self.client.get(api + "/points", params={"path": missing})
        self.assertEqual(r.status_code, 422)

    def _fake_volume(self, names):
        """Patch the fused-volume reader with in-memory blocks."""
        rng = np.random.default_rng(0)
        info = SimpleNamespace(levels=[0, 1])
        chans = [
            SimpleNamespace(name=c, zarr_path=f"s3://b/ch_{c}.zarr", info=info)
            for c in names
        ]

        def extract(wanted, regions, size, level, on_progress):
            """Two regions of random blocks; origins in level 0."""
            n = len(regions) * len(wanted)
            on_progress(n, n)
            blocks = [
                {
                    c.name: rng.gamma(2, 50, size).astype(np.uint16)
                    for c in wanted
                }
                for _ in regions
            ]
            return blocks, [(0, 0, 0), (100, 200, 300)][: len(regions)]

        return [
            mock.patch.object(
                pv.zarr_reader, "detect_channels", return_value=chans
            ),
            mock.patch.object(
                pv.zarr_reader,
                "level_scale_factors",
                return_value=(1.0, 2.0, 2.0),
            ),
            mock.patch.object(
                pv.zarr_reader, "extract_region_blocks", side_effect=extract
            ),
        ]

    def test_sample_regions(self):
        """Picked regions: same rule, level-0 coordinates, metadata."""
        patches = self._fake_volume(CH + ["638"])
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        seen = []
        res = pv.sample_regions(
            "s3://b/fused",
            CH,
            [[1, 2, 3], [4, 5, 6]],
            [8, 8, 8],
            level=1,
            cap=20,
            progress=lambda *a: seen.append(a),
        )
        self.assertEqual(seen, [("reading blocks", 6, 6)])
        self.assertEqual(
            res["n"], sum(sum(b["bins"]["sampled"]) for b in res["blocks"])
        )
        self.assertEqual(res["blocks"][0]["bins"]["edges"], list(pv.BIN_EDGES))
        self.assertNotIn("tile", res["blocks"][0])
        self.assertEqual(res["level"], 1)
        cols = res["columns"]
        second = [i for i, b in enumerate(cols["block"]) if b == 1]
        self.assertTrue(all(cols["z"][i] >= 100 for i in second))
        self.assertTrue(all(cols["y"][i] % 2 == 0 for i in second))
        self.assertEqual(res["blocks"][1]["origin_l0"], [100, 200, 300])
        self.assertEqual(sorted(res["blocks"][0]["zarr"]), sorted(CH))
        with self.assertRaisesRegex(ValueError, "not in this volume"):
            pv.sample_regions(
                "s3://b/fused", ["999", "488"], [[0, 0, 0]], [8, 8, 8]
            )

    def test_sample_endpoint_job(self):
        """POST /sample runs as a job polled through /run-status."""
        patches = self._fake_volume(CH)
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        api = "/api/bleedthrough"
        bad = self.client.post(api + "/pipeline/sample", json={})
        self.assertEqual(bad.status_code, 400)
        r = self.client.post(
            api + "/pipeline/sample",
            json={
                "base_path": "s3://b/fused",
                "channels": CH,
                "regions": [[1, 2, 3]],
                "block_size": 8,
                "cap": 10,
            },
        )
        job = r.json()["job_id"]
        for _ in range(200):
            st = self.client.get(api + "/run-status", params={"job_id": job})
            if st.json().get("state") == "done":
                break
            time.sleep(0.02)
        self.assertEqual(st.json()["result"]["n"], 7)  # 10 // 7 per bin
        r = self.client.post(
            api + "/pipeline/sample",
            json={
                "base_path": "s3://b/fused",
                "channels": ["1", "2"],
                "regions": [[1, 2, 3]],
            },
        )
        job = r.json()["job_id"]
        for _ in range(200):
            st = self.client.get(api + "/run-status", params={"job_id": job})
            if st.status_code != 200 or st.json().get("state") != "running":
                break
            time.sleep(0.02)
        self.assertEqual(st.status_code, 422)


if __name__ == "__main__":
    unittest.main()
