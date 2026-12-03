"""Tests for the raw-tile mode (no network).

S3 listings and zarr metadata reads are replaced by mocks; the region
reader returns in-memory blocks.
"""

import time
import unittest
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

from see_spot import pipeline_view as pv
from see_spot import zarr_reader as zr
from see_spot import zarr_store as zs
from see_spot.app import app

BASE = "s3://bucket/HCR_1/SPIM"
T0 = "Tile_X_0000_Y_0000_Z_0000"
T1 = "Tile_X_0001_Y_0002_Z_0000"
T2 = "Tile_X_0002_Y_0000_Z_0000"


def listing():
    """Prefix names of a raw-tile folder; T2 misses channel 561."""
    names = [f"{t}_ch_{c}.ome.zarr" for t in (T0, T1) for c in ("561", "488")]
    return names + [f"{T2}_ch_488.ome.zarr", "derived", "ch_488.zarr"]


def info(levels=2, shape=(64, 64, 64)):
    """Multiscale metadata of a small tile pyramid."""
    return zs.MultiscaleInfo(
        zarr_path="s3://bucket/x.zarr",
        levels=[
            zs.LevelInfo(
                path=str(k),
                shape_zyx=tuple(s // 2**k for s in shape),
                scale_zyx=(1.0 * 2**k, 0.5 * 2**k, 0.5 * 2**k),
                chunks_zyx=(32, 32, 32),
            )
            for k in range(levels)
        ],
        axis_names=("t", "c", "z", "y", "x"),
        dtype="<u2",
        chunks_zyx=(32, 32, 32),
        translation_zyx=(0.0, 0.0, 0.0),
    )


class TestTileListing(unittest.TestCase):
    """Names to tiles, and tiles to channels."""

    def setUp(self):
        """Mock the S3 listing and clear the reader cache."""
        p = mock.patch.object(
            zs.s3_handler, "list_prefixes", return_value=listing()
        )
        self.lister = p.start()
        self.addCleanup(p.stop)
        zr._tiles_cache.clear()
        self.addCleanup(zr._tiles_cache.clear)

    def test_tile_regex(self):
        """Name groups; other names do not match."""
        m = zs.TILE_RE.match("tile_x_0004_Y_0005_Z_0001_ch_639.ome.zarr")
        self.assertEqual(
            m.groups(),
            ("tile_x_0004_Y_0005_Z_0001", "0004", "0005", "0001", "639"),
        )
        for bad in ("ch_488.zarr", f"{T0}_ch_488.zarr", f"{T0}.ome.zarr"):
            self.assertIsNone(zs.TILE_RE.match(bad), bad)

    def test_list_tile_zarrs(self):
        """Every tile, sorted, with grid indices and channel URIs."""
        found = zs.zarr_store.list_tile_zarrs(BASE + "/")
        self.lister.assert_called_once_with("HCR_1/SPIM", bucket_name="bucket")
        self.assertEqual(list(found), [T0, T1, T2])
        self.assertEqual((found[T1]["x"], found[T1]["y"]), (1, 2))
        self.assertEqual(
            found[T0]["channels"]["488"],
            f"{BASE}/{T0}_ch_488.ome.zarr",
        )
        self.assertEqual(list(found[T2]["channels"]), ["488"])

    def test_channel_listing_skips_tiles(self):
        """A fused listing never takes a raw tile for a channel."""
        found = zs.zarr_store.list_channel_zarrs(BASE)
        self.assertEqual([c for c, _ in found], ["488"])

    def test_detect_tiles(self):
        """Complete tiles only, channels by wavelength, grid, cache."""
        res = zr.detect_tiles(BASE)
        self.assertEqual([t["name"] for t in res["tiles"]], [T0, T1])
        self.assertEqual(res["channels"], ["488", "561"])
        self.assertEqual(res["incomplete"], [T2])
        self.assertEqual(res["grid"], {"nx": 2, "ny": 3, "nz": 1})
        zr.detect_tiles(BASE + "/")
        self.assertEqual(self.lister.call_count, 1)

    def test_detect_tiles_none(self):
        """A folder without tiles gives an empty result."""
        self.lister.return_value = ["ch_488.zarr"]
        res = zr.detect_tiles("s3://bucket/other")
        self.assertEqual(res["tiles"], [])
        self.assertEqual(res["grid"], {"nx": 0, "ny": 0, "nz": 0})

    def test_tile_channels(self):
        """Infos in wavelength order; unknown or incomplete tile fails."""
        with mock.patch.object(
            zs.zarr_store, "read_multiscale_metadata", return_value=info()
        ):
            chans = zr.tile_channels(BASE, T1)
        self.assertEqual([c.name for c in chans], ["488", "561"])
        self.assertTrue(chans[1].zarr_path.endswith(f"{T1}_ch_561.ome.zarr"))
        for bad in (T2, "Tile_X_0009_Y_0009_Z_0000"):
            with self.assertRaisesRegex(zs.ZarrMetadataError, "no complete"):
                zr.tile_channels(BASE, bad)


class TestDetectEndpoint(unittest.TestCase):
    """``/detect`` and ``/tile-info``."""

    def setUp(self):
        """Client and mocked metadata."""
        self.client = TestClient(app)
        zr._tiles_cache.clear()
        self.addCleanup(zr._tiles_cache.clear)
        for p in (
            mock.patch.object(
                zs.s3_handler, "list_prefixes", return_value=listing()
            ),
            mock.patch.object(
                zs.zarr_store, "read_multiscale_metadata", return_value=info()
            ),
        ):
            p.start()
            self.addCleanup(p.stop)
        from see_spot import bleedthrough_api as api

        warm = mock.patch.object(api, "warm_atlas")
        self.warm = warm.start()
        self.addCleanup(warm.stop)

    def test_detect_tiles_mode(self):
        """A raw-tile folder answers in tile mode with the first tile."""
        r = self.client.post(
            "/api/bleedthrough/detect", json={"base_path": BASE}
        )
        self.assertEqual(r.status_code, 200, r.text)
        # the mosaic of the channel the page shows first starts building
        self.warm.assert_called_once_with(BASE, "561")
        d = r.json()
        self.assertEqual(d["mode"], "tiles")
        self.assertEqual(d["tile"], T0)
        self.assertEqual([t["name"] for t in d["tiles"]], [T0, T1])
        self.assertEqual(d["incomplete"], [T2])
        self.assertEqual([c["name"] for c in d["channels"]], ["488", "561"])

    def test_detect_fused_mode(self):
        """Without tiles the fused search runs as before."""
        chans = [
            zr.ChannelInfo(
                name=c, zarr_path=f"s3://b/ch_{c}.zarr", info=info()
            )
            for c in ("488", "561")
        ]
        with (
            mock.patch.object(zr, "detect_tiles", return_value={"tiles": []}),
            mock.patch.object(zr, "detect_channels", return_value=chans),
        ):
            r = self.client.post(
                "/api/bleedthrough/detect", json={"base_path": "s3://b/f"}
            )
        self.assertEqual(r.json()["mode"], "fused")
        self.assertNotIn("tiles", r.json())

    def test_detect_errors(self):
        """No path is a 400, bad metadata a 422, other failures a 502."""
        api = "/api/bleedthrough/detect"
        self.assertEqual(
            self.client.post(api, json={"base_path": " "}).status_code, 400
        )
        for err, code in (
            (zs.ZarrMetadataError("bad"), 422),
            (OSError("network"), 502),
        ):
            with mock.patch.object(zr, "detect_tiles", side_effect=err):
                r = self.client.post(api, json={"base_path": BASE})
            self.assertEqual(r.status_code, code)

    def test_tile_info(self):
        """One tile's pyramid; an unknown tile is a 422."""
        api = "/api/bleedthrough/tile-info"
        r = self.client.get(api, params={"base_path": BASE, "tile": T1})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual((r.json()["mode"], r.json()["tile"]), ("tiles", T1))
        r = self.client.get(api, params={"base_path": BASE, "tile": T2})
        self.assertEqual(r.status_code, 422)
        with mock.patch.object(
            zr, "tile_channels", side_effect=OSError("network")
        ):
            r = self.client.get(api, params={"base_path": BASE, "tile": T1})
        self.assertEqual(r.status_code, 502)


class TestTileSampling(unittest.TestCase):
    """Regions picked on raw tiles."""

    def setUp(self):
        """Mock the tile channels and the region reader."""
        self.calls = []
        rng = np.random.default_rng(0)

        def channels(base, tile):
            """Two channels per tile; tile name in the URI."""
            return [
                zr.ChannelInfo(
                    name=c, zarr_path=f"{base}/{tile}_ch_{c}", info=info()
                )
                for c in ("561", "488")
            ]

        def extract(wanted, regions, size, level, on_progress):
            """Random blocks; the origin encodes the region centre."""
            self.calls.append((wanted[0].zarr_path, regions))
            n = len(regions) * len(wanted)
            on_progress(n, n)
            blocks = [
                {
                    c.name: rng.gamma(2, 50, size).astype(np.uint16)
                    for c in wanted
                }
                for _ in regions
            ]
            return blocks, [tuple(r) for r in regions]

        for p in (
            mock.patch.object(pv.zarr_reader, "tile_channels", channels),
            mock.patch.object(
                pv.zarr_reader, "extract_region_blocks", side_effect=extract
            ),
            mock.patch.object(
                pv.zarr_reader,
                "level_scale_factors",
                return_value=(2.0, 2.0, 2.0),
            ),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_grouped_by_tile_in_order(self):
        """One read per tile; blocks keep the request order and tile."""
        regions = [
            {"tile": T1, "center": [10, 20, 30]},
            {"tile": T0, "center": [1, 2, 3]},
            {"tile": T1, "center": [40, 50, 60]},
        ]
        seen = []
        res = pv.sample_regions(
            BASE,
            ["488", "561"],
            regions,
            [8, 8, 8],
            level=1,
            cap=14,
            progress=lambda *a: seen.append(a),
            mode="tiles",
        )
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(self.calls[0][0].startswith(f"{BASE}/{T1}"))
        self.assertEqual(self.calls[0][1], [[10, 20, 30], [40, 50, 60]])
        self.assertEqual(seen[-1], ("reading blocks", 6, 6))
        self.assertEqual([b["tile"] for b in res["blocks"]], [T1, T0, T1])
        self.assertEqual(
            [b["origin_l0"] for b in res["blocks"]],
            [[10, 20, 30], [1, 2, 3], [40, 50, 60]],
        )
        self.assertEqual(
            res["blocks"][1]["zarr"]["488"], f"{BASE}/{T0}_ch_488"
        )
        self.assertEqual((res["mode"], res["level"]), ("tiles", 1))
        self.assertEqual(res["n"], 3 * 14)
        self.assertIn("r_561", res["columns"])
        self.assertIn("bin", res["columns"])

    def test_missing_channel(self):
        """A channel the tile lacks is an error naming the tile."""
        with self.assertRaisesRegex(ValueError, T0):
            pv.sample_regions(
                BASE,
                ["488", "638"],
                [{"tile": T0, "center": [0, 0, 0]}],
                [8, 8, 8],
                mode="tiles",
            )

    def test_endpoint(self):
        """POST /sample in tile mode; malformed regions are a 400."""
        client = TestClient(app)
        api = "/api/bleedthrough"
        body = {
            "base_path": BASE,
            "mode": "tiles",
            "channels": ["488", "561"],
            "regions": [[1, 2, 3]],
        }
        self.assertEqual(
            client.post(api + "/pipeline/sample", json=body).status_code, 400
        )
        body["regions"] = [{"tile": T0, "center": [4, 5, 6]}]
        body["block_size"] = 8
        body["cap"] = 7
        job = client.post(api + "/pipeline/sample", json=body).json()["job_id"]
        for _ in range(200):
            st = client.get(api + "/run-status", params={"job_id": job})
            if st.json().get("state") == "done":
                break
            time.sleep(0.02)
        res = st.json()["result"]
        self.assertEqual(res["blocks"][0]["tile"], T0)
        self.assertEqual(res["n"], 7)


if __name__ == "__main__":
    unittest.main()


def zarray(shape=(1, 1, 32, 32, 32), chunks=(1, 1, 32, 32, 32), **kw):
    """``.zarray`` of a raw-tile level (blosc zstd, like the real tiles)."""
    meta = {
        "chunks": list(chunks),
        "compressor": {
            "id": "blosc", "cname": "zstd", "clevel": 3,
            "shuffle": 1, "blocksize": 0,
        },
        "dimension_separator": "/",
        "dtype": "<u2",
        "fill_value": 0,
        "filters": None,
        "order": "C",
        "shape": list(shape),
        "zarr_format": 2,
    }
    meta.update(kw)
    return meta


class TestThumbFastPath(unittest.TestCase):
    """Middle planes read as raw chunk objects, zarr only as fallback."""

    def setUp(self):
        """Store of 5-D tiles: level 1 is (1,1,32,40,52), chunks 16^3."""
        from numcodecs import get_codec

        zr._tiles_cache.clear()
        self.addCleanup(zr._tiles_cache.clear)
        self.meta = zarray((1, 1, 32, 40, 52), (1, 1, 16, 16, 16))
        codec = get_codec(self.meta["compressor"])
        rng = np.random.default_rng(0)
        self.full, self.objects, self.opened = {}, {}, []
        for tile in (T0, T1):
            arr = rng.integers(0, 4000, (1, 1, 32, 40, 52), dtype=np.uint16)
            self.full[tile] = arr
            for cy in range(3):
                for cx in range(4):
                    chunk = np.zeros((1, 1, 16, 16, 16), np.uint16)
                    part = arr[:, :, 16:32, 16 * cy:16 * cy + 16,
                               16 * cx:16 * cx + 16]
                    chunk[..., : part.shape[3], : part.shape[4]] = part
                    key = (f"HCR_1/SPIM/{tile}_ch_561.ome.zarr/1/"
                           f"0/0/1/{cy}/{cx}")
                    self.objects[key] = codec.encode(chunk)

        def open_level(uri, level):
            """zarr fallback: the full level array."""
            self.opened.append(uri)
            return self.full[T0 if T0 in uri else T1]

        for p in (
            mock.patch.object(
                zs.s3_handler, "list_prefixes", return_value=listing()
            ),
            mock.patch.object(
                zs.zarr_store, "read_multiscale_metadata", return_value=info()
            ),
            mock.patch.object(
                zs.zarr_store, "_get_json", side_effect=lambda b, k: self.meta
            ),
            mock.patch.object(
                zs.s3_handler,
                "get_object",
                side_effect=lambda key, bucket_name: self.objects.get(key),
            ),
            mock.patch.object(zs.zarr_store, "open_level", open_level),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_chunks_assembled(self):
        """2-D plane from 3x4 chunks (edge chunks cut) == array slice."""
        got = zr.tile_thumbnails(BASE, "561")
        for tile in (T0, T1):
            np.testing.assert_array_equal(got[tile], self.full[tile][0, 0, 16])
        self.assertEqual(self.opened, [])

    def test_missing_chunk_falls_back(self):
        """A missing chunk object -> that tile is read through zarr."""
        self.objects = {
            k: v for k, v in self.objects.items() if T1 not in k or "2/3" not in k
        }
        got = zr.tile_thumbnails(BASE, "561")
        np.testing.assert_array_equal(got[T1], self.full[T1][0, 0, 16])
        self.assertEqual(len(self.opened), 1)
        self.assertIn(T1, self.opened[0])

    def test_filters_use_zarr(self):
        """Filters or F order -> no fast path; no tiles -> empty."""
        self.meta["filters"] = [{"id": "delta", "dtype": "<u2"}]
        got = zr.tile_thumbnails(BASE, "561")
        np.testing.assert_array_equal(got[T0], self.full[T0][0, 0, 16])
        self.assertEqual(len(self.opened), 2)
        self.assertEqual(zr.tile_thumbnails(BASE, "999"), {})

    def test_uncompressed(self):
        """No compressor: chunk bytes are the raw array."""
        self.meta["compressor"] = None
        self.objects = {
            k: self.full[T0 if T0 in k else T1][
                :, :, 16:32, 16 * int(k[-3]):16 * int(k[-3]) + 16,
                16 * int(k[-1]):16 * int(k[-1]) + 16,
            ].copy().tobytes()
            for k in self.objects if k.endswith("0/0")
        }
        self.meta["shape"] = [1, 1, 32, 16, 16]
        plane = zr._plane_from_chunks(
            f"{BASE}/{T0}_ch_561.ome.zarr", 1, self.meta,
            ("t", "c", "z", "y", "x"), 16,
        )
        np.testing.assert_array_equal(plane, self.full[T0][0, 0, 16, :16, :16])


class TestTileAtlas(unittest.TestCase):
    """The mosaic: one PNG of all tiles' coarsest middle slices."""

    def setUp(self):
        """Mock the listing, metadata and reads; clear the caches."""
        from see_spot import bleedthrough_api as api

        self.api = api
        zr._tiles_cache.clear()
        api._thumbs_cache.clear()
        self.addCleanup(zr._tiles_cache.clear)
        self.addCleanup(api._thumbs_cache.clear)
        self.reads = []

        def open_level(uri, level):
            """Level-1 array; tile T1 is brighter in its middle slice."""
            self.reads.append((uri, level))
            arr = np.zeros((1, 1, 32, 32, 32), np.uint16)
            arr[0, 0, 16, :, 16:] = 500 if T1 in uri else 100
            return arr

        for p in (
            mock.patch.object(
                zs.s3_handler, "list_prefixes", return_value=listing()
            ),
            mock.patch.object(
                zs.zarr_store, "read_multiscale_metadata", return_value=info()
            ),
            mock.patch.object(zs.zarr_store, "open_level", open_level),
            # no chunk objects -> every tile takes the zarr fallback
            mock.patch.object(
                zs.zarr_store, "_get_json", return_value=zarray()
            ),
            mock.patch.object(zs.s3_handler, "get_object", return_value=None),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_thumbnails(self):
        """Complete tiles only, coarsest level, middle z."""
        got = zr.tile_thumbnails(BASE, "561")
        self.assertEqual(sorted(got), [T0, T1])
        self.assertEqual(got[T1].shape, (32, 32))
        self.assertEqual(int(got[T1].max()), 500)
        self.assertEqual({lvl for _, lvl in self.reads}, {1})

    def test_atlas_layout_and_cache(self):
        """Tile (x, y) at column x, row y; cached per path + channel."""
        from io import BytesIO

        from PIL import Image

        body = self.api.tile_atlas(BASE, "561", cell=16)
        img = np.asarray(Image.open(BytesIO(body)))
        self.assertEqual(img.shape, (3 * 16, 2 * 16))  # ny 3, nx 2
        t1 = img[32:48, 16:32]  # T1 = X1 Y2
        self.assertEqual(int(t1[:, 8:].min()), 255)  # bright half
        self.assertEqual(int(t1[:, :8].max()), 0)
        self.assertEqual(int(img[16:32, :].max()), 0)  # no tile at y 1
        n = len(self.reads)
        self.assertIs(self.api.tile_atlas(BASE + "/", "561", cell=16), body)
        self.assertEqual(len(self.reads), n)

    def test_endpoint(self):
        """PNG with the cell size; a failure is a 502."""
        client = TestClient(app)
        api = "/api/bleedthrough/tile-thumbs"
        r = client.get(api, params={"base_path": BASE, "channel": "488"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "image/png")
        self.assertEqual(r.headers["x-cell"], str(self.api.THUMB_CELL))
        with mock.patch.object(
            zr, "tile_thumbnails", side_effect=OSError("network")
        ):
            r = client.get(api, params={"base_path": BASE, "channel": "561"})
        self.assertEqual(r.status_code, 502)


class TestTileAtlasWarm(TestTileAtlas):
    """Detect starts the build; a request during the build waits for it."""

    def test_warm_then_request(self):
        """One build for warm + request; a failed warm is rebuilt."""
        import threading

        gate = threading.Event()
        calls = []
        real = zr.tile_thumbnails

        def slow(base, ch):
            """Hold the warm build until the request is waiting."""
            calls.append(ch)
            gate.wait(5)
            return real(base, ch)

        with mock.patch.object(zr, "tile_thumbnails", slow):
            self.api.warm_atlas(BASE, "561")
            self.api.warm_atlas(BASE, "561")  # already running: no-op
            got = []
            t = threading.Thread(
                target=lambda: got.append(self.api.tile_atlas(BASE, "561"))
            )
            t.start()
            gate.set()
            t.join(5)
        self.assertEqual(calls, ["561"])
        self.assertIs(got[0], self.api._thumbs_cache[(BASE, "561")])
        self.api.warm_atlas(BASE, "561")  # cached: no-op
        self.assertEqual(self.api._atlas_inflight, {})

        def boom(base, ch):
            """A warm build that fails."""
            raise OSError("network")

        with mock.patch.object(zr, "tile_thumbnails", boom):
            self.api.warm_atlas(BASE, "488")
            fut = self.api._atlas_inflight.get((BASE, "488"))
            with self.assertRaises(OSError):
                fut.result(5)
        with mock.patch.object(
            self.api, "_atlas_inflight", {(BASE, "488"): fut}
        ):
            body = self.api.tile_atlas(BASE, "488")
        self.assertTrue(body.startswith(b"\x89PNG"))


class TestTileAtlasEdges(TestTileAtlas):
    """A tile without a slice stays black; the cache is bounded."""

    def test_missing_and_eviction(self):
        """Only T0 read -> T1 cell empty; cache keeps the last 8."""
        from io import BytesIO

        from PIL import Image

        plane = np.full((32, 32), 7, np.uint16)
        plane[0, 0] = 9
        with mock.patch.object(
            zr, "tile_thumbnails", return_value={T0: plane}
        ):
            img = np.asarray(
                Image.open(BytesIO(self.api.tile_atlas(BASE, "x", cell=16)))
            )
            self.assertEqual(int(img[32:48, 16:32].max()), 0)
            for k in range(self.api._THUMBS_LIMIT + 1):
                self.api.tile_atlas(BASE, f"c{k}", cell=16)
        self.assertEqual(len(self.api._thumbs_cache), self.api._THUMBS_LIMIT)
