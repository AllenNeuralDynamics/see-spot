"""Tests for the bleed-through Neuroglancer link (range and layout).

No network: zarr reads and metadata are replaced by in-memory arrays.
"""

import json
import unittest
from unittest import mock
from urllib.parse import unquote, urlparse

import numpy as np
from fastapi.testclient import TestClient

from see_spot import ng_utils
from see_spot import zarr_reader as zr
from see_spot import zarr_store as zs
from see_spot.app import app

PATHS = [
    f"s3://bucket/ds/Tile_X_0000_Y_0000_Z_0000_ch_{c}.ome.zarr"
    for c in ("488", "561")
]


def info():
    """Two-level pyramid, y and x halve, z kept."""
    return zs.MultiscaleInfo(
        zarr_path=PATHS[0],
        levels=[
            zs.LevelInfo("0", (64, 512, 512), (1.0, 0.5, 0.5), (32,) * 3),
            zs.LevelInfo("1", (64, 256, 256), (1.0, 1.0, 1.0), (32,) * 3),
        ],
        axis_names=("t", "c", "z", "y", "x"),
        dtype="<u2",
        chunks_zyx=(32, 32, 32),
        translation_zyx=(0.0, 0.0, 0.0),
    )


def state_of(url):
    """Neuroglancer state of a direct link."""
    return json.loads(unquote(urlparse(url).fragment.lstrip("!")))


class TestMinMax(unittest.TestCase):
    """Range of a link = min-max of a cube around the voxel."""

    def test_minmax_around(self):
        """Cube at level 1 around the voxel, clamped to the volume."""
        level1 = np.zeros((1, 1, 64, 256, 256), np.uint16) + 100
        level1[0, 0, 10, 20, 30] = 7  # inside the cube
        level1[0, 0, 10, 20, 31] = 900
        level1[0, 0, 63, 255, 255] = 5000  # outside the cube
        opened = []

        def open_level(path, lvl):
            """Record the level read."""
            opened.append(lvl)
            return level1

        with (
            mock.patch.object(
                zs.zarr_store, "read_multiscale_metadata", return_value=info()
            ),
            mock.patch.object(zs.zarr_store, "open_level", open_level),
        ):
            got = zr.minmax_around(PATHS, [10, 40, 60], side=32)
        self.assertEqual(got, {p: (7.0, 900.0) for p in PATHS})
        self.assertEqual(opened, [1, 1])


class TestLink(unittest.TestCase):
    """Direct builder and the endpoint."""

    def test_pair_link(self):
        """Ranges, layout, visibility, metres, marker at the voxel."""
        st = state_of(
            ng_utils.create_pair_link(
                PATHS,
                [1.0, 0.5, 0.5],
                [10, 40, 60],
                visible_channels=["561"],
                ranges={PATHS[0]: (7.0, 900.0)},
            )
        )
        self.assertEqual(st["layout"], "xy")
        self.assertEqual(st["position"], [60, 40, 10, 0])
        self.assertEqual(st["dimensions"]["x"], [5e-07, "m"])
        self.assertEqual(st["dimensions"]["z"], [1e-06, "m"])
        imgs = [lay for lay in st["layers"] if lay["type"] == "image"]
        self.assertEqual(
            [lay["shaderControls"]["normalized"]["range"] for lay in imgs],
            [[7.0, 900.0], [90, 1200]],
        )
        self.assertEqual([lay["visible"] for lay in imgs], [False, True])
        ann = st["layers"][-1]["annotations"][0]["point"]
        self.assertEqual(ann, [60, 40, 10, 0.5, 0])
        with self.assertRaisesRegex(ValueError, "no channel"):
            ng_utils.create_pair_link(["s3://b/x.zarr"], [1, 1, 1], [0, 0, 0])

    def test_same_layers_as_old_builder(self):
        """Source, shader and blending match create_link_no_upload."""
        new = state_of(
            ng_utils.create_pair_link(PATHS, [1.0, 0.5, 0.5], [3, 2, 1])
        )
        old = state_of(
            ng_utils.create_link_no_upload(
                PATHS,
                resolution_zyx=[1.0, 0.5, 0.5],
                position=[1, 2, 3, 0],
                point_annotation=[1, 2, 3, 0.5, 0],
                annotation_color="#FFFF00",
                cross_section_scale=0.2,
                spot_id=0,
            )
        )
        self.assertEqual(new["dimensions"], old["dimensions"])
        keys = ("source", "shader", "blend", "name", "localDimensions")
        for a, b in zip(new["layers"], old["layers"]):
            self.assertEqual(
                {k: a.get(k) for k in keys}, {k: b.get(k) for k in keys}
            )
        self.assertEqual(new["layers"][-1], old["layers"][-1])

    def test_endpoint(self):
        """Min-max ranges + y-x view; fallbacks keep the link working."""
        client = TestClient(app)
        body = {
            "zarr_paths": PATHS,
            "position": [10, 40, 60],
            "channels": ["488"],
        }
        meta = mock.patch.object(
            zs.zarr_store, "read_multiscale_metadata", return_value=info()
        )
        with (
            mock.patch.object(
                zr,
                "minmax_around",
                return_value={p: (1.0, 2.0) for p in PATHS},
            ) as mm,
            meta,
        ):
            r = client.post("/api/bleedthrough/ng-link", json=body)
        mm.assert_called_once_with(PATHS, [10, 40, 60])
        st = state_of(r.json()["url"])
        self.assertEqual(st["layout"], "xy")
        self.assertEqual(st["dimensions"]["y"], [5e-07, "m"])
        imgs = [lay for lay in st["layers"] if lay.get("type") == "image"]
        self.assertEqual(
            [lay["shaderControls"]["normalized"]["range"] for lay in imgs],
            [[1.0, 2.0], [1.0, 2.0]],
        )
        with (
            mock.patch.object(
                zr, "minmax_around", side_effect=OSError("network")
            ),
            mock.patch.object(
                zs.zarr_store,
                "read_multiscale_metadata",
                side_effect=zs.ZarrMetadataError("bad"),
            ),
            mock.patch.object(
                ng_utils,
                "read_zarr_resolution_boto",
                return_value=[2.0, 0.5, 0.5],
            ),
        ):
            r = client.post("/api/bleedthrough/ng-link", json=body)
        st = state_of(r.json()["url"])
        self.assertEqual(
            st["layers"][0]["shaderControls"]["normalized"]["range"],
            [90, 1200],
        )
        self.assertEqual(st["dimensions"]["z"], [2e-06, "m"])
        with (
            mock.patch.object(zr, "minmax_around", return_value={}),
            mock.patch.object(
                zs.zarr_store, "read_multiscale_metadata", return_value=info()
            ),
        ):
            bad = dict(body, zarr_paths=["s3://b/x.zarr"])
            r = client.post("/api/bleedthrough/ng-link", json=bad)
        self.assertEqual(r.status_code, 500)


if __name__ == "__main__":
    unittest.main()
