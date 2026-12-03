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
    """Builder options and the endpoint."""

    def test_builder_ranges_and_layout(self):
        """Listed layers get their range; layout is set when given."""
        url = ng_utils.create_link_no_upload(
            PATHS,
            resolution_zyx=[1.0, 0.5, 0.5],
            position=[1, 2, 3, 0],
            point_annotation=[1, 2, 3, 0.5, 0],
            ranges={PATHS[0]: (7.0, 900.0)},
            layout="xy",
        )
        st = state_of(url)
        imgs = [lay for lay in st["layers"] if lay.get("type") == "image"]
        got = [lay["shaderControls"]["normalized"]["range"] for lay in imgs]
        self.assertEqual(got, [[7.0, 900.0], [90, 1200]])
        self.assertEqual(st["layout"], "xy")
        plain = state_of(
            ng_utils.create_link_no_upload(
                PATHS,
                resolution_zyx=[1.0, 0.5, 0.5],
                position=[1, 2, 3, 0],
                point_annotation=[1, 2, 3, 0.5, 0],
            )
        )
        self.assertNotIn("layout", plain)

    def test_endpoint(self):
        """Min-max ranges + y-x view; a failed read keeps the old range."""
        client = TestClient(app)
        body = {
            "zarr_paths": PATHS,
            "position": [10, 40, 60],
            "channels": ["488"],
        }
        with (
            mock.patch.object(
                zr,
                "minmax_around",
                return_value={p: (1.0, 2.0) for p in PATHS},
            ) as mm,
            mock.patch.object(
                ng_utils,
                "read_zarr_resolution_boto",
                return_value=[1.0, 0.5, 0.5],
            ),
        ):
            r = client.post("/api/bleedthrough/ng-link", json=body)
        mm.assert_called_once_with(PATHS, [10, 40, 60])
        st = state_of(r.json()["url"])
        self.assertEqual(st["layout"], "xy")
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
                ng_utils,
                "read_zarr_resolution_boto",
                return_value=[1.0, 0.5, 0.5],
            ),
        ):
            r = client.post("/api/bleedthrough/ng-link", json=body)
        st = state_of(r.json()["url"])
        self.assertEqual(
            st["layers"][0]["shaderControls"]["normalized"]["range"],
            [90, 1200],
        )


if __name__ == "__main__":
    unittest.main()
