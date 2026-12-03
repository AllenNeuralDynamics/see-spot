"""HTTP endpoints of the bleed-through page: the raw-tile viewer.

The page shows the output of the spim-blind-unmixing package against
the data it was computed from. This module serves the data side: the
tiles (``/detect``, ``/tile-info``), the tile mosaic (``/tile-thumbs``),
the slice viewer (``/slab``) and Neuroglancer links (``/ng-link``). The
package result itself is served by :mod:`pipeline_view`. Nothing here
estimates bleed-through.
"""

import logging
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse, Response
from PIL import Image
from starlette.concurrency import run_in_threadpool

from see_spot import ng_utils, zarr_reader
from see_spot.compress import accepts_gzip, encoded_response, gzip_bytes
from see_spot.zarr_store import ZarrMetadataError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/bleedthrough", tags=["bleedthrough"])

# Thumbnail contrast window, as percentiles of the plane.
DEFAULT_LOW_PCT = 0.5
DEFAULT_HIGH_PCT = 99.5

# Guards the atlas cache and the builds in flight.
_atlas_lock = Lock()


def _stretch(
    plane: np.ndarray,
    low_pct: float = DEFAULT_LOW_PCT,
    high_pct: float = DEFAULT_HIGH_PCT,
) -> np.ndarray:
    """Contrast-stretch a 2-D array to 8 bits between two percentiles.

    Args:
        plane: Image data.
        low_pct: Percentile mapped to black.
        high_pct: Percentile mapped to white.

    Returns:
        uint8 array of the same shape.
    """
    data = np.asarray(plane, dtype=np.float32)
    low_pct = float(np.clip(low_pct, 0.0, 100.0))
    high_pct = float(np.clip(high_pct, 0.0, 100.0))
    if high_pct <= low_pct:
        low_pct, high_pct = DEFAULT_LOW_PCT, DEFAULT_HIGH_PCT
    low, high = np.percentile(data, (low_pct, high_pct))
    if not np.isfinite(high) or high <= low:
        low, high = float(data.min()), float(max(data.max(), data.min() + 1))
    scaled = np.clip((data - low) / (high - low), 0.0, 1.0)
    return (scaled * 255).astype(np.uint8)


def _volume_payload(base_path: str, channels) -> Dict[str, Any]:
    """Channel list and pyramid of one volume (fused, or one raw tile).

    Args:
        base_path: Path the user gave.
        channels: Channel infos on one grid.

    Returns:
        ``base_path``, ``channels`` (name, zarr path, shape), the shared
        shape, voxel size, chunks and per-level shapes.
    """
    first = channels[0].info
    return {
        "base_path": base_path,
        "channels": [
            {
                "name": c.name,
                "zarr_path": c.zarr_path,
                "shape_zyx": [int(v) for v in c.info.shape_zyx],
            }
            for c in channels
        ],
        "shape_zyx": [int(v) for v in first.shape_zyx],
        "voxel_size_zyx": [float(v) for v in first.voxel_size_zyx],
        "lateral_voxel_um": first.lateral_voxel_um,
        "chunks_zyx": [int(v) for v in first.chunks_zyx],
        "levels": [
            {
                "level": index,
                "shape_zyx": [int(v) for v in level.shape_zyx],
                "chunks_zyx": [int(v) for v in level.chunks_zyx],
                "voxel_um": [float(v) for v in level.scale_zyx],
            }
            for index, level in enumerate(first.levels)
        ],
    }


def _detect(base_path: str) -> Dict[str, Any]:
    """Detect a raw-tile folder first, then a fused volume.

    Args:
        base_path: ``s3://`` URI typed by the user.

    Returns:
        The fused payload with ``mode: "fused"``, or, for raw tiles, the
        payload of the first tile with ``mode: "tiles"``, ``tile``,
        ``tiles``, ``grid`` and ``incomplete``.
    """
    tiles = zarr_reader.detect_tiles(base_path)
    if tiles["tiles"]:
        # The page shows the second channel first (bleedthrough.js
        # applyVolume); build its mosaic while the metadata is read.
        names = tiles["channels"]
        warm_atlas(base_path, names[1] if len(names) > 1 else names[0])
        first = tiles["tiles"][0]["name"]
        channels = zarr_reader.tile_channels(base_path, first)
        out = _volume_payload(base_path, channels)
        out.update(
            mode="tiles",
            tile=first,
            tiles=tiles["tiles"],
            grid=tiles["grid"],
            incomplete=tiles["incomplete"],
        )
        return out
    channels = zarr_reader.detect_channels(base_path)
    zarr_reader.validate_common_grid(channels)
    out = _volume_payload(base_path, channels)
    out["mode"] = "fused"
    return out


@router.post("/detect")
async def detect(payload: Dict[str, Any]):
    """Enumerate channels and grid metadata for a fused directory or raw tiles.

    Args:
        payload: JSON body carrying ``base_path``.

    Returns:
        See :func:`_detect`.
    """
    base_path = (payload or {}).get("base_path", "").strip()
    if not base_path:
        return JSONResponse(
            status_code=400, content={"error": "base_path is required"}
        )
    try:
        return await run_in_threadpool(_detect, base_path)
    except ZarrMetadataError as err:
        logger.warning("detect failed for %s: %s", base_path, err)
        return JSONResponse(status_code=422, content={"error": str(err)})
    except Exception as err:
        logger.error("detect failed for %s: %s", base_path, err)
        return JSONResponse(status_code=502, content={"error": str(err)})


@router.get("/tile-info")
async def tile_info(base_path: str = Query(...), tile: str = Query(...)):
    """Channels and pyramid of one raw tile (see :func:`_volume_payload`).

    Args:
        base_path: ``s3://`` URI of the raw-tile folder.
        tile: Tile name.

    Returns:
        The payload with ``mode: "tiles"`` and ``tile``, or an error.
    """
    try:
        channels = await run_in_threadpool(
            zarr_reader.tile_channels, base_path, tile
        )
    except ZarrMetadataError as err:
        return JSONResponse(status_code=422, content={"error": str(err)})
    except Exception as err:
        logger.error("tile-info failed for %s %s: %s", base_path, tile, err)
        return JSONResponse(status_code=502, content={"error": str(err)})
    out = _volume_payload(base_path, channels)
    out.update(mode="tiles", tile=tile)
    return out


THUMB_CELL = 64  # atlas pixels per tile in the mosaic
_thumbs_cache: "OrderedDict[Tuple[str, str], bytes]" = OrderedDict()
_THUMBS_LIMIT = 8


_atlas_inflight: Dict[Tuple[str, str], Any] = {}  # key -> Future (warm)
_warm_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="atlas")


def tile_atlas(base_path: str, channel: str, cell: int = THUMB_CELL) -> bytes:
    """One PNG holding every tile's thumbnail at its grid position.

    Tile ``(x, y)`` fills the ``cell`` x ``cell`` square at column x,
    row y (centred, aspect kept, strided down to fit), each stretched on
    its own. Cached per path and channel; a build that
    :func:`warm_atlas` already started is awaited, not repeated.

    Args:
        base_path: ``s3://`` URI of the raw-tile folder.
        channel: Channel name.
        cell: Square size of one tile, pixels.

    Returns:
        PNG bytes of ``(ny * cell, nx * cell)``.
    """
    key = (base_path.rstrip("/"), str(channel))
    with _atlas_lock:
        hit = _thumbs_cache.get(key)
        running = _atlas_inflight.get(key)
    if hit is not None:
        return hit
    if running is not None:
        try:
            return running.result()
        except Exception:  # the warm build failed: build here and report
            pass
    return _build_atlas(base_path, channel, cell)


def warm_atlas(base_path: str, channel: str) -> None:
    """Start building the atlas in the background (no-op when cached).

    ``/detect`` calls it as soon as it knows the tiles, so the mosaic
    does not wait for the rest of the detect payload plus a second
    request.

    Args:
        base_path: ``s3://`` URI of the raw-tile folder.
        channel: Channel name the page will show first.
    """
    key = (base_path.rstrip("/"), str(channel))
    with _atlas_lock:
        if key in _thumbs_cache or key in _atlas_inflight:
            return
        future = _warm_pool.submit(_build_atlas, base_path, channel, THUMB_CELL)
        _atlas_inflight[key] = future

    def _done(_):
        """Forget the finished build (its result is in the cache)."""
        with _atlas_lock:
            _atlas_inflight.pop(key, None)

    future.add_done_callback(_done)


def _build_atlas(base_path: str, channel: str, cell: int) -> bytes:
    """Read the thumbnails and write the atlas PNG (see :func:`tile_atlas`).

    Args:
        base_path: ``s3://`` URI of the raw-tile folder.
        channel: Channel name.
        cell: Square size of one tile, pixels.

    Returns:
        PNG bytes, also stored in the cache.
    """
    key = (base_path.rstrip("/"), str(channel))
    info = zarr_reader.detect_tiles(base_path)
    planes = zarr_reader.tile_thumbnails(base_path, channel)
    grid = info["grid"]
    atlas = np.zeros((grid["ny"] * cell, grid["nx"] * cell), np.uint8)
    for tile in info["tiles"]:
        plane = planes.get(tile["name"])
        if plane is None:
            continue
        step = max(1, -(-max(plane.shape) // cell))
        small = _stretch(plane[::step, ::step])
        h, w = small.shape
        y0 = tile["y"] * cell + (cell - h) // 2
        x0 = tile["x"] * cell + (cell - w) // 2
        y1, x1 = y0 + h, x0 + w
        atlas[y0:y1, x0:x1] = small
    buffer = BytesIO()
    Image.fromarray(atlas, mode="L").save(buffer, format="PNG")
    body = buffer.getvalue()
    with _atlas_lock:
        _thumbs_cache[key] = body
        while len(_thumbs_cache) > _THUMBS_LIMIT:
            _thumbs_cache.popitem(last=False)
    return body


@router.get("/tile-thumbs")
async def tile_thumbs(base_path: str = Query(...), channel: str = Query(...)):
    """Mosaic of all raw tiles of one channel, as one PNG.

    Args:
        base_path: ``s3://`` URI of the raw-tile folder.
        channel: Channel name.

    Returns:
        PNG (see :func:`tile_atlas`; cell size in ``X-Cell``), or an
        error.
    """
    try:
        body = await run_in_threadpool(tile_atlas, base_path, channel)
    except Exception as err:
        logger.error("tile-thumbs failed for %s: %s", base_path, err)
        return JSONResponse(status_code=502, content={"error": str(err)})
    return Response(
        content=body,
        media_type="image/png",
        headers={
            "Cache-Control": "public, max-age=3600",
            "X-Cell": str(THUMB_CELL),
        },
    )


@router.get("/slab")
async def slab(
    request: Request,
    zarr_path: str = Query(...),
    plane: str = Query("XY"),
    start: int = Query(0),
    count: int = Query(32),
    level: Optional[int] = Query(None),
    target_px: int = Query(320),
    crop: Optional[str] = Query(None),
):
    """Serve a run of viewer planes as raw little-endian uint16.

    Raw rather than PNG, and a slab rather than a plane, because both
    of the viewer's slow paths are round trips. Sixteen-bit samples let
    the browser re-window the contrast with no request at all, and
    consecutive planes share chunks so the slab costs about what one
    plane costs. After this lands, scrubbing and contrast are local.

    Args:
        request: The request (gzip when the client accepts it; raw
            uint16 planes compress about 3x).
        zarr_path: ``s3://`` URI of the channel's zarr group.
        plane: ``XY``, ``ZY`` or ``ZX``.
        start: First index along the fixed axis, in level voxels.
        count: How many planes to return.
        level: Pyramid level; auto-selected when omitted.
        target_px: Longest side of a plane after decimation.
        crop: Optional ``"row0,row1,col0,col1"`` in level voxels, to
            spend the resolution budget on the imaged region instead of
            the empty margin around it.

    Returns:
        ``application/octet-stream`` of ``count * rows * cols`` uint16,
        with the geometry in the headers.
    """
    box = None
    if crop:
        try:
            box = [int(v) for v in crop.split(",")]
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"error": "crop must be 'row0,row1,col0,col1'"},
            )
        if len(box) != 4:
            return JSONResponse(
                status_code=400,
                content={"error": "crop must be 'row0,row1,col0,col1'"},
            )
    try:
        data, chosen, shape, step = await run_in_threadpool(
            zarr_reader.read_slab,
            zarr_path,
            plane,
            start,
            count,
            level,
            target_px,
            box,
        )
    except Exception as err:
        logger.error("slab failed for %s: %s", zarr_path, err)
        return JSONResponse(status_code=502, content={"error": str(err)})

    body = np.ascontiguousarray(data, dtype="<u2").tobytes()
    zipped = accepts_gzip(request)
    if zipped:
        body = await run_in_threadpool(gzip_bytes, body)
    return encoded_response(
        body,
        zipped,
        "application/octet-stream",
        {
            # Immutable for a given URL, so re-visiting a slab during a
            # session never touches the network again.
            "Cache-Control": "public, max-age=3600",
            "X-Slab-Shape": ",".join(str(int(v)) for v in data.shape),
            "X-Zarr-Level": str(chosen),
            "X-Level-Shape": ",".join(str(int(v)) for v in shape),
            "X-Step": str(int(step)),
            "X-Start": str(int(start)),
        },
    )


def _voxel_um(zarr_path: str) -> List[float]:
    """Level-0 voxel size of a zarr (cached metadata; boto fallback).

    Args:
        zarr_path: ``s3://`` URI.

    Returns:
        z, y, x in micrometres.
    """
    try:
        info = zarr_reader.zarr_store.read_multiscale_metadata(zarr_path)
        return [float(v) for v in info.voxel_size_zyx]
    except ZarrMetadataError:
        return list(ng_utils.read_zarr_resolution_boto(zarr_path))


@router.post("/ng-link")
async def ng_link(payload: Dict[str, Any]):
    """Build a Neuroglancer link centred on one voxel.

    Args:
        payload: JSON body with ``zarr_paths`` and a ``position`` given
            as level-0 ``[z, y, x]``. An optional ``channels`` list
            names the channels to start visible; the rest load hidden.
            The link opens in the y-x view (``layout``, default
            ``"xy"``), and each layer's display range is the min-max of
            a cube around the voxel (the fixed range if the read fails).

    Returns:
        A dict holding the Neuroglancer ``url``.
    """
    body = payload or {}
    paths = body.get("zarr_paths") or []
    position = body.get("position") or []
    # A click comes from one panel, so only that pair is worth showing.
    # Opening every channel at once blends them into an unreadable
    # composite, which is the opposite of what the click asked.
    visible = body.get("channels") or None
    if not paths or len(position) != 3:
        return JSONResponse(
            status_code=400,
            content={"error": "zarr_paths and a [z,y,x] position required"},
        )

    z, y, x = (int(v) for v in position)
    try:
        ranges = await run_in_threadpool(
            zarr_reader.minmax_around, paths, [z, y, x]
        )
    except Exception as err:
        logger.warning("ng-link range read failed: %s", err)
        ranges = None
    try:
        voxel = await run_in_threadpool(_voxel_um, paths[0])
        url = ng_utils.create_pair_link(
            paths,
            voxel,
            [z, y, x],
            visible_channels=visible,
            ranges=ranges,
            layout=body.get("layout", "xy"),
            cross_section_scale=body.get("cross_section_scale", 0.2),
            annotation_color=body.get("annotation_color", "#FFFF00"),
            spot_id=body.get("spot_id", 0),
        )
    except Exception as err:
        logger.error("ng-link failed: %s", err, exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(err)})
    return {"url": url}
