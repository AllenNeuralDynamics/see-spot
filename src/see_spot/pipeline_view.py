"""Show a spim-blind-unmixing output folder on the bleed-through page.

The package (``spim-blind-unmixing``) estimates one bleed-through
coefficient per channel pair and writes a standard folder
``<dataset>/image_blind_spectral_unmixing/``. Its ``viewer-export`` step
adds ``viewer/points.parquet`` and ``viewer/manifest.json``: the voxels
of the blocks the coefficients were estimated from.

These endpoints serve that folder to the page (the viewer export is
optional: an ``unmixing.json`` alone gives the rays), and sample other
regions, of a fused volume or of raw tiles, with the same rule, so the
package's dye rays can be checked away from the evidence blocks too.

Point rule (identical to the package, viewer schema 1.1): values are raw
intensity minus the block median (signed, never clipped). ``r_<ch>`` is
the voxel's percentile rank in its block and channel, in tenths of a
percent; a block is sampled uniformly within strata of ``max_c r_<ch>``
(edges ``BIN_EDGES``), and the true count per stratum is kept, so the
page can show a uniform sample of the voxels above any percentile.
Bit ``c`` of ``bright`` is set where ``r_<ch> >= 950`` (above the block
p95: the harness rule). Schema 1.0 exports hold the p95 voxels only.
"""

import functools
import json
import logging
import os
import posixpath
import re
import uuid
from collections import OrderedDict
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

import fsspec
import numpy as np
import polars as pl
import yaml
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from see_spot import bleedthrough_api as api
from see_spot import zarr_reader
from see_spot.zarr_store import ZarrMetadataError

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/bleedthrough/pipeline", tags=["bleedthrough-pipeline"]
)

ROOT_NAME = "image_blind_spectral_unmixing"
VIEWER_SCHEMA = "spim-blind-unmixing-viewer/1"
UNMIXING_SCHEMA = "spim-blind-unmixing/1"
Q = 95.0
DEFAULT_CAP = 7000
QS = np.arange(1001) / 10.0  # percentiles 0, 0.1, ..., 100 (QS[950] == 95.0)
BIN_EDGES = (0, 500, 750, 900, 950, 980, 990)  # strata of max rank (tenths)
_ZONES_LIMIT = 8
_FILE_RE = re.compile(r"^[A-Za-z0-9_.\-/]+\.(png|json)$")
_POINTS_LIMIT = 4


@functools.lru_cache(maxsize=1)
def _s3_anon() -> bool:
    """Whether S3 is read anonymously.

    ``SEESPOT_S3_ANON`` (1/0) decides when set. Otherwise AWS credentials
    are used when the default chain finds some (private buckets work,
    public ones too), and anonymous access when it finds none.

    Returns:
        True for anonymous access.
    """
    env = os.environ.get("SEESPOT_S3_ANON")
    if env is not None:
        return env.strip().lower() not in ("0", "false", "no", "")
    try:
        import boto3

        return boto3.Session().get_credentials() is None
    except Exception:  # pragma: no cover - boto3 is a dependency
        return True


def _fs(path: str) -> Tuple[Any, str]:
    """File system and bare path for a local path or URI.

    Args:
        path: ``s3://bucket/prefix`` (see :func:`_s3_anon`), ``file://``
            or a local path.

    Returns:
        ``(filesystem, path)`` as returned by fsspec.
    """
    opts = {"anon": _s3_anon()} if path.startswith("s3://") else {}
    return fsspec.core.url_to_fs(path.rstrip("/"), **opts)


def _join(root: str, *parts: str) -> str:
    """Join a URI or path with ``/`` (works for S3 and local).

    Args:
        root: URI or path.
        *parts: Names to append.

    Returns:
        The joined URI or path.
    """
    return posixpath.join(root.rstrip("/"), *parts)


def _has_viewer(path: str) -> bool:
    """Whether ``path`` holds ``viewer/manifest.json``.

    Args:
        path: URI or local path.

    Returns:
        True when the manifest exists.
    """
    fs, bare = _fs(path)
    return fs.exists(_join(bare, "viewer", "manifest.json"))


_MAX_SCAN = 64  # an output folder holds a handful of entries; skip big ones


def _is_output(path: str) -> bool:
    """Whether ``path`` is an output folder (viewer export or a result).

    Args:
        path: URI or local path.

    Returns:
        True when it holds ``viewer/manifest.json`` or a
        ``<method>/unmixing.json``.
    """
    if _has_viewer(path):
        return True
    fs, bare = _fs(path)
    if not fs.isdir(bare):
        return False
    entries = fs.ls(bare, detail=False)
    if len(entries) > _MAX_SCAN:
        return False
    return any(fs.exists(_join(e, "unmixing.json")) for e in entries)


def _names_result(path: str) -> bool:
    """Whether ``path`` names one result: an ``unmixing.json`` or its folder.

    Args:
        path: URI or local path (no trailing slash).

    Returns:
        True for ``…/<method>/unmixing.json`` or ``…/<method>``.
    """
    fs, bare = _fs(path)
    if path.endswith(".json"):
        return fs.exists(bare)
    return fs.exists(_join(bare, "unmixing.json"))


def find_outputs(path: str) -> List[str]:
    """Results under a path, as the references the page passes back.

    Accepts an ``unmixing.json``, its method folder, an output folder
    (with or without a viewer export), a dataset folder holding one, or a
    root holding several dataset folders (e.g. ``<root>/s3/…`` and
    ``<root>/h804363/…``).

    Args:
        path: Local path or ``s3://`` URI typed by the user.

    Returns:
        Paths or URIs, sorted: the path itself when it names one result
        or one output folder, else the output folders below it.

    Raises:
        ValueError: If the path is empty.
    """
    path = path.strip().rstrip("/")
    if not path:
        raise ValueError("a path is required")
    if _names_result(path):
        return [path]
    for cand in (path, _join(path, ROOT_NAME)):
        if _is_output(cand):
            return [cand]
    fs, bare = _fs(path)
    found = []
    if fs.isdir(bare):
        entries = fs.ls(bare, detail=False)
        for entry in entries[:_MAX_SCAN]:
            name = entry.rstrip("/").split("/")[-1]
            cand = _join(path, name, ROOT_NAME)
            if _is_output(cand):
                found.append(cand)
    return sorted(found)


def locate(path: str) -> Tuple[str, Optional[str]]:
    """Output folder of a path, and the method when it names one result.

    Args:
        path: As for :func:`find_outputs`.

    Returns:
        ``(root, method)``; ``method`` is None for an output folder.

    Raises:
        ValueError: If none is found, or several are (pick one).
    """
    found = find_outputs(path)
    if len(found) > 1:
        raise ValueError(
            "several datasets under this path; pick one: " + ", ".join(found)
        )
    if not found:
        raise ValueError(
            f"no unmixing.json or {ROOT_NAME} output under {path.strip()}"
        )
    ref = found[0]
    if ref.endswith(".json"):
        method_dir = posixpath.dirname(ref)
        return posixpath.dirname(method_dir), posixpath.basename(method_dir)
    if _names_result(ref):
        return posixpath.dirname(ref), posixpath.basename(ref)
    return ref, None


def resolve_root(path: str) -> str:
    """The output folder of a path (see :func:`locate`).

    Args:
        path: Local path or ``s3://`` URI.

    Returns:
        The URI or path of the output folder.
    """
    return locate(path)[0]


def dataset_name(root: str) -> str:
    """Display name of an output folder (its dataset folder's name).

    Args:
        root: Output folder.

    Returns:
        The parent's name for ``…/<dataset>/image_blind_spectral_unmixing``,
        else the folder's own name.
    """
    parts = root.rstrip("/").split("/")
    return (
        parts[-2] if parts[-1] == ROOT_NAME and len(parts) > 1 else parts[-1]
    )


def _read_json(root: str, rel: str) -> Optional[Any]:
    """Read a JSON file under the output folder.

    Args:
        root: Output folder.
        rel: Relative path.

    Returns:
        The parsed JSON, or None when the file is absent.
    """
    fs, bare = _fs(root)
    p = _join(bare, rel)
    if not fs.exists(p):
        return None
    with fs.open(p, "r") as fh:
        return json.load(fh)


def methods_of(root: str) -> List[str]:
    """Method folders of the output that hold an ``unmixing.json``.

    Args:
        root: Output folder.

    Returns:
        Sorted method names.
    """
    fs, bare = _fs(root)
    out = []
    for entry in fs.ls(bare, detail=False):
        if fs.exists(_join(entry, "unmixing.json")):
            out.append(entry.rstrip("/").split("/")[-1])
    return sorted(out)


CONFIG_KEYS = ("name", "input", "channels", "level", "block", "block_voxel_um")


def read_config(root: str) -> Optional[Dict[str, Any]]:
    """Block geometry of the output's ``config.yaml`` (None when absent).

    Args:
        root: Output folder.

    Returns:
        ``name``, ``input``, ``channels``, ``level``, ``block`` and
        ``block_voxel_um`` as far as present.
    """
    fs, bare = _fs(root)
    p = _join(bare, "config.yaml")
    if not fs.exists(p):
        return None
    with fs.open(p, "r") as fh:
        cfg = yaml.safe_load(fh) or {}
    return {k: cfg[k] for k in CONFIG_KEYS if k in cfg}


def load_result(path: str) -> Dict[str, Any]:
    """Everything the page needs except the points.

    Args:
        path: An ``unmixing.json``, its method folder, an output folder,
            its dataset folder or the output root.

    Returns:
        ``root``, ``dataset``, ``manifest`` (None without a viewer
        export), ``has_points``, ``zones`` (method -> zones file),
        ``methods`` (name -> unmixing.json; only the named one when the
        path names one result), ``comparison`` (spot reference, or None),
        ``qc`` (name -> qc.json, or None), ``config`` (see
        :func:`read_config`) and ``files`` (key -> relative path of the
        summary PNGs that exist).

    Raises:
        ValueError: If the manifest or every result has an unsupported
            schema.
    """
    root, only = locate(path)
    man = _read_json(root, "viewer/manifest.json")
    if man is not None and not str(man.get("schema", "")).startswith(
        VIEWER_SCHEMA
    ):
        raise ValueError(f"unsupported viewer schema {man.get('schema')!r}")
    methods = {}
    for m in [only] if only else methods_of(root):
        rec = _read_json(root, f"{m}/unmixing.json")
        if not str(rec.get("schema", "")).startswith(UNMIXING_SCHEMA):
            logger.warning("skip %s: schema %r", m, rec.get("schema"))
            continue
        methods[m] = rec
    if not methods:
        raise ValueError(f"no <method>/unmixing.json under {root}")
    fs, bare = _fs(root)
    listed = (man or {}).get("files") or {
        "coverage": "selection/coverage.png",
        "alpha_summary": "alpha_summary.png",
    }
    files = {
        key: rel
        for key, rel in listed.items()
        if rel.endswith(".png") and fs.exists(_join(bare, rel))
    }
    return {
        "root": root,
        "dataset": dataset_name(root),
        "manifest": man,
        "has_points": man is not None,
        "zones": {
            m: rel
            for m, rel in ((man or {}).get("zones") or {}).items()
            if m in methods
        },
        "methods": methods,
        "comparison": _read_json(root, "comparison.json"),
        "qc": {m: _read_json(root, f"{m}/qc/qc.json") for m in methods},
        "config": read_config(root),
        "files": files,
    }


def rank_tenths(flat: np.ndarray) -> np.ndarray:
    """Percentile rank of every voxel in its channel, in tenths of a percent.

    ``rank >= k`` holds exactly where the value is above
    ``np.percentile(channel, k / 10)``.

    Args:
        flat: Array ``(C, N)``.

    Returns:
        ``(C, N)`` uint16 ranks, 0 to 1000.
    """
    out = np.empty(flat.shape, np.uint16)
    for c in range(flat.shape[0]):
        tab = np.percentile(flat[c], QS)
        out[c] = np.maximum(np.searchsorted(tab, flat[c], side="left") - 1, 0)
    return out


def sample_block(
    block: Dict[str, np.ndarray],
    names: Sequence[str],
    cap: int = DEFAULT_CAP,
    seed: int = 0,
) -> Dict[str, Any]:
    """Viewer points of one block (the package's rule, schema 1.1).

    Args:
        block: Channel name -> array ``(Z, Y, X)``.
        names: Channel order.
        cap: Most points kept (``cap // len(BIN_EDGES)`` per stratum).
        seed: Seed of the sample.

    Returns:
        ``idx`` (n,) flat indices, ``v`` (C, n) float32 raw minus median,
        ``rank`` (C, n) uint16, ``bin`` (n,) uint8, ``bright`` (n,) uint8
        bitmask, ``counts``/``sampled`` voxels per stratum in the block
        and in the sample, and per channel ``median``, ``std`` and
        ``lims`` (p0.1, p99.9 minus median).

    Raises:
        ValueError: With more than 8 channels (uint8 bitmask).
    """
    if len(names) > 8:
        raise ValueError("at most 8 channels fit the uint8 bitmask")
    flat = np.stack([np.asarray(block[c], np.float32).ravel() for c in names])
    med = np.median(flat, 1)
    rank = rank_tenths(flat)
    bins = (
        np.searchsorted(np.asarray(BIN_EDGES), rank.max(0), side="right") - 1
    )
    bins = bins.astype(np.uint8)
    per = max(int(cap) // len(BIN_EDGES), 1)
    rng = np.random.default_rng(seed)
    parts, counts, sampled = [], [], []
    for b in range(len(BIN_EDGES)):
        members = np.flatnonzero(bins == b)
        take = rng.choice(members, min(per, members.size), replace=False)
        parts.append(take)
        counts.append(int(members.size))
        sampled.append(int(take.size))
    idx = np.concatenate(parts).astype(np.int64)
    r = rank[:, idx]
    bright = np.zeros(idx.size, np.uint8)
    for c in range(len(names)):
        bright |= (r[c] >= 950).astype(np.uint8) << c
    vals = flat[:, idx].astype(np.float64) - med[:, None]
    lims = np.percentile(flat, [0.1, 99.9], axis=1).T - med[:, None]
    return {
        "idx": idx,
        "v": vals.astype(np.float32),
        "rank": r,
        "bin": bins[idx],
        "bright": bright,
        "counts": counts,
        "sampled": sampled,
        "median": med.astype(float),
        "std": flat.std(1).astype(float),
        "lims": lims.astype(float),
    }


def _columns(table: Dict[str, Any], names: Sequence[str]) -> Dict[str, Any]:
    """JSON-ready columns; values rounded to 0.01 to keep the payload small.

    Args:
        table: Column name -> array.
        names: Channel names (``v_<name>`` columns).

    Returns:
        Column name -> list.
    """
    ints = ["block", "z", "y", "x", "bright"]
    ints += [k for k in ["bin"] + [f"r_{c}" for c in names] if k in table]
    out = {k: np.asarray(table[k]).astype(np.int64).tolist() for k in ints}
    for c in names:
        vals = np.asarray(table[f"v_{c}"], float)
        out[f"v_{c}"] = np.round(vals, 2).tolist()
    return out


_points_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_points_lock = Lock()


def _points_entry(root: str) -> Dict[str, Any]:
    """Cache entry ``{"data", "body"}`` of an output folder's points.

    Keyed by file version (size + modification tag), so a re-export is
    picked up. ``body`` is the JSON bytes, built on first use.

    Args:
        root: Output folder (see :func:`resolve_root`).

    Returns:
        The cache entry.
    """
    man = _read_json(root, "viewer/manifest.json")
    if man is None:
        raise FileNotFoundError(
            f"no viewer export (viewer/manifest.json) in {root}: only the "
            "rays and picked regions can be shown"
        )
    fs, bare = _fs(root)
    p = _join(bare, "viewer", man.get("points", "points.parquet"))
    info = fs.info(p)
    tag = info.get("ETag") or info.get("mtime") or info.get("LastModified")
    key = f"{root}|{info.get('size')}|{tag}"
    with _points_lock:
        hit = _points_cache.get(key)
        if hit is not None:
            _points_cache.move_to_end(key)
            return hit
    with fs.open(p, "rb") as fh:
        frame = pl.read_parquet(fh)
    table = {k: frame[k].to_numpy() for k in frame.columns}
    names = list(man["channels"])
    entry = {
        "data": {
            "channels": names,
            "n": int(table["block"].size),
            "columns": _columns(table, names),
        },
        "body": None,
    }
    with _points_lock:
        _points_cache[key] = entry
        while len(_points_cache) > _POINTS_LIMIT:
            _points_cache.popitem(last=False)
    return entry


def load_points(root: str) -> Dict[str, Any]:
    """The evidence-block points of an output folder, as columns.

    Args:
        root: Output folder (see :func:`resolve_root`).

    Returns:
        ``channels``, ``n`` and ``columns`` (``block, z, y, x, bright,
        v_<ch>``).
    """
    return _points_entry(root)["data"]


def points_body(root: str) -> bytes:
    """The points as JSON bytes, serialised once per file version.

    Encoding ~2 million numbers takes seconds; the cached bytes make a
    reload instant.

    Args:
        root: Output folder.

    Returns:
        UTF-8 JSON of :func:`load_points`.
    """
    entry = _points_entry(root)
    if entry["body"] is None:
        body = json.dumps(entry["data"], separators=(",", ":"))
        entry["body"] = body.encode()
    return entry["body"]


_zones_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def load_zones(root: str, method: str) -> Dict[str, Any]:
    """The rank-1 zones a method sampled, with its support (viewer export).

    Only the zones in the estimator's sample are returned: the support is
    drawn from them, and the full pool can hold ~10^6 zones.

    Args:
        root: Output folder.
        method: Method with a zones file in the manifest.

    Returns:
        ``channels``, ``n`` and ``columns``: ``block, z, y, x`` (tile
        level-0 centre), ``support`` (dye index or -1), ``sampled``
        (0/1), ``a_<ch>`` (the zone's 1-sigma arm, raw units; the slope
        ``a_d / a_s`` is the zone's own alpha[s->d]).

    Raises:
        FileNotFoundError: If the export has no zones for the method.
    """
    man = _read_json(root, "viewer/manifest.json") or {}
    rel = (man.get("zones") or {}).get(method)
    if not rel:
        raise FileNotFoundError(f"no zones for {method!r} in {root}")
    fs, bare = _fs(root)
    p = _join(bare, "viewer", rel)
    info = fs.info(p)
    tag = info.get("ETag") or info.get("mtime") or info.get("LastModified")
    key = f"{root}|{rel}|{info.get('size')}|{tag}"
    with _points_lock:
        hit = _zones_cache.get(key)
    if hit is not None:
        return hit
    with fs.open(p, "rb") as fh:
        frame = pl.read_parquet(fh)
    frame = frame.filter(pl.col("sampled").cast(pl.Int64) == 1)
    names = list(man["channels"])
    cols = {
        k: frame[k].cast(pl.Int64).to_list()
        for k in ("block", "z", "y", "x", "support", "sampled")
    }
    for c in names:
        vals = frame[f"a_{c}"].to_numpy().astype(float)
        cols[f"a_{c}"] = np.round(vals, 3).tolist()
    out = {"channels": names, "n": frame.height, "columns": cols}
    with _points_lock:
        _zones_cache[key] = out
        while len(_zones_cache) > _ZONES_LIMIT:
            _zones_cache.popitem(last=False)
    return out


def _block_meta(
    b: int, origin: Sequence[int], factors: Sequence[float], s: Dict, wanted
) -> Dict[str, Any]:
    """Manifest-like record of one sampled region.

    Args:
        b: Region index.
        origin: Level-0 origin ``(z, y, x)``.
        factors: Level-0 voxels per voxel of the read level, per axis.
        s: Output of :func:`sample_block`.
        wanted: Channel infos, in pipeline order.

    Returns:
        Per-block record (same keys the page reads from the manifest).
    """
    names = [c.name for c in wanted]
    return {
        "block_id": b,
        "name": f"region{b}",
        "bins": {
            "edges": list(BIN_EDGES),
            "counts": s["counts"],
            "sampled": s["sampled"],
        },
        "origin_l0": [int(v) for v in origin],
        "factors": [float(f) for f in factors],
        "zarr": {c.name: c.zarr_path for c in wanted},
        "median": dict(zip(names, s["median"].tolist())),
        "std": dict(zip(names, s["std"].tolist())),
        "lims": {c: s["lims"][k].tolist() for k, c in enumerate(names)},
        "n_points": int(s["idx"].size),
    }


def _ordered(channels, names: Sequence[str], where: str) -> List[Any]:
    """The channel infos of a volume, in the pipeline's channel order.

    Args:
        channels: Channel infos of the volume.
        names: Channels wanted, in order.
        where: Volume name, for the error message.

    Returns:
        The infos, ordered as ``names``.

    Raises:
        ValueError: If a channel is missing.
    """
    by_name = {c.name: c for c in channels}
    missing = [c for c in names if c not in by_name]
    if missing:
        raise ValueError(
            f"channels {missing} are not in {where} (found {sorted(by_name)})"
        )
    return [by_name[c] for c in names]


def _volumes(
    base_path: str, names: Sequence[str], regions: Sequence[Any], mode: str
) -> List[Tuple[Optional[str], List[Any], List[Tuple[int, List[int]]]]]:
    """Group the regions by the volume they are read from.

    Args:
        base_path: Fused dataset root, or the raw-tile folder.
        names: Channels, in the pipeline's order.
        regions: Fused: ``[z, y, x]``; tiles: ``{"tile", "center"}``.
        mode: ``"fused"`` or ``"tiles"``.

    Returns:
        ``(tile or None, channel infos, [(region index, centre)])`` per
        volume, tiles in the order they first appear.
    """
    if mode != "tiles":
        wanted = _ordered(
            zarr_reader.detect_channels(base_path), names, "this volume"
        )
        items = [(i, [int(v) for v in r]) for i, r in enumerate(regions)]
        return [(None, wanted, items)]
    groups: "OrderedDict[str, List[Tuple[int, List[int]]]]" = OrderedDict()
    for i, r in enumerate(regions):
        centre = [int(v) for v in r["center"]]
        groups.setdefault(str(r["tile"]), []).append((i, centre))
    return [
        (
            tile,
            _ordered(zarr_reader.tile_channels(base_path, tile), names, tile),
            items,
        )
        for tile, items in groups.items()
    ]


def sample_regions(
    base_path: str,
    channel_names: Sequence[str],
    regions: Sequence[Any],
    size_zyx: Sequence[int],
    level: int = 0,
    cap: int = DEFAULT_CAP,
    progress: Optional[Any] = None,
    mode: str = "fused",
) -> Dict[str, Any]:
    """Sample picked regions of a fused volume or of raw tiles.

    Args:
        base_path: Fused dataset root, or the raw-tile folder.
        channel_names: Channels, in the pipeline's order.
        regions: Fused: block centres ``[z, y, x]`` in level-0 voxels.
            Tiles: ``{"tile": name, "center": [z, y, x]}`` (level-0
            voxels of that tile).
        size_zyx: Block extent in voxels of ``level``.
        level: Pyramid level read.
        cap: Points per block.
        progress: Optional ``(stage, done, total)`` callback.
        mode: ``"fused"`` or ``"tiles"``.

    Returns:
        ``channels``, ``n``, ``columns`` (as :func:`load_points`),
        ``blocks`` (see :func:`_block_meta`; ``tile`` for raw tiles),
        ``level``, ``mode`` and ``source``.

    Raises:
        ValueError: If a requested channel is missing from a volume.
    """
    volumes = _volumes(base_path, channel_names, regions, mode)
    total = len(regions) * len(channel_names)
    state = {"base": 0}

    def _tick(done: int, _total: int) -> None:
        """Forward read progress over all volumes."""
        if progress is not None:
            progress("reading blocks", state["base"] + done, total)

    read: List[Any] = [None] * len(regions)
    used_level = int(level)
    for tile, wanted, items in volumes:
        info = wanted[0].info
        used_level = max(0, min(int(level), len(info.levels) - 1))
        factors = zarr_reader.level_scale_factors(info, used_level)
        blocks, origins = zarr_reader.extract_region_blocks(
            wanted,
            [c for _, c in items],
            size_zyx,
            level=used_level,
            on_progress=_tick,
        )
        state["base"] += len(items) * len(channel_names)
        for (i, _), block, origin in zip(items, blocks, origins):
            read[i] = (block, origin, factors, wanted, tile)
    cols: Dict[str, List[np.ndarray]] = {}
    meta = []
    for b, (block, origin, factors, wanted, tile) in enumerate(read):
        s = sample_block(block, channel_names, cap, seed=b)
        shape = next(iter(block.values())).shape
        zyx = np.stack(np.unravel_index(s["idx"], shape)).astype(float)
        part = {
            "block": np.full(s["idx"].size, b),
            "bright": s["bright"],
            "bin": s["bin"],
        }
        for i, ax in enumerate("zyx"):
            part[ax] = np.round(origin[i] + zyx[i] * factors[i])
        for k, c in enumerate(channel_names):
            part[f"v_{c}"] = s["v"][k]
            part[f"r_{c}"] = s["rank"][k]
        for k, v in part.items():
            cols.setdefault(k, []).append(v)
        rec = _block_meta(b, origin, factors, s, wanted)
        if tile is not None:
            rec["tile"] = tile
        meta.append(rec)
    table = {k: np.concatenate(v) for k, v in cols.items()}
    return {
        "channels": list(channel_names),
        "n": int(table["block"].size),
        "columns": _columns(table, channel_names),
        "blocks": meta,
        "level": used_level,
        "mode": mode,
        "source": "regions",
    }


def _error(err: Exception, status: int = 422) -> JSONResponse:
    """JSON error response.

    Args:
        err: The error.
        status: HTTP status.

    Returns:
        ``{"error": message}`` with that status.
    """
    return JSONResponse(status_code=status, content={"error": str(err)})


@router.get("")
async def pipeline(path: str = Query(...)):
    """Manifest, per-method results, spot reference and QC of an output.

    Args:
        path: ``unmixing.json``, its method folder, an output folder, its
            dataset folder or the output root (local or ``s3://``).

    Returns:
        See :func:`load_result`, or a 422 error.
    """
    try:
        return await run_in_threadpool(load_result, path)
    except (ValueError, FileNotFoundError, PermissionError) as err:
        return _error(err)


@router.get("/datasets")
async def datasets(path: str = Query(...)):
    """Output folders under a path, for the dataset dropdown.

    Args:
        path: Output folder, dataset folder or a root of several.

    Returns:
        ``{"outputs": [{"dataset", "root"}]}``, or a 422 error when none.
    """
    try:
        found = await run_in_threadpool(find_outputs, path)
    except (ValueError, FileNotFoundError, PermissionError) as err:
        return _error(err)
    if not found:
        return _error(
            ValueError(
                f"no unmixing.json or {ROOT_NAME} output under {path.strip()}"
            )
        )
    outputs = []
    for ref in found:
        root, method = await run_in_threadpool(locate, ref)
        name = dataset_name(root) + (f" ({method})" if method else "")
        outputs.append({"dataset": name, "root": ref})
    return {"outputs": outputs}


@router.get("/points")
async def points(path: str = Query(...)):
    """Points of the evidence blocks (see :func:`load_points`).

    Args:
        path: As for ``GET /pipeline``.

    Returns:
        The columns, or a 422 error.
    """
    try:
        root = await run_in_threadpool(resolve_root, path)
        body = await run_in_threadpool(points_body, root)
    except FileNotFoundError as err:
        return _error(err, 404)
    except (ValueError, PermissionError) as err:
        return _error(err)
    return Response(content=body, media_type="application/json")


@router.get("/zones")
async def zones(path: str = Query(...), method: str = Query(...)):
    """Zones a method fitted on (see :func:`load_zones`).

    Args:
        path: As for ``GET /pipeline``.
        method: Method name.

    Returns:
        The columns, or a 404 error when the export has none.
    """
    try:
        root = await run_in_threadpool(resolve_root, path)
        return await run_in_threadpool(load_zones, root, method)
    except FileNotFoundError as err:
        return _error(err, 404)
    except (ValueError, PermissionError) as err:
        return _error(err)


@router.get("/file")
async def file(path: str = Query(...), rel: str = Query(...)):
    """A PNG or JSON file of the output folder (summary figures).

    Only plain relative names ending in ``.png`` or ``.json`` are served.

    Args:
        path: As for ``GET /pipeline``.
        rel: Path relative to the output folder.

    Returns:
        The file bytes, or an error.
    """
    if not _FILE_RE.match(rel) or ".." in rel.split("/"):
        return _error(ValueError("bad file name"), 400)
    try:
        root = await run_in_threadpool(resolve_root, path)
        fs, bare = _fs(root)
        data = await run_in_threadpool(fs.cat_file, _join(bare, rel))
    except (ValueError, FileNotFoundError, PermissionError) as err:
        return _error(err, 404)
    media = "image/png" if rel.endswith(".png") else "application/json"
    return Response(content=data, media_type=media)


@router.post("/sample")
async def sample(payload: Dict[str, Any]):
    """Start sampling picked regions (fused volume or raw tiles).

    Args:
        payload: ``base_path``, ``mode`` (``"fused"`` default, or
            ``"tiles"``), ``channels`` (pipeline order), ``regions``
            (fused: level-0 centres ``[z, y, x]``; tiles: ``{"tile",
            "center"}``), ``block_size``, ``level`` and ``cap``.

    Returns:
        ``{job_id}``; poll ``/api/bleedthrough/run-status``.
    """
    body = payload or {}
    base_path = str(body.get("base_path", "")).strip()
    channels = [str(c) for c in body.get("channels") or []]
    regions = body.get("regions") or []
    if not base_path or len(channels) < 2 or not regions:
        msg = "base_path, 2+ channels and regions are required"
        return _error(ValueError(msg), 400)
    mode = str(body.get("mode") or "fused")
    try:
        if mode == "tiles":
            regions = [
                {
                    "tile": str(r["tile"]),
                    "center": [int(v) for v in r["center"]],
                }
                for r in regions
            ]
        else:
            regions = [[int(v) for v in r] for r in regions]
    except (KeyError, TypeError, ValueError) as err:
        return _error(ValueError(f"bad regions for mode {mode!r}: {err}"), 400)
    size = body.get("block_size") or [128, 128, 128]
    if isinstance(size, (int, float)):
        size = [int(size)] * 3
    args = (
        base_path,
        channels,
        regions,
        [int(v) for v in size],
        int(body.get("level", 0)),
        int(body.get("cap", DEFAULT_CAP)),
    )
    job_id = uuid.uuid4().hex

    def _progress(stage: str, done: int, total: int) -> None:
        """Record progress against the job."""
        api._set_job(job_id, stage=stage, done=done, total=total)

    def _work() -> None:
        """Run the sampling and store its result on the job."""
        try:
            result = sample_regions(*args, progress=_progress, mode=mode)
            api._set_job(job_id, state="done", stage="done", result=result)
        except (ValueError, ZarrMetadataError) as err:
            logger.warning("sample rejected: %s", err)
            api._set_job(job_id, state="error", error=str(err), status=422)
        except Exception as err:  # pragma: no cover - unexpected
            logger.error("sample failed: %s", err, exc_info=True)
            api._set_job(job_id, state="error", error=str(err), status=500)

    api._set_job(job_id, state="running", stage="queued", done=0, total=0)
    api._job_pool.submit(_work)
    return {"job_id": job_id}
