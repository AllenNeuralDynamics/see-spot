"""Show a spim-blind-unmixing output folder on the bleed-through page.

The package (``spim-blind-unmixing``) estimates one bleed-through
coefficient per channel pair and writes a standard folder
``<dataset>/image_blind_spectral_unmixing/``. Its ``viewer-export`` step
adds ``viewer/points.parquet`` and ``viewer/manifest.json``: the voxels
of the blocks the coefficients were estimated from.

These endpoints serve that folder to the page, and sample other regions
of a fused volume with the same rule, so the package's dye rays can be
checked away from the evidence blocks too.

Point rule (identical to the package and to its QC figures): values are
raw intensity minus the block median (signed, never clipped); bit ``c``
of ``bright`` is set where channel ``c`` is above its block p95; per
block, the voxels bright in any channel are kept, then a seeded uniform
sample of at most ``cap``.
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
DEFAULT_CAP = 4000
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


def find_outputs(path: str) -> List[str]:
    """Output folders with a viewer export under a path.

    Accepts an output folder, a dataset folder holding one, or a root
    holding several dataset folders (e.g. ``<root>/s3/…`` and
    ``<root>/h804363/…``).

    Args:
        path: Local path or ``s3://`` URI typed by the user.

    Returns:
        URIs or paths of the output folders, sorted.

    Raises:
        ValueError: If the path is empty.
    """
    path = path.strip().rstrip("/")
    if not path:
        raise ValueError("a path is required")
    for cand in (path, _join(path, ROOT_NAME)):
        if _has_viewer(cand):
            return [cand]
    fs, bare = _fs(path)
    found = []
    if fs.isdir(bare):
        for entry in fs.ls(bare, detail=False):
            name = entry.rstrip("/").split("/")[-1]
            cand = _join(path, name, ROOT_NAME)
            if _has_viewer(cand):
                found.append(cand)
    return sorted(found)


def resolve_root(path: str) -> str:
    """The one output folder under a path (see :func:`find_outputs`).

    Args:
        path: Local path or ``s3://`` URI.

    Returns:
        The URI or path of the output folder (with ``viewer/``).

    Raises:
        ValueError: If none is found, or several are (pick one).
    """
    found = find_outputs(path)
    if len(found) == 1:
        return found[0]
    if found:
        raise ValueError(
            "several datasets under this path; pick one: " + ", ".join(found)
        )
    raise ValueError(
        f"no {ROOT_NAME}/viewer/manifest.json under {path.strip()}; run "
        "the package's viewer-export step first"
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


def load_result(path: str) -> Dict[str, Any]:
    """Everything the page needs except the points.

    Args:
        path: Output folder, its dataset folder or the output root.

    Returns:
        ``root``, ``manifest``, ``methods`` (name -> unmixing.json),
        ``comparison`` (spot reference, or None), ``qc`` (name ->
        qc.json, or None) and ``files`` (key -> relative path of the
        summary PNGs that exist).

    Raises:
        ValueError: If the manifest or every result has an unsupported
            schema.
    """
    root = resolve_root(path)
    man = _read_json(root, "viewer/manifest.json")
    if not str(man.get("schema", "")).startswith(VIEWER_SCHEMA):
        raise ValueError(f"unsupported viewer schema {man.get('schema')!r}")
    methods = {}
    for m in methods_of(root):
        rec = _read_json(root, f"{m}/unmixing.json")
        if not str(rec.get("schema", "")).startswith(UNMIXING_SCHEMA):
            logger.warning("skip %s: schema %r", m, rec.get("schema"))
            continue
        methods[m] = rec
    if not methods:
        raise ValueError(f"no <method>/unmixing.json under {root}")
    fs, bare = _fs(root)
    files = {
        key: rel
        for key, rel in (man.get("files") or {}).items()
        if rel.endswith(".png") and fs.exists(_join(bare, rel))
    }
    return {
        "root": root,
        "manifest": man,
        "methods": methods,
        "comparison": _read_json(root, "comparison.json"),
        "qc": {m: _read_json(root, f"{m}/qc/qc.json") for m in methods},
        "files": files,
    }


def sample_block(
    block: Dict[str, np.ndarray],
    names: Sequence[str],
    cap: int = DEFAULT_CAP,
    seed: int = 0,
) -> Dict[str, Any]:
    """Viewer points of one block (the package's rule).

    Args:
        block: Channel name -> array ``(Z, Y, X)``.
        names: Channel order.
        cap: Most points kept.
        seed: Seed of the sample.

    Returns:
        ``idx`` (n,) flat indices, ``v`` (C, n) float32 raw minus
        median, ``bright`` (n,) uint8 bitmask, and per channel
        ``median``, ``std`` and ``lims`` (p0.1, p99.9 minus median).

    Raises:
        ValueError: With more than 8 channels (uint8 bitmask).
    """
    if len(names) > 8:
        raise ValueError("at most 8 channels fit the uint8 bitmask")
    flat = np.stack([np.asarray(block[c], np.float32).ravel() for c in names])
    med = np.median(flat, 1)
    thr = np.percentile(flat, Q, axis=1)
    bits = np.zeros(flat.shape[1], np.uint8)
    for c in range(len(names)):
        bits |= (flat[c] > thr[c]).astype(np.uint8) << c
    idx = np.flatnonzero(bits)
    if idx.size > cap:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, cap, replace=False))
    vals = flat[:, idx].astype(np.float64) - med[:, None]
    lims = np.percentile(flat, [0.1, 99.9], axis=1).T - med[:, None]
    return {
        "idx": idx,
        "v": vals.astype(np.float32),
        "bright": bits[idx],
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
    out = {
        k: np.asarray(table[k]).astype(np.int64).tolist()
        for k in ("block", "z", "y", "x", "bright")
    }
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
        "origin_l0": [int(v) for v in origin],
        "factors": [float(f) for f in factors],
        "zarr": {c.name: c.zarr_path for c in wanted},
        "median": dict(zip(names, s["median"].tolist())),
        "std": dict(zip(names, s["std"].tolist())),
        "lims": {c: s["lims"][k].tolist() for k, c in enumerate(names)},
        "n_points": int(s["idx"].size),
    }


def sample_regions(
    base_path: str,
    channel_names: Sequence[str],
    regions: Sequence[Sequence[int]],
    size_zyx: Sequence[int],
    level: int = 0,
    cap: int = DEFAULT_CAP,
    progress: Optional[Any] = None,
) -> Dict[str, Any]:
    """Sample picked regions of a fused volume with the package's rule.

    Args:
        base_path: Fused dataset root (as for the Diagnostics run).
        channel_names: Channels, in the pipeline's order.
        regions: Block centres in level-0 voxels.
        size_zyx: Block extent in voxels of ``level``.
        level: Pyramid level read.
        cap: Points per block.
        progress: Optional ``(stage, done, total)`` callback.

    Returns:
        ``channels``, ``n``, ``columns`` (as :func:`load_points`),
        ``blocks`` (see :func:`_block_meta`), ``level`` and ``source``.

    Raises:
        ValueError: If a requested channel is missing from the volume.
    """
    by_name = {c.name: c for c in zarr_reader.detect_channels(base_path)}
    missing = [c for c in channel_names if c not in by_name]
    if missing:
        raise ValueError(
            f"channels {missing} are not in this volume "
            f"(found {sorted(by_name)})"
        )
    wanted = [by_name[c] for c in channel_names]
    info = wanted[0].info
    level = max(0, min(int(level), len(info.levels) - 1))
    factors = zarr_reader.level_scale_factors(info, level)

    def _tick(done: int, total: int) -> None:
        """Forward read progress."""
        if progress is not None:
            progress("reading blocks", done, total)

    blocks, origins = zarr_reader.extract_region_blocks(
        wanted, regions, size_zyx, level=level, on_progress=_tick
    )
    cols: Dict[str, List[np.ndarray]] = {}
    meta = []
    for b, (block, origin) in enumerate(zip(blocks, origins)):
        s = sample_block(block, channel_names, cap, seed=b)
        shape = next(iter(block.values())).shape
        zyx = np.stack(np.unravel_index(s["idx"], shape)).astype(float)
        part = {"block": np.full(s["idx"].size, b), "bright": s["bright"]}
        for i, ax in enumerate("zyx"):
            part[ax] = np.round(origin[i] + zyx[i] * factors[i])
        for k, c in enumerate(channel_names):
            part[f"v_{c}"] = s["v"][k]
        for k, v in part.items():
            cols.setdefault(k, []).append(v)
        meta.append(_block_meta(b, origin, factors, s, wanted))
    table = {k: np.concatenate(v) for k, v in cols.items()}
    return {
        "channels": list(channel_names),
        "n": int(table["block"].size),
        "columns": _columns(table, channel_names),
        "blocks": meta,
        "level": level,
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
        path: Output folder, its dataset folder or the output root
            (local or ``s3://``).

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
                f"no {ROOT_NAME}/viewer/manifest.json under {path.strip()}"
            )
        )
    return {
        "outputs": [
            {"dataset": r.rstrip("/").split("/")[-2], "root": r} for r in found
        ]
    }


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
    except (ValueError, FileNotFoundError, PermissionError) as err:
        return _error(err)
    return Response(content=body, media_type="application/json")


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
    """Start sampling picked regions of a fused volume (Inspect regions).

    Args:
        payload: ``base_path``, ``channels`` (pipeline order),
            ``regions`` (level-0 centres), ``block_size``, ``level``
            and ``cap``.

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
    size = body.get("block_size") or [128, 128, 128]
    if isinstance(size, (int, float)):
        size = [int(size)] * 3
    args = (
        base_path,
        channels,
        [[int(v) for v in r] for r in regions],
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
            result = sample_regions(*args, progress=_progress)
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
