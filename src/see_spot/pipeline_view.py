"""Show a spim-blind-unmixing output folder on the bleed-through page.

The package (``spim-blind-unmixing``) estimates one bleed-through
coefficient per channel pair and writes a standard folder
``<dataset>/image_blind_spectral_unmixing/``. Its ``viewer-export`` step
adds ``viewer/points.parquet`` and ``viewer/manifest.json``: the voxels
of the blocks the coefficients were estimated from.

These endpoints serve that folder to the page as the package wrote it
(the viewer export is optional: an ``unmixing.json`` alone gives the
rays). Nothing here estimates or samples: the page only shows the
package's dye rays against the package's points.

Point rule (set by the package, viewer schema 1.1): values are raw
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
from collections import OrderedDict
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

import fsspec
import numpy as np
import polars as pl
import yaml
from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from see_spot.compress import accepts_gzip, encoded_response, gzip_bytes

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/bleedthrough/pipeline", tags=["bleedthrough-pipeline"]
)

ROOT_NAME = "image_blind_spectral_unmixing"
VIEWER_SCHEMA = "spim-blind-unmixing-viewer/1"
UNMIXING_SCHEMA = "spim-blind-unmixing/1"
BIN_EDGES = (0, 500, 750, 900, 950, 980, 990)  # strata of max rank (tenths)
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
        export), ``has_points``, ``methods`` (name -> unmixing.json;
        only the named one when the path names one result),
        ``comparison`` (spot reference, or None), ``qc`` (name ->
        qc.json, or None) and ``config`` (see :func:`read_config`).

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
    return {
        "root": root,
        "dataset": dataset_name(root),
        "manifest": man,
        "has_points": man is not None,
        "methods": methods,
        "comparison": _read_json(root, "comparison.json"),
        "qc": {m: _read_json(root, f"{m}/qc/qc.json") for m in methods},
        "config": read_config(root),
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
    """Cache entry ``{"data", "body", "gzip"}`` of an output's points.

    Keyed by file version (size + modification tag), so a re-export is
    picked up. ``body`` is the JSON bytes and ``gzip`` their gzip, each
    built on first use.

    Args:
        root: Output folder (see :func:`resolve_root`).

    Returns:
        The cache entry.
    """
    man = _read_json(root, "viewer/manifest.json")
    if man is None:
        raise FileNotFoundError(
            f"no viewer export (viewer/manifest.json) in {root}: only the "
            "rays can be shown"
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
        "gzip": None,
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


def points_gzip(root: str) -> bytes:
    """The points JSON gzipped, compressed once per file version.

    About 3x smaller (s3: 24.8 -> 7.6 MB), which is what a remote
    browser waits for.

    Args:
        root: Output folder.

    Returns:
        Gzip of :func:`points_body`.
    """
    entry = _points_entry(root)
    if entry["gzip"] is None:
        entry["gzip"] = gzip_bytes(points_body(root))
    return entry["gzip"]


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
async def points(request: Request, path: str = Query(...)):
    """Points of the evidence blocks (see :func:`load_points`).

    Args:
        request: The request (gzip when the client accepts it).
        path: As for ``GET /pipeline``.

    Returns:
        The columns, or a 422 error.
    """
    zipped = accepts_gzip(request)
    try:
        root = await run_in_threadpool(resolve_root, path)
        body = await run_in_threadpool(
            points_gzip if zipped else points_body, root
        )
    except FileNotFoundError as err:
        return _error(err, 404)
    except (ValueError, PermissionError) as err:
        return _error(err)
    return encoded_response(body, zipped, "application/json")
