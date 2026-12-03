"""Gzip for the large responses of the bleed-through page.

The points (about 25 MB of JSON) and the viewer slabs (raw uint16, about
10 MB) are sent uncompressed otherwise. Level 1 is used: on s3 it gives
24.8 -> 7.6 MB for the points in about 0.26 s and 9.6 -> 3.3 MB for a
slab in about 0.1 s; higher levels save little more and cost seconds.
"""

import gzip

from fastapi import Request
from fastapi.responses import Response

GZIP_LEVEL = 1


def accepts_gzip(request: Request) -> bool:
    """Whether the client accepts a gzip body.

    Args:
        request: The incoming request.

    Returns:
        True when ``Accept-Encoding`` lists gzip.
    """
    return "gzip" in request.headers.get("accept-encoding", "").lower()


def gzip_bytes(body: bytes, level: int = GZIP_LEVEL) -> bytes:
    """Gzip a body (no timestamp, so equal input gives equal bytes).

    Args:
        body: Bytes to compress.
        level: Compression level, 1-9.

    Returns:
        The gzip stream.
    """
    return gzip.compress(body, compresslevel=level, mtime=0)


def encoded_response(
    body: bytes, gzipped: bool, media_type: str, headers: dict = None
) -> Response:
    """Response carrying a body that may be gzip-encoded.

    Args:
        body: The bytes to send (already compressed when ``gzipped``).
        gzipped: Whether ``body`` is gzip.
        media_type: Content type of the decoded body.
        headers: Extra headers.

    Returns:
        The response, with ``Content-Encoding: gzip`` when compressed and
        ``Vary: Accept-Encoding`` always (caches keep both forms apart).
    """
    out = dict(headers or {})
    out["Vary"] = "Accept-Encoding"
    if gzipped:
        out["Content-Encoding"] = "gzip"
    return Response(content=body, media_type=media_type, headers=out)
