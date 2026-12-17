# SPDX-License-Identifier: Apache-2.0
"""Fast paths in front of two vendored ``ttaw.io`` functions, ``b64decode`` and ``decode_image`` (same results;
anything unusual goes the vendored way). :func:`install` puts them into ``ttaw.io``, whose ``decode_cameras`` /
``load_camera`` call them through the module globals; the server and the Python API install them, the vendored file is
not edited.

Measured in the serving image on a KITScenes frame (1920 x 1080 JPEG q95, 490 KB): the vendored base64 decode spends
4.4 ms (its whitespace regex) and PIL 14.1 ms; one strict ``binascii`` pass 0.45 ms and OpenCV's decode
(libjpeg-turbo) 5.6 ms, the same pixels. Copied from the METEOR-2-p150 bundle (``host/fastio.py``).
"""
from __future__ import annotations

import binascii
import io

import numpy as np

from ..ttaw import io as tio

__all__ = ["fast_b64decode", "fast_decode_image", "install"]

_B64_DECODE = tio.b64decode
_IMAGE_DECODE = tio.decode_image


def fast_b64decode(s, *, field="data", max_bytes=None):
    """``ttaw.io.b64decode`` for plain standard base64 (what the clients send) in one strict ``binascii`` pass; data:
    URIs, whitespace, the URL-safe alphabet, missing padding, too large or invalid input: the vendored function (its
    checks and messages)."""
    if (
        isinstance(s, str)
        and s
        and not s.startswith("data:")
        and (max_bytes is None or len(s) * 3 // 4 <= max_bytes + 3)
    ):
        try:
            raw = binascii.a2b_base64(s, strict_mode=True)
        except (binascii.Error, ValueError, TypeError):
            raw = None
        if raw:
            if max_bytes is not None and len(raw) > max_bytes:
                raise tio.InputError(f"{field} is larger than {max_bytes} bytes")
            return raw
    raw = _B64_DECODE(s, field=field, max_bytes=max_bytes)
    if max_bytes is not None and len(raw) > max_bytes:
        raise tio.InputError(f"{field} is larger than {max_bytes} bytes")
    return raw


def fast_decode_image(raw, *, fmt="auto", max_side=8192):
    """``ttaw.io.decode_image`` with OpenCV for complete baseline RGB JPEGs: PIL reads the header only (format, mode,
    size: the max-side check before any decoding), OpenCV decodes (no EXIF rotation, as PIL). Grey / CMYK JPEGs, files
    that do not end with the EOI marker (OpenCV would return a truncated JPEG half grey where PIL raises), PNG, npy and
    anything OpenCV refuses: the vendored function."""
    if (
        fmt in ("auto", "jpeg", "jpg")
        and isinstance(raw, (bytes, bytearray))
        and raw[:3] == b"\xff\xd8\xff"
        and raw[-2:] == b"\xff\xd9"
    ):
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as im:
                ok = im.format == "JPEG" and im.mode == "RGB" and max(im.size) <= max_side
                size = im.size
        except Exception:  # noqa: BLE001 - the vendored path reports it
            ok = False
        if ok:
            try:
                import cv2
            except ImportError:
                cv2 = None
            if cv2 is not None:
                a = cv2.imdecode(
                    np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
                )
                if a is not None and a.ndim == 3 and (a.shape[1], a.shape[0]) == tuple(size):
                    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
    return _IMAGE_DECODE(raw, fmt=fmt, max_side=max_side)


def install() -> None:
    """Route ``ttaw.io.b64decode`` / ``ttaw.io.decode_image`` through the fast paths (idempotent)."""
    tio.b64decode = fast_b64decode
    tio.decode_image = fast_decode_image
