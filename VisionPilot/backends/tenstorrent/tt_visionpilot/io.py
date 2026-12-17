# SPDX-License-Identifier: Apache-2.0
"""Input decoding and output encoding: the vendored ``ttaw.io`` re-exported (images, cameras, encoders; every client
mistake raises :class:`InputError`, HTTP 400)."""
from .ttaw import io as _io
from .ttaw.io import *  # noqa: F401,F403

__all__ = list(_io.__all__)
