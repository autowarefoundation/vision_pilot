# SPDX-License-Identifier: Apache-2.0
"""The input stem as 4x4 space-to-depth: an exact rewrite of the first two convolutions.

Every VisionPilot network starts with ``conv 3x3 / 2 (pad 1) + SiLU`` twice on the 1024 x 512 RGB image. Uploading
that image as one 3-byte row per pixel costs ~13 ms on the p150 (524,288 pages); as 4 x 4 cells of 48 bytes it costs
0.85 ms (33,153 pages), and a dense 48-channel input also suits the convolution engine better than 3 channels.

Host packing (``pack_s2d4``): the uint8 image, padded by one zero row / column at the top / left (and to a multiple of
four at the bottom / right), cut into 4 x 4 cells; cell ``(I, J)`` holds padded rows ``4I .. 4I+3`` and columns
``4J .. 4J+3``, channel ``(r * 4 + s) * 3 + c``.

Device (``rewrite_stem``):

- conv 1 becomes a 2 x 2 / 1 convolution over the cells whose 64 output channels are conv 1's output in 2 x 2
  space-to-depth form (channel ``(di * 2 + dj) * 16 + o`` = conv 1's pixel ``(2I + di, 2J + dj)``, channel ``o``).
  The network's input scaling ``a[c]`` (1/255, or 1/(255 std)) is folded into its weights. ImageNet's offset
  ``b[c] = -mean / std`` is linear too: its interior contribution goes into the bias, and the border term (conv 1's
  zero padding is zero in *normalised* units, i.e. not where the raw image is 0) is one constant map added before
  the SiLU, non-zero only on conv 1's first row and column;
- conv 2 becomes a 2 x 2 / 1 convolution over that space-to-depth map with padding (top 1, left 1): its output is
  conv 2's output, unchanged.

Both are exact rewrites (same products, regrouped), checked on the host against the original plan.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

S2D = 4
C1_OUT_S2D = 2  # conv 1's output in 2 x 2 space-to-depth form


def cells(h: int, w: int) -> Tuple[int, int]:
    """Cell grid of an h x w image (h, w multiples of 4): one cell row / column more than h/4, w/4."""
    if h % S2D or w % S2D:
        raise ValueError(f"image {h}x{w}: sides must be multiples of {S2D}")
    return h // S2D + 1, w // S2D + 1


def wide_cols(wc: int) -> int:
    """Padded cell columns per row for the fused ``vp_stem`` kernel: ``wp * 48`` is a multiple of 64 B and every
    33-cell 1,600 B aligned read at column tile ``j * 1,536`` stays strictly in-bounds (257 -> 260 cells, 12,480 B).
    """
    if wc < 2:
        raise ValueError(f"wc must be >= 2, got {wc}")
    j_max = (wc - 2) // 32
    cell_bytes = S2D * S2D * 3
    need_bytes = max(wc * cell_bytes, j_max * 1536 + 1600)
    row_bytes = ((need_bytes + 191) // 192) * 192  # lcm(48, 64) = 192
    return row_bytes // cell_bytes


def pack_s2d4(
    rgb: np.ndarray,
    out: Optional[np.ndarray] = None,
    pad_buf: Optional[np.ndarray] = None,
    *,
    wide: bool = False,
) -> np.ndarray:
    """uint8 (H, W, 3) -> uint8 (Hc * Wc, 48) (or ``(Hc, wide_cols(Wc) * 48)`` when ``wide=True`` for ``vp_stem``).

    When ``pad_buf`` (zero-initialised ``uint8 (4*Hc, 4*Wc, 3)``) and ``out`` (``uint8 (Hc*Wc, 48)`` or zero-initialised
    ``uint8 (Hc, Wp*48)`` for ``wide=True``) are preallocated by the caller, no per-frame allocation happens; only
    ``pad_buf[1:1+H, 1:1+W]`` is overwritten, so the zero border (and wide row tail padding) stays zero across calls.
    """
    h, w, c = rgb.shape
    if c != 3:
        raise ValueError(f"expected 3 channels, got {rgb.shape}")
    hc, wc = cells(h, w)
    cell_bytes = S2D * S2D * 3
    if pad_buf is None:
        p = np.zeros((S2D * hc, S2D * wc, 3), np.uint8)
    else:
        if (
            pad_buf.shape != (S2D * hc, S2D * wc, 3)
            or pad_buf.dtype != np.uint8
            or not pad_buf.flags["C_CONTIGUOUS"]
        ):
            raise ValueError(
                f"pad_buf: expected C-contiguous uint8 {(S2D * hc, S2D * wc, 3)}, "
                f"got {pad_buf.dtype} {pad_buf.shape}"
            )
        p = pad_buf
    p[1 : 1 + h, 1 : 1 + w] = rgb
    item = np.dtype((np.void, S2D * 3))
    src = p.reshape(hc, S2D, wc, S2D * 3).view(item)[..., 0]  # [hc, 4, wc]
    if wide:
        wp = wide_cols(wc)
        if out is None:
            out = np.zeros((hc, wp * cell_bytes), np.uint8)
        elif (
            out.shape != (hc, wp * cell_bytes)
            or out.dtype != np.uint8
            or not out.flags["C_CONTIGUOUS"]
        ):
            raise ValueError(
                f"out: expected C-contiguous uint8 {(hc, wp * cell_bytes)}, got {out.dtype} {out.shape}"
            )
        dst = out.reshape(hc, wp, cell_bytes).view(item)[:, :wc, :]  # [hc, wc, 4]
    else:
        if out is None:
            out = np.empty((hc * wc, cell_bytes), np.uint8)
        elif (
            out.shape != (hc * wc, cell_bytes)
            or out.dtype != np.uint8
            or not out.flags["C_CONTIGUOUS"]
        ):
            raise ValueError(
                f"out: expected C-contiguous uint8 {(hc * wc, cell_bytes)}, got {out.dtype} {out.shape}"
            )
        dst = out.reshape(hc, wc, cell_bytes).view(item)  # [hc, wc, 4]
    for r in range(S2D):
        dst[:, :, r] = src[:, r, :]
    return out


def stem_conv1(
    w1: np.ndarray, b1: Optional[np.ndarray], scale: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """conv 1 (Cout x 3 x 3 x 3, stride 2, pad 1) on the cells: (4*Cout x 48 x 2 x 2) weights and the tiled bias."""
    cout = w1.shape[0]
    wp = np.zeros((4 * cout, 48, 2, 2), np.float64)
    for di in range(2):
        for dj in range(2):
            for ky in range(3):
                for kx in range(3):
                    pr, ps = 2 * di + ky, 2 * dj + kx  # padded offsets from the cell origin 4I, 4J
                    KY, r = divmod(pr, S2D)
                    KX, s = divmod(ps, S2D)
                    for c in range(3):
                        wp[
                            (di * 2 + dj) * cout : (di * 2 + dj + 1) * cout,
                            (r * S2D + s) * 3 + c,
                            KY,
                            KX,
                        ] += w1[:, c, ky, kx] * float(scale[c])
    bias = np.zeros(cout, np.float64) if b1 is None else np.asarray(b1, np.float64)
    return wp.astype(np.float32), np.tile(bias, 4).astype(np.float32)


def stem_offset_map(
    w1: np.ndarray, offset: np.ndarray, h: int, w: int
) -> Tuple[np.ndarray, np.ndarray]:
    """The ImageNet offset term of conv 1 in the space-to-depth layout: (interior constant per output channel,
    border correction map ``[(h/4) * (w/4), 4 * Cout]`` that is zero except at conv 1's first row / column).
    """
    cout = w1.shape[0]
    oh, ow = h // 2, w // 2
    # B[i, j, o] = sum_{c, ky, kx} w1[o, c, ky, kx] * offset[c] * inside(2i - 1 + ky, 2j - 1 + kx)
    k = np.einsum(
        "ocyx,c->oyx", w1.astype(np.float64), np.asarray(offset, np.float64)
    )  # [Cout, 3, 3]
    inside_r = np.ones((oh, 3), bool)
    inside_r[0, 0] = False  # row -1 (top padding); bottom never reaches row h
    inside_c = np.ones((ow, 3), bool)
    inside_c[0, 0] = False
    full = np.einsum("oyx,iy,jx->ijo", k, inside_r.astype(np.float64), inside_c.astype(np.float64))
    interior = k.sum(axis=(1, 2))
    corr = full - interior[None, None, :]
    corr_s2d = (
        corr.reshape(oh // 2, 2, ow // 2, 2, cout)
        .transpose(0, 2, 1, 3, 4)
        .reshape((oh // 2) * (ow // 2), 4 * cout)
    )
    return interior.astype(np.float32), corr_s2d.astype(np.float32)


def stem_border_vectors(
    w1: np.ndarray, offset: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compact ImageNet offset vectors in S2D2 channel layout: ``(interior, border_top, border_left, border_tl)``,
    each shape ``(4 * Cout,)`` float32 (exact for all ``y == 0`` top border, ``x == 0`` left border, and ``(0, 0)``).
    """
    cout = w1.shape[0]
    k = np.einsum(
        "ocyx,c->oyx", w1.astype(np.float64), np.asarray(offset, np.float64)
    )  # [Cout, 3, 3]
    interior = k.sum(axis=(1, 2))
    top_d = -k[:, 0, :].sum(axis=1)
    left_d = -k[:, :, 0].sum(axis=1)
    tl_d = k[:, 1:, 1:].sum(axis=(1, 2)) - interior

    interior_s2d = np.tile(interior, 4)
    c_top = np.zeros(4 * cout, np.float64)
    c_left = np.zeros(4 * cout, np.float64)
    c_tl = np.zeros(4 * cout, np.float64)
    # S2D2 channel order: (di * 2 + dj) * cout + o
    c_top[0:cout] = top_d
    c_top[cout : 2 * cout] = top_d
    c_left[0:cout] = left_d
    c_left[2 * cout : 3 * cout] = left_d
    c_tl[0:cout] = tl_d
    c_tl[cout : 2 * cout] = top_d
    c_tl[2 * cout : 3 * cout] = left_d
    return (
        interior_s2d.astype(np.float32),
        c_top.astype(np.float32),
        c_left.astype(np.float32),
        c_tl.astype(np.float32),
    )


def stem_conv2(w2: np.ndarray) -> np.ndarray:
    """conv 2 (Cout2 x Cin x 3 x 3, stride 2, pad 1) on conv 1's 2 x 2 space-to-depth map: Cout2 x 4*Cin x 2 x 2,
    to run with stride 1 and padding (top 1, bottom 0, left 1, right 0)."""
    cout, cin = w2.shape[:2]
    tap = {0: (0, 1), 1: (1, 0), 2: (1, 1)}  # kernel row ky -> (block row KY, sub-row di)
    wp = np.zeros((cout, 4 * cin, 2, 2), np.float32)
    for ky in range(3):
        KY, di = tap[ky]
        for kx in range(3):
            KX, dj = tap[kx]
            wp[:, (di * 2 + dj) * cin : (di * 2 + dj + 1) * cin, KY, KX] = w2[:, :, ky, kx]
    return wp


def rewrite_stem(plan, scale: np.ndarray, offset: np.ndarray, *, fused_stem: bool = False) -> None:
    """Rewrite ``plan`` in place: each network input becomes a cell map ``(Hc, Wc, 48)`` of raw uint8 values and
    its first two convolutions run on cells (see the module docstring). With ``fused_stem=True``, conv 1 (+ any
    ImageNet offset + SiLU) becomes one ``vp_stem`` step over wide padded rows ``[1, 1, Hc, Wp * 48]``.
    """
    from .plan import PlanError, Step

    steps: List = list(plan.steps)
    for inp in plan.spec.inputs:
        _, h, w, c = plan.meta[inp]
        users = [s for s in steps if inp in s.inputs]
        if len(users) != 1 or users[0].kind != "conv":
            raise PlanError(f"stem of {inp}: expected one conv on the input, got {users}")
        s1 = users[0]
        p1 = s1.params
        if (p1["stride"], p1["padding"], p1["groups"], p1["weight"].shape[1:]) != (
            (2, 2),
            (1, 1, 1, 1),
            1,
            (3, 3, 3),
        ):
            raise PlanError(
                f"stem of {inp}: conv 1 is {p1['stride']} {p1['padding']} {p1['weight'].shape}"
            )
        u2 = [s for s in steps if s1.outputs[0] in s.inputs]
        if len(u2) != 1 or u2[0].kind != "conv":
            raise PlanError(f"stem of {inp}: conv 1's output feeds {u2}")
        s2 = u2[0]
        p2 = s2.params
        if (p2["stride"], p2["padding"], p2["groups"], p2["weight"].shape[2:]) != (
            (2, 2),
            (1, 1, 1, 1),
            1,
            (3, 3),
        ):
            raise PlanError(
                f"stem of {inp}: conv 2 is {p2['stride']} {p2['padding']} {p2['weight'].shape}"
            )
        cout1 = p1["weight"].shape[0]
        hc, wc = cells(h, w)
        w1p, b1p = stem_conv1(p1["weight"], p1["bias"], scale)
        new: List = []
        if fused_stem:
            if 4 * cout1 != 64 or (w // S2D) % 32 != 0 or p1["act"] not in (None, "silu"):
                raise PlanError(
                    f"fused vp_stem of {inp}: needs 4*Cout1=64, (W/4)%32==0, act in (None, 'silu'), "
                    f"got 4*{cout1}, W={w}, act={p1['act']!r}"
                )
            if np.any(np.asarray(offset) != 0):
                interior_s2d, c_top, c_left, c_tl = stem_border_vectors(p1["weight"], offset)
                b1p = (b1p.astype(np.float64) + interior_s2d.astype(np.float64)).astype(np.float32)
            else:
                c_top = c_left = c_tl = None
            new.append(
                Step(
                    "vp_stem",
                    (inp,),
                    s1.outputs,
                    dict(
                        weight=w1p,
                        bias=b1p,
                        border_top=c_top,
                        border_left=c_left,
                        border_tl=c_tl,
                        act=p1["act"],
                        h=h,
                        w=w,
                        name=p1["name"] + "_vp_stem",
                    ),
                    s1.nodes,
                )
            )
        elif np.any(np.asarray(offset) != 0):
            interior, corr = stem_offset_map(p1["weight"], offset, h, w)
            b1p = b1p + np.tile(interior, 4)
            pre = s1.outputs[0] + "__stem_pre"
            mid = s1.outputs[0] + "__stem_mid"
            # weight_terms=2: the folded offset makes the bias large next to conv 1's output (the interior constant
            # sum_c w * (-mean / std) ~ 10); one bf16 rounding of it is a per-channel error at every pixel (w4:
            # AutoDrive distance relL2 1e-2 instead of 1e-3), two bf16 terms keep it at ~fp32
            new.append(
                Step(
                    "conv",
                    (inp,),
                    (pre,),
                    dict(
                        weight=w1p,
                        bias=b1p,
                        stride=(1, 1),
                        padding=(0, 0, 0, 0),
                        groups=1,
                        act=None,
                        weight_terms=2,
                        name=p1["name"] + "_s2d4",
                    ),
                    s1.nodes,
                )
            )
            new.append(
                Step("add_const", (pre,), (mid,), dict(map=corr, name=p1["name"] + "_offset"))
            )
            new.append(Step("act", (mid,), s1.outputs, dict(kind=p1["act"])))
            plan.meta[pre] = plan.meta[mid] = ("map", h // 4, w // 4, 4 * cout1)
        else:
            new.append(
                Step(
                    "conv",
                    (inp,),
                    s1.outputs,
                    dict(
                        weight=w1p,
                        bias=b1p,
                        stride=(1, 1),
                        padding=(0, 0, 0, 0),
                        groups=1,
                        act=p1["act"],
                        name=p1["name"] + "_s2d4",
                    ),
                    s1.nodes,
                )
            )
        i1 = steps.index(s1)
        steps[i1 : i1 + 1] = new
        s2.params = dict(
            p2,
            weight=stem_conv2(p2["weight"]),
            stride=(1, 1),
            padding=(1, 0, 1, 0),
            name=p2["name"] + "_s2d2",
        )
        plan.meta[inp] = ("map", hc, wc, S2D * S2D * 3)
        plan.meta[s1.outputs[0]] = ("map", h // 4, w // 4, 4 * cout1)
    for i, s in enumerate(steps):
        s.index = i
    plan.steps = steps
    plan.input_format = "s2d4_wide" if fused_stem else "s2d4"
