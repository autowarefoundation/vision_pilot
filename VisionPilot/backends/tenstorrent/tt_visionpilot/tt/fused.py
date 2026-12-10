# SPDX-License-Identifier: Apache-2.0
"""Custom megakernels for VisionPilot on Blackhole p150 (ttnn.generic_op)."""
from __future__ import annotations

import os
import struct
from typing import Any, List, Optional, Tuple

import numpy as np

from ..stem import S2D, wide_cols

__all__ = ["ctx_mean", "vp_stem_weights", "vp_stem"]

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TB16 = 2048
TB32 = 4096


def _grid(dev: Any) -> Tuple[int, int, int, Any]:
    import ttnn

    g = dev.compute_with_storage_grid_size()
    crs = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))]
    )
    return g.x, g.y, g.x * g.y, crs


def _cb(crs: Any, idx: int, pages: int, dtype: Any, page_bytes: int):
    import ttnn

    return ttnn.CBDescriptor(
        total_size=pages * page_bytes,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(idx, dtype, page_bytes)],
    )


def _acc(t: Any) -> List[int]:
    import ttnn

    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _kernel(crs: Any, filename: str, ct_args: List[int], rt_args: List[int], config: Any):
    import ttnn

    return ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, filename),
        core_ranges=crs,
        compile_time_args=ct_args,
        common_runtime_args=rt_args,
        config=config,
    )


def _bf16_bits(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return rounded & 0xFFFF


def ctx_mean(x: Any, rows: int, channels: int, memory_config: Any = None) -> Any:
    """Exact 120-core parallel spatial mean over bf16 TILE ``[1, 1, rows, channels]`` -> bf16 TILE ``[1, 1, 1, channels]``
    (supports DRAM interleaved and L1 height-sharded inputs; ``rows`` multiple of 32, power-of-2 scale exact in bf16;
    ``channels`` multiple of 32 <= 256). Replaces single-core ``ttnn.matmul(ones, x)`` (317 us -> ~15 us on 128x256).
    """
    import ttnn

    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"ctx_mean: expected bf16 TILE, got {x.dtype} {x.layout}")
    if rows % 32 or channels % 32 or channels > 256:
        raise ValueError(
            f"ctx_mean: rows ({rows}) and channels ({channels} <= 256) must be multiples of 32"
        )
    mt = rows // 32
    ct = channels // 32
    dev = x.device()
    gx, _, nc, crs = _grid(dev)
    # Pick worker count NW <= min(nc, mt) that fills complete 32-row tiles (or exactly 16 with worker-side row+16 zero)
    if mt >= 96 and nc >= 96:
        nw = 96
    elif mt >= 64 and nc >= 64:
        nw = 64
    elif mt >= 32 and nc >= 32:
        nw = 32
    elif mt >= 16 and nc >= 16:
        nw = 16
    else:
        raise ValueError(f"ctx_mean: unsupported mt={mt} on nc={nc}")
    rn = (nw + 31) // 32
    scale_bits = _bf16_bits(1.0 / float(rows))
    c0 = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, channels]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        dev,
        memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )
    CB_S, CB_ONE, CB_X, CB_PART, CB_GATH, CB_OUT = 0, 1, 2, 3, 4, 16
    cbs = [
        _cb(crs, CB_S, 1, ttnn.bfloat16, TB16),
        _cb(crs, CB_ONE, 1, ttnn.bfloat16, TB16),
        _cb(crs, CB_X, 2 * ct, ttnn.bfloat16, TB16),
        _cb(crs, CB_PART, ct, ttnn.float32, TB32),
        _cb(crs, CB_GATH, rn * ct, ttnn.float32, TB32),
        _cb(crs, CB_OUT, ct, ttnn.bfloat16, TB16),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0)]
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        dst_full_sync_en=(ct > 4),
        math_approx_mode=False,
    )
    ks = [
        _kernel(
            crs,
            "ctx_mean_reader.cpp",
            [mt, ct, nw, gx, scale_bits, CB_S, CB_ONE, CB_X] + _acc(x),
            [x.buffer_address()],
            ttnn.ReaderConfigDescriptor(),
        ),
        _kernel(
            crs,
            "ctx_mean_writer.cpp",
            [ct, nw, gx, rn, c0.x, c0.y, 0, CB_PART, CB_GATH, CB_OUT] + _acc(out),
            [out.buffer_address()],
            ttnn.WriterConfigDescriptor(),
        ),
        _kernel(
            crs,
            "ctx_mean_compute.cpp",
            [mt, ct, nw, gx, rn, CB_S, CB_ONE, CB_X, CB_PART, CB_GATH, CB_OUT],
            [],
            ccfg,
        ),
    ]
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=sems, cbs=cbs))
    return out


def _round_bf16(a: np.ndarray) -> np.ndarray:
    """Round float32 to nearest bfloat16 (ties to even), returned as float32."""
    f = np.ascontiguousarray(a, np.float32)
    u = f.view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def vp_stem_weights(
    weight: Any,
    bias: Any,
    *,
    border_top: Optional[Any] = None,
    border_left: Optional[Any] = None,
    border_tl: Optional[Any] = None,
    terms: int = 3,
) -> np.ndarray:
    """Pack ``vp_stem`` conv1 weights ``[64, 48, 2, 2]`` (OIHW from ``stem_conv1``), interior bias ``[64]``, and
    optional border vectors (``border_top``, ``border_left``, ``border_tl`` of shape ``[64]``) into a
    ``[terms * 14 * 32, 32]`` float32 tile stack where every entry is an exact bfloat16 value.

    With ``terms=3`` (default), every float32 weight, bias, and border entry is decomposed bit-exactly into 3 bf16
    terms (all 24 significant bits preserved without TF32 SrcA truncation), ordered smallest-to-largest so fp32 DEST
    accumulation preserves low-order bits. Tile ``p * 14 + k * 2 + n`` holds K-tile ``k`` (``0..5`` = im2col
    ``[y,x | y,x+1 | y+1,x | y+1,x+1]``, ``6`` = 4-row bias/border tile) and N-tile ``n`` (``0..1``).
    """
    w = np.asarray(weight, np.float64)
    b = np.asarray(bias, np.float64)
    if w.shape != (64, 48, 2, 2) or b.shape != (64,):
        raise ValueError(
            f"vp_stem_weights: expected weight (64, 48, 2, 2) + bias (64,), got {w.shape} + {b.shape}"
        )
    if terms not in (1, 2, 3):
        raise ValueError(f"vp_stem_weights: terms must be 1, 2, or 3, got {terms}")

    m = np.zeros((224, 64), np.float64)
    m[0:48, :] = w[:, :, 0, 0].T
    m[48:96, :] = w[:, :, 0, 1].T
    m[96:144, :] = w[:, :, 1, 0].T
    m[144:192, :] = w[:, :, 1, 1].T
    m[192, :] = b
    if border_top is not None:
        bt = np.asarray(border_top, np.float64)
        if bt.shape != (64,):
            raise ValueError(f"vp_stem_weights: border_top expected (64,), got {bt.shape}")
        m[193, :] = bt
    if border_left is not None:
        bl = np.asarray(border_left, np.float64)
        if bl.shape != (64,):
            raise ValueError(f"vp_stem_weights: border_left expected (64,), got {bl.shape}")
        m[194, :] = bl
    if border_tl is not None:
        btl = np.asarray(border_tl, np.float64)
        if btl.shape != (64,):
            raise ValueError(f"vp_stem_weights: border_tl expected (64,), got {btl.shape}")
        m[195, :] = btl

    rem = m.copy()
    mats: List[np.ndarray] = []
    for _ in range(terms):
        t = _round_bf16(rem.astype(np.float32))
        mats.append(t)
        rem = rem - t.astype(np.float64)
    mats.reverse()  # accumulate smallest residual term first in fp32 DEST

    tiles = [
        mat[k * 32 : (k + 1) * 32, n * 32 : (n + 1) * 32]
        for mat in mats
        for k in range(7)
        for n in range(2)
    ]
    return np.ascontiguousarray(np.concatenate(tiles, axis=0), np.float32)


def vp_stem(
    x: Any,
    weight: Any,
    height: int,
    width: int,
    *,
    silu: bool = True,
    terms: int = 3,
    memory_config: Any = None,
) -> Any:
    """Fused uint8 wide-row S2D4 stem kernel (uint8->bf16 LUT + 2x2/s1 conv 48->64 + bias + ImageNet border + SiLU).

    ``x``: uint8 ROW_MAJOR ``[1, 1, Hc, Wp * 48]`` (from ``pack_s2d4(..., wide=True)``; 129 pages of 12,480 B for
    512x1024). ``weight``: :func:`vp_stem_weights` uploaded as bf16 TILE ``[1, 1, terms * 14 * 32, 32]``.
    Returns bf16 TILE ``[1, 1, (H/4) * (W/4), 64]`` in DRAM (or ``memory_config``)."""
    import ttnn

    if height % S2D or width % (S2D * 32):
        raise ValueError(
            f"vp_stem: height ({height}) must be a multiple of 4 and width ({width}) of 128"
        )
    if terms not in (1, 2, 3):
        raise ValueError(f"vp_stem: terms must be 1, 2, or 3, got {terms}")
    oh, ow = height // S2D, width // S2D
    hc, wc = oh + 1, ow + 1
    wp = wide_cols(wc)
    row_bytes = wp * S2D * S2D * 3
    if (
        x.dtype != ttnn.uint8
        or x.layout != ttnn.ROW_MAJOR_LAYOUT
        or tuple(int(s) for s in x.shape)[-2:] != (hc, row_bytes)
    ):
        raise ValueError(
            f"vp_stem: x expected uint8 ROW_MAJOR [{hc}, {row_bytes}], "
            f"got {x.dtype} {x.layout} {tuple(int(s) for s in x.shape)}"
        )
    wt = terms * 14
    if (
        weight.dtype != ttnn.bfloat16
        or weight.layout != ttnn.TILE_LAYOUT
        or tuple(int(s) for s in weight.shape)[-2:] != (wt * 32, 32)
    ):
        raise ValueError(
            f"vp_stem: weight expected bf16 TILE [{wt * 32}, 32], "
            f"got {weight.dtype} {weight.layout} {tuple(int(s) for s in weight.shape)}"
        )

    ct = ow // 32
    units = oh * ct
    dev = x.device()
    gx, _, nc, crs = _grid(dev)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, oh * ow, 64]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        dev,
        memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )

    CB_W, CB_M, CB_RM, CB_X, CB_SCR, CB_OUT = 0, 1, 2, 3, 4, 16
    cbs = [
        _cb(crs, CB_W, wt, ttnn.bfloat16, TB16),
        _cb(crs, CB_M, 4, ttnn.bfloat16, TB16),
        _cb(crs, CB_RM, 12, ttnn.bfloat16, TB16),
        _cb(crs, CB_X, 6, ttnn.bfloat16, TB16),
        _cb(crs, CB_SCR, 5, ttnn.bfloat16, TB16),
        _cb(crs, CB_OUT, 4, ttnn.bfloat16, TB16),
    ]
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
        math_approx_mode=False,
    )
    ks = [
        _kernel(
            crs,
            "vp_stem_reader.cpp",
            [units, nc, gx, oh, wt, CB_W, CB_M, CB_RM, CB_SCR] + _acc(x) + _acc(weight),
            [x.buffer_address(), weight.buffer_address()],
            ttnn.ReaderConfigDescriptor(),
        ),
        _kernel(
            crs,
            "vp_stem_writer.cpp",
            [units, nc, gx, oh, ct, CB_OUT] + _acc(out),
            [out.buffer_address()],
            ttnn.WriterConfigDescriptor(),
        ),
        _kernel(
            crs,
            "vp_stem_compute.cpp",
            [units, nc, gx, oh, terms, int(bool(silu)), CB_W, CB_M, CB_RM, CB_X, CB_OUT],
            [],
            ccfg,
        ),
    ]
    ttnn.generic_op([x, weight, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out
