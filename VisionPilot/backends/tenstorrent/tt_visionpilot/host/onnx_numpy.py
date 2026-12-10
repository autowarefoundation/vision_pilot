# SPDX-License-Identifier: Apache-2.0
"""A small numpy interpreter for the ONNX ops of the VisionPilot graphs (NCHW, float32 by default).

Uses: the host tail of each network (the few ops after the last device tensor: AutoSteer's soft-argmax, AutoSpeed's
DFL box decode, AutoDrive's MLP), the CPU reference when onnxruntime is absent, and the layout check of the device
plan on the host. Only the ops the folded graphs contain are implemented; anything else raises.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..graph import Graph, Node

_OPS: Dict[str, Callable[[Node, List[Any]], List[np.ndarray]]] = {}


def _op(*names: str):
    def deco(fn):
        for n in names:
            _OPS[n] = fn
        return fn

    return deco


def supported_ops() -> List[str]:
    return sorted(_OPS)


def run(
    graph: Graph,
    feeds: Dict[str, np.ndarray],
    *,
    nodes: Optional[Iterable[Node]] = None,
    env: Optional[Dict[str, np.ndarray]] = None,
    dtype: Any = np.float32,
) -> Dict[str, np.ndarray]:
    """Run ``nodes`` (default: the whole graph) and return the environment (every computed tensor by name).
    ``env`` seeds tensors computed elsewhere (e.g. the device outputs of the plan)."""
    out: Dict[str, np.ndarray] = {}
    if env:
        out.update(env)
    out.update(feeds)
    for n in (graph.nodes if nodes is None else nodes):
        fn = _OPS.get(n.op)
        if fn is None:
            raise NotImplementedError(f"onnx_numpy: op {n.op} ({n.name}) is not implemented")
        args = []
        for i in n.inputs:
            if not i:
                args.append(None)
            elif i in out:
                args.append(out[i])
            elif graph.is_const(i):
                args.append(graph.const(i))
            else:
                raise KeyError(f"onnx_numpy: {n.name} needs {i!r}, which is not computed")
        res = fn(n, args)
        for o, v in zip(n.outputs, res):
            if o:
                v = np.asarray(v)
                if v.dtype.kind == "f" and v.dtype != dtype:
                    v = v.astype(dtype)
                out[o] = v
    return out


# ----------------------------------------------------------------------------- element-wise


@_op("Add")
def _add(n, a):
    return [a[0] + a[1]]


@_op("Sub")
def _sub(n, a):
    return [a[0] - a[1]]


@_op("Mul")
def _mul(n, a):
    return [a[0] * a[1]]


@_op("Div")
def _div(n, a):
    return [a[0] / a[1]]


def _float(x: np.ndarray) -> np.ndarray:
    """float32 stays float32 (onnxruntime's arithmetic), anything else goes to float64."""
    return x if x.dtype == np.float32 else x.astype(np.float64)


@_op("Sigmoid")
def _sigmoid(n, a):
    x = _float(a[0])
    with np.errstate(over="ignore"):
        return [1.0 / (1.0 + np.exp(-x))]


@_op("Relu")
def _relu(n, a):
    return [np.maximum(a[0], 0)]


@_op("Tanh")
def _tanh(n, a):
    return [np.tanh(a[0])]


@_op("Exp")
def _exp(n, a):
    return [np.exp(a[0])]


@_op("Identity")
def _identity(n, a):
    return [a[0]]


@_op("Cast")
def _cast(n, a):
    import onnx

    return [a[0].astype(onnx.helper.tensor_dtype_to_np_dtype(int(n.attr("to"))))]


# ----------------------------------------------------------------------------- shape ops


def _axes(n: Node, a: List[Any], idx: int) -> Optional[List[int]]:
    if len(a) > idx and a[idx] is not None:
        return [int(x) for x in np.asarray(a[idx]).reshape(-1)]
    v = n.attr("axes")
    return None if v is None else [int(x) for x in v]


@_op("Reshape")
def _reshape(n, a):
    shape = [int(s) for s in np.asarray(a[1]).reshape(-1)]
    if not n.attr("allowzero", 0):
        shape = [a[0].shape[i] if s == 0 else s for i, s in enumerate(shape)]
    return [a[0].reshape(shape)]


@_op("Transpose")
def _transpose(n, a):
    perm = n.attr("perm")
    return [np.transpose(a[0], perm)]


@_op("Squeeze")
def _squeeze(n, a):
    axes = _axes(n, a, 1)
    return [np.squeeze(a[0], axis=None if axes is None else tuple(axes))]


@_op("Unsqueeze")
def _unsqueeze(n, a):
    x = a[0]
    for ax in sorted(_axes(n, a, 1)):
        x = np.expand_dims(x, ax)
    return [x]


@_op("Concat")
def _concat(n, a):
    return [np.concatenate([x for x in a if x is not None], axis=int(n.attr("axis")))]


@_op("Split")
def _split(n, a):
    axis = int(n.attr("axis", 0))
    x = a[0]
    if len(a) > 1 and a[1] is not None:
        sizes = [int(s) for s in np.asarray(a[1]).reshape(-1)]
    elif n.attr("split") is not None:
        sizes = [int(s) for s in n.attr("split")]
    else:
        k = int(n.attr("num_outputs", len(n.outputs)))
        step = -(-x.shape[axis] // k)
        sizes = [min(step, x.shape[axis] - i * step) for i in range(k)]
    idx = np.cumsum(sizes)[:-1]
    return list(np.split(x, idx, axis=axis))


@_op("Shape")
def _shape(n, a):
    return [np.asarray(a[0].shape, np.int64)]


@_op("Gather")
def _gather(n, a):
    return [np.take(a[0], np.asarray(a[1]).astype(np.int64), axis=int(n.attr("axis", 0)))]


@_op("Expand")
def _expand(n, a):
    shape = [int(s) for s in np.asarray(a[1]).reshape(-1)]
    return [a[0] * np.ones(shape, a[0].dtype)]


# ----------------------------------------------------------------------------- reductions, softmax, matmul


@_op("ReduceMean")
def _reduce_mean(n, a):
    axes = _axes(n, a, 1)
    return [
        np.mean(
            a[0], axis=None if axes is None else tuple(axes), keepdims=bool(n.attr("keepdims", 1))
        )
    ]


@_op("ReduceSum")
def _reduce_sum(n, a):
    axes = _axes(n, a, 1)
    return [
        np.sum(
            a[0], axis=None if axes is None else tuple(axes), keepdims=bool(n.attr("keepdims", 1))
        )
    ]


@_op("Softmax")
def _softmax(n, a):
    axis = int(n.attr("axis", -1))
    x = _float(a[0])
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return [e / e.sum(axis=axis, keepdims=True)]


@_op("MatMul")
def _matmul(n, a):
    return [np.matmul(a[0], a[1])]


@_op("Gemm")
def _gemm(n, a):
    x, w = a[0], a[1]
    if n.attr("transA", 0):
        x = x.T
    if n.attr("transB", 0):
        w = w.T
    y = float(n.attr("alpha", 1.0)) * (x @ w)
    if len(a) > 2 and a[2] is not None:
        y = y + float(n.attr("beta", 1.0)) * a[2]
    return [y]


# ----------------------------------------------------------------------------- conv, pool, resize


def conv_nchw(
    x: np.ndarray,
    w: np.ndarray,
    b: Optional[np.ndarray],
    strides: Sequence[int],
    pads: Sequence[int],
    dilations: Sequence[int],
    group: int,
) -> np.ndarray:
    """N-D (1-D or 2-D) convolution; ``pads`` as ONNX orders them (all begins, then all ends)."""
    nd = x.ndim - 2
    if nd == 1:
        y = conv_nchw(
            x[:, :, None, :],
            w[:, :, None, :],
            b,
            (1, strides[0]),
            (0, pads[0], 0, pads[1]),
            (1, dilations[0]),
            group,
        )
        return y[:, :, 0, :]
    if nd != 2:
        raise NotImplementedError(f"conv of {nd}-D input")
    (sh, sw), (dh, dw) = strides, dilations
    pt, pl, pb, pr = pads
    xp = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (pt, pb), (pl, pr)))
    n_, c, _, _ = xp.shape
    o, cg, kh, kw = w.shape
    og = o // group
    win = np.lib.stride_tricks.sliding_window_view(
        xp, ((kh - 1) * dh + 1, (kw - 1) * dw + 1), axis=(2, 3)
    )
    win = win[:, :, ::sh, ::sw, ::dh, ::dw]  # [N, C, OH, OW, kh, kw]
    oh, ow = win.shape[2], win.shape[3]
    out = np.empty((n_, o, oh, ow), np.float32)
    for gi in range(group):
        wg = w[gi * og : (gi + 1) * og].reshape(og, -1).astype(np.float32)  # [og, cg*kh*kw]
        xg = win[:, gi * cg : (gi + 1) * cg]  # [N, cg, OH, OW, kh, kw]
        cols = np.ascontiguousarray(np.moveaxis(xg, 1, 3)).reshape(
            n_, oh, ow, -1
        )  # [N, OH, OW, cg*kh*kw]
        out[:, gi * og : (gi + 1) * og] = np.moveaxis(cols @ wg.T, 3, 1)
    if b is not None:
        out += b.reshape(1, -1, 1, 1).astype(np.float32)
    return out


@_op("Conv")
def _conv(n, a):
    x, w = a[0], a[1]
    b = a[2] if len(a) > 2 else None
    nd = x.ndim - 2
    strides = n.attr("strides", [1] * nd)
    pads = n.attr("pads", [0] * (2 * nd))
    dil = n.attr("dilations", [1] * nd)
    if n.attr("auto_pad", "NOTSET") not in ("NOTSET", ""):
        raise NotImplementedError(f"{n.name}: auto_pad {n.attr('auto_pad')}")
    return [conv_nchw(x, w, b, strides, pads, dil, int(n.attr("group", 1)))]


@_op("MaxPool")
def _maxpool(n, a):
    x = a[0]
    kh, kw = n.attr("kernel_shape")
    sh, sw = n.attr("strides", [1, 1])
    pt, pl, pb, pr = n.attr("pads", [0, 0, 0, 0])
    if n.attr("ceil_mode", 0) or any(d != 1 for d in n.attr("dilations", [1, 1])):
        raise NotImplementedError(f"{n.name}: ceil_mode / dilation")
    xp = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), constant_values=-np.inf)
    win = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw]
    return [win.max(axis=(4, 5))]


@_op("Resize")
def _resize(n, a):
    x = a[0]
    if n.attr("mode", "nearest") != "nearest":
        raise NotImplementedError(f"{n.name}: resize mode {n.attr('mode')}")
    scales = a[2] if len(a) > 2 and a[2] is not None and np.asarray(a[2]).size else None
    sizes = a[3] if len(a) > 3 and a[3] is not None and np.asarray(a[3]).size else None
    if sizes is not None:
        out_shape = [int(s) for s in np.asarray(sizes).reshape(-1)]
        scales = [o / i for o, i in zip(out_shape, x.shape)]
    else:
        scales = [float(s) for s in np.asarray(scales).reshape(-1)]
        out_shape = [int(np.floor(i * s)) for i, s in zip(x.shape, scales)]
    ctm = n.attr("coordinate_transformation_mode", "half_pixel")
    mode = n.attr("nearest_mode", "round_prefer_floor")
    y = x
    for ax, (ins, outs, s) in enumerate(zip(x.shape, out_shape, scales)):
        if ins == outs:
            continue
        o = np.arange(outs, dtype=np.float64)
        if ctm == "asymmetric":
            src = o / s
        elif ctm in ("half_pixel", "pytorch_half_pixel"):
            src = (o + 0.5) / s - 0.5
        elif ctm == "align_corners":
            src = o * (ins - 1) / max(outs - 1, 1)
        else:
            raise NotImplementedError(f"{n.name}: coordinate_transformation_mode {ctm}")
        if mode == "floor":
            idx = np.floor(src)
        elif mode == "ceil":
            idx = np.ceil(src)
        elif mode == "round_prefer_ceil":
            idx = np.floor(src + 0.5)
        else:
            idx = np.ceil(src - 0.5)
        y = np.take(y, np.clip(idx, 0, ins - 1).astype(np.int64), axis=ax)
    return [y]
