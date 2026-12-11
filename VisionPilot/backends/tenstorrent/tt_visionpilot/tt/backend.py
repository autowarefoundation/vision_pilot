# SPDX-License-Identifier: Apache-2.0
"""ttnn backend of the plan (``plan.Plan``): every step on the p150.

Maps are ttaw ``FeatureMap``s (``[1, 1, H*W, C]`` TILE bf16; kxk convs run on the L1 path and keep L1 height-sharded
outputs when ``VP_KEEP_L1=1`` [default], falling back to DRAM interleaved only before ops that require it), vectors are
``[1, 1, 1, N]`` TILE tensors. Convs are ttaw ``Conv2d`` (HiFi4 + fp32 accumulation + packer L1 accumulation, weights
prepared by the first call), matmuls take an explicit HiFi4 + fp32 compute config (``ttaw.precision``: a matmul
without one drops to LoFi). CTX spatial means use the 120-core parallel ``tt/fused.py:ctx_mean`` kernel (``VP_FUSED_MEAN=1``
default), SPPF chained maxpools stay ROW_MAJOR through concat, and C2PSA attention batches across heads.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..plan import Step
from ..ttaw.ops.conv import (
    CONV_PRECISION,
    Conv2d,
    FeatureMap,
    concat_channels,
    fmap_from_numpy,
    fmap_to_numpy,
)
from ..ttaw.ops.upsample import upsample_nearest
from ..ttaw.precision import compute_kernel_config


class TtBackend:
    def __init__(
        self,
        device: Any,
        *,
        conv_precision: str = CONV_PRECISION,
        weight_terms: int = 1,
        matmul_fidelity: str = "HiFi4",
        keep_l1: Optional[bool] = None,
        fused_mean: Optional[bool] = None,
        fused_stem: Optional[bool] = None,
    ):
        import os

        self.device = device
        # VP_CONV_PRECISION overrides the conv precision (experiments; ttaw Precision spec)
        self.conv_precision = os.environ.get("VP_CONV_PRECISION", conv_precision)
        self.weight_terms = int(weight_terms)
        self.keep_l1 = (
            (os.environ.get("VP_KEEP_L1", "1") != "0") if keep_l1 is None else bool(keep_l1)
        )
        self.fused_mean = (
            (os.environ.get("VP_FUSED_MEAN", "1") != "0")
            if fused_mean is None
            else bool(fused_mean)
        )
        self.fused_stem = (
            (os.environ.get("VP_FUSED_STEM", "1") != "0")
            if fused_stem is None
            else bool(fused_stem)
        )
        self._stem_terms = int(os.environ.get("VP_STEM_TERMS", "3"))
        self._mm_cfg = None
        self._mm_fidelity = matmul_fidelity
        self._layers: Dict[int, Any] = {}

    # ------------------------------------------------------------------ helpers
    @property
    def mm_config(self):
        if self._mm_cfg is None:
            self._mm_cfg = compute_kernel_config(
                self._mm_fidelity, fp32_acc=True, packer_l1_acc=True
            )
        return self._mm_cfg

    def _const(self, key: Any, make) -> Any:
        v = self._layers.get(key)
        if v is None:
            v = make()
            self._layers[key] = v
        return v

    def _upload(self, a: np.ndarray, dtype: str = "bfloat16", layout: str = "tile") -> Any:
        import torch
        import ttnn

        lay = ttnn.TILE_LAYOUT if layout == "tile" else ttnn.ROW_MAJOR_LAYOUT
        dt = {"bfloat16": ttnn.bfloat16, "float32": ttnn.float32}[dtype]
        return ttnn.from_torch(
            torch.from_numpy(np.ascontiguousarray(a, np.float32)),
            dtype=dt,
            layout=lay,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    @staticmethod
    def _dram(x: Any) -> Any:
        import ttnn

        if isinstance(x, FeatureMap):
            t = x.tensor
            if t.memory_config().is_sharded():
                t = ttnn.sharded_to_interleaved(t, ttnn.DRAM_MEMORY_CONFIG)
            if t.layout != ttnn.TILE_LAYOUT:
                t = ttnn.to_layout(t, ttnn.TILE_LAYOUT)
            return x if t is x.tensor else x.with_tensor(t)
        t = x
        if t.memory_config().is_sharded():
            t = ttnn.sharded_to_interleaved(t, ttnn.DRAM_MEMORY_CONFIG)
        if t.layout != ttnn.TILE_LAYOUT:
            t = ttnn.to_layout(t, ttnn.TILE_LAYOUT)
        return t

    # ------------------------------------------------------------------ I/O
    def input_map(self, nchw: np.ndarray, layout: str = "row_major") -> FeatureMap:
        return fmap_from_numpy(nchw, self.device, dtype="bfloat16", layout=layout)

    @staticmethod
    def to_nchw(value: FeatureMap, meta: Sequence = None) -> np.ndarray:
        return fmap_to_numpy(value)

    @staticmethod
    def release(value: Any) -> None:
        import ttnn

        if isinstance(value, FeatureMap):
            value.deallocate()
        elif value is not None and hasattr(value, "is_allocated") and value.is_allocated():
            ttnn.deallocate(value, False)

    # ------------------------------------------------------------------ steps
    def step(self, s: Step, args: List[Any], metas: List[Sequence]) -> Any:
        return getattr(self, "_" + s.kind)(s, args, metas)

    def _conv(self, s: Step, args, metas):
        p = s.params
        x = args[0]
        if not isinstance(x, FeatureMap):
            _, h, w, c = metas[0]
            x = FeatureMap(x, 1, h, w, c)
        kh, kw_ = p["weight"].shape[2:]
        is_1x1 = (kh, kw_) == (1, 1) and tuple(p["stride"]) == (1, 1)
        wt = int(p.get("weight_terms", self.weight_terms))
        if self.keep_l1 and not is_1x1:
            ckw = dict(
                slicing="l1",
                conv_config={"config_tensors_in_dram": True},
                output_memory_config=None if wt == 1 else "dram",
            )
        else:
            ckw = {}
        conv = self._const(
            s.index,
            lambda: Conv2d(
                p["weight"],
                p["bias"],
                stride=p["stride"],
                padding=p["padding"],
                groups=p["groups"],
                activation=p["act"],
                precision=self.conv_precision,
                weight_terms=wt,
                name=p["name"],
                **ckw,
            ),
        )
        return conv(x)

    def _vp_stem(self, s: Step, args, metas):
        from .fused import vp_stem, vp_stem_weights

        p = s.params
        x = args[0].tensor if isinstance(args[0], FeatureMap) else args[0]
        terms = int(p.get("weight_terms", self._stem_terms))
        w = self._const(
            s.index,
            lambda: self._upload(
                vp_stem_weights(
                    p["weight"],
                    p["bias"],
                    border_top=p.get("border_top"),
                    border_left=p.get("border_left"),
                    border_tl=p.get("border_tl"),
                    terms=terms,
                )[None, None],
                dtype="bfloat16",
                layout="tile",
            ),
        )
        y = vp_stem(x, w, int(p["h"]), int(p["w"]), silu=(p["act"] == "silu"), terms=terms)
        return FeatureMap(y, 1, int(p["h"]) // 4, int(p["w"]) // 4, int(p["weight"].shape[0]))

    def _act(self, s: Step, args, metas):
        import ttnn

        x = args[0]
        if x.tensor.layout != ttnn.TILE_LAYOUT:
            x = self._dram(x)
        fn = {"silu": ttnn.silu, "sigmoid": ttnn.sigmoid}[s.params["kind"]]
        return x.with_tensor(fn(x.tensor))

    def _add(self, s: Step, args, metas):
        import ttnn

        a, b = args
        if (
            a.tensor.memory_config().is_sharded()
            and b.tensor.memory_config().is_sharded()
            and a.tensor.memory_config() == b.tensor.memory_config()
            and a.tensor.layout == ttnn.TILE_LAYOUT
            and b.tensor.layout == ttnn.TILE_LAYOUT
        ):
            return a.with_tensor(ttnn.add(a.tensor, b.tensor))
        a, b = self._dram(a), self._dram(b)
        return a.with_tensor(ttnn.add(a.tensor, b.tensor))

    def _add_const(self, s: Step, args, metas):
        import ttnn

        x = self._dram(args[0])
        c = self._const(
            s.index, lambda: self._upload(np.asarray(s.params["map"], np.float32)[None, None])
        )
        return x.with_tensor(ttnn.add(x.tensor, c))

    def _mul(self, s: Step, args, metas):
        import ttnn

        a, b = args
        if (
            a.tensor.memory_config().is_sharded()
            and b.tensor.memory_config().is_sharded()
            and a.tensor.memory_config() == b.tensor.memory_config()
            and a.tensor.layout == ttnn.TILE_LAYOUT
            and b.tensor.layout == ttnn.TILE_LAYOUT
        ):
            return a.with_tensor(ttnn.multiply(a.tensor, b.tensor))
        a, b = self._dram(a), self._dram(b)
        return a.with_tensor(ttnn.multiply(a.tensor, b.tensor))

    def _slice(self, s: Step, args, metas):
        import ttnn

        x = self._dram(args[0])
        shape = [int(d) for d in x.tensor.shape]
        begin = [0, 0, 0, s.params["begin"]]
        end = [shape[0], shape[1], shape[2], s.params["end"]]
        return x.with_tensor(ttnn.slice(x.tensor, begin, end), s.params["end"] - s.params["begin"])

    def _concat(self, s: Step, args, metas):
        import ttnn

        # SPPF optimization: when maxpool inputs stay ROW_MAJOR, concat in ROW_MAJOR and tilize ONCE
        if any(a.tensor.layout == ttnn.ROW_MAJOR_LAYOUT for a in args):
            rms = []
            for a in args:
                t = a.tensor
                if t.memory_config().is_sharded():
                    t = ttnn.sharded_to_interleaved(t, ttnn.DRAM_MEMORY_CONFIG)
                if t.layout != ttnn.ROW_MAJOR_LAYOUT:
                    t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
                rms.append(t)
            y = ttnn.concat(rms, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            y = ttnn.to_layout(y, ttnn.TILE_LAYOUT)
            return FeatureMap(
                y, args[0].batch, args[0].height, args[0].width, sum(a.channels for a in args)
            )
        return concat_channels([self._dram(a) for a in args])

    def _maxpool(self, s: Step, args, metas):
        import ttnn

        x = args[0]
        (kh, kw), (sh, sw), (ph, pw) = s.params["kernel"], s.params["stride"], s.params["padding"]
        t = x.tensor
        if t.memory_config().is_sharded():
            t = ttnn.sharded_to_interleaved(t, ttnn.DRAM_MEMORY_CONFIG)
        if t.layout != ttnn.ROW_MAJOR_LAYOUT:
            t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
        y = ttnn.max_pool2d(
            t,
            x.batch,
            x.height,
            x.width,
            x.channels,
            [kh, kw],
            [sh, sw],
            [ph, pw],
            [1, 1],
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # Keep ROW_MAJOR through chained SPPF maxpools -> concat (eliminates 4 layout conversions per backbone)
        oh = (x.height + 2 * ph - kh) // sh + 1
        ow = (x.width + 2 * pw - kw) // sw + 1
        return FeatureMap(y, x.batch, oh, ow, x.channels)

    def _upsample(self, s: Step, args, metas):
        return upsample_nearest(self._dram(args[0]), s.params["scale"])

    def _mean(self, s: Step, args, metas):
        import ttnn

        x = args[0]
        rows = x.rows
        if (
            self.fused_mean
            and x.tensor.layout == ttnn.TILE_LAYOUT
            and x.tensor.dtype == ttnn.bfloat16
            and rows % 32 == 0
            and (rows & (rows - 1)) == 0
            and x.channels % 32 == 0
            and x.channels <= 256
            and rows // 32 >= 16
        ):
            from .fused import ctx_mean

            return ctx_mean(x.tensor, rows, x.channels)
        x = self._dram(x)
        # mean over rows as a matmul with a 1/rows row (fp32 accumulation; 1/rows is a power of two here)
        ones = self._const(
            ("mean", rows), lambda: self._upload(np.full((1, 1, 1, rows), 1.0 / rows, np.float32))
        )
        # float32 output: a bf16 output rounds the mean (relL2 1.5e-3 vs 5e-5, probe w3), one cast for the linear
        m = ttnn.matmul(ones, x.tensor, compute_kernel_config=self.mm_config, dtype=ttnn.float32)
        return ttnn.typecast(m, ttnn.bfloat16)

    def _alias(self, s: Step, args, metas):
        return args[0]

    def _linear(self, s: Step, args, metas):
        import ttnn

        p = s.params
        wt, b = self._const(
            s.index,
            lambda: (
                self._upload(np.ascontiguousarray(p["weight"].T)[None, None]),
                None if p["bias"] is None else self._upload(p["bias"].reshape(1, 1, 1, -1)),
            ),
        )
        y = ttnn.linear(args[0], wt, bias=b, compute_kernel_config=self.mm_config)
        if p["act"] == "silu":
            y = ttnn.silu(y)
        elif p["act"] is not None:
            raise ValueError(f"linear activation {p['act']}")
        return y

    def _vec_to_map(self, s: Step, args, metas):
        import ttnn

        t = ttnn.transpose(args[0], -2, -1)  # [1, 1, 1, n] -> [1, 1, n, 1]
        return FeatureMap(t, 1, s.params["h"], s.params["w"], 1)

    def _attention(self, s: Step, args, metas):
        import ttnn

        p = s.params
        x = self._dram(args[0])
        heads, dk, dv = p["heads"], p["dk"], p["dv"]
        cq = 2 * dk + dv
        rows = x.rows
        qs, ks, vs = [], [], []
        for hd in range(heads):
            base = hd * cq
            qs.append(ttnn.slice(x.tensor, [0, 0, 0, base], [1, 1, rows, base + dk]))
            ks.append(ttnn.slice(x.tensor, [0, 0, 0, base + dk], [1, 1, rows, base + 2 * dk]))
            vs.append(ttnn.slice(x.tensor, [0, 0, 0, base + 2 * dk], [1, 1, rows, base + cq]))
        qb = ttnn.concat(qs, dim=1)
        kb = ttnn.concat(ks, dim=1)
        vb = ttnn.concat(vs, dim=1)
        for t in qs + ks:
            ttnn.deallocate(t)
        a = ttnn.matmul(qb, kb, transpose_b=True, compute_kernel_config=self.mm_config)
        ttnn.deallocate(qb)
        ttnn.deallocate(kb)
        a = ttnn.multiply(a, float(p["scale"]))
        a = ttnn.softmax(a, dim=-1, numeric_stable=True)
        ob = ttnn.matmul(a, vb, compute_kernel_config=self.mm_config)
        ttnn.deallocate(a)
        ttnn.deallocate(vb)
        outs = [ttnn.slice(ob, [0, hd, 0, 0], [1, hd + 1, rows, dv]) for hd in range(heads)]
        ttnn.deallocate(ob)
        o = ttnn.concat(outs, dim=3)
        vv = ttnn.concat(vs, dim=3)
        for t in outs + vs:
            ttnn.deallocate(t)
        return [x.with_tensor(o, heads * dv), x.with_tensor(vv, heads * dv)]
