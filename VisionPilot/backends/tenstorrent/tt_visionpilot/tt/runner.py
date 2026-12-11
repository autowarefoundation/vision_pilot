# SPDX-License-Identifier: Apache-2.0
"""VisionPilot networks on the p150 as captured traces (ttaw ``TraceRunner``).

One ``TraceRunner`` holds every network loaded on the device, one trace variant each (``capture()`` warms all
variants before capturing any: a program compiled after a capture could overwrite another trace's buffers, ttaw
API section 3). ``NetRunner`` is the one-network case. With ``unified=True``, all three networks (AutoSteer,
AutoSpeed, AutoDrive) also run in ONE trace (``all/prime``, ``all/stream``, ``all/pair``) sharing one front
``uint8 -> bf16`` upload/typecast and one packed readback.

Input: each network image as uint8 4 x 4 space-to-depth cells ``[1, 1, Hc*Wc, 48]`` (``stem.pack_s2d4`` into
preallocated host buffers; 0.85 ms to upload instead of 13 ms for one 3-byte row per pixel). Inside the trace: one
typecast to bf16 (exact for 0..255), the plan with its stem rewritten for cells (``stem.rewrite_stem``: the input
scaling is folded into the first convolution), then the cut tensors packed into one readback (default ``bfloat16``:
bit-exact to device ``bf16->fp32`` while halving PCIe D2H traffic; cuts of at most 32 channels are transposed to
``[C, H*W]`` first, so their packed rows are long). The host tail (``Plan.run_tail`` / ``AutoSpeedRows.decode``)
turns them into the network outputs exactly as the ONNX file defines them.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from ..graph import Graph
from ..models import NetworkSpec
from ..plan import Plan
from ..stem import S2D, pack_s2d4, rewrite_stem, wide_cols
from ..ttaw.ops.conv import FeatureMap
from ..ttaw.tensors import HostStaging
from ..ttaw.trace import TraceRunner, pack_outputs
from .backend import TtBackend

SMALL_CUT = 32


def _as_f32(a: Any) -> np.ndarray:
    """View/convert a packed readback array to float32 (supports zero-copy fp32 and raw uint16 bf16 bits)."""
    arr = np.asarray(a)
    if arr.dtype == np.uint16:
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr if arr.dtype == np.float32 else arr.astype(np.float32)


class _Net:
    def __init__(
        self,
        device: Any,
        spec: NetworkSpec,
        graph: Graph,
        backend: TtBackend,
        *,
        pack_dtype: str = "bfloat16",
    ):
        self.spec = spec
        self.graph = graph
        self.plan = Plan(graph, spec)
        self.image_hw = {name: tuple(graph.shape(name)[2:]) for name in spec.inputs}
        self.fused_stem = bool(backend.fused_stem)
        a, b = spec.channel_affine()
        rewrite_stem(self.plan, a, b, fused_stem=self.fused_stem)
        self.backend = backend
        self.pack_dtype = pack_dtype
        self.cells = {name: self.plan.meta[name][1:3] for name in spec.inputs}
        # preallocated host pack buffers per input: zero per-frame allocation for pack_s2d4
        self._pad_bufs: Dict[str, np.ndarray] = {}
        self._pack_bufs: Dict[str, np.ndarray] = {}
        for name, (hc, wc) in self.cells.items():
            self._pad_bufs[name] = np.zeros((S2D * hc, S2D * wc, 3), np.uint8)
            if self.fused_stem:
                wp = wide_cols(wc)
                self._pack_bufs[name] = np.zeros((hc, wp * S2D * S2D * 3), np.uint8)
            else:
                self._pack_bufs[name] = np.empty((hc * wc, S2D * S2D * 3), np.uint8)
        # streams (AutoDrive): frame t's curr-branch boundary tensors are frame t+1's prev-branch ones
        self.branches = self.plan.branches()

    def input_shape(self, name: str) -> Tuple[int, int, int, int]:
        hc, wc = self.cells[name]
        if self.fused_stem:
            return (1, 1, hc, wide_cols(wc) * S2D * S2D * 3)
        return (1, 1, hc * wc, S2D * S2D * 3)

    def state_key(self, i: int) -> str:
        return f"{self.spec.name}/prev_feat{i}"

    def _feed(self, ctx, name):
        if self.fused_stem:
            return ctx[self.input_key(name)]
        import ttnn

        hc, wc = self.cells[name]
        return FeatureMap(ttnn.typecast(ctx[self.input_key(name)], ttnn.bfloat16), 1, hc, wc, 48)

    def forward_prime(self, ctx):
        """Frame 1 of a stream: the curr branch only, its boundary tensors into the states."""
        import ttnn

        br = self.branches
        curr_in = self.spec.inputs[1]
        out = self.plan.run(
            self.backend,
            {curr_in: self._feed(ctx, curr_in)},
            steps=br["curr"],
            outputs=[c for _, c in br["boundary"]],
        )
        for i, (_, c) in enumerate(br["boundary"]):
            t = out[c].tensor
            if t.memory_config().is_sharded():
                t = ttnn.sharded_to_interleaved(t, ttnn.DRAM_MEMORY_CONFIG)
            ctx.write_state(self.state_key(i), t)
        return out[br["boundary"][0][1]].tensor

    def forward_stream(self, ctx):
        """Frame t > 1: the curr branch, the head on (state = frame t-1's boundary, frame t's), the states updated."""
        import ttnn

        br = self.branches
        curr_in = self.spec.inputs[1]
        feeds = {curr_in: self._feed(ctx, curr_in)}
        for i, (p, _) in enumerate(br["boundary"]):
            _, h, w, c = self.plan.meta[p]
            feeds[p] = FeatureMap(ctx[self.state_key(i)], 1, h, w, c)
        out = self.plan.run(
            self.backend,
            feeds,
            steps=br["curr"] + br["head"],
            outputs=list(self.spec.cut) + [c for _, c in br["boundary"]],
        )
        packed = self._pack(out)
        for i, (_, c) in enumerate(br["boundary"]):
            t = out[c].tensor
            if t.memory_config().is_sharded():
                t = ttnn.sharded_to_interleaved(t, ttnn.DRAM_MEMORY_CONFIG)
            ctx.write_state(self.state_key(i), t)
        return packed

    def input_key(self, name: str) -> str:
        return f"{self.spec.name}/{name}"

    def forward(self, ctx):
        feeds = {name: self._feed(ctx, name) for name in self.cells}
        return self._pack(self.plan.run(self.backend, feeds))

    def _pack_tensors(self, cut: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
        import ttnn

        out = {}
        for c in self.spec.cut:
            t = cut[c].tensor
            if t.memory_config().is_sharded():
                t = ttnn.sharded_to_interleaved(t, ttnn.DRAM_MEMORY_CONFIG)
            if t.layout != ttnn.TILE_LAYOUT:
                t = ttnn.to_layout(t, ttnn.TILE_LAYOUT)
            if self.plan.meta[c][3] <= SMALL_CUT:
                t = ttnn.transpose(t, -2, -1)  # [1, 1, H*W, C] -> [1, 1, C, H*W]
            out[f"{prefix}{c}"] = t
        return out

    def _pack(self, cut: Mapping[str, Any]):
        return pack_outputs(self._pack_tensors(cut), dtype=self.pack_dtype)

    def pack_input(self, name: str, img: np.ndarray) -> np.ndarray:
        h, w = self.image_hw[name]
        if img.shape != (h, w, 3) or img.dtype != np.uint8:
            raise ValueError(f"{name}: expected uint8 ({h}, {w}, 3), got {img.dtype} {img.shape}")
        if self.fused_stem:
            hc, _ = self.cells[name]
            return pack_s2d4(
                img, out=self._pack_bufs[name], pad_buf=self._pad_bufs[name], wide=True
            ).reshape(1, 1, hc, -1)
        return pack_s2d4(img, out=self._pack_bufs[name], pad_buf=self._pad_bufs[name]).reshape(
            1, 1, -1, 48
        )

    def device_inputs(
        self, images_rgb: Mapping[str, np.ndarray], only=None
    ) -> Dict[str, np.ndarray]:
        out = {}
        for name in self.image_hw:
            if only is not None and name not in only:
                continue
            out[self.input_key(name)] = self.pack_input(name, images_rgb[name])
        return out

    def rows(self, packed: Mapping[str, np.ndarray], *, prefix: str = "") -> Dict[str, np.ndarray]:
        """The cut tensors as ``[H * W, C]`` row views of the packed readback (zero-copy when float32; cuts wider
        than ``SMALL_CUT`` only, the layout :meth:`unpack` starts from)."""
        out = {}
        for c in self.spec.cut:
            _, hh, ww, cc = self.plan.meta[c]
            if cc <= SMALL_CUT:
                raise ValueError(f"{c}: {cc} channels are packed transposed; use unpack")
            a = _as_f32(packed[f"{prefix}{c}"])
            out[c] = a.reshape(-1, a.shape[-1])[: hh * ww, :cc]
        return out

    def unpack(
        self, packed: Mapping[str, np.ndarray], *, prefix: str = ""
    ) -> Dict[str, np.ndarray]:
        out = {}
        for c in self.spec.cut:
            _, hh, ww, cc = self.plan.meta[c]
            a = _as_f32(packed[f"{prefix}{c}"])
            if cc <= SMALL_CUT:
                a = a.reshape(-1, a.shape[-1])[:cc, : hh * ww].T
            else:
                a = a.reshape(-1, a.shape[-1])[: hh * ww, :cc]
            out[c] = np.ascontiguousarray(a.reshape(hh, ww, cc).transpose(2, 0, 1)[None])
        return out


class MultiNetRunner:
    """Several networks on one device: one TraceRunner, one variant per network (named by ``spec.name``), and
    optionally unified single-trace 3-model variants (``all/prime``, ``all/stream``, ``all/pair``).
    """

    def __init__(
        self,
        device: Any,
        nets: Mapping[str, Tuple[NetworkSpec, Graph]],
        *,
        num_command_queues: int = 1,
        weight_terms: int = 1,
        conv_precision: Optional[str] = None,
        pack_dtype: Optional[str] = None,
        read_view: bool = True,
        unified: bool = False,
        individual: bool = True,
        fused_stem: Optional[bool] = None,
    ):
        import ttnn

        if pack_dtype is None:
            pack_dtype = os.environ.get("VP_PACK_DTYPE", "float32")
        if pack_dtype not in ("bfloat16", "float32"):
            raise ValueError(f"pack_dtype={pack_dtype!r}: expected 'bfloat16' or 'float32'")
        self.device = device
        self.pack_dtype = pack_dtype
        self.unified = bool(unified)
        self.individual = bool(individual)
        self.fused_stem = (
            (os.environ.get("VP_FUSED_STEM", "1") != "0")
            if fused_stem is None
            else bool(fused_stem)
        )
        kw = {} if conv_precision is None else {"conv_precision": conv_precision}
        self.nets: Dict[str, _Net] = {}
        self.runner = TraceRunner(
            device, num_command_queues=num_command_queues, name="visionpilot", read_view=read_view
        )
        for key, (spec, graph) in nets.items():
            net = _Net(
                device,
                spec,
                graph,
                TtBackend(device, weight_terms=weight_terms, fused_stem=self.fused_stem, **kw),
                pack_dtype=pack_dtype,
            )
            self.nets[key] = net
            # state slots are shared by both individual stream and unified stream variants
            if net.branches is not None:
                for i, (p, _) in enumerate(net.branches["boundary"]):
                    _, h, w, c = net.plan.meta[p]
                    self.runner.add_state(
                        net.state_key(i),
                        shape=(1, 1, h * w, c),
                        dtype="bfloat16",
                        layout=ttnn.TILE_LAYOUT,
                    )
            if self.individual:
                for name in net.cells:
                    self.runner.add_input(
                        net.input_key(name),
                        shape=net.input_shape(name),
                        dtype="uint8",
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                    )
                self.runner.add_variant(key, net.forward)
                if net.branches is not None:
                    self.runner.add_variant(f"{key}/prime", net.forward_prime)
                    self.runner.add_variant(f"{key}/stream", net.forward_stream)
        if self.unified:
            need = {"autosteer", "autospeed", "autodrive"}
            if not need.issubset(self.nets):
                raise ValueError(f"unified=True requires {sorted(need)}, got {sorted(self.nets)}")
            net_as, net_sp, net_ad = (
                self.nets["autosteer"],
                self.nets["autospeed"],
                self.nets["autodrive"],
            )
            if net_ad.branches is None:
                raise ValueError("unified=True requires AutoDrive to have streamable branches")
            as_in, sp_in = net_as.spec.inputs[0], net_sp.spec.inputs[0]
            if net_as.cells[as_in] != net_sp.cells[sp_in]:
                raise ValueError(
                    f"AutoSteer {net_as.cells[as_in]} and AutoSpeed {net_sp.cells[sp_in]} cell grids differ"
                )
            ad_prev_in, ad_curr_in = net_ad.spec.inputs
            shape_f = net_as.input_shape(as_in)
            shape_c = net_ad.input_shape(ad_curr_in)
            shape_p = net_ad.input_shape(ad_prev_in)
            self.runner.add_input(
                "unified/front", shape=shape_f, dtype="uint8", layout=ttnn.ROW_MAJOR_LAYOUT
            )
            self.runner.add_input(
                "unified/drive_curr", shape=shape_c, dtype="uint8", layout=ttnn.ROW_MAJOR_LAYOUT
            )
            self.runner.add_input(
                "unified/drive_prev", shape=shape_p, dtype="uint8", layout=ttnn.ROW_MAJOR_LAYOUT
            )
            self._u_stage = {
                "unified/front": HostStaging(shape_f, "uint8"),
                "unified/drive_curr": HostStaging(shape_c, "uint8"),
                "unified/drive_prev": HostStaging(shape_p, "uint8"),
            }
            for slot_name, target_net, in_name in (
                ("unified/front", net_as, as_in),
                ("unified/drive_curr", net_ad, ad_curr_in),
                ("unified/drive_prev", net_ad, ad_prev_in),
            ):
                st = self._u_stage[slot_name]
                if st.zero_copy:
                    if self.fused_stem:
                        st.view.fill(0)
                        target_net._pack_bufs[in_name] = st.view.reshape(
                            target_net.cells[in_name][0], -1
                        )
                    else:
                        target_net._pack_bufs[in_name] = st.view.reshape(-1, 48)
            self.runner.add_variant("all/prime", self._forward_all_prime)
            self.runner.add_variant("all/stream", self._forward_all_stream)
            self.runner.add_variant("all/pair", self._forward_all_pair)
        self.timings: Dict[str, float] = {}

    def _unified_front_fm(self, ctx) -> Any:
        if self.fused_stem:
            return ctx["unified/front"]
        import ttnn

        net_as = self.nets["autosteer"]
        hc, wc = net_as.cells[net_as.spec.inputs[0]]
        return FeatureMap(ttnn.typecast(ctx["unified/front"], ttnn.bfloat16), 1, hc, wc, 48)

    def _unified_drive_fm(self, ctx, slot_name: str, input_name: str) -> Any:
        if self.fused_stem:
            return ctx[slot_name]
        import ttnn

        net_ad = self.nets["autodrive"]
        hc, wc = net_ad.cells[input_name]
        return FeatureMap(ttnn.typecast(ctx[slot_name], ttnn.bfloat16), 1, hc, wc, 48)

    def _forward_all_prime(self, ctx):
        """Frame 0 of a unified stream: AutoSteer + AutoSpeed return live outputs while AutoDrive primes its state."""
        net_as, net_sp, net_ad = (
            self.nets["autosteer"],
            self.nets["autospeed"],
            self.nets["autodrive"],
        )
        front_fm = self._unified_front_fm(ctx)
        as_cut = net_as.plan.run(net_as.backend, {net_as.spec.inputs[0]: front_fm})
        sp_cut = net_sp.plan.run(net_sp.backend, {net_sp.spec.inputs[0]: front_fm})
        if not self.fused_stem:
            net_as.backend.release(front_fm)

        br = net_ad.branches
        curr_in = net_ad.spec.inputs[1]
        drive_fm = self._unified_drive_fm(ctx, "unified/drive_curr", curr_in)
        ad_out = net_ad.plan.run(
            net_ad.backend,
            {curr_in: drive_fm},
            steps=br["curr"],
            outputs=[c for _, c in br["boundary"]],
        )
        if not self.fused_stem:
            net_ad.backend.release(drive_fm)
        for i, (_, c) in enumerate(br["boundary"]):
            t = ad_out[c].tensor
            if t.memory_config().is_sharded():
                import ttnn

                t = ttnn.sharded_to_interleaved(t, ttnn.DRAM_MEMORY_CONFIG)
            ctx.write_state(net_ad.state_key(i), t)
            net_ad.backend.release(ad_out[c])

        tensors = {}
        tensors.update(net_as._pack_tensors(as_cut, prefix="as/"))
        tensors.update(net_sp._pack_tensors(sp_cut, prefix="sp/"))
        return pack_outputs(tensors, dtype=self.pack_dtype)

    def _forward_all_stream(self, ctx):
        """Steady-state unified stream: AutoSteer + AutoSpeed + AutoDrive (curr + head) in ONE trace and ONE read."""
        net_as, net_sp, net_ad = (
            self.nets["autosteer"],
            self.nets["autospeed"],
            self.nets["autodrive"],
        )
        front_fm = self._unified_front_fm(ctx)
        as_cut = net_as.plan.run(net_as.backend, {net_as.spec.inputs[0]: front_fm})
        sp_cut = net_sp.plan.run(net_sp.backend, {net_sp.spec.inputs[0]: front_fm})
        if not self.fused_stem:
            net_as.backend.release(front_fm)

        br = net_ad.branches
        curr_in = net_ad.spec.inputs[1]
        drive_fm = self._unified_drive_fm(ctx, "unified/drive_curr", curr_in)
        ad_feeds = {curr_in: drive_fm}
        for i, (p, _) in enumerate(br["boundary"]):
            _, h, w, c = net_ad.plan.meta[p]
            ad_feeds[p] = FeatureMap(ctx[net_ad.state_key(i)], 1, h, w, c)
        ad_out = net_ad.plan.run(
            net_ad.backend,
            ad_feeds,
            steps=br["curr"] + br["head"],
            outputs=list(net_ad.spec.cut) + [c for _, c in br["boundary"]],
        )
        if not self.fused_stem:
            net_ad.backend.release(drive_fm)
        for i, (_, c) in enumerate(br["boundary"]):
            t = ad_out[c].tensor
            if t.memory_config().is_sharded():
                import ttnn

                t = ttnn.sharded_to_interleaved(t, ttnn.DRAM_MEMORY_CONFIG)
            ctx.write_state(net_ad.state_key(i), t)
            if c not in net_ad.spec.cut:
                net_ad.backend.release(ad_out[c])

        tensors = {}
        tensors.update(net_as._pack_tensors(as_cut, prefix="as/"))
        tensors.update(net_sp._pack_tensors(sp_cut, prefix="sp/"))
        tensors.update(net_ad._pack_tensors(ad_out, prefix="ad/"))
        return pack_outputs(tensors, dtype=self.pack_dtype)

    def _forward_all_pair(self, ctx):
        """Stateless 2-frame unified variant: AutoSteer + AutoSpeed + AutoDrive(prev, curr) in ONE trace."""
        net_as, net_sp, net_ad = (
            self.nets["autosteer"],
            self.nets["autospeed"],
            self.nets["autodrive"],
        )
        front_fm = self._unified_front_fm(ctx)
        as_cut = net_as.plan.run(net_as.backend, {net_as.spec.inputs[0]: front_fm})
        sp_cut = net_sp.plan.run(net_sp.backend, {net_sp.spec.inputs[0]: front_fm})
        if not self.fused_stem:
            net_as.backend.release(front_fm)

        prev_in, curr_in = net_ad.spec.inputs
        prev_fm = self._unified_drive_fm(ctx, "unified/drive_prev", prev_in)
        curr_fm = self._unified_drive_fm(ctx, "unified/drive_curr", curr_in)
        ad_cut = net_ad.plan.run(net_ad.backend, {prev_in: prev_fm, curr_in: curr_fm})
        if not self.fused_stem:
            net_ad.backend.release(prev_fm)
            net_ad.backend.release(curr_fm)

        tensors = {}
        tensors.update(net_as._pack_tensors(as_cut, prefix="as/"))
        tensors.update(net_sp._pack_tensors(sp_cut, prefix="sp/"))
        tensors.update(net_ad._pack_tensors(ad_cut, prefix="ad/"))
        return pack_outputs(tensors, dtype=self.pack_dtype)

    def capture(self) -> None:
        t0 = time.perf_counter()
        self.runner.capture()
        self.timings["capture_s"] = time.perf_counter() - t0

    def run_device(self, key: str, images_rgb: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """``images_rgb[input name]``: uint8 ``(512, 1024, 3)`` RGB network image -> the cut tensors (NCHW)."""
        net = self.nets[key]
        packed = self.runner(key, inputs=net.device_inputs(images_rgb))
        return net.unpack(packed)

    def __call__(self, key: str, images_rgb: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return self.nets[key].plan.run_tail(self.run_device(key, images_rgb))

    def run_device_rows(
        self, key: str, images_rgb: Mapping[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Like :meth:`run_device`, but the cut tensors as ``[H * W, C]`` row views (no NCHW copy)."""
        net = self.nets[key]
        return net.rows(self.runner(key, inputs=net.device_inputs(images_rgb)))

    def stream(
        self, key: str, image_rgb: np.ndarray, *, fresh: bool
    ) -> Optional[Dict[str, np.ndarray]]:
        """One frame of a stream of a two-frame network (AutoDrive): ``fresh`` (the first frame) primes the state
        and returns None (VisionPilot returns nothing on its first frame too); later frames return the outputs of
        (previous frame, this frame), with one backbone pass per frame."""
        net = self.nets[key]
        if net.branches is None:
            raise ValueError(f"{key} has no stream form")
        curr_in = net.spec.inputs[1]
        inputs = net.device_inputs({curr_in: image_rgb}, only=(curr_in,))
        if fresh:
            self.runner.run(f"{key}/prime", inputs=inputs)
            return None
        packed = self.runner(f"{key}/stream", inputs=inputs)
        return net.plan.run_tail(net.unpack(packed))

    def run_all_stream(
        self, front_rgb: np.ndarray, drive_rgb: np.ndarray, *, fresh: bool
    ) -> Dict[str, Optional[Dict[str, np.ndarray]]]:
        """Run all three networks in ONE trace (AutoDrive stream mode).

        Returns ``{"autosteer": cut_nchw, "autospeed": cut_rows, "autodrive": cut_nchw_or_None}``.
        When ``fresh`` is True, AutoSteer and AutoSpeed still return live outputs while AutoDrive primes its state.
        """
        if not self.unified:
            raise RuntimeError("MultiNetRunner was not initialized with unified=True")
        net_as, net_sp, net_ad = (
            self.nets["autosteer"],
            self.nets["autospeed"],
            self.nets["autodrive"],
        )
        as_in = net_as.spec.inputs[0]
        ad_curr_in = net_ad.spec.inputs[1]
        front_packed = net_as.pack_input(as_in, front_rgb)
        st_f = self._u_stage["unified/front"]
        st_c = self._u_stage["unified/drive_curr"]
        hf = (
            st_f.tensor
            if (st_f.zero_copy and np.shares_memory(front_packed, st_f.view))
            else front_packed
        )
        if drive_rgb is front_rgb:
            hc = hf
        else:
            drive_packed = net_ad.pack_input(ad_curr_in, drive_rgb)
            hc = (
                st_c.tensor
                if (st_c.zero_copy and np.shares_memory(drive_packed, st_c.view))
                else drive_packed
            )
        inputs = {"unified/front": hf, "unified/drive_curr": hc}
        if fresh:
            packed = self.runner("all/prime", inputs=inputs)
            return {
                "autosteer": net_as.unpack(packed, prefix="as/"),
                "autospeed": net_sp.rows(packed, prefix="sp/"),
                "autodrive": None,
            }
        packed = self.runner("all/stream", inputs=inputs)
        return {
            "autosteer": net_as.unpack(packed, prefix="as/"),
            "autospeed": net_sp.rows(packed, prefix="sp/"),
            "autodrive": net_ad.unpack(packed, prefix="ad/"),
        }

    def run_all_pair(
        self, front_rgb: np.ndarray, drive_prev_rgb: np.ndarray, drive_curr_rgb: np.ndarray
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Run all three networks in ONE trace (stateless AutoDrive pair mode).

        Returns ``{"autosteer": cut_nchw, "autospeed": cut_rows, "autodrive": cut_nchw}``."""
        if not self.unified:
            raise RuntimeError("MultiNetRunner was not initialized with unified=True")
        net_as, net_sp, net_ad = (
            self.nets["autosteer"],
            self.nets["autospeed"],
            self.nets["autodrive"],
        )
        as_in = net_as.spec.inputs[0]
        ad_prev_in, ad_curr_in = net_ad.spec.inputs
        front_packed = net_as.pack_input(as_in, front_rgb)
        st_f = self._u_stage["unified/front"]
        st_p = self._u_stage["unified/drive_prev"]
        st_c = self._u_stage["unified/drive_curr"]
        hf = (
            st_f.tensor
            if (st_f.zero_copy and np.shares_memory(front_packed, st_f.view))
            else front_packed
        )
        if drive_prev_rgb is front_rgb:
            hp = hf
        else:
            prev_packed = net_ad.pack_input(ad_prev_in, drive_prev_rgb)
            hp = (
                st_p.tensor
                if (st_p.zero_copy and np.shares_memory(prev_packed, st_p.view))
                else prev_packed
            )
        if drive_curr_rgb is front_rgb:
            hc = hf
        else:
            curr_packed = net_ad.pack_input(ad_curr_in, drive_curr_rgb)
            hc = (
                st_c.tensor
                if (st_c.zero_copy and np.shares_memory(curr_packed, st_c.view))
                else curr_packed
            )
        inputs = {
            "unified/front": hf,
            "unified/drive_prev": hp,
            "unified/drive_curr": hc,
        }
        packed = self.runner("all/pair", inputs=inputs)
        return {
            "autosteer": net_as.unpack(packed, prefix="as/"),
            "autospeed": net_sp.rows(packed, prefix="sp/"),
            "autodrive": net_ad.unpack(packed, prefix="ad/"),
        }

    def release(self) -> None:
        self.runner.release()


class NetRunner:
    """One network: ``NetRunner(device, spec, graph)``; ``capture()``, ``run_device(images)``, ``__call__``."""

    def __init__(self, device: Any, spec: NetworkSpec, graph: Graph, **kw: Any):
        self.multi = MultiNetRunner(device, {spec.name: (spec, graph)}, **kw)
        self.key = spec.name
        self.spec = spec
        self.plan = self.multi.nets[self.key].plan
        self.runner = self.multi.runner
        self.timings = self.multi.timings

    def capture(self) -> None:
        self.multi.capture()

    def run_device(self, images_rgb: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return self.multi.run_device(self.key, images_rgb)

    def __call__(self, images_rgb: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return self.multi(self.key, images_rgb)

    def run_device_rows(self, images_rgb: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return self.multi.run_device_rows(self.key, images_rgb)

    @property
    def streams(self) -> bool:
        return self.multi.nets[self.key].branches is not None

    def stream(self, image_rgb: np.ndarray, *, fresh: bool) -> Optional[Dict[str, np.ndarray]]:
        return self.multi.stream(self.key, image_rgb, fresh=fresh)

    def release(self) -> None:
        self.multi.release()
