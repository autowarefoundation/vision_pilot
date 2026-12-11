# SPDX-License-Identifier: Apache-2.0
"""Outputs of the three networks, decoded as VisionPilot's C++ decodes them (``modules/models/src``):

- AutoSteer: ``xp`` and ``h_vector``, the two [64] outputs as they come (``auto_steer.cpp``);
- AutoSpeed: per anchor ``cx, cy, w, h`` and the class with the highest ``1 / (1 + exp(-p))`` of the four class
  outputs ``p``, kept when that is at least ``conf_threshold`` (0.6), then greedy NMS at IoU ``iou_threshold``
  (0.45) (``auto_speed.cpp post_process`` / ``nms``). The ONNX file's class outputs are already sigmoid
  probabilities, so VisionPilot's rule keeps ``p >= 0.405`` and reports scores in [0.5, 0.731]; it is reproduced as
  is (the raw probabilities are in ``class_prob``). Boxes are in network pixels (1024 x 512) and, with the
  geometry of the top-crop / resize, in the input frame (``box_xyxy_input``);
- AutoDrive: ``dist_normalized``, ``curvature_raw``, ``flag_prob = sigmoid(flag_logit)`` (``auto_drive.cpp``), plus
  ``distance_m = 150 * (1 - dist_normalized)`` (``longitudinal_fusion.cpp``) and ``curvature_per_m = 0.21 *
  curvature_raw`` (``CURV_SCALE`` of ``load_data_auto_drive.py``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .ttaw.io import to_jsonable

D_MAX_M = 150.0
CURV_SCALE = 0.21


def _envelope(model: str, frame_id: str, meta: dict, timing_ms: dict) -> Dict[str, Any]:
    return {
        "model": model,
        "frame_id": frame_id,
        "meta": to_jsonable(meta),
        "timing_ms": to_jsonable(timing_ms),
    }


class AutoSteerOutput:
    def __init__(
        self,
        xp: np.ndarray,
        h_vector: np.ndarray,
        *,
        model: str,
        frame_id: str = "camera",
        meta: Optional[dict] = None,
    ):
        self.xp = np.asarray(xp, np.float32).reshape(-1)
        self.h_vector = np.asarray(h_vector, np.float32).reshape(-1)
        self.model, self.frame_id, self.meta, self.timing_ms = model, frame_id, dict(meta or {}), {}

    def to_dict(self, output_format: str = "json") -> Dict[str, Any]:
        d = _envelope(self.model, self.frame_id, self.meta, self.timing_ms)
        d.update({"xp": self.xp.tolist(), "h_vector": self.h_vector.tolist()})
        return d


def autospeed_decode(output: np.ndarray, conf_threshold: float = 0.6, iou_threshold: float = 0.45):
    """``output`` [1, 4 + K, N] -> (boxes xyxy [M, 4], scores [M], class ids [M], class_prob [M, K]) in VisionPilot's
    order (score-descending NMS keep order)."""
    o = np.asarray(output, np.float32).reshape(output.shape[-2], output.shape[-1])
    cx, cy, w, h = o[0], o[1], o[2], o[3]
    probs = o[4:]
    with np.errstate(over="ignore"):
        s = (1.0 / (1.0 + np.exp(-probs))).astype(
            np.float32
        )  # VisionPilot's sigmoid on the class outputs
    best = np.argmax(s, axis=0)
    score = s[best, np.arange(s.shape[1])]
    keep = np.nonzero(score >= np.float32(conf_threshold))[0]
    boxes = np.stack([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], axis=1)[keep]
    sc, cl, cp = score[keep], best[keep], probs[:, keep].T
    order = np.argsort(-sc, kind="stable")
    return _nms(boxes[order], sc[order], cl[order], cp[order], iou_threshold)


class AutoSpeedRows:
    """The host tail of AutoSpeed (``Reshape / Concat / Split / Sigmoid / DFL softmax + conv / box arithmetic``) for
    the anchors that pass the decode's class threshold only, straight from the device's cut rows ``[H * W, 68]``
    (before ``NetRunner.unpack``): the class rows of every anchor go through the sigmoid and the threshold; the few
    anchors that pass (tens of the 10,752) get their DFL distances and box. The DFL sums run in a fixed order
    (softmax and expectation over the 16 contiguous bins of each side), so the result does not depend on how many
    anchors pass; the full-size numpy tail rounds its BLAS matmul by row position, so the two agree to float32
    rounding (``tests/dev_breakdown.py`` / ``host_autospeed_rows``: same detections, boxes within 1e-4 px).
    Constants (bin weights, anchor centres, strides, the level order) come from the graph."""

    def __init__(self, plan: Any):
        tail = plan.tail
        cat = next(
            i
            for i, n in enumerate(tail)
            if n.op == "Concat" and len(n.inputs) == len(plan.spec.cut)
        )
        src = {n.outputs[0]: n.inputs[0] for n in tail[:cat] if n.op == "Reshape"}
        self.levels = [src[v] for v in tail[cat].inputs]
        g = plan.graph
        consts = {}
        for n in tail[cat + 1 :]:
            for i in n.inputs:
                if i and g.is_const(i):
                    consts[i] = np.asarray(g.const(i))
        dfl = next(n for n in tail if n.op == "Conv")
        self.w = consts[dfl.inputs[1]].astype(np.float32).reshape(-1)  # [16] bin values
        self.nbin = len(self.w)
        anc = [n for n in tail if n.op in ("Add", "Sub") and n.inputs[0] in consts]
        self.anchor = consts[anc[0].inputs[0]].astype(np.float32).reshape(2, -1)  # [2, N] centres
        mul = next(n for n in tail if n.op == "Mul")
        self.stride = consts[mul.inputs[1]].astype(np.float32).reshape(-1)  # [N]
        div = next(n for n in tail if n.op == "Div")
        self.two = np.float32(consts[div.inputs[1]])
        self.nbox = 4 * self.nbin

    def decode(
        self, rows: Dict[str, np.ndarray], conf_threshold: float = 0.6, iou_threshold: float = 0.45
    ):
        levels = [np.asarray(rows[c], np.float32) for c in self.levels]
        k = levels[0].shape[1] - self.nbox

        def empty():
            return (
                np.zeros((0, 4), np.float32),
                np.zeros(0, np.float32),
                np.zeros(0, np.int64),
                np.zeros((0, k), np.float32),
            )

        conf_f32 = np.float32(conf_threshold)
        s_max = np.float32(1.0 / (1.0 + np.exp(-np.float32(1.0))))
        if np.isnan(conf_f32) or conf_f32 > s_max:
            return empty()
        if conf_f32 <= np.float32(0.5):
            t_logit = None
        else:
            p_thr = math.log(float(conf_f32) / (1.0 - float(conf_f32)))
            if p_thr <= 0.0:
                t_logit = None
            elif p_thr >= 1.0 - 1e-6:
                t_logit = np.float32(10.0)
            else:
                # 1e-3 logit margin avoids any float32 rounding false negatives; exact sigmoids run on candidates
                t_logit = np.float32(math.log(p_thr / (1.0 - p_thr)) - 1e-3)

        if t_logit is None:
            cand_rows = np.concatenate(levels, 0)
            cand_idx = np.arange(len(cand_rows), dtype=np.int64)
        else:
            parts = []
            idxs = []
            off = 0
            b = self.nbox
            for lv in levels:
                # column-wise maximum along N is ~8x faster than strided lv[:, b:].max(axis=1) in NumPy
                if k == 4:
                    m = np.maximum(
                        np.maximum(lv[:, b], lv[:, b + 1]), np.maximum(lv[:, b + 2], lv[:, b + 3])
                    )
                else:
                    m = lv[:, b]
                    for j in range(1, k):
                        m = np.maximum(m, lv[:, b + j])
                li = np.nonzero(m >= t_logit)[0]
                if len(li):
                    parts.append(lv[li])
                    idxs.append(li + off)
                off += len(lv)
            if not parts:
                return empty()
            cand_rows = np.concatenate(parts, 0)
            cand_idx = np.concatenate(idxs, 0)

        cls = cand_rows[:, self.nbox :]
        with np.errstate(over="ignore"):
            p = (1.0 / (1.0 + np.exp(-cls))).astype(np.float32)  # the graph's Sigmoid
            s = (1.0 / (1.0 + np.exp(-p))).astype(np.float32)  # VisionPilot's sigmoid
        best = np.argmax(s, axis=1)
        score = s[np.arange(len(s)), best]
        keep = np.nonzero(score >= conf_f32)[0]
        if not len(keep):
            return empty()
        idx = cand_idx[keep]
        sub = cand_rows[keep, : self.nbox].reshape(-1, 4, self.nbin)
        e = np.exp(sub - sub.max(axis=2, keepdims=True))
        sm = e / e.sum(axis=2, keepdims=True)
        dist = (sm * self.w).sum(axis=2)  # [M, 4]: l, t, r, b
        a = self.anchor[:, idx].T  # [M, 2]
        x2y2 = a + dist[:, 2:]
        x1y1 = a - dist[:, :2]
        wh = x2y2 - x1y1
        c = (x1y1 + x2y2) / self.two
        st = self.stride[idx][:, None]
        cx, cy = c[:, 0] * st[:, 0], c[:, 1] * st[:, 0]
        w, h = wh[:, 0] * st[:, 0], wh[:, 1] * st[:, 0]
        boxes = np.stack([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], axis=1).astype(
            np.float32
        )
        sc, cl, cp = score[keep], best[keep], p[keep]
        order = np.argsort(-sc, kind="stable")
        return _nms(boxes[order], sc[order], cl[order], cp[order], iou_threshold)


def _nms(boxes, sc, cl, cp, iou_threshold):
    """``autospeed_decode``'s greedy NMS on boxes already in score order."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    suppressed = np.zeros(len(sc), bool)
    out: List[int] = []
    for i in range(len(sc)):
        if suppressed[i]:
            continue
        out.append(i)
        ix1 = np.maximum(boxes[i, 0], boxes[i + 1 :, 0])
        iy1 = np.maximum(boxes[i, 1], boxes[i + 1 :, 1])
        ix2 = np.minimum(boxes[i, 2], boxes[i + 1 :, 2])
        iy2 = np.minimum(boxes[i, 3], boxes[i + 1 :, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        iou = inter / (area[i] + area[i + 1 :] - inter + np.float32(1e-6))
        suppressed[i + 1 :] |= iou > iou_threshold
    k = np.asarray(out, np.int64)
    return boxes[k], sc[k], cl[k], cp[k]


class AutoSpeedOutput:
    LABELS = ("class_0", "class_1", "class_2", "class_3")

    def __init__(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        class_prob: np.ndarray,
        *,
        geometry: dict,
        model: str,
        frame_id: str = "camera",
        meta: Optional[dict] = None,
    ):
        self.boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        self.scores = np.asarray(scores, np.float32).reshape(-1)
        self.class_ids = np.asarray(class_ids, np.int64).reshape(-1)
        self.class_prob = np.asarray(class_prob, np.float32).reshape(
            len(self.scores), len(self.LABELS)
        )
        self.geometry = geometry
        self.model, self.frame_id, self.meta, self.timing_ms = model, frame_id, dict(meta or {}), {}

    def boxes_input(self) -> np.ndarray:
        g = self.geometry
        b = self.boxes.astype(np.float64).copy()
        b[:, [0, 2]] *= g["scale_x"]
        b[:, [1, 3]] = b[:, [1, 3]] * g["scale_y"] + g["crop_top"]
        return b

    def to_dict(self, output_format: str = "json") -> Dict[str, Any]:
        d = _envelope(
            self.model, self.frame_id, dict(self.meta, geometry=self.geometry), self.timing_ms
        )
        bi = self.boxes_input()
        d["detections"] = [
            {
                "class_id": int(c),
                "score": float(s),
                "box_xyxy": [float(v) for v in b],
                "box_xyxy_input": [float(v) for v in bb],
                "class_prob": [float(v) for v in p],
            }
            for b, bb, s, c, p in zip(self.boxes, bi, self.scores, self.class_ids, self.class_prob)
        ]
        d["num_detections"] = len(self.scores)
        return d


class AutoDriveOutput:
    """``ready`` is False for the first frame of a stream (one image per call): VisionPilot also returns nothing
    until it has two frames; every value is then None."""

    def __init__(
        self,
        distance: Optional[float],
        curvature: Optional[float],
        flag_logit: Optional[float],
        *,
        model: str,
        frame_id: str = "camera",
        meta: Optional[dict] = None,
    ):
        self.ready = distance is not None
        self.dist_normalized = None if distance is None else float(distance)
        self.curvature_raw = None if curvature is None else float(curvature)
        self.flag_logit = None if flag_logit is None else float(flag_logit)
        if flag_logit is None:
            self.flag_prob = None
        else:
            with np.errstate(over="ignore"):
                self.flag_prob = float(1.0 / (1.0 + np.exp(-np.float32(flag_logit))))
        self.model, self.frame_id, self.meta, self.timing_ms = model, frame_id, dict(meta or {}), {}

    def to_dict(self, output_format: str = "json") -> Dict[str, Any]:
        d = _envelope(self.model, self.frame_id, self.meta, self.timing_ms)
        r = self.ready
        d.update(
            {
                "ready": r,
                "dist_normalized": self.dist_normalized,
                "distance_m": D_MAX_M * (1.0 - self.dist_normalized) if r else None,
                "curvature_raw": self.curvature_raw,
                "curvature_per_m": CURV_SCALE * self.curvature_raw if r else None,
                "flag_logit": self.flag_logit,
                "flag_prob": self.flag_prob,
            }
        )
        return d


@dataclass
class VisionPilotOutput:
    """Combined outputs of all three VisionPilot networks (AutoSteer, AutoSpeed, AutoDrive) from one chip."""

    autosteer: AutoSteerOutput
    autospeed: AutoSpeedOutput
    autodrive: AutoDriveOutput
    model: str = "vision_pilot-p150"
    frame_id: str = "camera"
    meta: Optional[Dict[str, Any]] = field(default_factory=dict)
    timing_ms: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.meta = dict(self.meta or {})
        self.timing_ms = dict(self.timing_ms or {})

    def to_dict(self, output_format: str = "json") -> Dict[str, Any]:
        d = _envelope(self.model, self.frame_id, self.meta, self.timing_ms)
        d["autosteer"] = self.autosteer.to_dict(output_format)
        d["autospeed"] = self.autospeed.to_dict(output_format)
        d["autodrive"] = self.autodrive.to_dict(output_format)
        return d
