# SPDX-License-Identifier: Apache-2.0
"""Python API: the VisionPilot networks on one Tenstorrent Blackhole p150.

    from tt_visionpilot.api import AutoSteer, AutoSpeed, AutoDrive

    with AutoSteer.from_pretrained() as model:          # weights -> device -> plan -> trace captured
        out = model(images=[{"camera": "front", "path": "frame.jpg"}])
    print(out.to_dict())                                 # the same JSON as POST /predict

Each class serves one published ONNX file (the file VisionPilot itself loads; vision_pilot 87a82ec8
``VisionPilot/modules/models/weights``). At load the file is folded for batch 1 (onnxruntime, basic level), the
device plan is built from the folded graph (``plan.py``), the input stem rewritten for 4 x 4 space-to-depth uploads
(``stem.py``) and the frame captured as one trace (``tt/runner.py``). A call: host pre-processing as VisionPilot
(``host/prep.py``) -> upload + replay + one packed read -> the graph's last ops on the host -> VisionPilot's
decoding (``outputs.py``).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from . import io as tio
from .models import NETWORKS
from .outputs import (
    AutoDriveOutput,
    AutoSpeedOutput,
    AutoSpeedRows,
    AutoSteerOutput,
    VisionPilotOutput,
)
from .ttaw.api_base import ModelBase

__all__ = [
    "AutoSteer",
    "AutoSpeed",
    "AutoDrive",
    "VisionPilot",
    "MODELS",
    "DEVICE_DEFAULTS",
    "fold_onnx",
]

DEVICE_DEFAULTS: Dict[str, Any] = {
    "num_command_queues": 1,
    "l1_small_size": 32768,
    "trace_region_size": 96 << 20,
}

# sha256 of the published files (vision_pilot 87a82ec8 VisionPilot/modules/models/weights == the README's Google
# Drive files; AutoSpeed also == AutowareFoundation/auto_speed models/autospeed_2_fp32.onnx)
ONNX_SHA256 = {
    "autosteer": "770d26f431467bbcc7fe3e794411cac36d8dfbd1658e4eb4a37d48342db7cbf6",
    "autospeed": "adff7dd9fa9c2d306d9228a87edcf2ae256edbdc9e4b9541fd471880aa5c1451",
    "autodrive": "196a82289ba7d96f574cc4dfa8815dadb9f104397c7c2bec7c98333e5ee8762d",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fold_onnx(src: Path, cache_dir: Optional[Path] = None) -> Path:
    """The published file with the batch fixed to 1 and constants folded (onnxruntime basic level), cached next to
    the HF cache by content hash. A file ``folded/<name>`` next to ``src`` (made by ``tools/fold.py``) is used
    when present."""
    pre = src.parent / "folded" / src.name
    if pre.exists():
        return pre
    digest = _sha256(src)[:16]
    cache = Path(
        cache_dir or os.environ.get("VP_FOLD_CACHE") or Path.home() / ".cache" / "tt_visionpilot"
    )
    cache.mkdir(parents=True, exist_ok=True)
    dst = cache / f"{src.stem}.{digest}.folded.onnx"
    if dst.exists():
        return dst
    import onnx
    import onnxruntime as ort

    m = onnx.load(str(src))
    for v in list(m.graph.input) + list(m.graph.output):
        dims = v.type.tensor_type.shape.dim
        if dims and dims[0].dim_param:
            dims[0].dim_value = 1
    pid = os.getpid()
    tmp = cache / f"{src.stem}.{digest}.b1.tmp.{pid}.onnx"
    tmp_dst = cache / f"{src.stem}.{digest}.folded.tmp.{pid}.onnx"
    try:
        onnx.save(m, str(tmp))
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = str(tmp_dst)
        so.intra_op_num_threads = 4
        ort.InferenceSession(str(tmp), so, providers=["CPUExecutionProvider"])
        os.replace(tmp_dst, dst)
    finally:
        for p in (tmp, tmp_dst):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
    return dst


def _order_pair(cams: list, order: tuple) -> list:
    by_name = {c.name: c for c in cams}
    missing = [n for n in order if n not in by_name]
    extra = [c.name for c in cams if c.name not in order]
    if missing or extra:
        raise tio.InputError(
            f"cameras must be exactly {list(order)}; missing {missing}, unexpected {extra}"
        )
    return [by_name[n] for n in order]


class _VisionPilotNet(ModelBase):
    NETWORK = ""
    WEIGHTS_FILE = ""
    VARIANTS = ("default",)
    DEFAULT_VARIANT = "default"
    INPUT_KIND = "camera"
    REQUIRE_CALIBRATION = False
    WEIGHTS_LICENSE = (
        "Apache-2.0 (vision_pilot README: the complete codebase, including AI model weights)"
    )
    DEVICE_DEFAULTS = DEVICE_DEFAULTS

    def _build(self) -> None:
        from .graph import Graph
        from .host import fastio
        from .tt.runner import NetRunner

        fastio.install()  # fast base64 / JPEG decode of the request images (the same pixels)

        src = Path(self.weights_path) / self.WEIGHTS_FILE
        if not src.exists():
            raise FileNotFoundError(f"{src}: weights file missing")
        digest = _sha256(src)
        if digest != ONNX_SHA256[self.NETWORK] and os.environ.get("VP_ALLOW_OTHER_WEIGHTS") != "1":
            raise ValueError(
                f"{src.name}: sha256 {digest[:16]}... is not the published file "
                f"({ONNX_SHA256[self.NETWORK][:16]}...); VP_ALLOW_OTHER_WEIGHTS=1 to run it anyway"
            )
        self.spec = NETWORKS[self.NETWORK]
        self.graph = Graph(fold_onnx(src))
        self.net = NetRunner(self.device, self.spec, self.graph)
        self.weights_sha256 = digest

    def _warm_one(self, variant: Any) -> None:
        self.net.capture()

    def _images(self, images: Any, n: int):
        cams = tio.load_cameras(images, require_calibration=False)
        if len(cams) != n:
            raise tio.InputError(f"{self.MODEL_NAME} takes {n} image(s), got {len(cams)}")
        return cams

    def _forward(self, prepared: Dict[str, Any]) -> Dict[str, np.ndarray]:
        return self.net.run_device(prepared["images"])

    def _release(self) -> None:
        net = getattr(self, "net", None)
        if net is not None:
            net.release()

    def extra_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"network": self.NETWORK}
        if getattr(self, "net", None) is not None:
            info["plan"] = self.net.plan.summary()
            info["weights_sha256"] = self.weights_sha256
            info["trace"] = self.net.runner.describe()
        return info


class AutoSteer(_VisionPilotNet):
    """AutoSteer 2.0 (ego path) on one p150."""

    MODEL_NAME = "auto_steer-p150"
    ENV_PREFIX = "AUTOSTEER"
    NETWORK = "autosteer"
    WEIGHTS_FILE = "weights/autosteer_fp32.onnx"
    DEFAULT_REPO = "changh95/auto_steer-p150"
    DEFAULT_REVISION = "c6f1e132e5ddc084d7ab2f31a5f6944be830f688"
    ALLOW_PATTERNS = ["weights/*"]
    LABELS = ()

    def _prepare(self, points: Any = None, *, images: Any = None, **_: Any) -> Dict[str, Any]:
        from .host.prep import front_image

        if points is not None:
            raise tio.InputError("AutoSteer takes one front camera image, not points")
        cam = self._images(images, 1)[0]
        img, geom = front_image(cam.image)
        return {"images": {"input": img}, "geometry": geom, "camera": cam.name}

    def _postprocess(self, raw, prepared, params) -> AutoSteerOutput:
        outs = self.net.plan.run_tail(raw)
        return AutoSteerOutput(
            outs["lane_value"],
            outs["height"],
            model=self.MODEL_NAME,
            frame_id=prepared["camera"] or "camera",
            meta={"geometry": prepared["geometry"]},
        )


class AutoSpeed(_VisionPilotNet):
    """AutoSpeed 2.0 (closest in-path object detection) on one p150."""

    MODEL_NAME = "auto_speed-p150"
    ENV_PREFIX = "AUTOSPEED"
    NETWORK = "autospeed"
    WEIGHTS_FILE = "models/autospeed_2_fp32.onnx"
    DEFAULT_REPO = "AutowareFoundation/auto_speed"
    DEFAULT_REVISION = "cee87c3a001cb1a0cbf0ffcb3f2121e4ef4935b7"
    ALLOW_PATTERNS = ["models/autospeed_2_fp32.onnx", "README.md"]
    WEIGHTS_LICENSE = "Apache-2.0 (AutowareFoundation/auto_speed model card)"
    LABELS = AutoSpeedOutput.LABELS
    RUNTIME_PARAMS = {
        "conf_threshold": (float, 0.0, 1.0, 0.6),
        "iou_threshold": (float, 0.0, 1.0, 0.45),
    }

    def _prepare(self, points: Any = None, *, images: Any = None, **_: Any) -> Dict[str, Any]:
        from .host.prep import front_image

        if points is not None:
            raise tio.InputError("AutoSpeed takes one front camera image, not points")
        cam = self._images(images, 1)[0]
        img, geom = front_image(cam.image)
        return {"images": {"input": img}, "geometry": geom, "camera": cam.name}

    def _forward(self, prepared: Dict[str, Any]) -> Dict[str, np.ndarray]:
        return self.net.run_device_rows(prepared["images"])  # cut rows: no NCHW unpack

    def _postprocess(self, raw, prepared, params) -> AutoSpeedOutput:
        if getattr(self, "_rows", None) is None:
            self._rows = AutoSpeedRows(self.net.plan)
        # the host tail for the anchors over the class threshold only (outputs.AutoSpeedRows)
        b, s, c, p = self._rows.decode(
            raw, float(params["conf_threshold"]), float(params["iou_threshold"])
        )
        return AutoSpeedOutput(
            b,
            s,
            c,
            p,
            geometry=prepared["geometry"],
            model=self.MODEL_NAME,
            frame_id=prepared["camera"] or "camera",
        )


class AutoDrive(_VisionPilotNet):
    """AutoDrive (distance to the closest in-path object, road curvature, its presence) on one p150.

    Two frames ``images=[{"camera": "prev", ...}, {"camera": "curr", ...}]``: both backbones run (stateless). Or
    one frame per call with ``stream={"id": ..., "reset": ...}``: the server keeps the previous frame's backbone
    output on the device, so each frame runs one backbone (4.5 ms instead of 8 ms on the p150); the first frame of a
    stream (new id or ``reset``) returns ``ready: false``, as VisionPilot returns nothing on its first frame. Frames
    are either already warped (1024 x 512) or raw with ``homography`` (3x3, raw pixel -> warped 1024 x 512,
    VisionPilot's ``C``)."""

    MODEL_NAME = "auto_drive-p150"
    ENV_PREFIX = "AUTODRIVE"
    NETWORK = "autodrive"
    WEIGHTS_FILE = "weights/autodrive_fp32.onnx"
    DEFAULT_REPO = "changh95/auto_drive-p150"
    DEFAULT_REVISION = "541c0fdd0e09f5967f05918a0442c6b7f2bb992e"
    ALLOW_PATTERNS = ["weights/*"]
    INPUT_KIND = "multicam"
    # no CAMERA_ORDER: the server would then demand both frames on every request; _prepare orders a pair itself and
    # takes a single frame as one frame of a stream
    CAMERA_ORDER = ()
    PAIR_ORDER = ("prev", "curr")
    EXTRA_INPUTS = ("homography",)

    def _prepare(
        self,
        points: Any = None,
        *,
        images: Any = None,
        homography: Any = None,
        stream: Any = None,
        **_: Any,
    ) -> Dict[str, Any]:
        from .host.prep import warped_image

        if points is not None:
            raise tio.InputError(
                "AutoDrive takes two camera frames (prev, curr), or one frame of a stream, not points"
            )
        cams = tio.load_cameras(images, require_calibration=False)
        if len(cams) == 1:
            mode = "stream"
        else:
            cams = _order_pair(cams, self.PAIR_ORDER)
            mode = "pair"
        H = None
        if homography is not None:
            H = np.asarray(homography, np.float64)
            if H.size != 9 or not np.all(np.isfinite(H)):
                raise tio.InputError("homography must be 9 finite numbers (3x3, row-major)")
        try:
            warped = [warped_image(c.image, H) for c in cams]
        except ValueError as e:
            raise tio.InputError(str(e)) from None
        if mode == "pair":
            return {
                "mode": mode,
                "images": {"image_prev": warped[0], "image_curr": warped[1]},
                "camera": "curr",
            }
        sid = str((stream or {}).get("id") or "default")
        fresh = bool((stream or {}).get("reset")) or sid != getattr(self, "_stream_id", None)
        return {
            "mode": mode,
            "image": warped[0],
            "fresh": fresh,
            "stream_id": sid,
            "camera": cams[0].name,
        }

    def _forward(self, prepared: Dict[str, Any]) -> Any:
        if prepared["mode"] == "pair":
            return self.net.plan.run_tail(self.net.run_device(prepared["images"]))
        out = self.net.stream(prepared["image"], fresh=prepared["fresh"])
        self._stream_id = prepared["stream_id"]
        return out

    def _postprocess(self, raw, prepared, params) -> AutoDriveOutput:
        meta = {"mode": prepared["mode"]}
        if prepared["mode"] == "stream":
            meta.update({"stream_id": prepared["stream_id"], "fresh": prepared["fresh"]})
        frame_id = prepared["camera"] or "camera"
        if raw is None:
            return AutoDriveOutput(
                None, None, None, model=self.MODEL_NAME, frame_id=frame_id, meta=meta
            )
        return AutoDriveOutput(
            raw["distance"].reshape(-1)[0],
            raw["curvature"].reshape(-1)[0],
            raw["flag_logit"].reshape(-1)[0],
            model=self.MODEL_NAME,
            frame_id=frame_id,
            meta=meta,
        )


_SUB_CLASSES = {"autosteer": AutoSteer, "autospeed": AutoSpeed, "autodrive": AutoDrive}


def _find_onnx_in_dir(net_name: str, base: Path) -> Optional[Path]:
    sub_cls = _SUB_CLASSES[net_name]
    spec = NETWORKS[net_name]
    wf = Path(sub_cls.WEIGHTS_FILE)
    candidates = (
        base / wf,
        base / spec.onnx_file,
        base / wf.name,
        base / "weights" / spec.onnx_file,
        base / "weights" / wf.name,
        base / net_name / wf,
        base / net_name / spec.onnx_file,
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _resolve_onnx(net_name: str, base: Optional[Path]) -> Path:
    env_val = os.environ.get(f"VP_WEIGHTS_{net_name.upper()}")
    if env_val:
        p = Path(env_val).expanduser()
        if p.is_file():
            return p
        if p.is_dir():
            found = _find_onnx_in_dir(net_name, p)
            if found is not None:
                return found
        raise FileNotFoundError(f"VP_WEIGHTS_{net_name.upper()}={p}: ONNX weights not found")
    if base is not None and base.is_dir():
        found = _find_onnx_in_dir(net_name, base)
        if found is not None:
            return found
    sub_cls = _SUB_CLASSES[net_name]
    sub_dir = sub_cls.resolve_weights()
    src = sub_dir / sub_cls.WEIGHTS_FILE
    if not src.is_file():
        raise FileNotFoundError(f"{src}: {net_name} weights file missing")
    return src


class VisionPilot(ModelBase):
    """Unified VisionPilot (AutoSteer 2.0 + AutoSpeed 2.0 + AutoDrive) in ONE trace on one p150.

    Decodes each front camera frame once, runs all three networks in a single captured trace (sharing one front
    uint8 -> bf16 upload/typecast between AutoSteer and AutoSpeed and one packed readback), and returns a
    :class:`VisionPilotOutput` combining all three network outputs.
    """

    MODEL_NAME = "vision_pilot-p150"
    ENV_PREFIX = "VISIONPILOT"
    NETWORK = "all"
    DEFAULT_REPO = "changh95/vision_pilot-p150"
    VARIANTS = ("default",)
    DEFAULT_VARIANT = "default"
    INPUT_KIND = "multicam"
    CAMERA_ORDER = ()
    PAIR_ORDER = ("prev", "curr")
    REQUIRE_CALIBRATION = False
    WEIGHTS_LICENSE = (
        "Apache-2.0 (vision_pilot README: the complete codebase, including AI model weights)"
    )
    LABELS = AutoSpeedOutput.LABELS
    RUNTIME_PARAMS = dict(AutoSpeed.RUNTIME_PARAMS)
    EXTRA_INPUTS = ("homography",)
    DEVICE_DEFAULTS: Dict[str, Any] = {
        "num_command_queues": 1,
        "l1_small_size": 32768,
        "trace_region_size": 192 << 20,
    }
    DEFAULT_HFOV_DEG = 54.0

    @classmethod
    def resolve_weights(
        cls,
        model_id: Optional[str] = None,
        revision: Optional[str] = None,
        weights_dir: Optional[str] = None,
    ) -> Path:
        base: Optional[Path] = None
        for cand in (weights_dir, os.environ.get(f"{cls.ENV_PREFIX}_WEIGHTS_DIR"), model_id):
            if cand and Path(cand).expanduser().is_dir():
                base = Path(cand).expanduser()
                break
        if base is None and model_id and model_id != cls.DEFAULT_REPO:
            base = super().resolve_weights(model_id, revision, weights_dir)
        # Pre-resolve all three ONNX weights BEFORE ModelBase opens the device (a Hub problem must not claim the chip).
        resolved = [_resolve_onnx(n, base) for n in ("autosteer", "autospeed", "autodrive")]
        return base if base is not None else resolved[0].parent

    def _build(self) -> None:
        from .graph import Graph
        from .host import fastio
        from .tt.runner import MultiNetRunner

        fastio.install()
        nets = {}
        self.weights_sha256: Dict[str, str] = {}
        for name in ("autosteer", "autospeed", "autodrive"):
            src = _resolve_onnx(name, self.weights_path)
            digest = _sha256(src)
            if digest != ONNX_SHA256[name] and os.environ.get("VP_ALLOW_OTHER_WEIGHTS") != "1":
                raise ValueError(
                    f"{src.name}: sha256 {digest[:16]}... is not the published file "
                    f"({ONNX_SHA256[name][:16]}...); VP_ALLOW_OTHER_WEIGHTS=1 to run it anyway"
                )
            self.weights_sha256[name] = digest
            nets[name] = (NETWORKS[name], Graph(fold_onnx(src)))
        self.multi = MultiNetRunner(self.device, nets, unified=True, individual=False)
        self._rows = AutoSpeedRows(self.multi.nets["autospeed"].plan)

    def _warm_one(self, variant: Any) -> None:
        self.multi.capture()

    def _prepare(
        self,
        points: Any = None,
        *,
        images: Any = None,
        homography: Any = None,
        stream: Any = None,
        **_: Any,
    ) -> Dict[str, Any]:
        from .host.prep import center_crop_homography, front_image, warped_image
        from .models import NET_H, NET_W

        if points is not None:
            raise tio.InputError(
                "VisionPilot takes one front camera frame (stream) or two frames (prev, curr), "
                "not points"
            )
        cams = tio.load_cameras(images, require_calibration=False)
        split_warped = None
        if len(cams) == 1:
            mode = "stream"
            curr_cam = cams[0]
        elif len(cams) == 2 and {c.name for c in cams} == {"front", "warped"}:
            by_name = {c.name: c for c in cams}
            mode = "stream"
            curr_cam = by_name["front"]
            split_warped = by_name["warped"]
        else:
            cams = _order_pair(cams, self.PAIR_ORDER)
            mode = "pair"
            curr_cam = cams[1]
        H = None
        if homography is not None:
            H = np.asarray(homography, np.float64)
            if H.size != 9 or not np.all(np.isfinite(H)):
                raise tio.InputError("homography must be 9 finite numbers (3x3, row-major)")
            H = H.reshape(3, 3)
        elif split_warped is None and curr_cam.image.shape[:2] != (NET_H, NET_W):
            h, w = curr_cam.image.shape[:2]
            H = center_crop_homography(w, h, self.DEFAULT_HFOV_DEG)
        front, geom = front_image(curr_cam.image)
        if mode == "pair":
            prev_cam = cams[0]
            H_prev = H
            if homography is None:
                if prev_cam.image.shape[:2] != (NET_H, NET_W):
                    ph, pw = prev_cam.image.shape[:2]
                    H_prev = center_crop_homography(pw, ph, self.DEFAULT_HFOV_DEG)
                else:
                    H_prev = None
            try:
                drive_prev = warped_image(prev_cam.image, H_prev)
                drive_curr = (
                    front
                    if (H is None and curr_cam.image.shape[:2] == (NET_H, NET_W))
                    else warped_image(curr_cam.image, H)
                )
            except ValueError as e:
                raise tio.InputError(str(e)) from None
            return {
                "mode": mode,
                "front": front,
                "drive_prev": drive_prev,
                "drive_curr": drive_curr,
                "geometry": geom,
                "camera": "curr",
            }
        try:
            if split_warped is not None:
                drive = warped_image(split_warped.image, H)
            else:
                drive = (
                    front
                    if (H is None and curr_cam.image.shape[:2] == (NET_H, NET_W))
                    else warped_image(curr_cam.image, H)
                )
        except ValueError as e:
            raise tio.InputError(str(e)) from None
        sid = str((stream or {}).get("id") or "default")
        fresh = bool((stream or {}).get("reset")) or sid != getattr(self, "_stream_id", None)
        return {
            "mode": mode,
            "front": front,
            "drive": drive,
            "fresh": fresh,
            "stream_id": sid,
            "geometry": geom,
            "camera": curr_cam.name,
        }

    def _forward(self, prepared: Dict[str, Any]) -> Dict[str, Any]:
        if prepared["mode"] == "pair":
            return self.multi.run_all_pair(
                prepared["front"], prepared["drive_prev"], prepared["drive_curr"]
            )
        raw = self.multi.run_all_stream(
            prepared["front"], prepared["drive"], fresh=prepared["fresh"]
        )
        self._stream_id = prepared["stream_id"]
        return raw

    def _postprocess(
        self, raw: Dict[str, Any], prepared: Dict[str, Any], params: Dict[str, Any]
    ) -> VisionPilotOutput:
        frame_id = prepared["camera"] or "camera"
        geom = prepared["geometry"]

        as_outs = self.multi.nets["autosteer"].plan.run_tail(raw["autosteer"])
        autosteer = AutoSteerOutput(
            as_outs["lane_value"],
            as_outs["height"],
            model=AutoSteer.MODEL_NAME,
            frame_id=frame_id,
            meta={"geometry": geom},
        )

        if getattr(self, "_rows", None) is None:
            self._rows = AutoSpeedRows(self.multi.nets["autospeed"].plan)
        b, s, c, p = self._rows.decode(
            raw["autospeed"], float(params["conf_threshold"]), float(params["iou_threshold"])
        )
        autospeed = AutoSpeedOutput(
            b, s, c, p, geometry=geom, model=AutoSpeed.MODEL_NAME, frame_id=frame_id
        )

        ad_meta: Dict[str, Any] = {"mode": prepared["mode"]}
        if prepared["mode"] == "stream":
            ad_meta.update({"stream_id": prepared["stream_id"], "fresh": prepared["fresh"]})
        if raw["autodrive"] is None:
            autodrive = AutoDriveOutput(
                None, None, None, model=AutoDrive.MODEL_NAME, frame_id=frame_id, meta=ad_meta
            )
        else:
            ad_outs = self.multi.nets["autodrive"].plan.run_tail(raw["autodrive"])
            autodrive = AutoDriveOutput(
                ad_outs["distance"].reshape(-1)[0],
                ad_outs["curvature"].reshape(-1)[0],
                ad_outs["flag_logit"].reshape(-1)[0],
                model=AutoDrive.MODEL_NAME,
                frame_id=frame_id,
                meta=ad_meta,
            )

        meta: Dict[str, Any] = {"mode": prepared["mode"], "geometry": geom}
        if prepared["mode"] == "stream":
            meta.update({"stream_id": prepared["stream_id"], "fresh": prepared["fresh"]})
        return VisionPilotOutput(
            autosteer=autosteer,
            autospeed=autospeed,
            autodrive=autodrive,
            model=self.MODEL_NAME,
            frame_id=frame_id,
            meta=meta,
        )

    def _release(self) -> None:
        multi = getattr(self, "multi", None)
        if multi is not None:
            multi.release()

    def extra_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"network": self.NETWORK}
        if getattr(self, "multi", None) is not None:
            info["plans"] = {k: net.plan.summary() for k, net in self.multi.nets.items()}
            info["weights_sha256"] = dict(self.weights_sha256)
            info["trace"] = self.multi.runner.describe()
        return info


MODELS = {
    "autosteer": AutoSteer,
    "autospeed": AutoSpeed,
    "autodrive": AutoDrive,
    "all": VisionPilot,
}
