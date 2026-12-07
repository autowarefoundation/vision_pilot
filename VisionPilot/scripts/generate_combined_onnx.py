#!/usr/bin/env python3
"""Generate VisionPilot's fixed INT8 combined ONNX graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import checker, version_converter
from onnx.compose import merge_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    return parser.parse_args()


def load_model(path: Path) -> onnx.ModelProto:
    return onnx.load(str(path), load_external_data=False)


def main() -> None:
    args = parse_args()
    models = args.models
    output = models / "visionpilot_combined_int8.onnx"

    autodrive = load_model(models / "autodrive_int8.onnx")
    autosteer = load_model(models / "autosteer_int8.onnx")
    autospeed = load_model(models / "autospeed_int8.onnx")

    # AutoDrive and AutoSpeed use opset 18; AutoSteer currently uses opset 20.
    autosteer = version_converter.convert_version(autosteer, 18)

    drive_steer = merge_models(
        autodrive,
        autosteer,
        io_map=[],
        prefix1="ad_",
        prefix2="as_",
    )
    merged = merge_models(
        drive_steer,
        autospeed,
        io_map=[],
        prefix1="",
        prefix2="asp_",
    )

    checker.check_model(merged)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(merged, str(output))

    print(f"wrote {output}")
    print("inputs:", ", ".join(value.name for value in merged.graph.input))
    print("outputs:", ", ".join(value.name for value in merged.graph.output))


if __name__ == "__main__":
    main()
