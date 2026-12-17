# VisionPilot Tenstorrent Blackhole Backend

Run all three VisionPilot perception networks (**AutoSteer 2.0**, **AutoSpeed 2.0**, and **AutoDrive**)
on a single **Tenstorrent Blackhole p150** in one unified captured trace (**5.89 ms device replay /
8.96 ms end-to-end call = 111.6 FPS**), seamlessly integrated with VisionPilot's native C++
`InferencePipeline`, `LongitudinalFusion`, `LateralFusion`, and `Planner`.

## Architecture & Optimizations

- **Unified 3-in-1 Single-Trace Device Runtime (`tt_visionpilot/tt/runner.py`)**: compiles AutoSteer,
  AutoSpeed, and AutoDrive from the published VisionPilot FP32 ONNX weights (`autosteer_fp32.onnx`,
  `autospeed_fp32.onnx`, `autodrive_fp32.onnx`) into a single captured TT-NN trace on one Blackhole
  p150 chip, sharing the front-camera `uint8 -> bf16` upload/typecast between AutoSteer and AutoSpeed
  and reading back all outputs in one packed transfer.
- **Custom Blackhole TT-Metal Kernels (`tt_visionpilot/tt/kernels/`)**:
  - `vp_stem`: fused 4x4 space-to-depth input stem with per-channel affine normalization on device.
  - `ctx_mean`: fused global context mean pooling for backbone blocks.
- **Native C++ VisionPilot Engine Integration (`engine.provider = tenstorrent`)**:
  `VisionPilot/modules/engine/src/tenstorrent_client.cpp` connects `InferencePipeline` directly to the
  Tenstorrent serving endpoint without requiring ONNX Runtime weights locally, feeding predictions
  into VisionPilot's native C++ fusion, planning, visualization, and ROS 2 interfaces.

## Verified Performance (Single Blackhole p150a)

| Metric                                                                |       Unified 3-in-1 (`vision_pilot-p150`) |
| --------------------------------------------------------------------- | -----------------------------------------: |
| Device trace replay                                                   |                                **5.89 ms** |
| End-to-end Python API call                                            |                    **8.96 ms (111.6 FPS)** |
| Parity vs separate network runs                                       |                      **0.000 (bit-exact)** |
| Parity vs FP32 ONNX CPU reference (AutoSteer / AutoDrive / AutoSpeed) | **PCC >= 0.999 / exact box & class match** |

## Quickstart

### 1. Start the Tenstorrent Backend Server

**Option A — Prebuilt Blackhole container (recommended, no `tt-metal` build required):**

```bash
tt serve changh95/vision_pilot-p150
```

**Option B — Run directly from this repository on a Blackhole host (`tt-nn` installed):**

```bash
VP_NETWORK=all VISIONPILOT_WEIGHTS_DIR=VisionPilot/modules/models/weights \
  PYTHONPATH=VisionPilot/backends/tenstorrent \
  python3 -m uvicorn --host 0.0.0.0 --port 20000 --lifespan on tt_visionpilot.server.app:app
```

### 2. Configure VisionPilot C++ to Use Tenstorrent

In `VisionPilot/config/vision_pilot.conf`, set:

```ini
engine.provider        = tenstorrent
engine.tt_url          = http://127.0.0.1:20000
engine.tt_timeout_ms   = 5000
engine.tt_stream_id    = visionpilot
engine.tt_image_format = jpeg
```

Then run VisionPilot normally — `InferencePipeline` routes all three perception networks to the
Blackhole p150 while running preprocessing, fusion, planning, and display/ROS 2 locally in C++.

## License

Apache-2.0.
