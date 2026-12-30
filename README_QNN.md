# VisionPilot on CentOS Stream 10 AArch64 with Qualcomm QNN and HTP

This procedure builds VisionPilot and ONNX Runtime on a CentOS Stream 10
AArch64 SA8775P board, then runs VisionPilot with the QNN HTP execution
provider and WebRTC enabled.

## Repository setup

Install DNF repository-management tools, enable EPEL and CRB, and enable the
CentOS Automotive SIG dependency repository:

```bash
dnf install -y \
  dnf-plugins-core

dnf install -y \
  https://dl.fedoraproject.org/pub/epel/epel-release-latest-10.noarch.rpm

dnf config-manager \
  --set-enabled \
  epel

dnf config-manager \
  --set-enabled \
  crb

dnf copr enable -y \
  @centos-automotive-sig/visionpilot-deps
```

## Build-time prerequisites

Install the tools and development files required to configure and compile
ONNX Runtime and VisionPilot:

```bash
dnf install -y \
  git \
  patch \
  cmake \
  gcc \
  gcc-c++ \
  make \
  python3 \
  unzip \
  pkgconf-pkg-config \
  opencv-devel \
  python3-opencv \
  boost-devel \
  json-devel \
  gstreamer1-devel \
  gstreamer1-plugins-base-devel \
  gstreamer1-plugins-bad-free-devel
```

## Runtime dependencies

Install the runtime packages used by VisionPilot and its WebRTC pipeline:

```bash
dnf install -y \
  gstreamer1-plugins-good \
  gstreamer1-plugins-bad-free \
  libnice \
  libnice-gstreamer1 \
  visionpilot-gstreamer-webrtc
```

## Qualcomm AI Runtime SDK

Download the latest Qualcomm AI Runtime Community SDK for Linux/AArch64 from
the [Qualcomm Software Center](https://softwarecenter.qualcomm.com/catalog/item/Qualcomm_AI_Runtime_Community).

Use the QNN runtime files from the same QAIRT SDK that you downloaded and
extracted. This procedure was verified with QAIRT 2.53.40.261203.

Download the archive from the Software Center page, then extract it and set
the actual extracted SDK path:

```bash
export QAIRT_ARCHIVE=<path_to_downloaded_qairt_zip>
export QAIRT_PARENT_DIR=<directory_for_extraction>

unzip -q \
  "$QAIRT_ARCHIVE" \
  -d "$QAIRT_PARENT_DIR"

export QAIRT_SDK_ROOT=<path_to_extracted_qairt_sdk>

source \
  "$QAIRT_SDK_ROOT/bin/envsetup.sh"
```

The extracted SDK must provide the QNN headers, the AArch64 Linux libraries,
and the HTP libraries matching the target board.

## Build ONNX Runtime with QNN

### Build with the packaged ONNX Runtime

Install the packaged ONNX Runtime:

```bash
dnf install -y \
  onnxruntime-qnn \
  onnxruntime-qnn-devel
```

### Build ONNX Runtime from source

Use this path when the packaged RPM is unavailable or a custom ONNX Runtime
build is required.

Clone ONNX Runtime, including its submodules:

```bash
git clone \
  --recursive \
  https://github.com/microsoft/onnxruntime.git \
  <path_to_onnxruntime>

cd \
  <path_to_onnxruntime>
```

Run the validated build:

```bash
./build.sh \
  --use_qnn static_lib \
  --qnn_home "$QAIRT_SDK_ROOT" \
  --build_shared_lib \
  --config Release \
  --target onnxruntime \
  --parallel 1 \
  --skip_tests \
  --allow_running_as_root \
  --build_dir build/Linux
```

For the manually built ONNX Runtime, create the layout required by VisionPilot:

```bash
mkdir -p \
  <path-to-ort_qnn_sdk>

export ORT_SDK_ROOT=<path-to-ort_qnn_sdk>
export ORT_SOURCE_DIR=<path_to_onnxruntime>

ln -sfn \
  "$ORT_SOURCE_DIR/include/onnxruntime/core/session" \
  "$ORT_SDK_ROOT/include"

ln -sfn \
  "$ORT_SOURCE_DIR/build/Linux/Release" \
  "$ORT_SDK_ROOT/lib"
```

## Install the QNN runtime files

Set the QNN host-library and HTP-file paths to locations inside the extracted
SDK.

For example, for a setup using QAIRT 2.53.40.261203:

```bash
export QAIRT_LIB_DIR="$QAIRT_SDK_ROOT/lib/aarch64-oe-linux-gcc9.3"

mkdir -p \
  /opt/onnxruntime-qnn \
  /usr/share/fastrpc

ln -sfn \
  "$QAIRT_LIB_DIR/libQnnHtp.so" \
  "$QAIRT_LIB_DIR/libQnnHtpV73Stub.so" \
  "$QAIRT_LIB_DIR/libQnnSystem.so" \
  "$QAIRT_LIB_DIR/libQnnHtpPrepare.so" \
  /opt/onnxruntime-qnn/

ln -sfn \
  "$QAIRT_SDK_ROOT/lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so" \
  /opt/onnxruntime-qnn/libQnnHtpV73Skel.so

ln -sfn \
  "$QAIRT_SDK_ROOT/lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so" \
  /usr/share/fastrpc/libQnnHtpV73Skel.so
```

## Configure and build VisionPilot

```bash
cd \
  <path_to_visionpilot>
```

For the packaged ONNX Runtime:

```bash
cmake \
  -S . \
  -B build \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGPU=OFF \
  -DONNXRUNTIME_SYSTEM=ON \
  -DENABLE_ROS2_INTERFACE=OFF
```

For the manually built ONNX Runtime:

```bash
cmake \
  -S . \
  -B build \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGPU=OFF \
  -DONNXRUNTIME_ROOT="$ORT_SDK_ROOT" \
  -DENABLE_ROS2_INTERFACE=OFF
```

Use either `ONNXRUNTIME_ROOT` or `ONNXRUNTIME_SYSTEM=ON` for a build, never
both.

For a build from the VisionPilot source tree, edit:

```text
<path-to-visionpilot>/config/vision_pilot.conf
```

Set `engine.model_dir` to the directory containing the model file:

```ini
engine.provider                 = qnn
engine.model_dir                = <path-to-visionpilot>/modules/models/weights
engine.qnn_backend_path         = /opt/onnxruntime-qnn/libQnnHtp.so
engine.qnn_soc_model            = 52
engine.qnn_htp_performance_mode = burst

# QNN uses the combined model.
model.mode                      = combined

# Individual mode uses:
#   autodrive_<precision>.onnx
#   autosteer_<precision>.onnx
#   autospeed_<precision>.onnx
#
# Set model.precision to fp32 or int8 when using individual mode.
# model.mode                    = individual
# model.precision               = fp32
```

For an installed VisionPilot package, `cmake --install build` places the
configuration under `/usr/share/visionpilot/config` and the model file under
`/usr/share/visionpilot/modules/models/weights`. Edit:

```ini
engine.model_dir = /usr/share/visionpilot/modules/models/weights
```

Build VisionPilot:

```bash
cmake \
  --build build \
  --parallel 1
```

#### Run Vision Pilot on test data and visualize outputs

**OpenLane Dataset:**

To test Vision Pilot using open loop scenario testing, first download the
sample data from the
[Google Drive](https://drive.google.com/drive/folders/1-Sxgz3XHzFD6XtETz1sVFRtDKY3W57QB?usp=sharing)
directory.

This directory contains video composed of image data from sequences in the
appropriate dataset and vehicle speed data extracted from the dataset.

Update `vision_pilot.conf` inside the `config` directory and set:

```ini
source.mode = video
```

Then update `vision_pilot_test.conf`:

```ini
source.input_video         = <INPUT_VIDEO_FILE_PATH>
source.input_vehicle_speed = <INPUT_VEHICLE_SPEED_FILE_PATH>
```

Set these values to the paths of the downloaded video and vehicle-speed files.

When VisionPilot is built from source, update these configuration files before
building.

## Run VisionPilot

```bash
cd \
  <path_to_visionpilot>/build

export ADSP_LIBRARY_PATH=/usr/share/fastrpc:/opt/onnxruntime-qnn

# Packaged ONNX Runtime RPM:
export LD_LIBRARY_PATH=/opt/onnxruntime-qnn:${LD_LIBRARY_PATH:-}

# Manual ONNX Runtime build:
export LD_LIBRARY_PATH="$ORT_SDK_ROOT/lib:/opt/onnxruntime-qnn:${LD_LIBRARY_PATH:-}"

./VisionPilot
```
