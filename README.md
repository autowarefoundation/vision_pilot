# Vision Pilot - Open Source L2 ADAS

<p align="center">
    <picture>
        <source media="(prefers-color-scheme: dark)">
        <img src="./Media/VisionPilot_logo.png" alt="VisionPilot" width="100%">
    </picture>
</p>

<div align="center">

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Discord](https://img.shields.io/discord/953808765935816715?label=Autoware%20Discord)](https://discord.com/invite/Q94UsPvReQ)
![GitHub commit activity](https://img.shields.io/github/commit-activity/m/autowarefoundation/autoware.privately-owned-vehicles)
![GitHub Repo stars](https://img.shields.io/github/stars/autowarefoundation/autoware.privately-owned-vehicles)

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-27338e?style=for-the-badge&logo=OpenCV&logoColor=whit)
![ROS](https://img.shields.io/badge/ROS-22314E?style=for-the-badge&logo=ROS&logoColor=whit)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/company/the-autoware-foundation)
[![YouTube](https://img.shields.io/badge/YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://www.youtube.com/@autowarefoundation)
[![Website](https://img.shields.io/badge/website-000000?style=for-the-badge&logo=About.me&logoColor=white)](https://autoware.org/)
</div>

<div align="center">

⭐ Star us on GitHub — your support motivates us a lot!

</div>

## Free and fully open-source stack for L2 ADAS

[![Watch the Video](/Media/Vision_Pilot_Thumbnail.jpg)](https://drive.google.com/file/d/16jRW5uB5yv2vV_jAUNkCiqJAamWzTh_y/view)

**This codebase contains a productionizable and safety certifiable implementation of an open-source L2 ADAS system
called Vision Pilot.**

Vision Pilot is designed to be integrated with automotive OEMs and Tier-1 suppliers in series production passenger cars,
and the system can optionally be adopted for transportation and logistics use-cases in buses and trucks.

We offer the complete codebase as free and fully open-source, including AI model weights to help democratize access to
this vital technology. Vision Pilot is available under the permissive Apache 2.0 license and can freely be used for
both commercial and research purposes.


<img src="/Media/VisionPilot_1.0.png" width="100%">

Vision Pilot is designed to support basic/entry L2 ADAS features for in-lane autonomous driving including the following
features:

- **ACC** - autonomous cruise control
- **FCW** - forward collision warning
- **AEB** - autonomous emergency braking
- **LKAS** - lane keep assist
- **LDW** - lane departure warning
- **ISA** - intelligent speed assist
- **Autopilot** - single-lane hands-free highway autopilot

**Sensor specification:**

Vision Pilot can be run with a single, front-facing, monocular camera with 52 - 55 degree horizontal field-of-view, and
1MP - 2MP resolution.

### Hybrid End-to-End AI Architecture

We utilize a **Hybrid End-to-End AI Architecture** as the core of Vision Pilot in which data is processed in parallel by
perception AI models for safety, and End-to-End AI models for performance.

<img src="/Media/VisionPilot_architecture.png" width="100%">

Specifically, Vision Pilot leverages three open-source AI models developed by the Autoware Foundation, these are:

1. [AutoSpeed](https://github.com/autowarefoundation/auto_speed) - Closest in-path object detection
2. [AutoSteer](https://github.com/autowarefoundation/auto_steer) - Ego path future waypoint detection
3. [AutoDrive](https://github.com/autowarefoundation/auto_drive) - End to End distance/in-path object presence detection
   and road curvature estimation

### No Reliance on High Definition Maps

**Vision Pilot does not require 3D high definition maps** and operates in a 'mapless' mode to follow the road in
real-time.

### Presentation

For more information about Vision Pilot, please view our introductory presentation at
this [link](https://canva.link/qjz6rwp40v7apft)

## Getting Started

There are three ways you can build and run Vision Pilot - we provide example data which you can use for visualization
and evaluation, select from the drop down options below:

<details>
<summary><b>Option 1 - Download and build from source</b></summary>

To get started with the project, download the source code from:

```bash
  git clone https://github.com/autowarefoundation/autoware_vision_pilot.git
```

#### Get ONNX Runtime

VisionPilot uses ONNX Runtime to run the AI models. The GitHub releases of ONNX Runtime return 404 at the moment, so the CPU and GPU routes below download ONNX Runtime from NuGet.

- https://github.com/autowarefoundation/vision_pilot/issues/476

> **Pick one of the three routes below and follow only that route.** Each route ends with the value of `engine.provider` to set in `config/vision_pilot.conf`. Set this value before you build, because the build copies the `config` directory.

| Route | Pick this route if | ONNX Runtime | `engine.provider` |
|---|---|---|---|
| 1. CPU | You have no NVIDIA GPU, or you use arm64. | [Microsoft.ML.OnnxRuntime](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime) 1.32.0 | `cpu` |
| 2. GPU | You have an NVIDIA GPU on x64. | [Microsoft.ML.OnnxRuntime.Gpu.Linux](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.Gpu.Linux) 1.32.0, CUDA 13 | `cuda` or `tensorrt` |
| 3. ROS 2 | You build with `rosdep` in a ROS 2 environment. | `onnxruntime_vendor`, CPU only | `cpu` |

<details>
<summary><b>Route 1: CPU</b> (no NVIDIA GPU, x64 or arm64)</summary>

These commands make the CPU build in `onnxruntime/`. Run all commands of this route in one directory, for example your home directory.

1. Install the download tools.

```bash
  sudo apt install wget unzip
```

2. Download the package and make sure that the SHA-256 is correct. On arm64, set `ORT_ARCH=arm64`.

```bash
  ORT_VERSION=1.32.0
  ORT_ARCH=x64
  wget -O ort.nupkg "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ORT_VERSION}/microsoft.ml.onnxruntime.${ORT_VERSION}.nupkg"
  echo "a9150bc2992cbbb6722070da9910e1ffa989a8bfc67bdd5bb8e745ca755641db  ort.nupkg" | sha256sum -c -
```

3. Extract the headers and the libraries, then delete the downloaded files.

```bash
  unzip -q ort.nupkg 'build/native/include/*' "runtimes/linux-${ORT_ARCH}/native/*" -d ort_extract
  mkdir -p onnxruntime/include onnxruntime/lib
  cp -r ort_extract/build/native/include/* onnxruntime/include/
  cp ort_extract/runtimes/linux-${ORT_ARCH}/native/*.so onnxruntime/lib/
  ln -sf libonnxruntime.so onnxruntime/lib/libonnxruntime.so.1
  rm -rf ort.nupkg ort_extract
```

4. Get the absolute path of `onnxruntime/`. Use this path for `<ONNX_RUNTIME_ROOT_PATH>` in the build commands below. Do not use a relative path, because CMake resolves it from the build directory.

```bash
  realpath onnxruntime
```

5. In `VisionPilot/config/vision_pilot.conf`, set `engine.provider = cpu`.

</details>

<details>
<summary><b>Route 2: GPU</b> (NVIDIA GPU, x64, CUDA 13)</summary>

The GPU route needs an NVIDIA GPU, x64, and Ubuntu 24.04. The NuGet package for ONNX Runtime 1.32.0 uses CUDA 13, cuDNN 9, and TensorRT 10. Run all commands of this route in one directory, for example your home directory.

1. Install the NVIDIA driver and the CUDA 13 toolkit. Use the instructions on the [CUDA downloads](https://developer.nvidia.com/cuda-downloads) page. The toolkit installer adds the NVIDIA apt repository.

2. Install cuDNN and TensorRT from the NVIDIA apt repository, and the download tools.

```bash
  sudo apt install libcudnn9-cuda-13 libnvinfer10 libnvinfer-plugin10 libnvonnxparsers10 wget unzip
```

3. Download the package and make sure that the SHA-256 is correct.

```bash
  ORT_VERSION=1.32.0
  wget -O ort-gpu.nupkg "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/${ORT_VERSION}/microsoft.ml.onnxruntime.gpu.linux.${ORT_VERSION}.nupkg"
  echo "3d01949bc846d41961b37988d1e63d782a6effcb93b650a6e0577fef982d38b5  ort-gpu.nupkg" | sha256sum -c -
```

4. Extract the headers and the libraries, then delete the downloaded files. The GPU package keeps its headers in `buildTransitive/native/include/`.

```bash
  unzip -q ort-gpu.nupkg 'buildTransitive/native/include/*' 'runtimes/linux-x64/native/*' -d ort_extract
  mkdir -p onnxruntime/include onnxruntime/lib
  cp -r ort_extract/buildTransitive/native/include/* onnxruntime/include/
  cp ort_extract/runtimes/linux-x64/native/*.so onnxruntime/lib/
  ln -sf libonnxruntime.so onnxruntime/lib/libonnxruntime.so.1
  rm -rf ort-gpu.nupkg ort_extract
```

5. Make sure that the CUDA and TensorRT libraries load. These commands must print nothing. If a library shows `not found`, add its directory to `LD_LIBRARY_PATH`, for example `/usr/local/cuda/lib64`.

```bash
  ldd onnxruntime/lib/libonnxruntime_providers_cuda.so | grep "not found"
  ldd onnxruntime/lib/libonnxruntime_providers_tensorrt.so | grep "not found"
```

6. Get the absolute path of `onnxruntime/`. Use this path for `<ONNX_RUNTIME_ROOT_PATH>` in the build commands below. Do not use a relative path, because CMake resolves it from the build directory.

```bash
  realpath onnxruntime
```

7. In `VisionPilot/config/vision_pilot.conf`, set `engine.provider = cuda` or `engine.provider = tensorrt`. With `tensorrt`, the first run builds the TensorRT engines and takes several minutes. Later runs read the engines from `engine.cache_dir`.

</details>

<details>
<summary><b>Route 3: ROS 2</b> (<code>rosdep</code> and <code>onnxruntime_vendor</code>)</summary>

If you build in a sourced ROS 2 environment that has the `onnxruntime_vendor` package (for example `ros-jazzy-onnxruntime-vendor`, which `rosdep install` installs), you do not need to download ONNX Runtime.

1. Leave out `-DONNXRUNTIME_ROOT` in the build commands below.
2. In `VisionPilot/config/vision_pilot.conf`, set `engine.provider = cpu`.

A `colcon build` turns on the ROS 2 interface by default. To build without it, add `--cmake-args -DENABLE_ROS2_INTERFACE=OFF`. A `colcon build` also uses the Eigen that `rosdep install` installs (`libeigen3-dev`, 3.4 on Ubuntu 24.04), so the build does not need network access. A plain CMake build downloads Eigen 5.0.0. CMake keeps these defaults from the first configure of a build directory. If you built this package with colcon before, delete `build/vision_pilot` once, or pass both options explicitly.

</details>

#### Build

Build the project:

```bash
  cd VisionPilot
```

```bash
  mkdir build && cd build
```

```bash
  cmake -DONNXRUNTIME_ROOT=<ONNX_RUNTIME_ROOT_PATH> ../
```

or with ROS 2 support

```bash
  cmake -DONNXRUNTIME_ROOT=<ONNX_RUNTIME_ROOT_PATH> -DENABLE_ROS2_INTERFACE=ON ../
```

or with the optional Occupancy BEV window (heuristic 3D / bird's-eye panel beside the HUD; default is OFF):

```bash
  cmake -DONNXRUNTIME_ROOT=<ONNX_RUNTIME_ROOT_PATH> -DENABLE_OCCUPANCY=ON ../
```

```bash
  make
```

This will build the project and create VisionPilot executable inside the build directory.
See `VisionPilot/modules/visualization/README.md` for Occupancy controls (orbit / pan / zoom).

#### Run Vision Pilot on test data and visualize outputs

**OpenLane Dataset:**

To test Vision Pilot using open loop scenario testing, first download the sample data from
the [Google Drive](https://drive.google.com/drive/folders/1-Sxgz3XHzFD6XtETz1sVFRtDKY3W57QB?usp=sharing) directory.

This directory contains video composed of image data from sequences in the appropriate dataset and vehicle speed data
extracted from the dataset.

Update VisionPilot config files `vision_pilot.conf` inside `config` directory and set:

```
source.mode             = video
```

and `vision_pilot_test.conf` set:

```
source.input_video         = <INPUT_VIDEO_FILE_PATH>
source.input_vehicle_speed = <INPUT_VEHICLE_SPEED_FILE_PATH>
```

to point to the appropriate video file path and vehicle speed file path.

*Note*: When VisionPilot built from source, update config files before the build.

Run VisionPilot from inside `build` directory

```
./VisionPilot
```

#### Build VisionPilot DEB package

To build Debian DEB package for VisionPilot run

```bash
  cpack -G DEB
```

To build Debian DEB package for VisionPilot with CPU support build VisionPilot with

```bash
  cmake -DONNXRUNTIME_ROOT=<ONNX_RUNTIME_ROOT_PATH> -DGPU=OFF ../
```

```bash
  make
```

```bash
  cpack -G DEB
```

### QNN smoke test

The normal test suite does not require QNN hardware. On a QNN-enabled target,
provide one EPContext model and run:

```bash
export VISIONPILOT_QNN_TEST_MODEL=/path/to/model_qnn_ctx.onnx
ctest --test-dir build -R qnn_session --output-on-failure
```

</details>

<details>
<summary><b>Option 2 - Use the pre-built Debian package</b></summary>

### Install from the pre-built Debian package

This method is recommended in case new system installation and cuda dependencies are not installed yet.

Download [VisionPilot](https://github.com/autowarefoundation/autoware_vision_pilot.git) prebuilt binary.

Install the .deb package

```bash
  sudo apt install ./VisionPilot-1.0-x86_64.deb
```

Reboot the system, cuda dependencies for VisionPilot installed.

#### Run Vision Pilot on test data and visualize outputs

**OpenLane Dataset:**

To test Vision Pilot using open loop scenario testing, first download the sample data from
the [Google Drive](https://drive.google.com/drive/folders/1-Sxgz3XHzFD6XtETz1sVFRtDKY3W57QB?usp=sharing) directory.

This directory contains video composed of image data from sequences in the appropriate dataset and vehicle speed data
extracted from the dataset.

Update VisionPilot config files `vision_pilot.conf` set:

```
source.mode             = video
```

and `vision_pilot_test.conf` set:

```
source.input_video         = <INPUT_VIDEO_FILE_PATH>
source.input_vehicle_speed = <INPUT_VEHICLE_SPEED_FILE_PATH>
```

to point to the appropriate video file path and vehicle speed file path.

*Note*: When VisionPilot installed from prebuilt binary update the config files inside:

```
/usr/share/visionpilot/config
```

directory.

Run VisionPilot from the command line

```
VisionPilot
```

</details>

<details>
<summary><b>Option 3 - Use the Docker container</b></summary>

### Run inside Docker container

To run Vision Pilot inside a Docker container, build the container using the Dockerfiles provided in the docker
directory of the repository.
Docker containers can be built with GPU/CPU support, NO_ROS2/ROS 2 support, and optional Occupancy BEV support.

To build the container, go to the docker subdirectory and run the following commands:

Default is GPU support NO ROS 2 support

```bash
  ./build.sh --gpu --ros2 
```

to build with CPU support

```bash
  ./build.sh --cpu
```

to enable the optional Occupancy BEV window (pass alongside `--gpu` or `--cpu`):

```bash
  ./build.sh --gpu --occupancy
```

To run the container use the `run.sh` script. For example to run the container with CPU support

```bash
  ./run.sh --cpu
```

or with GPU support and ROS 2 support

```bash
  ./run.sh --gpu --ros2
```

*_Note:_* Before building the container update the config files inside: `config` directory.

If building with CPU support update `config/vision_pilot.conf`

```
engine.provider     = cpu
```

and when building with ros2 support update

```
source.mode         = ros2
```

When using video input source update `config/vision_pilot_test.conf`

```
source.input_video         = <INPUT_VIDEO_FILE_PATH>
source.input_vehicle_speed = <INPUT_VEHICLE_SPEED_FILE_PATH>
```

Input directory can be modified in the source by using `run.sh` script switch

```bash
  ./run.sh --gpu --data <HOST_DIR>:<CONTAINER_DIR>
```

*_Note:_* <CONTAINER_DIR> need to be the same as during the container build.

</details>

## Running Vision Pilot in a Simulator

We support the CARLA Simulator version 1.0 for closed-loop testing of Vision Pilot in a virtual environment

CARLA 1.0 with Unreal Engine 5: https://carla.org/

### How to Install CARLA Simulator

1. Download binaries and dependencies following official
   documentation: https://carla-ue5.readthedocs.io/en/latest/start_quickstart/#

2. If your GPU has 6GB or less of VRAM then you should please follow the modifications specified
   in https://gist.github.com/xmfcx/a5e32fdecfcd85c6cc9d472ce7a3a98d to run CARLA with lower VRAM requirements using
   docker (tested with RTX3060 laptop version)

### How to run CARLA Simulator with Vision Pilot

Change the file path below to where CARLA is downloaded and run. Make sure to change the `--volume` path to your local
specific directory path.

```sh
docker run -it --rm \
  --gpus all \
  --net=host \
  --user=$(id -u):$(id -g) \
  --group-add video \
  --env DISPLAY=$DISPLAY \
  --env NVIDIA_DRIVER_CAPABILITIES=all \
  --env NVIDIA_VISIBLE_DEVICES=all \
  --volume /tmp/.X11-unix:/tmp/.X11-unix:rw \
  carlasim/carla:1.0 bash CarlaUnreal.sh \
  -nosound \
  -quality-level=Low
```

Note: VisionPilot tested with CARLA Town04_Opt

<details>
<summary><b>Option 1 - run with ROS 2 native interface</b></summary>

To run with ROS 2 native interface, add `--ros2` at the end

#### Update VisionPilot config

Update `vision_pilot.conf` set `source.mode`

```bash
 source.mode = ros2 
```

and also `vision_pilot_ros2.conf` set `source.input_camera_topic`

```bash
  source.input_camera_topic = /carla/hero/main_cam/image
```
</details>
<details>
<summary><b>Option 2 - run with V4l2 and SocketCAN interface</b></summary>

#### Update VisionPilot config

Update `vision_pilot.conf` set `source.mode`

```bash
 source.mode = v4l2 
```

To run with V4l2 and SocketCAN interface install download and install [cannelloni](https://github.com/mguentner/cannelloni) SocketCAN over Ethernet tunnel library. Install `python-can` and `cantools` python packages on the host running CARLA simulator. Go to  `Simulation/CARLA/V4L2_SocketCAN/carla` directory on the host running CARLA simulator and run 
```bash
./run.sh -h <VISION_PILOT_HOST_IP>
```
and on the host running VisionPilot in the `Simulation/CARLA/V4L2_SocketCAN/client` directory run 

```bash
./run.sh -h <CARLA_HOST_IP>
```
</details>

#### Build VisionPilot

Build VisionPilot with ROS 2 support

```bash
  cmake -DONNXRUNTIME_ROOT=<ONNX_RUNTIME_ROOT_PATH> -DENABLE_ROS2_INTERFACE=ON ../
```

#### Build CARLA bridge

Go to Simulation/CARLA/ROS2 directory and build the CARLA ROS 2 bridge

```bash
  colcon build
```

#### Run CARLA Bridge

Source the installation directory

```bash
  source ./install/setup.bash
```

```bash
  ros2 launch  carla_bridge_bringup carla_bridge.launch.py host:=<HOST> port:=<PORT>
```

_Note_: If you are running CARLA on a different machine to the one which is running Vision Pilot you need to specify the
host and port parameters. Set the IP address of the machine running CARLA as a host and set the port on which CARLA is
publishing as a port.

#### Run VisionPilot

Go to VisionPilot build directory and run the VisionPilot

```bash
  ./VisionPilot
```

[![Watch the Video](/Media/Vision_Pilot_CARLA.jpg)](https://drive.google.com/file/d/1OkGYpB-zLN2oX1XATrCIuRdDRkkKm_8w/view?usp=drive_link)

## Running Vision Pilot with your own camera

In order to run Vision Pilot with your own camera, you will need to calibrate your camera and provide the calibration
information to the Vision Pilot app - this is important for Vision Pilot to accurately measure the shape of the road and
the distance to objects.

### Calibrate your camera

Please follow the steps in the [calibration guide](/Calibration/) and save the calibration yaml file in
the [Vision Pilot config folder](/VisionPilot/config/) and overwrite the data of
the [H.yaml](/VisionPilot/config/H.yaml) file with your calibration file parameters - we suggest you retain a copy of
the original H.yaml parameters so that you can run Vision Pilot on our example data.

## Roadmap

- Support for fusion between front-facing camera and automotive RADAR
- Support for 8MP camera resolution with 120 degree horizontal field-of-view
- Safety Verification and Automotive Standards Compliance (ISO26262, ISO8800)

## Contributing

To learn more about how to participate in this project, please read the [onboarding guide](/ONBOARDING.md)
