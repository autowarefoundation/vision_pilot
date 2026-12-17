# SPDX-License-Identifier: Apache-2.0
"""VisionPilot (Autoware Foundation) networks on one Tenstorrent Blackhole p150.

Three networks of VisionPilot share this package: AutoSteer 2.0 (ego path), AutoSpeed 2.0 (in-path objects) and
AutoDrive (distance to the closest in-path object, road curvature). Each is published as its own Hugging Face
package (``changh95/auto_steer-p150``, ``changh95/auto_speed-p150``, ``changh95/auto_drive-p150``).

The device graph is built from the published fp32 ONNX file of each network (the files VisionPilot itself loads),
so the port runs exactly the network VisionPilot runs. Importing this package never imports ttnn, onnxruntime or
torch and never opens a device.
"""

__version__ = "0.1.0"
