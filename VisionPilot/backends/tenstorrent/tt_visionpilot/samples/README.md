# Samples

`synthetic_road_0.png`, `synthetic_road_1.png`: procedurally drawn 1920x1080 road scenes (`tools/make_samples.py`, fixed seed; no third-party data; Apache-2.0). `synthetic_road.<net>.reference.json`: the `/predict` body of the fp32 onnxruntime reference of the published ONNX file on the same request (AutoSteer / AutoSpeed: frame 1; AutoDrive: frames 0, 1 with the homography stored in the file), opencv 4.11.0, onnxruntime 1.23.2.
