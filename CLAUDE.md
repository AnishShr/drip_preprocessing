# CLAUDE.md

Camera preprocessing for DRIP on a Clearpath Jackal. The chain is: RealSense D435i raw colour → Depth Pro 2 (Apple,
`depthpro2-s`) metric depth → `depthimage_to_laserscan` LaserScan. User-facing docs: `README.md`.

## Platform: native only, the Jackal laptop

- Ubuntu 20.04, ROS Noetic, NVIDIA RTX 3080 with the CUDA 12.4 driver.
- The Jackal PC runs the roscore and the RealSense driver (`realsense.launch color:=true` from
  vins_visual_inertial_odometry).
- Docs and code describe native builds on this platform only: no containers, no other ROS distributions or machines.

## Native: C++ node, ONNX model

- `depth_pro2_node` (C++, catkin) runs Depth Pro 2 as an ONNX file in ONNX Runtime's C++ library (1.22 GPU build,
  downloaded by `setup_workspace.py onnxruntime`, linked by `-DONNXRUNTIME_ROOTDIR` as in vins_visual_inertial_odometry).
  The Jackal laptop has no torch, no venv, no Python packages (user, 2026-12-01: torch's CUDA/torchvision coupling broke
  the venv set-up). It uses `cv_bridge` and `image_transport` (raw or compressed); mono8 is converted to rgb8.
- The ONNX files come from `export/export_onnx.py` on the export laptop (Python, torch CPU, `export/venv/`).
  - Only `depthpro2-s` is kept, in git, in `models/` (94 MiB each, under GitHub's 100 MiB limit; user, 2026-12-01).
    `models/LICENSE_MODEL` and `models/README.md` are required by Apple's licence: redistributed Model Derivatives
    carry the licence and are marked as modified.
  - B (~370 MiB each) is over the limit: not kept (`.gitignore`).
  - Graph: `image` uint8 (1, 480, 640, 3) RGB → `inverse_depth` float32 (1, 480, 640); depth = fx / (W · inv).
  - Stream variants wrap Apple's `CausalStep` (`demo/export/stream.py`, the checkout at `aa389cb`); caches are inputs,
    `<name>_out` outputs. The node keeps them on the GPU with IoBinding.
  - Metadata `depth_pro2.*` (model, height, width, window, caches): the node checks the image size against it.
  - Verified 2026-12-01 on vio_test_2.bag: < 1e-5 relative to PyTorch for single, stream16, stream4.
- `setup_workspace.py` (system Python 3.8): keep it 3.8-compatible.

## Layout

- `catkin_ws/src/depth_pro2_ros/`: the package (`src/depth_pro2_node.cpp`, launch/, config/, rviz/).
  - `launch/depth_pro2.launch` is live. The input is launch args: `camera:=color|infra1` gives the default
    `image`, `camera_info` and `scan_frame`, which can be overridden, plus `transport:=raw|compressed`. The node
    gets them as remaps (`image`, `camera_info`) and the `~transport` param; `model` (s, the default | b), `variant` and `onnx` pick the model file.
  - `config/depth_pro2.yaml` holds the node's parameters (device, crop_bottom, max_depth, log_period), loaded with
    rosparam.
  - `launch/bag.launch` plays a ROS 1 bag with its clock on the machine's own roscore (it refuses otherwise). It
    includes depth_pro2.launch with `pass_all_args`, which forwards command-line args, so the topic defaults live in
    one place. Its `camera` defaults to `infra1`: the Jackal's VIO bags, `vio_test_2.bag` and `rtk_cam_imu.bag`, have
    infra1/infra2 mono8 640x480 and no colour.
- `setup.yaml` + `setup_workspace.py`: `check | onnxruntime | build | model`, `--dry-run`.
- `export/`: `export_onnx.py` + `export.yaml` (`source | export | verify`), on the export laptop.

## Conventions

- **Settings live in YAML** (`config/*.yaml`, `setup.yaml`), every key required, no defaults in code. Scripts take
  `--config` and have `--dry-run`. Things are run with launch files and launch args, not shell scripts.
- **Calibration is static:** factory `camera_info`, read once at the start.
- **Nothing is resized.** The model is exported at the camera's size; `crop_bottom` only cuts rows (K stays) and
  needs a model exported for the rows kept.
- **Output:** depth is 32FC1 metres along the optical axis, +inf beyond `max_depth`. The node republishes
  `camera_info` with the depth image's header and height.
- **Changing behaviour** means updating `README.md` in the same change.

## Working with the user

- Don't launch roscore, bags, nodes or long installs yourself: give the commands; the user runs them on the Jackal
  laptop and reports back. Read-only checks (xmllint, `python3 -m py_compile`, `--dry-run`) are fine. No test builds
  or runs in Docker containers (user, 2026-12-01).
- No synthetic data or throwaway test runs: analyse the real bags the user provides.
- Commit or push only when asked.

## Checks without ROS

```bash
xmllint --noout catkin_ws/src/depth_pro2_ros/launch/*.launch catkin_ws/src/depth_pro2_ros/package.xml
python3 -m py_compile setup_workspace.py export/export_onnx.py
./setup_workspace.py --config setup.yaml --dry-run onnxruntime build model
```
