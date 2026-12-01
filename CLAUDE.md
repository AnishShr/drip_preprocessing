# CLAUDE.md

Camera preprocessing for DRIP on a Clearpath Jackal:
1. A RealSense D435i raw image goes into a monocular depth model (ONNX on the GPU): Depth Pro 2, UniDepth or Depth
   Anything 3.
2. The model gives metric depth.
3. `depth_image_proc` turns it into a point cloud.
4. `pointcloud_to_laserscan` turns that into a LaserScan in `base_link`, via TF.

User-facing docs: `README.md`, `models/*/README.md`.

## Platform: native only, the Jackal laptop

- Ubuntu 20.04, ROS Noetic, NVIDIA RTX 3080 with the CUDA 12.4 driver.
- The Jackal PC runs the roscore and the RealSense driver (`realsense.launch color:=true` from
  vins_visual_inertial_odometry).
- Docs and code describe native builds on this platform only: no containers, no other ROS distributions or machines.

## Node and models

- **`mono_depth_node`** (C++, package `drip_preprocessing`, catkin) runs any ONNX file from `export/export_onnx.py`
  in ONNX Runtime's C++ library.
  - ONNX Runtime is the 1.22 GPU build, downloaded by `setup_workspace.py onnxruntime` and linked by
    `-DONNXRUNTIME_ROOTDIR`, as in vins_visual_inertial_odometry.
  - It runs on the CUDA provider; streams keep their caches on the GPU through IoBinding.
  - No torch, venv or Python packages on the Jackal (user, 2026-12-01).
- **The ONNX contract:**
  - inputs: `image` uint8 (1, H, W, 3) RGB; optional `intrinsics` float32 (1, 3, 3) K; stream caches, returned as
    `<name>_out`.
  - output: `depth` float32 (1, H, W).
  - metadata `mono_depth.*`: model, height, width, metric (1 = metres, 0 = relative), window, caches.
- **Relative models** (`mono_depth.metric = 0`, DA3-Small) are scaled to metres from the floor: the camera's pose in
  `ground_frame` from TF plus `ground_z` give each floor pixel's true depth, and the scale is the median ratio over
  the bottom rows, smoothed.
- **`models/<model>/<model_type>.onnx`**: `models/` is empty in git (only `.gitkeep`). Users download each model's
  folder from the cloud storage (SharePoint `depth_models`, link in the README; user, 2026-12-01). The launch's
  `model`/`model_type` pick the file; `setup_workspace.py model` checks the ones downloaded.
  - The folders are `depth_pro_2` (`s_stream16`, `s_stream4`, `s_single`), `uniDepth` (`v2_small`) and
    `depthAnything_v3` (`small`). Only the small models (user).
  - Each folder carries its licence file and a `README.md` (from `export/notices/<model>.md`). The licences require
    them with the files: Apple ML Research Model licence, CC BY-NC 4.0, Apache 2.0.
- **Export:** `export/` (`export_onnx.py` + `export.yaml` + `families/*.py` + `notices/*.md`,
  `source | export | verify`) runs on the export laptop; the user uploads the `models/<family>/` folders.
  - It uses Python ≥ 3.11 and CUDA torch from the same index as torchvision, in `export/venv/`, with the repo
    checkouts in `export/sources/`.
  - The model runs on the GPU in float32 with TF32 off.
  - verify: ONNX Runtime CPU vs the model's own PyTorch inference:
    - Depth Pro 2: `infer` / `stream`.
    - UniDepth: `infer` with K, autocast unwrapped (its `infer` runs fp16 by default).
    - DA3: the wrapper itself.
  - Verified 2026-12-01 on `vio_test_2.bag`: ≤ 3.2e-5 relative (p99).
  - Gotchas:
    - DA3's RoPE sizes its tables from data, so the adapter patches a constant length.
    - Wrappers must be `.to(device)` for their buffers.
    - UniDepth needs `config["training"]["export"] = True` (plain attention).
- **`setup_workspace.py`** (system Python 3.8): keep it 3.8-compatible.

## Layout

- `catkin_ws/src/drip_preprocessing/`: `src/mono_depth_node.cpp`, `launch/`, `config/`, `rviz/`.
  - **`launch/mono_depth.launch`** is live.
    - `model:=depth_pro_2|uniDepth|depthAnything_v3` and `model_type:=` (default per model) pick the ONNX file.
    - `camera:=color|infra1` gives the default `image` and `camera_info` (overridable), plus `transport:=raw|compressed`.
    - `scan:=true`: a nodelet manager with `depth_image_proc/point_cloud_xyz` and `pointcloud_to_laserscan`.
  - **`launch/bag.launch`** plays a ROS 1 bag with its clock on the machine's own roscore (it refuses otherwise). It
    includes `mono_depth.launch` with `pass_all_args`. Its `camera` defaults to `infra1`: the Jackal's VIO bags,
    `vio_test_2.bag` and `rtk_cam_imu.bag`, have infra1/infra2 mono8 640x480 and no colour.
  - **`config/mono_depth.yaml`**: device, crop_bottom, max_depth, log_period, ground_*.
  - **`config/scan.yaml`**: `pointcloud_to_laserscan` (target_frame `base_link`, min/max height).
- `setup.yaml` + `setup_workspace.py`: `check | onnxruntime | build | model`, `--dry-run`.
- `models/`, `export/`: see above.

## Conventions

- **Settings live in YAML** (`config/*.yaml`, `setup.yaml`, `export/export.yaml`), every key required, no defaults in
  code. Scripts take `--config` and have `--dry-run`. Things are run with launch files and launch args, not shell
  scripts.
- **Calibration is static:** factory `camera_info`, read once at the start.
- **Nothing is resized in the node.** Each ONNX file takes and returns the camera's size, and resizes inside the graph.
- **Output:** depth is 32FC1 metres along the optical axis, +inf beyond `max_depth`. The scan is in the TF tree
  (`target_frame`).
- **Changing behaviour** means updating `README.md` (and `models/*/README.md`) in the same change.

## Working with the user

- Don't launch roscore, bags, nodes or long installs yourself: give the commands; the user runs them on the Jackal
  laptop and reports back. Read-only checks (xmllint, `python3 -m py_compile`, `--dry-run`) are fine. No test builds
  or runs in Docker containers (user, 2026-12-01).
- Exports and their checks run on this (export) laptop.
- No synthetic data or throwaway test runs: analyse the real bags the user provides.
- Commit or push only when asked.

## Checks without ROS

```bash
xmllint --noout catkin_ws/src/drip_preprocessing/launch/*.launch catkin_ws/src/drip_preprocessing/package.xml
python3 -m py_compile setup_workspace.py export/export_onnx.py export/families/*.py
./setup_workspace.py --config setup.yaml --dry-run onnxruntime build model
```
