# drip_preprocessing

Camera preprocessing for DRIP on the Clearpath Jackal, from one monocular camera:

1. A RealSense D435i raw image goes into
   [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) (Apple, November 2026, the small model `depthpro2-s`).
2. Depth Pro 2 gives a metric depth image (`/depth_pro2/depth`).
3. `depthimage_to_laserscan` turns that into a LaserScan (`/depth_pro2/scan`).

It runs live from the camera or on a recorded bag.

## Platform: the Jackal laptop, native

- Ubuntu 20.04 and ROS Noetic, native (no containers, no Python environments).
- NVIDIA RTX 3080 with the CUDA 12.4 driver.
- Live, the Jackal PC runs the roscore and the RealSense driver; the laptop runs this repository.

**The node** (`depth_pro2_node`) is C++. It runs Depth Pro 2 as an ONNX file in ONNX Runtime's C++ library (1.22, GPU
build, the same as LET-NET2's in vins_visual_inertial_odometry), and catkin builds it. The Jackal laptop needs no torch
and no Python packages.

**ONNX Runtime's CUDA provider** needs the CUDA 12 runtime libraries and cuDNN 9 on the library path; `setup_workspace.py
check` lists any it can't find. Without them, `device: cpu` works but takes about a second per frame.

**The ONNX files** are in git, in `models/`: `depthpro2-s` (24 M parameters), 94 MiB per file, under GitHub's 100 MiB
limit. They were made by `export/export_onnx.py` from Apple's PyTorch model. They are Model Derivatives under Apple's
research-only licence (non-commercial research): `models/LICENSE_MODEL` and `models/README.md` go with them.
`depthpro2-b` (97 M parameters) is too big for GitHub, at about 370 MiB per file. Export it with the same script and
copy it by hand; `.gitignore` keeps it out of git.

## Layout

- `catkin_ws/src/depth_pro2_ros/` is the ROS package:
  - `src/depth_pro2_node.cpp`
  - `launch/depth_pro2.launch` (live) and `launch/bag.launch` (a recorded bag)
  - `config/depth_pro2.yaml` (device, crop, range) and `config/depthimage_to_laserscan.yaml` (the scan)
  - `rviz/view.rviz`
- `setup.yaml` + `setup_workspace.py`: `check | onnxruntime | build | model`, `--dry-run` (the Jackal laptop).
- `export/`: `export_onnx.py` + `export.yaml` + `requirements.txt`, run on the export laptop
  (`source | export | verify`).
- `models/`: the depthpro2-s ONNX files, `LICENSE_MODEL` and `README.md`.
- Not in git: B ONNX files, `onnxruntime-linux-x64-gpu-1.22.0/`, the catkin `build/` and `devel/`
  folders, and `export/venv/` and `export/ml-depth-pro-2/`.

## Install (once, on the Jackal laptop)

```bash
git clone git@github.com:AnishShr/drip_preprocessing.git ~/drip_preprocessing && cd ~/drip_preprocessing
./setup_workspace.py --config setup.yaml check            # Ubuntu 20.04, Noetic, apt packages, NVIDIA driver
sudo apt install <what check lists>
./setup_workspace.py --config setup.yaml onnxruntime build
./setup_workspace.py --config setup.yaml model            # loads each model, runs two frames of zeros, prints the time
```

The steps:

- **`onnxruntime`** downloads ONNX Runtime 1.22's C++ library (GPU build, 216 MB) and reports whether its CUDA provider
  finds CUDA 12 and cuDNN 9.
- **`build`** runs catkin build, with `-DONNXRUNTIME_ROOTDIR`.
- **`model`** runs `depth_pro2_node --check` on each file in `models/` on the configured device. The second frame's
  time is the model's time per frame.

`--dry-run` prints the commands without running them.

## Export (on the export laptop only, not the Jackal)

**The Jackal laptop uses the ONNX files in `models/`, from git** (`depthpro2-s`: `single`, `stream4`, `stream16`). It
never exports and needs no torch, no PyTorch checkpoints and no Python environment: `git pull` brings the models.
Export again only for a new file (another image size, window or model), on the export laptop, then commit the new
ONNX file to `models/` (if it is under GitHub's 100 MiB limit).

Depth Pro 2 is a PyTorch model, so the export needs torch, with Python ≥ 3.11 and internet. It runs the PyTorch model on
the GPU when torch sees one (`device: auto` in `export.yaml`), in float32 with TF32 off, and on the CPU otherwise.
Install torch and torchvision together, from PyTorch's CUDA index (`cu128` covers RTX 30xx to 50xx), or from
`https://download.pytorch.org/whl/cpu` on a machine without an NVIDIA GPU:

```bash
cd ~/drip_preprocessing/export
python3 -m venv venv && venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
venv/bin/pip install -r requirements.txt
venv/bin/python export_onnx.py --config export.yaml        # source, export, verify
```

- **`source`** checks out Apple's repository at the pinned commit (`aa389cb`) into `ml-depth-pro-2/`. Its
  `demo/export/stream.py` is the streaming step that the stream variants wrap.
- **`export`** writes `models/depthpro2-<b|s>_480x640_<variant>.onnx` for each model in `models` (B: 97 M
  parameters; S: 24 M, faster and with less GPU memory). A file already there is kept unless `overwrite: true`.
  There are three variants per model:
  - `stream16`: each frame also attends the 15 before it (Depth Pro 2's unbuffered mode).
  - `stream4`: the same over 4 frames.
  - `single`: one frame alone.
- **`verify`** compares ONNX Runtime (on the CPU) with PyTorch (on the export device) on 20 consecutive frames of
  a bag.

The ONNX graph:
- **Input:** `image`, uint8 (1, 480, 640, 3) RGB, normalised inside.
- **Output:** `inverse_depth`, float32 (1, 480, 640); depth [m] = fx / (640 · inverse_depth).
- **Streams** also take their caches (13 tensors, zeros at the start) and return them as `<name>_out`. The node feeds
  them back and keeps them on the GPU.
- **One size per file.** Another image size (or `crop_bottom`) needs its own export: `height` and `width` in
  `export.yaml`.

The S files in `models/` were exported and verified on 2026-12-01 on the GPU (RTX 5060 laptop, torch 2.11+cu128,
float32, TF32 off; ONNX Runtime 1.22 on the CPU). The check ran on `vio_test_2.bag` infra1, from 30 s:

| variant | relative difference to PyTorch, worst frame's 99th percentile | time per frame (PyTorch on the GPU / ONNX Runtime on the CPU) |
|---|---|---|
| `single` | 3.1e-5 | 32 / 231 ms |
| `stream16` | 2.1e-5 | 42 / 581 ms |
| `stream4` | 1.9e-5 | 30 / 342 ms |

## Input topics

`camera` picks the default input topics and the scan's frame. Each can be overridden on the command line, live and on
bags.

| `camera` | `image` (default) | `camera_info` (default) | `scan_frame` (default) |
|---|---|---|---|
| `color` | `/camera/color/image_raw` | `/camera/color/camera_info` | `camera_color_frame` |
| `infra1` | `/camera/infra1/image_rect_raw` | `/camera/infra1/camera_info` | `camera_infra1_frame` |

- **`transport`:**
  - `raw` (the default) reads `<image>` as `sensor_msgs/Image`: rgb8, bgr8, rgba8, bgra8, or mono8, which is copied
    into three channels.
  - `compressed` reads `<image>/compressed` (JPEG or PNG).
- **`camera_info`** must belong to the same camera as `image`. The node reads it once, for fx and the image size.
- **`scan_frame`** is the camera's x-forward, z-up frame in the TF, not its optical frame.

`camera` defaults to `color` in `depth_pro2.launch` and to `infra1` in `bag.launch`.

## Run on a recorded bag

`bag.launch` plays a ROS 1 bag with its clock (`use_sim_time`) on this machine's own roscore. It runs the same node,
scan and rviz as live.

**1. Look at the bag's image topics.** Find the image and its `camera_info`, and check that `/tf_static` is there (rviz
needs it):

```bash
rosbag info /path/to/run.bag
```

**2. Run it** in a terminal of its own, with a local roscore:

```bash
cd ~/drip_preprocessing
source catkin_ws/devel/setup.bash
export ROS_MASTER_URI=http://localhost:11311 ROS_IP=127.0.0.1   # roslaunch starts a roscore here if none runs
roslaunch depth_pro2_ros bag.launch bag:=/absolute/path/to/run.bag
```

`bag.launch` stops if `ROS_MASTER_URI` is the Jackal's: the bag's `/tf`, `/clock` and odometry must never reach the
robot. The path must be absolute, because `rosbag play` runs in `~/.ros`.

**3. What happens:**
- The model loads, and the bag starts 10 s later (`delay`).
- rviz shows the camera image, the depth (black at 0 m, white at 10 m and beyond), the scan (red) and the TF. The view
  is from above, with fixed frame `base_link`.
- Every 5 s the node logs `ms/frame`, the output rate and the frames it skipped. At `rate:=1` it skips frames as it
  would live, so these are the live numbers.
- The launch ends when the bag ends.

**Examples:**

```bash
# The Jackal's VIO bags (vio_test_2.bag, rtk_cam_imu.bag): infrared only, the defaults (camera:=infra1)
roslaunch depth_pro2_ros bag.launch bag:=$HOME/bags/vio_test_2.bag

# A colour bag recorded from realsense.launch color:=true
roslaunch depth_pro2_ros bag.launch bag:=$HOME/bags/color_1.bag camera:=color

# Colour recorded as JPEG (only /camera/color/image_raw/compressed in the bag)
roslaunch depth_pro2_ros bag.launch bag:=$HOME/bags/color_jpeg.bag camera:=color transport:=compressed

# Other topic names: give the image, its camera_info and the scan's frame
roslaunch depth_pro2_ros bag.launch bag:=$HOME/bags/other.bag \
    image:=/front/color/image_raw camera_info:=/front/color/camera_info scan_frame:=front_color_frame

# Half speed (fewer skipped frames), without rviz
roslaunch depth_pro2_ros bag.launch bag:=$HOME/bags/vio_test_2.bag rate:=0.5 rviz:=false
```

**Arguments** (`bag.launch` passes all of them to `depth_pro2.launch`):

| argument | default | |
|---|---|---|
| `bag` | (required) | absolute path of a ROS 1 bag |
| `camera` | `infra1` | `color` · `infra1`: the default topics above |
| `image`, `camera_info`, `transport`, `scan_frame` | per `camera` | the input (see Input topics) |
| `rate` | `1.0` | `rosbag play -r` |
| `delay` | `10` | seconds before the bag plays, while the model loads |
| `rviz` | `true` | rviz with `rviz/view.rviz` |
| `scan` | `true` | `/depth_pro2/scan` |
| `cloud` | `false` | `/depth_pro2/points` (`ros-noetic-depth-image-proc`) |
| `model` | `s` | `s` (in git) · `b` (exported and copied by hand): `models/depthpro2-<model>_480x640_<variant>.onnx` |
| `variant` | `stream16` | `stream16` · `stream4` · `single` |
| `onnx` | from `model`, `variant` | another ONNX file |
| `config`, `scan_config` | `config/depth_pro2.yaml`, `config/depthimage_to_laserscan.yaml` | the settings |

**Infrared bags.** The node copies the greyscale image into three channels, but Depth Pro 2 was trained on colour. So
`infra1` tests the pipeline and gives a first look at the depth, not the colour camera's accuracy. The infrared camera
is global shutter with a wider view (79° vs about 55°). The projector's dots are in the image when it is on; it was off
in the VIO bags.

**To record a colour bag on the Jackal** (with `realsense.launch color:=true` running, over Ethernet):

```bash
rosbag record -O color_1.bag /camera/color/image_raw /camera/color/camera_info /tf /tf_static /odometry/filtered
```

## Run live

```bash
# Jackal PC: the camera with colour (realsense.launch from vins_visual_inertial_odometry; infra and IMU stay on)
roslaunch ~/realsense.launch color:=true

# Jackal laptop. Raw colour at 640x480 @ 30 is about 220 Mbit/s: Ethernet, not Wi-Fi.
source ~/drip_preprocessing/catkin_ws/devel/setup.bash
export ROS_MASTER_URI=http://<jackal>:11311 ROS_IP=<laptop ip>
roslaunch depth_pro2_ros depth_pro2.launch            # [camera:=infra1] [image:=...] [transport:=compressed] [rviz:=true]
```

The arguments are the same as on bags, without `bag`, `rate` and `delay`. Here `camera` defaults to `color` and `rviz`
to `false`. The node works on the newest frame and skips those that arrive while the model is busy. If `stream16` is
too slow, try `variant:=stream4`, then `variant:=single`. LET-VINS (`let_device: cuda`) shares the GPU when both run.

## Outputs

| topic | |
|---|---|
| `/depth_pro2/depth` | 32FC1, metres along the optical axis, the camera image's header; +inf beyond `max_depth` and for the sky |
| `/depth_pro2/camera_info` | the camera's `camera_info` with that header (height less `crop_bottom`) |
| `/depth_pro2/scan` | LaserScan in `scan_frame`, `scan:=true` (the default) |
| `/depth_pro2/points` | PointCloud2 in the camera's optical frame, `cloud:=true` |

## Resolution: nothing is resized

Depth Pro 2 runs at the input's own resolution, and the ONNX files are exported at the camera's 640x480 (a multiple of
32, so no padding). The depth image has the camera image's size and lines up with its `camera_info`. The node stops
if the image (less `crop_bottom`) isn't the size the model was exported for.

The focal length comes from `camera_info` (fx, in pixels of the image the model sees). `crop_bottom` can cut rows at
the bottom, for speed only, with a model exported for the rows kept. The depth image and its `camera_info` are then
shorter, with the same K. The floor is one of the model's metric-scale cues, so cropping is off (0) by default.

## The laser scan

`depthimage_to_laserscan` reads a band of `scan_height` rows centred on `cy`, which is the horizon when the camera is
level. For each column it keeps the nearest range. The floor rows at the bottom never enter it.

It does not remove the floor, so with a tall band or a camera pitched down, the floor appears as a ring of obstacles.
`config/depthimage_to_laserscan.yaml` has the geometry for checking this. Look at the scan in rviz on a clear floor.

Two limits:
- The band must fit in the image: `scan_height / 2 <= rows - cy`.
- `range_max` can be at most 10 m.

## Settings

`config/depth_pro2.yaml`, the node's parameters (every key required):

| key | values |
|---|---|
| `device` | `cuda` (ONNX Runtime's CUDA provider) · `cpu` |
| `crop_bottom` | rows cut at the bottom before the model (0: the whole frame); the model must be exported for the rows kept |
| `max_depth` | metres; farther (and the sky) → +inf |
| `log_period` | seconds between timing lines |

The model file and the input topics are launch arguments (`model`/`variant`/`onnx`, `camera`, `image`, `camera_info`,
`transport`).

`config/depthimage_to_laserscan.yaml` holds `scan_height`, `scan_time`, `range_min` and `range_max`. The launch sets
`output_frame_id` to `scan_frame`.

## Checks without ROS

```bash
xmllint --noout catkin_ws/src/depth_pro2_ros/launch/*.launch catkin_ws/src/depth_pro2_ros/package.xml
python3 -m py_compile setup_workspace.py export/export_onnx.py
./setup_workspace.py --config setup.yaml --dry-run onnxruntime build model
```
