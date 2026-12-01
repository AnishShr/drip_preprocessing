# drip_preprocessing

Camera preprocessing for DRIP on the Clearpath Jackal, from one monocular camera:

1. A RealSense D435i raw image goes into a monocular depth model: Depth Pro 2, UniDepth or Depth Anything 3. The
   model runs as an ONNX file on the GPU.
2. The model gives a metric depth image (`/mono_depth/depth`).
3. `depth_image_proc` turns it into a point cloud (`/mono_depth/points`).
4. `pointcloud_to_laserscan` turns that into a LaserScan in the robot's TF tree (`/mono_depth/scan`, in `base_link`).

The models are plug-and-play: choose one with `model:=` and `model_type:=` at launch. It runs live from the camera or
on a recorded bag.

## Platform: the Jackal laptop, native

- Ubuntu 20.04 and ROS Noetic, native (no containers, no Python environments).
- NVIDIA RTX 3080 with the CUDA 12.4 driver.
- Live, the Jackal PC runs the roscore and the RealSense driver; the laptop runs this repository.

**The node** (`mono_depth_node`, package `drip_preprocessing`) is C++. It runs the ONNX file in ONNX Runtime's C++
library (1.22, GPU build, the same as LET-NET2's in vins_visual_inertial_odometry) on the CUDA provider, and catkin
builds it. The Jackal laptop needs no torch and no Python packages. ONNX Runtime's CUDA provider needs the CUDA 12
runtime libraries and cuDNN 9 on the library path; `setup_workspace.py check` lists any it can't find.

## Models

The ONNX files are **not in git**: `models/` is empty in the repository. Download them from the cloud storage:

> **Models: [depth_models](https://tartuulikool-my.sharepoint.com/:f:/r/personal/anish_ut_ee/Documents/depth_models?d=w9ca558afbbea425b8645de7a042f1ebc&csf=1&web=1&e=g946Rh)**

**Each model has its own folder.** Put each model's folder into `models/` as it is in the cloud storage, keeping the
folder and file names. Only the models you use are needed:

```
models/
├── depth_pro_2/        s_stream16.onnx  s_stream4.onnx  s_single.onnx   LICENSE_MODEL  README.md
├── uniDepth/           v2_small.onnx                                    LICENSE        README.md
└── depthAnything_v3/   small.onnx                                       LICENSE        README.md
```

**The launch argument chooses the model.** It loads `models/<model>/<model_type>.onnx`: `model:=` names the folder
and `model_type:=` the file in it. Without `model_type`, each model has a default (the first below):

```bash
roslaunch drip_preprocessing mono_depth.launch                                          # depth_pro_2/s_stream16.onnx
roslaunch drip_preprocessing mono_depth.launch model:=depth_pro_2 model_type:=s_single  # depth_pro_2/s_single.onnx
roslaunch drip_preprocessing mono_depth.launch model:=uniDepth                          # uniDepth/v2_small.onnx
roslaunch drip_preprocessing mono_depth.launch model:=depthAnything_v3                  # depthAnything_v3/small.onnx
```

If the chosen file isn't there, the node stops and says which file it looked for.

Keep each folder's `LICENSE` and `README.md` with its ONNX files. The README says how the files were made from the
original model and how they were checked.

| `model` | `model_type` | depth | camera K | size | licence |
|---|---|---|---|---|---|
| `depth_pro_2` (default) | `s_stream16` (default), `s_stream4`, `s_single` | metric | used | 94 MiB each | Apple ML Research Model licence (research only) |
| `uniDepth` | `v2_small` | metric | used | 126 MiB | CC BY-NC 4.0 |
| `depthAnything_v3` | `small` | relative, scaled from the floor | not used | 108 MiB | Apache 2.0 |

- **Depth Pro 2 `s_stream16` / `s_stream4`:** each frame also attends the 15 or 3 frames before it, which steadies
  the depth over time. `s_single` takes each frame alone.
- **UniDepthV2-S** takes the camera's K, so its metric scale uses the real focal length.
- **Depth Anything 3 Small** gives relative depth only. The node scales it to metres from the floor; see Relative
  models.
- **Licences:** all three are for non-commercial research use here.

They were made by `export/export_onnx.py` (Export, below) and checked against each model's own PyTorch inference on
20 consecutive frames of `vio_test_2.bag`. The largest per-frame 99th-percentile relative difference was 3.2e-5 or
less. PyTorch takes 24–51 ms per frame on an RTX 5060 laptop GPU (float32).

## Install (once, on the Jackal laptop)

```bash
git clone git@github.com:AnishShr/drip_preprocessing.git ~/drip_preprocessing && cd ~/drip_preprocessing
./setup_workspace.py --config setup.yaml check            # Ubuntu 20.04, Noetic, apt packages, NVIDIA driver, CUDA libs
sudo apt install <what check lists>
./setup_workspace.py --config setup.yaml onnxruntime build
# download the folders of the models you use into models/ (Models, above)
./setup_workspace.py --config setup.yaml model            # loads each downloaded model on the GPU, runs two frames, prints the time
```

The steps:

- **`onnxruntime`** downloads ONNX Runtime 1.22's C++ library (GPU build, 216 MB). It reports whether its CUDA
  provider finds CUDA 12 and cuDNN 9.
- **`build`** runs catkin build, with `-DONNXRUNTIME_ROOTDIR`.
- **`model`** runs `mono_depth_node --check` on each file of `setup.yaml`'s `model.files` that is in `models/`, on
  the configured device. It skips the ones not downloaded. The second frame's time is the model's time per frame on
  the GPU.

`--dry-run` prints the commands without running them.

## Run on a recorded bag

`bag.launch` plays a ROS 1 bag with its clock (`use_sim_time`) on this machine's own roscore. It runs the same node,
cloud, scan and rviz as live. It stops if `ROS_MASTER_URI` is the Jackal's, because the bag's `/tf`, `/clock` and
odometry must never reach the robot. The bag needs the camera's image, its `camera_info`, and `/tf` and `/tf_static`
for the scan.

```bash
rosbag info /path/to/run.bag                                   # the image and camera_info topics, /tf, /tf_static
cd ~/drip_preprocessing && source catkin_ws/devel/setup.bash
export ROS_MASTER_URI=http://localhost:11311 ROS_IP=127.0.0.1   # roslaunch starts a roscore here if none runs
roslaunch drip_preprocessing bag.launch bag:=/absolute/path/to/run.bag
```

**What happens:**
- The model loads, and the bag starts 10 s later (`delay`).
- rviz shows the camera image, the depth (black at 0 m, white at 10 m and beyond), the point cloud, the scan (red) and
  the TF. The view is from above, with fixed frame `base_link`.
- Every 5 s the node logs `ms/frame`, the output rate, the frames it skipped, and the floor scale for relative models.
  At `rate:=1` it skips frames as it would live, so these are the live numbers.
- The launch ends when the bag ends.

**Examples:**

```bash
# The Jackal's VIO bags (vio_test_2.bag, rtk_cam_imu.bag): infrared only, so camera:=infra1 (the default here)
roslaunch drip_preprocessing bag.launch bag:=$HOME/bags/vio_test_2.bag                                    # Depth Pro 2 s_stream16
roslaunch drip_preprocessing bag.launch bag:=$HOME/bags/vio_test_2.bag model_type:=s_single
roslaunch drip_preprocessing bag.launch bag:=$HOME/bags/vio_test_2.bag model:=uniDepth
roslaunch drip_preprocessing bag.launch bag:=$HOME/bags/vio_test_2.bag model:=depthAnything_v3

# A colour bag recorded from realsense.launch color:=true; colour recorded as JPEG
roslaunch drip_preprocessing bag.launch bag:=$HOME/bags/color_1.bag camera:=color
roslaunch drip_preprocessing bag.launch bag:=$HOME/bags/color_jpeg.bag camera:=color transport:=compressed

# Other topic names: give the image and its camera_info
roslaunch drip_preprocessing bag.launch bag:=$HOME/bags/other.bag image:=/front/color/image_raw camera_info:=/front/color/camera_info
```

**Arguments** (`bag.launch` passes all of them to `mono_depth.launch`):

| argument | default | |
|---|---|---|
| `bag` | (required) | absolute path of a ROS 1 bag |
| `model` | `depth_pro_2` | `depth_pro_2` · `uniDepth` · `depthAnything_v3` |
| `model_type` | per `model` | `s_stream16` · `s_stream4` · `s_single` / `v2_small` / `small` |
| `onnx` | `models/<model>/<model_type>.onnx` | another ONNX file from `export/export_onnx.py` |
| `camera` | `infra1` (bag), `color` (live) | the default topics (Input topics) |
| `image`, `camera_info`, `transport` | per `camera`; `raw` | the input |
| `rate`, `delay` | `1.0`, `10` | `rosbag play -r`; seconds before the bag plays, while the model loads |
| `rviz` | `true` (bag), `false` (live) | rviz with `rviz/view.rviz` |
| `scan` | `true` | `/mono_depth/points` and `/mono_depth/scan` |
| `config`, `scan_config` | `config/mono_depth.yaml`, `config/scan.yaml` | the settings |

**Infrared bags.** The node copies the greyscale image into three channels, but the models were trained on colour.
So `infra1` tests the pipeline and gives a first look at the depth, not the colour camera's accuracy.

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
roslaunch drip_preprocessing mono_depth.launch                 # [model:=...] [model_type:=...] [camera:=infra1] [rviz:=true]
```

The arguments are the same as on bags, without `bag`, `rate` and `delay`. The node works on the newest frame and
skips those that arrive while the model is busy. LET-VINS (`let_device: cuda`) shares the GPU when both run.

## Input topics

| `camera` | `image` (default) | `camera_info` (default) |
|---|---|---|
| `color` | `/camera/color/image_raw` | `/camera/color/camera_info` |
| `infra1` | `/camera/infra1/image_rect_raw` | `/camera/infra1/camera_info` |

- **`transport`:**
  - `raw` (the default) reads `<image>` as `sensor_msgs/Image`: rgb8, bgr8, rgba8, bgra8, or mono8, which is copied
    into three channels.
  - `compressed` reads `<image>/compressed` (JPEG or PNG).
- **`camera_info`** must belong to the same camera as `image`. The node reads it once: its K goes to models that use
  the camera, and its size must be the size the model was exported for (640x480).

## Outputs

| topic | |
|---|---|
| `/mono_depth/depth` | 32FC1, metres along the optical axis, the camera image's header (its optical frame); +inf beyond `max_depth` and for the sky |
| `/mono_depth/camera_info` | the camera's `camera_info` with that header (height less `crop_bottom`) |
| `/mono_depth/points` | PointCloud2 in the camera's optical frame (`depth_image_proc/point_cloud_xyz`) |
| `/mono_depth/scan` | LaserScan in `target_frame` (`base_link`) (`pointcloud_to_laserscan`) |

## The laser scan, in the TF tree

The cloud is transformed into `target_frame` (`base_link`) through TF, so the scan follows the robot's TF tree,
whatever the camera's mount and pitch. Points between `min_height` and `max_height` in that frame become the scan, so
the floor and anything above the robot are left out (`config/scan.yaml`):
- The defaults are 0.05 m to 1.0 m above `base_link`. On the Jackal, `base_link` is about 6.4 cm above the floor, so
  the floor sits about 11 cm below `min_height`.
- The angles are ±45°; the camera sees about ±40° (infrared) or ±28° (colour).

The camera must be connected to `base_link` in TF (`camera_link` under the robot's tree, as in the VIO bags).

The point cloud and the scan run as nodelets in one manager, so the cloud (307,200 points per frame) isn't
serialised between them.

## Relative models: the scale from the floor

`depthAnything_v3/small` gives depth up to an unknown scale. The node scales it to metres, frame by frame, from the
floor (`config/mono_depth.yaml`, `ground_*`):
1. The camera's pose in `ground_frame` (`base_link`, from TF) and the floor's height there (`ground_z`, -0.064 m on
   the Jackal) give the true depth of every pixel that sees the floor.
2. The scale is the median of true / model depth over the bottom rows of the image (`ground_rows`), for floor points
   0.5–6 m away (`ground_range`).
3. It is smoothed over frames (`ground_smoothing`).

This assumes a flat floor in front of the robot. Obstacles in the bottom rows are outvoted while they cover less than
half of the floor samples. A frame with too few floor samples keeps the previous scale. Metric models (Depth Pro 2,
UniDepth) don't use any of this.

## Resolution: nothing is resized in the node

Each ONNX file takes the camera's 640x480 image and returns depth at 640x480, so the depth lines up with the camera's
`camera_info` pixel for pixel. Any resizing the model needs happens inside the graph:
- Depth Pro 2 runs at 640x480.
- UniDepth runs at 644x490.
- DA3 runs at 504x378.

`crop_bottom` can cut rows at the bottom, with a model exported for the rows kept (`export.yaml` `height`).

## Settings

`config/mono_depth.yaml`, the node's parameters (every key required):

| key | values |
|---|---|
| `device` | `cuda` (ONNX Runtime's CUDA provider) · `cpu` |
| `crop_bottom` | rows cut at the bottom before the model (0); the model must be exported for the rows kept |
| `max_depth` | metres; farther (and the sky) → +inf |
| `log_period` | seconds between timing lines |
| `ground_frame`, `ground_z`, `ground_rows`, `ground_range`, `ground_min_samples`, `ground_smoothing` | the floor scale for relative models |

`config/scan.yaml` holds `pointcloud_to_laserscan`'s parameters: `target_frame`, `min_height`, `max_height`, the angles
and ranges.

## Export (on the export laptop only, not the Jackal)

The Jackal laptop only downloads the ONNX files. Export again only for a new file: another model, image size, window
or precision. The export runs on the export laptop, and you then upload the new file to the cloud storage.

`export/export_onnx.py` wraps each model to one ONNX contract:
- **Input `image`:** uint8 (1, H, W, 3) RGB.
- **Input `intrinsics`:** float32 (1, 3, 3), the camera's K, for models that use it.
- **Stream caches:** float32 inputs, returned as `<name>_out`.
- **Output `depth`:** float32 (1, H, W).
- **Metadata:** `mono_depth.*` (model, height, width, metric, window).

Each family has an adapter in `export/families/`: `depth_pro_2.py`, `unidepth.py`, `depth_anything_v3.py`. Each one
replicates the model's own preprocessing and output conversion inside the graph. A new model family is one more
adapter.

The export needs torch, with Python ≥ 3.11 and internet. It runs the PyTorch model on the GPU when torch sees one
(`device: auto` in `export.yaml`), in float32 with TF32 off. Install torch and torchvision together, from PyTorch's
CUDA index (`cu128` covers RTX 30xx to 50xx), or from `https://download.pytorch.org/whl/cpu` without an NVIDIA GPU:

```bash
cd ~/drip_preprocessing/export
python3 -m venv venv && venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
venv/bin/pip install -r requirements.txt
venv/bin/python export_onnx.py --config export.yaml        # source, export, verify
```

- **`source`** clones each model's repository at its pinned commit into `export/sources/`. These are Apple's
  ml-depth-pro-2, UniDepth and Depth-Anything-3.
- **`export`** writes `models/<family>/<type>.onnx` for each entry of `models` in `export.yaml`. It copies the
  family's licence and its notice (`export/notices/<family>.md`, as `README.md`) next to it. Weights come from Apple's
  server or Hugging Face. A file already there is kept unless `overwrite: true`. Then upload the `models/<family>/`
  folder to the cloud storage.
- **`verify`** compares ONNX Runtime (CPU) with the model's own PyTorch inference (float32, on the GPU) on 20
  consecutive frames of `verify.bag`:
  - Depth Pro 2: `infer` / `stream`.
  - UniDepth: `infer` with K, without its float16 autocast.
  - DA3: the same graph in PyTorch.

## Checks without ROS

```bash
xmllint --noout catkin_ws/src/drip_preprocessing/launch/*.launch catkin_ws/src/drip_preprocessing/package.xml
python3 -m py_compile setup_workspace.py export/export_onnx.py export/families/*.py
./setup_workspace.py --config setup.yaml --dry-run onnxruntime build model
```
