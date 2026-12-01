# drip_preprocessing

Camera preprocessing for DRIP on the Clearpath Jackal, from one monocular camera. The chain is:

1. The RealSense D435i's raw colour image goes into
   [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) (Apple, November 2026, `depthpro2-b`).
2. Depth Pro 2 gives a metric depth image (`/depth_pro2/depth`).
3. `depthimage_to_laserscan` turns that into a LaserScan (`/depth_pro2/scan`).

## Platform: the Jackal laptop

- Ubuntu 20.04 and ROS Noetic, native (no containers).
- NVIDIA RTX 3080 with the CUDA 12.4 driver.
- The Jackal PC runs the roscore and the RealSense driver; the laptop runs this repository.

**Two Pythons.** Depth Pro 2 needs Python ≥ 3.11 and torch ≥ 2.7, but Noetic's Python is 3.8.
- The node runs in a Python 3.11 venv at `venv/`, made with uv, and roslaunch starts it with that interpreter
  (`launch-prefix`).
- It imports Noetic's own `rospy` and `sensor_msgs` from the sourced ROS environment. Both are pure Python and run on
  3.11 (checked: no API that 3.9–3.11 removed).
- It does not use `cv_bridge`, which is compiled for 3.8; it converts images with numpy and Pillow instead.
- Everything else (catkin, `depthimage_to_laserscan`, `setup_workspace.py`) is plain Noetic.

The Depth Pro 2 weights are under Apple's research-only model licence (non-commercial research).

## Layout

- `catkin_ws/src/depth_pro2_ros/` is the ROS package:
  - `scripts/depth_pro2_node.py`
  - `launch/depth_pro2.launch` (live) and `launch/bag.launch` (a recorded bag)
  - `config/depth_pro2_color.yaml`, `config/depth_pro2_infra1.yaml` and `config/depthimage_to_laserscan.yaml`
  - `rviz/view.rviz`
- `setup.yaml` + `setup_workspace.py`: `check | venv | weights | build`, `--dry-run`.
- `requirements.txt` is the venv's packages. Depth Pro 2 is pinned at commit `aa389cb`.
- `venv/` and the catkin `build/` and `devel/` folders are not in git.

## Install (once, on the Jackal laptop)

```bash
git clone git@github.com:AnishShr/drip_preprocessing.git ~/drip_preprocessing && cd ~/drip_preprocessing
./setup_workspace.py --config setup.yaml check        # Ubuntu 20.04, Noetic, apt packages, uv, NVIDIA driver
sudo apt install <what check lists>
curl -LsSf https://astral.sh/uv/install.sh | sh       # if check says no uv; then open a new terminal
./setup_workspace.py --config setup.yaml venv weights build
```

The steps:

- **`venv`** makes `venv/` with uv's Python 3.11. It installs torch from the CUDA 12.6 index, then
  `requirements.txt`, and prints torch's version and the GPU it sees. If that line says `CUDA GPU: none`, update the
  NVIDIA driver or set `venv.torch_index` to the cu118 index (see `setup.yaml`).
- **`weights`** downloads the configured model into `~/.cache/torch/hub/checkpoints` and loads it on the GPU. Do it
  while the laptop has internet. Sizes: S 97 MB, B 386 MB, L 1.3 GB, H+ 3.5 GB. With `focal: camera_info`, the
  focal-length estimator isn't downloaded at all.
- **`build`** runs catkin build. The package is Python only, so there is nothing to compile.

`--dry-run` prints the commands without running them.

## Run

```bash
# Jackal PC: the camera with colour (realsense.launch from vins_visual_inertial_odometry; infra and IMU stay on)
roslaunch ~/realsense.launch color:=true

# Jackal laptop. Raw colour at 640x480 @ 30 is about 220 Mbit/s: Ethernet, not Wi-Fi.
source ~/drip_preprocessing/catkin_ws/devel/setup.bash
export ROS_MASTER_URI=http://<jackal>:11311 ROS_IP=<laptop ip>
roslaunch depth_pro2_ros depth_pro2.launch          # [camera:=color|infra1] [scan:=false] [cloud:=true] [config:=<yaml>]
rviz   # Image /depth_pro2/depth; LaserScan /depth_pro2/scan (fixed frame camera_color_frame or base_link)
```

`camera` selects `config/depth_pro2_<camera>.yaml` and the scan's frame, `camera_<camera>_frame`. The default is
`color`; `infra1` is the left infrared camera (mono8).

| topic | |
|---|---|
| `/depth_pro2/depth` | 32FC1, metres along the optical axis, the camera image's header; +inf beyond `max_depth` and for the sky |
| `/depth_pro2/camera_info` | the camera's `camera_info` with that header (height less `crop_bottom`) |
| `/depth_pro2/scan` | LaserScan in `camera_<camera>_frame`, `scan:=true` (the default) |
| `/depth_pro2/points` | PointCloud2 in the camera's optical frame, `cloud:=true` |

**Timing log.** Every 5 s the node logs the time per frame, the output rate, the frames skipped and the peak GPU
memory. It works on the newest frame and skips those that arrive while the model is busy. LET-VINS
(`let_device: cuda`) shares the GPU when both run.

## On a recorded bag

`bag.launch` plays a ROS 1 bag with its clock (`use_sim_time`) on this machine's own roscore. It stops if
`ROS_MASTER_URI` is the Jackal's, because the bag's `/tf`, `/clock` and odometry must never reach the robot. It runs
the same node and scan as live, and rviz (`rviz/view.rviz`, fixed frame `base_link`) shows the camera image, the depth
(black 0 m to white 10 m), the scan and the TF.

```bash
source ~/drip_preprocessing/catkin_ws/devel/setup.bash
export ROS_MASTER_URI=http://localhost:11311 ROS_IP=127.0.0.1    # roslaunch starts a roscore here if none runs
roslaunch depth_pro2_ros bag.launch bag:=$HOME/bags/vio_test_2.bag      # absolute path; [camera:=color] [rate:=0.5] [rviz:=false]
```

- **`camera`** defaults to `infra1` here. The Jackal's VIO bags (`vio_test_2.bag`, `rtk_cam_imu.bag`) have only the
  infrared images, `/camera/infra1/image_rect_raw` (mono8 640x480 @ 30, fx 386.9). A colour bag takes `camera:=color`.
- **Rate.** At `rate:=1` the node skips frames as it would live, so its log gives the live ms/frame and output rate.
- **Start delay.** The bag starts after `delay` (10 s) so the model can load first, and its end ends the launch.
- **Infrared input.** The node copies the greyscale image into three channels, but Depth Pro 2 was trained on colour.
  So `infra1` tests the pipeline and gives a first look at the depth, not the colour camera's accuracy. The infrared
  camera is global shutter with a wider view (79° vs about 55°), and the projector's dots are in the image when it is
  on (it was off in the VIO bags).

To record a colour bag on the Jackal (with `realsense.launch color:=true` running):
`rosbag record -O <name>.bag /camera/color/image_raw /camera/color/camera_info /tf /tf_static /odometry/filtered`.

## Resolution: nothing is resized

Depth Pro 2 runs at the input's own resolution. It pads the image to a multiple of 32 internally and cuts the output
back, so the depth image has the colour image's size and lines up with its `camera_info`. 640x480 is already a
multiple of 32.

The focal length comes from `camera_info` (fx, in pixels of the image the model sees). `crop_bottom` can cut rows at
the bottom, for speed only. The depth image and its `camera_info` are then shorter, with the same K. The floor is one
of the model's metric-scale cues, so cropping is off (0) by default.

## The laser scan

`depthimage_to_laserscan` reads a band of `scan_height` rows centred on `cy`, which is the horizon when the camera is
level. For each column it keeps the nearest range. The floor rows at the bottom never enter it.

It does not remove the floor, so with a tall band or a camera pitched down, the floor appears as a ring of obstacles.
`config/depthimage_to_laserscan.yaml` has the geometry for checking this. Look at the scan in rviz on a clear floor.

Two limits:
- The band must fit in the image: `scan_height / 2 <= rows - cy`.
- `range_max` can be at most 10 m.

## Settings

`config/depth_pro2_color.yaml` and `config/depth_pro2_infra1.yaml` (the same keys, every key required):

| key | values |
|---|---|
| `model` | `depthpro2-s` · `-b` · `-l` · `-h` (H+) |
| `device`, `precision` | `cuda` / `cpu`; `bf16` (as trained) / `fp16` / `fp32` |
| `mode` | `unbuffered`: each frame also attends the `window - 1` before it (temporally consistent, no delay) · `single`: each frame alone |
| `window` | frames attended in `unbuffered` (16) |
| `focal` | `camera_info`: fx from the factory calibration · `estimate`: Depth Pro 2's focal-length estimator |
| `image_topic`, `transport`, `camera_info_topic` | `/camera/color/image_raw` or `/camera/infra1/image_rect_raw`; `raw` (rgb8 / mono8, no JPEG loss) / `compressed` (JPEG) |
| `crop_bottom` | rows cut at the bottom before the model (0: the whole frame); keep a multiple of 32 rows |
| `max_depth` | metres; farther (and the sky) → +inf |
| `log_period` | seconds between timing lines |

`config/depthimage_to_laserscan.yaml` holds `scan_height`, `scan_time`, `range_min` and `range_max`. The launch sets
`output_frame_id` from `camera`.

## Checks without ROS

```bash
xmllint --noout catkin_ws/src/depth_pro2_ros/launch/*.launch catkin_ws/src/depth_pro2_ros/package.xml
python3 -m py_compile setup_workspace.py catkin_ws/src/depth_pro2_ros/scripts/depth_pro2_node.py
./setup_workspace.py --config setup.yaml --dry-run venv weights build
venv/bin/python catkin_ws/src/depth_pro2_ros/scripts/depth_pro2_node.py \
    --config catkin_ws/src/depth_pro2_ros/config/depth_pro2_infra1.yaml --dry-run
```

For recorded videos and image folders, Depth Pro 2's own CLI is an alternative. It also has a buffered mode, in which
each frame also sees the frames after it:
`venv/bin/depth-pro-2 predict -i <video or folder> -o <dir> -m depthpro2-b --save-npz`.
