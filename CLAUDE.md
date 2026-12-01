# CLAUDE.md

Camera preprocessing for DRIP on a Clearpath Jackal. The chain is: RealSense D435i raw colour → Depth Pro 2 (Apple,
`depthpro2-b`) metric depth → `depthimage_to_laserscan` LaserScan. User-facing docs: `README.md`.

## Platform: native only, the Jackal laptop

- Ubuntu 20.04, ROS Noetic, NVIDIA RTX 3080 with the CUDA 12.4 driver.
- The Jackal PC runs the roscore and the RealSense driver (`realsense.launch color:=true` from
  vins_visual_inertial_odometry).
- Docs and code describe native builds on this platform only: no containers, no other ROS distributions or machines.

## Two Pythons

- **System Python 3.8 (Noetic):** catkin, `setup_workspace.py` and the ROS tools. Keep it 3.8-compatible.
- **`venv/` (Python 3.11, uv, not in git):** `depth_pro2_node.py`, because Depth Pro 2 needs Python ≥ 3.11 and
  torch ≥ 2.7.
  - roslaunch runs the node with `launch-prefix` = `venv/bin/python`.
  - It imports Noetic's pure-Python `rospy`, `genpy` and `sensor_msgs` from PYTHONPATH.
  - Never import compiled ROS Python modules there (`cv_bridge`, `tf2_py`, `tf`): they are built for 3.8.
  - Images are converted with numpy and Pillow.
  - The venv's packages are in `requirements.txt`, with Depth Pro 2 pinned at a commit. torch comes from
    `setup.yaml venv.torch_index`.

## Layout

- `catkin_ws/src/depth_pro2_ros/`: the package, Python only.
  - `launch/depth_pro2.launch` is live; `camera:=color|infra1` picks `config/depth_pro2_<camera>.yaml` and the
    scan's frame `camera_<camera>_frame`.
  - `launch/bag.launch` plays a ROS 1 bag with its clock on the machine's own roscore (it refuses otherwise), with
    `rviz/view.rviz`. Its `camera` defaults to `infra1`: the Jackal's VIO bags, `vio_test_2.bag` and
    `rtk_cam_imu.bag`, have infra1/infra2 mono8 640x480 and no colour.
  - The node takes rgb8, bgr8 and rgba8; mono8 is copied into three channels.
- `setup.yaml` + `setup_workspace.py`: `check | venv | weights | build`, `--dry-run`.

## Conventions

- **Settings live in YAML** (`config/*.yaml`, `setup.yaml`), every key required, no defaults in code. Scripts take
  `--config` and have `--dry-run`. Things are run with launch files and launch args, not shell scripts.
- **Calibration is static:** factory `camera_info`, read once at the start.
- **Nothing is resized.** Depth Pro 2 runs at the input's resolution: it pads to a multiple of 32 internally and cuts
  the output back. `crop_bottom` only cuts rows; K stays.
- **Output:** depth is 32FC1 metres along the optical axis, +inf beyond `max_depth`. The node republishes
  `camera_info` with the depth image's header and height.
- **Changing behaviour** means updating `README.md` in the same change.

## Working with the user

- Don't launch roscore, bags, nodes or long installs yourself: give the commands; the user runs them on the Jackal
  laptop and reports back. Read-only checks (xmllint, `python3 -m py_compile`, `--dry-run`) are fine.
- No synthetic data or throwaway test runs: analyse the real bags the user provides.
- Commit or push only when asked.

## Checks without ROS

```bash
xmllint --noout catkin_ws/src/depth_pro2_ros/launch/*.launch catkin_ws/src/depth_pro2_ros/package.xml
python3 -m py_compile setup_workspace.py catkin_ws/src/depth_pro2_ros/scripts/depth_pro2_node.py
./setup_workspace.py --config setup.yaml --dry-run venv weights build
```
