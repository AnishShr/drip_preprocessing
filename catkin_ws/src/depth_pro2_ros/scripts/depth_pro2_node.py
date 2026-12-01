#!/usr/bin/env python
"""Depth Pro 2 (Apple, 2026) on a ROS 1 colour image topic: metric depth for each frame it processes.

Publishes, under the node's name (depth_pro2):
  ~depth        sensor_msgs/Image 32FC1: metres along the optical axis (z), with the input image's header; the input's
                size less crop_bottom rows; farther than max_depth (and the sky) is +inf
  ~camera_info  the input's camera_info with the depth image's header and height (K unchanged: the rows are cut at
                the bottom), for depthimage_to_laserscan and depth_image_proc

Depth Pro 2 runs at the input's own resolution (it pads to a multiple of 32 inside and cuts the output back), so the
depth image is pixel-aligned with the camera; crop_bottom only removes rows (speed), it never resizes.

Depth Pro 2 needs Python >= 3.11 and torch >= 2.7, but ROS Noetic's Python is 3.8. So this script runs in a Python
3.11 virtual environment and imports Noetic's own rospy and message modules, which are pure Python, from the sourced
ROS environment (PYTHONPATH). It imports nothing compiled from ROS (no cv_bridge, no tf2_py).

  roslaunch depth_pro2_ros depth_pro2.launch [camera:=color|infra1]                (the node, with the venv's Python)
  roslaunch depth_pro2_ros bag.launch bag:=<bag> [camera:=infra1|color]            (on a recorded bag)
  <venv>/bin/python depth_pro2_node.py --config config/depth_pro2_color.yaml --dry-run  (the settings; no model, no ROS)
  <venv>/bin/python depth_pro2_node.py --config config/depth_pro2_color.yaml --fetch    (download + load the model; no ROS)

It processes the newest frame and skips any that arrive while the model is busy (counted in the log).
"""

import argparse
import copy
import dataclasses
import io
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml

CHOICES = {
    "model": ("depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h"),
    "device": ("cuda", "cpu"),
    "precision": ("bf16", "fp16", "fp32"),
    "mode": ("unbuffered", "single"),
    "focal": ("camera_info", "estimate"),
    "transport": ("raw", "compressed"),
}
KEYS = ("model", "device", "precision", "mode", "window", "focal", "image_topic", "transport", "camera_info_topic",
        "crop_bottom", "max_depth", "log_period")


def load_config(path):
    """The settings: every key in KEYS, nothing else, values checked."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    missing = [k for k in KEYS if k not in cfg]
    unknown = [k for k in cfg if k not in KEYS]
    if missing or unknown:
        sys.exit(f"{path}: missing keys {missing}, unknown keys {unknown}")
    for key, allowed in CHOICES.items():
        if cfg[key] not in allowed:
            sys.exit(f"{path}: {key} is {cfg[key]!r}, not one of {', '.join(allowed)}")
    if not (isinstance(cfg["window"], int) and cfg["window"] >= 1):
        sys.exit(f"{path}: window must be an integer >= 1, got {cfg['window']!r}")
    if not (isinstance(cfg["crop_bottom"], int) and cfg["crop_bottom"] >= 0):
        sys.exit(f"{path}: crop_bottom must be an integer >= 0 (rows), got {cfg['crop_bottom']!r}")
    for key in ("max_depth", "log_period"):
        if not (isinstance(cfg[key], (int, float)) and cfg[key] > 0):
            sys.exit(f"{path}: {key} must be a number > 0, got {cfg[key]!r}")
    return cfg


def model_config(cfg):
    """Depth Pro 2's preset; without the focal-length estimator when fx comes from camera_info."""
    from depth_pro_2 import PRESETS

    preset = PRESETS[cfg["model"]]
    if cfg["focal"] == "camera_info":  # not downloaded, not on the GPU
        preset = dataclasses.replace(preset, fov_checkpoint_uri=None)
    return preset


def create_model(cfg):
    """The model in eval mode on cfg's device, and its transform (RGB uint8 (H, W, 3) -> normalised tensor)."""
    import torch
    from depth_pro_2 import create_model_and_transforms

    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        sys.exit(f"device cuda: torch {torch.__version__} sees no CUDA GPU (check nvidia-smi and the torch wheel's CUDA)")
    precision = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg["precision"]]
    return create_model_and_transforms(model_config(cfg), device=cfg["device"], precision=precision)


def dry_run(cfg):
    """Print what the node would load, read and publish."""
    import torch

    preset = model_config(cfg)
    image_topic = cfg["image_topic"] + ("/compressed" if cfg["transport"] == "compressed" else "")
    print(f"model       {cfg['model']} on {cfg['device']}, {cfg['precision']}, mode {cfg['mode']}"
          + (f", window {cfg['window']}" if cfg["mode"] == "unbuffered" else ""))
    print(f"weights     {preset.checkpoint_uri}")
    print("focal       " + ("fx from " + cfg["camera_info_topic"] + " (no FOV estimator)" if cfg["focal"] == "camera_info"
                             else "Depth Pro 2's estimate: " + str(preset.fov_checkpoint_uri)))
    print(f"downloads   {Path(torch.hub.get_dir()) / 'checkpoints'} (on the first run, or with --fetch)")
    print(f"subscribes  {image_topic} ({cfg['transport']}), {cfg['camera_info_topic']} (once, at the start)")
    print("input       the image at its own resolution" + (f", less {cfg['crop_bottom']} rows at the bottom"
                                                              if cfg["crop_bottom"] else ", uncropped"))
    print(f"publishes   ~depth (32FC1 m, +inf beyond {cfg['max_depth']} m), ~camera_info")
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "none"
    print(f"torch       {torch.__version__}, CUDA GPU: {gpu}")


def fetch(cfg):
    """Download the weights (if not cached) and load the model, then report it."""
    import torch

    start = time.perf_counter()
    model, _ = create_model(cfg)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{cfg['model']}: {params:.1f} M parameters, loaded on {cfg['device']} in {time.perf_counter() - start:.1f} s")
    if cfg["device"] == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"{torch.cuda.get_device_name()}: {torch.cuda.memory_allocated() / 2**30:.2f} GiB of {total:.1f} GiB used")


class Latest:
    """The newest message of a subscription; one not taken before the next arrives is dropped (counted)."""

    def __init__(self):
        self._cond = threading.Condition()
        self._msg = None
        self.dropped = 0

    def put(self, msg):
        with self._cond:
            if self._msg is not None:
                self.dropped += 1
            self._msg = msg
            self._cond.notify()

    def take(self, timeout):
        with self._cond:
            if self._msg is None:
                self._cond.wait(timeout)
            msg, self._msg = self._msg, None
            return msg


def decode_raw(msg):
    """sensor_msgs/Image (rgb8, bgr8, rgba8, bgra8, mono8) -> RGB uint8 (H, W, 3).

    mono8 (the RealSense infrared cameras) is copied into all three channels: Depth Pro 2 takes RGB.
    """
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}
    if msg.encoding not in channels:
        raise ValueError(f"image encoding {msg.encoding!r}, expected one of {', '.join(channels)}")
    c = channels[msg.encoding]
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    image = rows[:, : msg.width * c].reshape(msg.height, msg.width, c)
    if c == 1:
        return np.repeat(image, 3, axis=2)
    image = image[..., :3]
    return image if msg.encoding.startswith("rgb") else image[..., ::-1]


def decode_compressed(msg):
    """sensor_msgs/CompressedImage (JPEG or PNG, image_transport's compressed) -> RGB uint8 (H, W, 3)."""
    from PIL import Image as PILImage

    return np.asarray(PILImage.open(io.BytesIO(msg.data)).convert("RGB"))


def depth_message(image_type, header, depth):
    """A 32FC1 sensor_msgs/Image (metres) with the input's header."""
    msg = image_type()
    msg.header = header
    msg.height, msg.width = depth.shape
    msg.encoding = "32FC1"
    msg.is_bigendian = int(sys.byteorder == "big")
    msg.step = msg.width * 4
    msg.data = np.ascontiguousarray(depth, dtype=np.float32).tobytes()
    return msg


def run(cfg):
    """The ROS node: newest frame in, depth + camera_info out, until shutdown."""
    import rospy
    import torch
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image

    rospy.init_node("depth_pro2")
    rospy.loginfo("depth_pro2: loading %s on %s (%s)", cfg["model"], cfg["device"], cfg["precision"])
    model, transform = create_model(cfg)

    rospy.loginfo("depth_pro2: waiting for %s", cfg["camera_info_topic"])
    info = rospy.wait_for_message(cfg["camera_info_topic"], CameraInfo)  # static calibration: read once
    f_px = info.K[0] if cfg["focal"] == "camera_info" else None
    height = info.height - cfg["crop_bottom"]  # rows kept, from the top: cx, cy, fx, fy stay as they are
    if height < 1:
        rospy.logfatal("depth_pro2: crop_bottom %d >= the image height %d", cfg["crop_bottom"], info.height)
        return
    if height % 32:
        rospy.logwarn("depth_pro2: %d rows kept: Depth Pro 2 pads them to %d (multiple of 32) with copies of the "
                      "last row; a crop that keeps a multiple of 32 avoids that", height, height + (-height % 32))
    info_out = copy.deepcopy(info)
    info_out.height = height

    pub_depth = rospy.Publisher("~depth", Image, queue_size=1)
    pub_info = rospy.Publisher("~camera_info", CameraInfo, queue_size=1)
    latest = Latest()
    if cfg["transport"] == "compressed":
        topic, msg_type, decode = cfg["image_topic"] + "/compressed", CompressedImage, decode_compressed
    else:
        topic, msg_type, decode = cfg["image_topic"], Image, decode_raw
    rospy.Subscriber(topic, msg_type, latest.put, queue_size=1, buff_size=2**24, tcp_nodelay=True)
    rospy.loginfo("depth_pro2: %s -> %s, fx %s", topic, rospy.resolve_name("~depth"),
                  f"{f_px:.1f} px (camera_info)" if f_px is not None else "estimated")

    # One stream for the run: every frame has camera_info's size, checked below
    stream = model.stream(window=cfg["window"], f_px=f_px, mode="unbuffered") if cfg["mode"] == "unbuffered" else None
    times, last_log = [], time.monotonic()
    while not rospy.is_shutdown():
        msg = latest.take(timeout=0.5)
        if msg is None:
            continue
        rgb = decode(msg)
        if rgb.shape[:2] != (info.height, info.width):
            rospy.signal_shutdown(f"image {rgb.shape[1]}x{rgb.shape[0]} but camera_info "
                                  f"{info.width}x{info.height}: not the same camera stream")
            break

        start = time.perf_counter()
        x = transform(rgb[:height])
        pred = stream.step(x)[0] if stream is not None else model.infer(x, f_px=f_px)
        depth = pred["depth"].float().cpu().numpy()
        times.append(time.perf_counter() - start)
        depth[depth > cfg["max_depth"]] = np.inf

        pub_depth.publish(depth_message(Image, msg.header, depth))
        info_out.header = msg.header
        pub_info.publish(info_out)

        now = time.monotonic()
        if now - last_log >= cfg["log_period"]:
            gpu = (f", GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
                   if cfg["device"] == "cuda" else "")
            rospy.loginfo("depth_pro2: %s %dx%d: %.0f ms/frame, %.1f Hz out, %d frames skipped%s",
                          cfg["model"], info_out.width, height, 1e3 * np.mean(times), len(times) / (now - last_log),
                          latest.dropped, gpu)
            times, last_log, latest.dropped = [], now, 0


def main():
    argv = [a for a in sys.argv[1:] if ":=" not in a]  # roslaunch appends __name:= and __log:=
    parser = argparse.ArgumentParser(description="Depth Pro 2 on a ROS 1 colour image topic")
    parser.add_argument("--config", required=True, help="settings YAML (config/depth_pro2_color.yaml, depth_pro2_infra1.yaml)")
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--dry-run", action="store_true", help="print the settings, weights and topics; no model, no ROS")
    only.add_argument("--fetch", action="store_true", help="download the weights and load the model, then exit; no ROS")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.dry_run:
        dry_run(cfg)
    elif args.fetch:
        fetch(cfg)
    else:
        run(cfg)


if __name__ == "__main__":
    main()
