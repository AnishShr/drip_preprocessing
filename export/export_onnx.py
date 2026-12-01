#!/usr/bin/env python3
"""Depth Pro 2 (PyTorch) to ONNX, and the check of the ONNX files against PyTorch on real frames, as export.yaml says:

  source   a checkout of Apple's repository at the pinned commit (source.dir): the package and demo/export/stream.py
           (Apple's streaming step, which the stream variants wrap); export and verify import both from it
  export   one ONNX file per model and variant into out_dir (a file already there is kept unless overwrite): single (one frame per call) or a stream of window frames
           (Depth Pro 2's unbuffered mode, its caches as inputs and outputs)
  verify   ONNX Runtime (CPU) vs PyTorch (float32, on the export device) on consecutive frames of a ROS 1 bag

  venv/bin/python export_onnx.py --config export.yaml [--dry-run] [source|export|verify ...]   (no step: all, in order)

Runs on this laptop in export/venv (requirements.txt: torch, Depth Pro 2, onnx, onnxruntime, rosbags). The ONNX
files need only ONNX Runtime: the Jackal laptop's C++ node runs them.

The ONNX graph: input image, uint8 (1, H, W, 3) RGB, normalised inside; output inverse_depth, float32 (1, H, W);
depth [m] = fx / (W * inverse_depth). A stream also takes its caches, float32, zeros at the start, and returns them
updated as <name>_out, for the next frame. The metadata (depth_pro2.*) says which.
"""
import argparse
import os
import sys
import time

import numpy as np
import yaml

STEPS = ("source", "export", "verify")
MODELS = ("depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h")


def log(msg):
    print("\033[1;36m[export]\033[0m " + msg, flush=True)


def fail(msg):
    print("\033[1;31m[export] " + msg + "\033[0m", file=sys.stderr, flush=True)
    sys.exit(1)


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    keys = ("source", "models", "device", "height", "width", "opset", "out_dir", "overwrite", "variants", "verify")
    missing = [k for k in keys if k not in cfg]
    if missing:
        fail(f"{path}: missing keys {missing}")
    if not cfg["models"] or any(m not in MODELS for m in cfg["models"]):
        fail(f"{path}: models must list some of {', '.join(MODELS)}, got {cfg['models']}")
    if cfg["device"] not in ("auto", "cuda", "cpu"):
        fail(f"{path}: device must be auto, cuda or cpu, got {cfg['device']!r}")
    if not isinstance(cfg["overwrite"], bool):
        fail(f"{path}: overwrite must be true or false")
    for v in cfg["variants"]:
        if set(v) != {"name", "window"} or not (isinstance(v["window"], int) and v["window"] >= 1):
            fail(f"{path}: a variant needs name and window (an integer >= 1): {v}")
    vkeys = ("bag", "topic", "start", "frames", "tolerance")
    if any(k not in cfg["verify"] for k in vkeys):
        fail(f"{path}: verify needs {', '.join(vkeys)}")
    if set(cfg["source"]) != {"url", "commit", "dir"}:
        fail(f"{path}: source needs url, commit and dir")
    root = os.path.dirname(os.path.abspath(path))
    cfg["out_dir"] = os.path.normpath(os.path.join(root, cfg["out_dir"]))
    cfg["source"]["dir"] = os.path.normpath(os.path.join(root, cfg["source"]["dir"]))
    return cfg


def run(cmd, dry):
    import shlex
    import subprocess

    print("\033[2m+ " + " ".join(shlex.quote(c) for c in cmd) + "\033[0m", flush=True)
    if not dry and subprocess.run(cmd).returncode != 0:
        fail("failed: " + " ".join(cmd))


def source(cfg, dry):
    """Clone Apple's repository and check out the pinned commit."""
    import subprocess

    s = cfg["source"]
    if not os.path.isdir(os.path.join(s["dir"], ".git")):
        run(["git", "clone", "--quiet", s["url"], s["dir"]], dry)
    run(["git", "-C", s["dir"], "checkout", "--quiet", s["commit"]], dry)
    if not dry:
        head = subprocess.run(["git", "-C", s["dir"], "rev-parse", "HEAD"], stdout=subprocess.PIPE,
                              universal_newlines=True).stdout.strip()
        if head != s["commit"]:
            fail(f"{s['dir']} is at {head}, not {s['commit']}")
        log(f"{s['dir']} at {head[:7]}")


def use_source(cfg):
    """Import depth_pro_2 and demo.export.stream from the checkout (source step), before anything else."""
    d = cfg["source"]["dir"]
    if not os.path.isfile(os.path.join(d, "demo", "export", "stream.py")):
        fail(f"no checkout at {d}: run the source step first")
    if "depth_pro_2" in sys.modules:
        fail("depth_pro_2 was imported before use_source")
    sys.path[:0] = [os.path.join(d, "src"), d]


def onnx_path(cfg, variant):
    return os.path.join(cfg["out_dir"], f"{cfg['model']}_{cfg['height']}x{cfg['width']}_{variant['name']}.onnx")


# --------------------------------------------------------------------------------------------------------- models
_DEVICE = []


def torch_device(cfg):
    """The device the PyTorch model runs on: the GPU when device is auto and torch sees one, else the CPU.

    On the GPU, TF32 is switched off: the model runs in exact float32, like ONNX Runtime on the CPU in verify.
    """
    import torch

    if not _DEVICE:
        gpu = torch.cuda.is_available()
        if cfg["device"] == "cuda" and not gpu:
            fail(f"device: cuda, but torch {torch.__version__} sees no CUDA GPU (a CPU-only torch, or the driver)")
        device = "cuda" if cfg["device"] == "cuda" or (cfg["device"] == "auto" and gpu) else "cpu"
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            log(f"PyTorch on the GPU: {torch.cuda.get_device_name()} (torch {torch.__version__}, float32, TF32 off)")
        else:
            log(f"PyTorch on the CPU (torch {torch.__version__}"
                + (", no CUDA GPU seen)" if cfg["device"] == "auto" else ")"))
        _DEVICE.append(device)
    return _DEVICE[0]


def load_model(cfg):
    """Depth Pro 2 in float32 on torch_device, without the focal-length estimator (fx comes from camera_info)."""
    import dataclasses

    import torch
    from depth_pro_2 import PRESETS, create_model_and_transforms

    preset = dataclasses.replace(PRESETS[cfg["model"]], fov_checkpoint_uri=None)
    return create_model_and_transforms(preset, device=torch_device(cfg), precision=torch.float32)


def wrappers():
    """The two exported modules, defined here so that torch is imported only when needed."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from depth_pro_2.model import INPUT_MULTIPLE

    from demo.export.stream import EMPTY_SLOT_LOGIT, CausalStep, normalize

    def unit_rgb(image):
        """uint8 (1, H, W, 3) -> float (1, 3, H, W) in [0, 1]."""
        return image.permute(0, 3, 1, 2).to(torch.float32) / 255.0

    class SingleFrame(nn.Module):
        """One frame: DepthPro2.forward on the normalised, padded image."""

        def __init__(self, model, height, width):
            super().__init__()
            self.model, self.height, self.width = model, height, width
            self.pad = (0, -width % INPUT_MULTIPLE, 0, -height % INPUT_MULTIPLE)

        def forward(self, image):
            x = normalize(unit_rgb(image))
            if any(self.pad):
                x = F.pad(x, self.pad, mode="replicate")
            return self.model(x)[:, 0, : self.height, : self.width]

    class StreamStep(CausalStep):
        """Apple's CausalStep (demo/export/stream.py), its cache buffers turned into inputs and outputs."""

        def __init__(self, model, window, height, width):
            super().__init__(model, window, height, width)
            self.cache_shapes = {name: tuple(getattr(self, name).shape) for name in self.cache_names}
            for name in self.cache_names:  # not in the graph: they come in as inputs
                delattr(self, name)
            self._in, self._out = {}, {}

        def forward(self, image, *caches):
            self._in, self._out = dict(zip(self.cache_names, caches)), {}
            inverse_depth = super().forward(unit_rgb(image))
            return (inverse_depth, *(self._out[name] for name in self.cache_names))

        def _push(self, name, latest, dim=0):
            cache = self._in[name]
            size = latest.shape[dim]
            updated = torch.cat([cache.narrow(dim, size, cache.shape[dim] - size), latest], dim=dim)
            self._out[name] = updated
            return updated

        def _advance(self):
            filled_in = self._in["filled"]
            filled = self._push("filled", filled_in.new_ones((1, filled_in.shape[1])))[:, 0]
            empty_slots = ((1 - filled) * EMPTY_SLOT_LOGIT)[:, None].expand(-1, self.num_patches)
            prefix_rows = filled.new_zeros(self.model.encoder.num_prefix_tokens)
            mask = torch.cat([prefix_rows, empty_slots.flatten()])[None]
            return (filled / filled.sum()).view(-1, 1, 1), mask

    return SingleFrame, StreamStep


def build(cfg, variant, model):
    """The module to export, its example inputs and the input/output names."""
    import torch

    SingleFrame, StreamStep = wrappers()
    h, w = cfg["height"], cfg["width"]
    device = next(model.parameters()).device
    image = torch.zeros((1, h, w, 3), dtype=torch.uint8, device=device)
    if variant["window"] == 1:
        return SingleFrame(model, h, w).eval(), (image,), ["image"], ["inverse_depth"]
    step = StreamStep(model, variant["window"], h, w).eval()
    caches = tuple(torch.zeros(step.cache_shapes[n], device=device) for n in step.cache_names)
    return (step, (image, *caches), ["image", *step.cache_names],
            ["inverse_depth", *(n + "_out" for n in step.cache_names)])


# --------------------------------------------------------------------------------------------------------- export
def export(cfg, dry):
    """One model's variants; a file already there is kept unless overwrite is true."""
    if not dry and "depth_pro_2" not in sys.modules:
        use_source(cfg)
    if not dry:
        os.makedirs(cfg["out_dir"], exist_ok=True)
    model = None
    for variant in cfg["variants"]:
        path = onnx_path(cfg, variant)
        if os.path.isfile(path) and not cfg["overwrite"]:
            log(f"{cfg['model']} {variant['name']}: {path} is there, kept (overwrite: false)")
            continue
        log(f"{cfg['model']} {variant['name']} (window {variant['window']}) -> {path}")
        if dry:
            continue
        import torch

        if model is None:
            model = load_model(cfg)[0]
        module, args, inputs, outputs = build(cfg, variant, model)
        start = time.perf_counter()
        with torch.no_grad():
            program = torch.onnx.export(module, args, dynamo=True, opset_version=cfg["opset"],
                                        input_names=inputs, output_names=outputs)
        program.save(path, external_data=False)
        add_metadata(path, cfg, variant, inputs)
        log(f"  {os.path.getsize(path) / 2**20:.0f} MB in {time.perf_counter() - start:.0f} s; "
            f"{len(inputs)} inputs, {len(outputs)} outputs")


def add_metadata(path, cfg, variant, inputs):
    import onnx

    m = onnx.load(path)
    meta = {
        "depth_pro2.model": cfg["model"],
        "depth_pro2.height": str(cfg["height"]),
        "depth_pro2.width": str(cfg["width"]),
        "depth_pro2.window": str(variant["window"]),
        "depth_pro2.caches": ",".join(inputs[1:]),  # empty: single frame
        "depth_pro2.input": "image: uint8 (1, height, width, 3) RGB",
        "depth_pro2.output": "inverse_depth: float32 (1, height, width); depth [m] = fx / (width * inverse_depth)",
        "depth_pro2.source": "github.com/apple-aiml-research/ml-depth-pro-2 aa389cb",
        "depth_pro2.license": "Apple Machine Learning Research Model license (research only)",
    }
    del m.metadata_props[:]
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v)
    onnx.save(m, path)


# --------------------------------------------------------------------------------------------------------- verify
def bag_frames(cfg):
    """Consecutive RGB uint8 frames (H, W, 3) from the bag, from verify.start seconds on."""
    from pathlib import Path

    from rosbags.highlevel import AnyReader

    v = cfg["verify"]
    frames = []
    with AnyReader([Path(v["bag"])]) as reader:
        conns = [c for c in reader.connections if c.topic == v["topic"]]
        if not conns:
            fail(f"{v['bag']} has no {v['topic']}")
        start = reader.start_time + int(v["start"] * 1e9)
        for conn, _, raw in reader.messages(connections=conns, start=start):
            msg = reader.deserialize(raw, conn.msgtype)
            rows = np.asarray(msg.data, np.uint8).reshape(msg.height, msg.step)
            if msg.encoding == "mono8":
                image = np.repeat(rows[:, : msg.width, None], 3, axis=2)
            elif msg.encoding in ("rgb8", "bgr8"):
                image = rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
                image = image if msg.encoding == "rgb8" else image[..., ::-1]
            else:
                fail(f"{v['topic']}: encoding {msg.encoding}, not mono8, rgb8 or bgr8")
            frames.append(np.ascontiguousarray(image[: cfg["height"], : cfg["width"]]))
            if len(frames) == v["frames"]:
                break
    if frames[0].shape[:2] != (cfg["height"], cfg["width"]):
        fail(f"frames are {frames[0].shape[1]}x{frames[0].shape[0]}, the export {cfg['width']}x{cfg['height']}")
    return frames


def relative_error(ref, got):
    """The 99th percentile and the maximum of |got - ref| / ref where ref is above 1e-3 of its maximum."""
    keep = ref > 1e-3 * ref.max()
    err = np.abs(got[keep] - ref[keep]) / ref[keep]
    return float(np.percentile(err, 99)), float(err.max())


def verify(cfg, dry):
    v = cfg["verify"]
    log(f"{cfg['model']}: {v['frames']} frames of {v['topic']} from {v['start']} s in {v['bag']}")
    for variant in cfg["variants"]:
        log(f"  {onnx_path(cfg, variant)}")
    if dry:
        return
    if "depth_pro_2" not in sys.modules:
        use_source(cfg)
    import onnxruntime as ort
    import torch

    frames = bag_frames(cfg)
    model, transform = load_model(cfg)
    worst = 0.0
    for variant in cfg["variants"]:
        path = onnx_path(cfg, variant)
        if not os.path.isfile(path):
            fail(f"{path} is missing: run export first")
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        names = [i.name for i in sess.get_inputs()]
        caches = {i.name: np.zeros(i.shape, np.float32) for i in sess.get_inputs() if i.name != "image"}
        stream = model.stream(window=variant["window"], mode="unbuffered") if variant["window"] > 1 else None
        p99s, t_pt, t_ort = [], 0.0, 0.0
        for frame in frames:
            start = time.perf_counter()
            with torch.no_grad():
                x = transform(frame)
                pred = stream.step(x)[0] if stream is not None else model.infer(x)
            ref = pred["inverse_depth"].cpu().numpy()
            t_pt += time.perf_counter() - start
            start = time.perf_counter()
            outs = sess.run(None, {"image": frame[None], **caches})
            t_ort += time.perf_counter() - start
            got = outs[0][0]
            for name, value in zip([o.name for o in sess.get_outputs()][1:], outs[1:]):
                caches[name[: -len("_out")]] = value
            p99, mx = relative_error(ref, got)
            p99s.append(p99)
            worst = max(worst, p99)
        n = len(frames)
        log(f"{cfg['model']} {variant['name']}: relative difference p99 per frame max {max(p99s):.2e} (last {p99s[-1]:.2e}); "
            f"PyTorch ({torch_device(cfg)}) {1e3 * t_pt / n:.0f} ms/frame, ONNX Runtime (cpu) {1e3 * t_ort / n:.0f} ms/frame; "
            f"inputs {len(names)}")
    if worst > v["tolerance"]:
        fail(f"{cfg['model']}: the ONNX files differ from PyTorch by up to {worst:.2e} (tolerance {v['tolerance']:.0e})")
    log(f"{cfg['model']}: all variants within {v['tolerance']:.0e} of PyTorch")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--config", required=True, help="export.yaml")
    ap.add_argument("--dry-run", action="store_true", help="print what it would do, change nothing")
    ap.add_argument("steps", nargs="*", metavar="STEP", help="source, export, verify (none: all, in order)")
    a = ap.parse_args()
    for step in a.steps:
        if step not in STEPS:
            ap.error(f"unknown step {step}: {', '.join(STEPS)}")
    cfg = load_config(a.config)
    for step in [s for s in STEPS if s in (a.steps or STEPS)]:
        log("--- " + step)
        if step == "source":
            source(cfg, a.dry_run)
            continue
        for name in cfg["models"]:  # export and verify: each model in turn
            {"export": export, "verify": verify}[step](dict(cfg, model=name), a.dry_run)


if __name__ == "__main__":
    main()
