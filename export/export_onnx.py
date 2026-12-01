#!/usr/bin/env python3
"""Monocular depth models (PyTorch) to ONNX for drip_preprocessing's mono_depth_node, and the check of the ONNX files
against PyTorch on real frames, as export.yaml says:

  source   clones each family's repository at its pinned commit (sources.<family>.dir); export and verify import
           the families' code from these checkouts
  export   one ONNX file per entry of models: <out_dir>/<family>/<type>.onnx, plus the family's licence file and
           its notice (notices/<family>.md as README.md); a file already there is kept unless overwrite. Upload the
           <out_dir>/<family>/ folders to the cloud storage (README: Models)
  verify   ONNX Runtime (CPU) vs PyTorch (float32, on the export device) on consecutive frames of a ROS 1 bag

  venv/bin/python export_onnx.py --config export.yaml [--dry-run] [source|export|verify ...]   (no step: all, in order)

The ONNX contract (every family; families/*.py wrap each model to it):
  input   image        uint8 (1, H, W, 3) RGB; normalisation and any resizing are inside the graph
  input   intrinsics   float32 (1, 3, 3), the camera matrix K of image (only models that use the camera)
  inputs  <caches>     float32, a stream's state: zeros at the start, then the previous frame's <cache>_out
  output  depth        float32 (1, H, W): metres along the optical axis (mono_depth.metric = 1), or relative depth,
                       proportional to it (mono_depth.metric = 0; the node scales it from the floor)
Metadata mono_depth.*: model, height, width, metric, window, caches, source, license.
"""
import argparse
import importlib
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

STEPS = ("source", "export", "verify")
FAMILIES = {"depth_pro_2": "families.depth_pro_2", "uniDepth": "families.unidepth",
            "depthAnything_v3": "families.depth_anything_v3"}


def log(msg):
    print("\033[1;36m[export]\033[0m " + msg, flush=True)


def fail(msg):
    print("\033[1;31m[export] " + msg + "\033[0m", file=sys.stderr, flush=True)
    sys.exit(1)


def family(name):
    return importlib.import_module(FAMILIES[name])


# --------------------------------------------------------------------------------------------------------- config
def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    keys = ("height", "width", "opset", "device", "out_dir", "notices", "overwrite", "sources", "models", "verify")
    missing = [k for k in keys if k not in cfg]
    if missing:
        fail(f"{path}: missing keys {missing}")
    if cfg["device"] not in ("auto", "cuda", "cpu"):
        fail(f"{path}: device must be auto, cuda or cpu, got {cfg['device']!r}")
    if not isinstance(cfg["overwrite"], bool):
        fail(f"{path}: overwrite must be true or false")
    root = os.path.dirname(os.path.abspath(path))
    for name, s in cfg["sources"].items():
        if name not in FAMILIES or set(s) != {"url", "commit", "dir"}:
            fail(f"{path}: sources.{name}: a family of {', '.join(FAMILIES)} with url, commit and dir")
        s["dir"] = os.path.normpath(os.path.join(root, s["dir"]))
    for entry in cfg["models"]:
        name = entry.get("family")
        if name not in cfg["sources"]:
            fail(f"{path}: models entry {entry}: family must be one of the sources ({', '.join(cfg['sources'])})")
        want = {"family", "type", *family_keys(name)}
        if set(entry) != want:
            fail(f"{path}: models entry {entry}: needs exactly {', '.join(sorted(want))}")
    vkeys = ("bag", "image_topic", "camera_info_topic", "start", "frames", "tolerance")
    if any(k not in cfg["verify"] for k in vkeys):
        fail(f"{path}: verify needs {', '.join(vkeys)}")
    cfg["out_dir"] = os.path.normpath(os.path.join(root, cfg["out_dir"]))
    cfg["notices"] = os.path.normpath(os.path.join(root, cfg["notices"]))
    for name in {e["family"] for e in cfg["models"]}:
        if not os.path.isfile(os.path.join(cfg["notices"], name + ".md")):
            fail(f"{path}: no notice {cfg['notices']}/{name}.md (copied as README.md next to the family's files)")
    return cfg


def family_keys(name):
    """A family's entry keys, read without importing its model code."""
    import ast

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), *FAMILIES[name].split(".")) + ".py"
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "ENTRY_KEYS":
            return ast.literal_eval(node.value)
    fail(f"{path}: no ENTRY_KEYS")


def onnx_path(cfg, entry):
    return os.path.join(cfg["out_dir"], entry["family"], entry["type"] + ".onnx")


# --------------------------------------------------------------------------------------------------------- source
def run(cmd, dry):
    import shlex

    print("\033[2m+ " + " ".join(shlex.quote(c) for c in cmd) + "\033[0m", flush=True)
    if not dry and subprocess.run(cmd).returncode != 0:
        fail("failed: " + " ".join(cmd))


def source(cfg, dry):
    for name, s in cfg["sources"].items():
        if not os.path.isdir(os.path.join(s["dir"], ".git")):
            run(["git", "clone", "--quiet", s["url"], s["dir"]], dry)
        run(["git", "-C", s["dir"], "checkout", "--quiet", s["commit"]], dry)
        if not dry:
            head = subprocess.run(["git", "-C", s["dir"], "rev-parse", "HEAD"], stdout=subprocess.PIPE,
                                  universal_newlines=True).stdout.strip()
            if head != s["commit"]:
                fail(f"{s['dir']} is at {head}, not {s['commit']}")
            log(f"{name}: {s['dir']} at {head[:7]}")


def use_sources(cfg):
    """Import every family's code from its checkout (the source step), once."""
    if getattr(use_sources, "done", False):
        return
    for name, s in cfg["sources"].items():
        if not os.path.isdir(s["dir"]):
            fail(f"no checkout at {s['dir']}: run the source step first")
        sys.path[:0] = family(name).sys_paths(s["dir"])
    use_sources.done = True


_DEVICE = []


def torch_device(cfg):
    """The GPU when device is auto (or cuda) and torch sees one, else the CPU. TF32 off: exact float32."""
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
            log(f"PyTorch on the CPU (torch {torch.__version__})")
        _DEVICE.append(device)
    return _DEVICE[0]


_HANDLES = {}


def handle_for(cfg, entry):
    """The family's loaded PyTorch model, shared by the entries that differ only in type and window."""
    key = (entry["family"], tuple(sorted((k, v) for k, v in entry.items() if k not in ("type", "window"))))
    if key not in _HANDLES:
        log(f"{entry['family']}: loading {dict(key[1])}")
        _HANDLES[key] = family(entry["family"]).load(entry, torch_device(cfg),
                                                     cfg["sources"][entry["family"]]["dir"])
    return _HANDLES[key]


# --------------------------------------------------------------------------------------------------------- export
def export(cfg, dry):
    if not dry:
        use_sources(cfg)
    for entry in cfg["models"]:
        path = onnx_path(cfg, entry)
        if os.path.isfile(path) and not cfg["overwrite"]:
            log(f"{entry['family']}/{entry['type']}: {path} is there, kept (overwrite: false)")
            continue
        log(f"{entry['family']}/{entry['type']} -> {path}")
        if dry:
            continue
        import torch

        fam = family(entry["family"])
        module, args, inputs, outputs = fam.build(handle_for(cfg, entry), entry, cfg["height"], cfg["width"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        start = time.perf_counter()
        with torch.no_grad():
            program = torch.onnx.export(module, args, dynamo=True, opset_version=cfg["opset"],
                                        input_names=inputs, output_names=outputs)
        program.save(path, external_data=False)
        add_metadata(path, cfg, entry, inputs)
        licence = os.path.join(cfg["sources"][entry["family"]]["dir"], fam.LICENSE_FILE)
        shutil.copyfile(licence, os.path.join(os.path.dirname(path), fam.LICENSE_FILE))
        shutil.copyfile(os.path.join(cfg["notices"], entry["family"] + ".md"),
                        os.path.join(os.path.dirname(path), "README.md"))
        extra = f" + {len(inputs) - 2} caches" if len(inputs) > 2 else ""
        log(f"  {os.path.getsize(path) / 2**20:.0f} MiB in {time.perf_counter() - start:.0f} s; "
            f"inputs {', '.join(inputs[:2])}{extra}")


def add_metadata(path, cfg, entry, inputs):
    import onnx

    fam, src = family(entry["family"]), cfg["sources"][entry["family"]]
    m = onnx.load(path)
    meta = {
        "mono_depth.model": f"{entry['family']}/{entry['type']}",
        "mono_depth.height": str(cfg["height"]),
        "mono_depth.width": str(cfg["width"]),
        "mono_depth.metric": "1" if fam.METRIC else "0",
        "mono_depth.window": str(fam.window(entry)),
        "mono_depth.caches": ",".join(i for i in inputs if i not in ("image", "intrinsics")),
        "mono_depth.source": f"{src['url']} {src['commit']}",
        "mono_depth.license": f"{fam.LICENSE_FILE} (next to this file)",
    }
    del m.metadata_props[:]
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v)
    onnx.save(m, path)


# --------------------------------------------------------------------------------------------------------- verify
def bag_frames(cfg):
    """Consecutive RGB uint8 frames (H, W, 3) and the camera matrix K from the bag."""
    from pathlib import Path

    from rosbags.highlevel import AnyReader

    v = cfg["verify"]
    frames, K = [], None
    with AnyReader([Path(v["bag"])]) as reader:
        info = [c for c in reader.connections if c.topic == v["camera_info_topic"]]
        images = [c for c in reader.connections if c.topic == v["image_topic"]]
        if not info or not images:
            fail(f"{v['bag']} lacks {v['camera_info_topic']} or {v['image_topic']}")
        for conn, _, raw in reader.messages(connections=info):
            K = np.array(reader.deserialize(raw, conn.msgtype).K, np.float32).reshape(3, 3)
            break
        start = reader.start_time + int(v["start"] * 1e9)
        for conn, _, raw in reader.messages(connections=images, start=start):
            msg = reader.deserialize(raw, conn.msgtype)
            rows = np.asarray(msg.data, np.uint8).reshape(msg.height, msg.step)
            if msg.encoding == "mono8":
                image = np.repeat(rows[:, : msg.width, None], 3, axis=2)
            elif msg.encoding in ("rgb8", "bgr8"):
                image = rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
                image = image if msg.encoding == "rgb8" else image[..., ::-1]
            else:
                fail(f"{v['image_topic']}: encoding {msg.encoding}, not mono8, rgb8 or bgr8")
            frames.append(np.ascontiguousarray(image))
            if len(frames) == v["frames"]:
                break
    if frames[0].shape[:2] != (cfg["height"], cfg["width"]):
        fail(f"frames are {frames[0].shape[1]}x{frames[0].shape[0]}, the export {cfg['width']}x{cfg['height']}")
    return frames, K


def relative_error(ref, got):
    """The 99th percentile of |got - ref| / ref over the pixels with a finite, positive reference."""
    keep = np.isfinite(ref) & (ref > 1e-6)
    return float(np.percentile(np.abs(got[keep] - ref[keep]) / ref[keep], 99))


def verify(cfg, dry):
    v = cfg["verify"]
    log(f"{v['frames']} frames of {v['image_topic']} from {v['start']} s in {v['bag']}")
    if dry:
        return
    use_sources(cfg)
    import onnxruntime as ort

    frames, K = bag_frames(cfg)
    worst = 0.0
    for entry in cfg["models"]:
        path = onnx_path(cfg, entry)
        if not os.path.isfile(path):
            fail(f"{path} is missing: run export first")
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        names = [i.name for i in sess.get_inputs()]
        caches = {i.name: np.zeros(i.shape, np.float32) for i in sess.get_inputs()
                  if i.name not in ("image", "intrinsics")}
        reference = family(entry["family"]).Reference(handle_for(cfg, entry), entry)
        errors, t_pt, t_ort = [], 0.0, 0.0
        for frame in frames:
            start = time.perf_counter()
            ref = np.asarray(reference(frame, K), np.float32).reshape(cfg["height"], cfg["width"])
            t_pt += time.perf_counter() - start
            feed = {"image": frame[None], **caches}
            if "intrinsics" in names:
                feed["intrinsics"] = K[None]
            start = time.perf_counter()
            outs = sess.run(None, feed)
            t_ort += time.perf_counter() - start
            for name, value in zip([o.name for o in sess.get_outputs()][1:], outs[1:]):
                caches[name[: -len("_out")]] = value
            errors.append(relative_error(ref, outs[0][0]))
        worst = max(worst, max(errors))
        n = len(frames)
        log(f"{entry['family']}/{entry['type']}: depth relative difference p99, worst frame {max(errors):.2e}; "
            f"PyTorch ({torch_device(cfg)}) {1e3 * t_pt / n:.0f} ms/frame, ONNX Runtime (cpu) "
            f"{1e3 * t_ort / n:.0f} ms/frame; median depth {np.median(outs[0][0]):.2f}")
    if worst > v["tolerance"]:
        fail(f"the ONNX files differ from PyTorch by up to {worst:.2e} (tolerance {v['tolerance']:.0e})")
    log(f"all within {v['tolerance']:.0e} of PyTorch")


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
        {"source": source, "export": export, "verify": verify}[step](cfg, a.dry_run)


if __name__ == "__main__":
    main()
