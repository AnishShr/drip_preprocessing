# uniDepth

ONNX file of UniDepthV2-S (`lpiccinelli/unidepth-v2-vits14`, 34 M parameters, metric depth), for `mono_depth_node`.

| file | camera | size |
|---|---|---|
| `v2_small.onnx` | uses the camera's K (`intrinsics` input) | 126 MiB |

**Licence:** UniDepth is released under Creative Commons BY-NC 4.0 ([LICENSE](LICENSE)): non-commercial use only,
with attribution to its authors (Piccinelli et al., ETH Zurich). This file is a modified version: an ONNX export,
see below.

**Source:** github.com/lpiccinelli-eth/UniDepth at commit 8d8cfe4c7ee15297099983607febf0d4f32eb3d6, with the
Hugging Face weights `lpiccinelli/unidepth-v2-vits14` (`model.safetensors`).

**Modifications.** Made by `export/export_onnx.py` with `export/export.yaml` in github.com/AnishShr/drip_preprocessing,
on the GPU (torch 2.11+cu128, float32 with TF32 off, ONNX opset 18). It is `UniDepthV2.infer(rgb, camera=K)` inside one graph, for a
fixed 480x640 input:

1. ImageNet normalisation.
2. The resize to the model's pixel budget, 490x644 (multiples of 14).
3. The camera rays from K (pinhole, pixel centres).
4. Encoder and decoder. The DINOv2 backbone uses plain attention, as in UniDepth's own export script, not xformers.
5. The 3-D points resized back to 480x640.

The output `depth` is the points' z, in metres along the optical axis.

**Checked against UniDepth's own `infer`** (with the camera, float32 on the GPU) on 20 consecutive frames of a
RealSense infrared bag: the largest per-frame 99th-percentile relative difference of the depth was 2.5e-5.
UniDepth's `infer` runs in float16 autocast by default; against that, this float32 file differs by up to 1.4 % at
the 99th percentile.
