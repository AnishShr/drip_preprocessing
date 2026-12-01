# depthAnything_v3

ONNX file of Depth Anything 3 Small (`depth-anything/DA3-SMALL`, about 34 M parameters), for `mono_depth_node`.

| file | depth | size |
|---|---|---|
| `small.onnx` | **relative** (up to scale): `mono_depth_node` scales it to metres from the floor | 108 MiB |

DA3-Small predicts relative depth, not metres; in the DA3 series only DA3-Metric-Large (0.35 B parameters) and the
Nested Giant are metric. The node's floor scale (`config/mono_depth.yaml`, `ground_*`) uses the camera's pose in TF
and the floor's height, so it needs a flat floor in the bottom of the image.

**Licence:** Apache 2.0 ([LICENSE](LICENSE)), for the code and for the DA3-Small weights (ByteDance Seed). This file
is a modified version: an ONNX export, see below.

**Source:** github.com/ByteDance-Seed/Depth-Anything-3 at commit 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4, with the
Hugging Face weights `depth-anything/DA3-SMALL` (`model.safetensors`; the auxiliary ray head's last layers, which the
depth doesn't use, have no weights there).

**Modifications.** Made by `export/export_onnx.py` with `export/export.yaml` in github.com/AnishShr/drip_preprocessing,
on the GPU (torch 2.11+cu128, float32 with TF32 off, ONNX opset 18). For a fixed 480x640 input, one view:

1. ImageNet normalisation.
2. The resize to DA3's processing resolution, 378x504: the longer side to 504, then multiples of 14. It uses
   antialiased bilinear, where DA3's own pipeline uses OpenCV's area resize.
3. The network in float32. DA3's API runs it in bfloat16 autocast.
4. The depth resized back to 480x640.

DA3's 2-D rotary position embedding sizes its tables from the data. For the export, the tables have a constant
length covering the 504x378 grid, which gives the same result.

**Checked** against the same graph in PyTorch (float32, GPU) on 20 consecutive frames of a RealSense infrared bag:
the largest per-frame 99th-percentile relative difference of the depth was 8.1e-6.
