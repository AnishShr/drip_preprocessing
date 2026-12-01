# depth_pro_2

ONNX files of Depth Pro 2 `depthpro2-s` (24 M parameters, metric depth), for `mono_depth_node`.

| file | frames attended | size |
|---|---|---|
| `s_stream16.onnx` | 16 (the current and 15 before; unbuffered stream) | 94 MiB |
| `s_stream4.onnx` | 4 (the current and 3 before) | 94 MiB |
| `s_single.onnx` | 1 | 94 MiB |

**These are Model Derivatives of an Apple Machine Learning Research Model**, redistributed under the Apple Machine
Learning Research Model License Agreement, a copy of which is in [LICENSE_MODEL](LICENSE_MODEL). They are for
Research Purposes only: non-commercial scientific research and academic development activities. They are not Apple's
files and are not endorsed by Apple.

**Source:** github.com/apple-aiml-research/ml-depth-pro-2 at commit aa389cbb0b74341664ed663a0966c859905cd6c0
(checkpoint `depthpro2-s-bgcc6f8bg3.pt`, without the focal-length estimator).

**Modifications.** Made by `export/export_onnx.py` with `export/export.yaml` in github.com/AnishShr/drip_preprocessing,
on the GPU (torch 2.11+cu128, float32 with TF32 off, ONNX opset 18):

- **Converted to ONNX** for a fixed 480x640 input. The input is uint8 RGB, normalised inside the graph.
- **Camera input:** the graph also takes the camera matrix `intrinsics`. It turns Depth Pro 2's focal-normalised
  inverse depth into metres: depth = fx / (640 · inverse_depth).
- **`s_single`** is `DepthPro2.forward` on one frame.
- **`s_stream4` and `s_stream16`** are the unbuffered streaming step of the source repository's
  `demo/export/stream.py` (`CausalStep`). Its 13 cache buffers are turned into inputs and returned as `<name>_out`.
- **Metadata:** `mono_depth.*` keys are added.

**Checked against Depth Pro 2's own inference** (`infer`, `stream(mode="unbuffered")`, float32 on the GPU) on 20
consecutive frames of a RealSense infrared bag: the largest per-frame 99th-percentile relative difference of the
depth was 3.2e-5 (`s_single`), 2.0e-5 (`s_stream4`) and 2.2e-5 (`s_stream16`).
