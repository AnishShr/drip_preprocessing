# models

ONNX files of Depth Pro 2 `depthpro2-s` (24 M parameters), for `depth_pro2_node`.

**These are Model Derivatives of an Apple Machine Learning Research Model**, redistributed under the
Apple Machine Learning Research Model License Agreement, a copy of which is in [LICENSE_MODEL](LICENSE_MODEL).
They are for Research Purposes only: non-commercial scientific research and academic development activities.
They are not Apple's files and are not endorsed by Apple.

**Source:** github.com/apple-aiml-research/ml-depth-pro-2 at commit aa389cbb0b74341664ed663a0966c859905cd6c0.
The PyTorch checkpoint is `depthpro2-s-bgcc6f8bg3.pt`, without the focal-length estimator.

**Modifications.** They were made by `export/export_onnx.py` with `export/export.yaml` in this repository
(torch 2.11+cu128 on the GPU, float32 with TF32 off, ONNX opset 18):

- **Converted to ONNX** for a fixed input of 480x640. The input is uint8 RGB (1, 480, 640, 3), and the ImageNet
  normalisation is moved into the graph. The output is `inverse_depth` float32 (1, 480, 640);
  depth [m] = fx / (640 · inverse_depth).
- **`single`** is `DepthPro2.forward` on one frame.
- **`stream4` and `stream16`** are the unbuffered streaming step of the source repository's
  `demo/export/stream.py` (`CausalStep`), over windows of 4 and 16 frames. Its cache buffers are turned into
  inputs, and returned as `<name>_out` outputs.
- **Metadata:** `depth_pro2.*` keys were added (model, height, width, window, caches, licence).

**Checked against the PyTorch model:** on 20 consecutive frames of a RealSense infrared bag, the largest per-frame
99th-percentile relative difference of the inverse depth was 3.1e-5 (`single`), 1.9e-5 (`stream4`) and
2.1e-5 (`stream16`).

| file | frames attended |
|---|---|
| `depthpro2-s_480x640_single.onnx` | 1 |
| `depthpro2-s_480x640_stream4.onnx` | 4 (the current and 3 before) |
| `depthpro2-s_480x640_stream16.onnx` | 16 (the current and 15 before) |
