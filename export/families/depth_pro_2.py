"""Depth Pro 2 (Apple): metric depth, single frame or a stream (unbuffered: each frame attends the window before it).

Wraps DepthPro2.forward (single) or the repository's demo/export/stream.py CausalStep (stream, its caches as inputs
and outputs) and turns the focal-normalised inverse depth into metres inside the graph: depth = fx / (W * inv).
Entry keys: size (s | b | l | h), window (1: single frame; > 1: stream of window frames).
"""
import dataclasses
import os

LICENSE_FILE = "LICENSE_MODEL"  # Apple Machine Learning Research Model License (research only)
METRIC = True
ENTRY_KEYS = ("size", "window")


def sys_paths(src):
    """The package (src/) and the repository root (demo/export/stream.py)."""
    return [os.path.join(src, "src"), src]


def load(entry, device, src):
    """The PyTorch model in float32 on device, without the focal-length estimator (fx comes from the camera)."""
    import torch
    from depth_pro_2 import PRESETS, create_model_and_transforms

    preset = dataclasses.replace(PRESETS[f"depthpro2-{entry['size']}"], fov_checkpoint_uri=None)
    model, transform = create_model_and_transforms(preset, device=device, precision=torch.float32)
    return {"model": model, "transform": transform, "device": device}


def window(entry):
    return entry["window"]


def build(handle, entry, height, width):
    """The module to export, its example inputs, and the input/output names."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from depth_pro_2.model import INPUT_MULTIPLE
    from demo.export.stream import EMPTY_SLOT_LOGIT, CausalStep, normalize

    model, device = handle["model"], handle["device"]

    def unit_rgb(image):
        """uint8 (1, H, W, 3) -> float (1, 3, H, W) in [0, 1]."""
        return image.permute(0, 3, 1, 2).to(torch.float32) / 255.0

    def to_depth(inverse_depth, intrinsics):
        """Depth Pro 2's focal-normalised inverse depth -> metres along the optical axis."""
        fx = intrinsics[:, 0, 0].view(-1, 1, 1)
        return fx / (width * inverse_depth)

    class SingleFrame(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.pad = (0, -width % INPUT_MULTIPLE, 0, -height % INPUT_MULTIPLE)

        def forward(self, image, intrinsics):
            x = normalize(unit_rgb(image))
            if any(self.pad):
                x = F.pad(x, self.pad, mode="replicate")
            return to_depth(self.model(x)[:, 0, :height, :width], intrinsics)

    class StreamStep(CausalStep):
        """CausalStep with its cache buffers turned into inputs and outputs."""

        def __init__(self, window):
            super().__init__(model, window, height, width)
            self.cache_shapes = {name: tuple(getattr(self, name).shape) for name in self.cache_names}
            for name in self.cache_names:  # not in the graph: they come in as inputs
                delattr(self, name)
            self._in, self._out = {}, {}

        def forward(self, image, intrinsics, *caches):
            self._in, self._out = dict(zip(self.cache_names, caches)), {}
            inverse_depth = super().forward(unit_rgb(image))
            return (to_depth(inverse_depth, intrinsics), *(self._out[name] for name in self.cache_names))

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

    image = torch.zeros((1, height, width, 3), dtype=torch.uint8, device=device)
    intrinsics = torch.eye(3, device=device)[None]
    if entry["window"] == 1:
        return SingleFrame().eval(), (image, intrinsics), ["image", "intrinsics"], ["depth"]
    step = StreamStep(entry["window"]).eval()
    caches = tuple(torch.zeros(step.cache_shapes[n], device=device) for n in step.cache_names)
    return (step, (image, intrinsics, *caches), ["image", "intrinsics", *step.cache_names],
            ["depth", *(n + "_out" for n in step.cache_names)])


class Reference:
    """Depth Pro 2's own API on consecutive frames: infer (single) or stream(mode="unbuffered").step."""

    def __init__(self, handle, entry):
        self.handle, self.entry, self.stream = handle, entry, None

    def __call__(self, rgb, K):
        import torch

        model, transform = self.handle["model"], self.handle["transform"]
        fx = float(K[0, 0])
        with torch.no_grad():
            x = transform(rgb)
            if self.entry["window"] == 1:
                return model.infer(x, f_px=fx)["depth"].cpu().numpy()
            if self.stream is None:
                self.stream = model.stream(window=self.entry["window"], f_px=fx, mode="unbuffered")
            return self.stream.step(x)[0]["depth"].cpu().numpy()
