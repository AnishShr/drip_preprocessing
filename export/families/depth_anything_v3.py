"""Depth Anything 3 (ByteDance Seed): depth from one image. DA3-Small is RELATIVE (up to scale): the node scales it to
metres from the floor (its ground scale settings).

The graph: ImageNet normalisation, the resize to DA3's processing resolution (the longer side to process_res, each
side to the nearest multiple of 14; antialiased bilinear, where DA3's own pipeline uses OpenCV's area resize), the
network in float32 on one view (DA3's API runs it in bfloat16 autocast), and the depth resized back to the input size.
Entry keys: preset (da3-small | da3-base | ...), weights (Hugging Face repository), process_res (504 in DA3's API).
"""
import os

LICENSE_FILE = "LICENSE"  # Apache 2.0 (the repository's LICENSE; DA3-Small and DA3-Base weights are Apache 2.0 too)
METRIC = False
ENTRY_KEYS = ("preset", "weights", "process_res")


def sys_paths(src):
    return [os.path.join(src, "src")]


def load(entry, device, src):
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    net = create_object(load_config(MODEL_REGISTRY[entry["preset"]]))
    weights = load_file(hf_hub_download(entry["weights"], "model.safetensors"))
    weights = {k[len("model."):] if k.startswith("model.") else k: v for k, v in weights.items()}
    missing, unexpected = net.load_state_dict(weights, strict=False)
    # the checkpoint has no weights for the auxiliary (ray) head's last layers, which the depth output doesn't use
    if unexpected or any(".output_conv2_aux." not in k for k in missing):
        raise RuntimeError(f"DA3 weights: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return {"model": net.to(device).eval(), "device": device}


def window(entry):
    return 1


def process_size(height, width, process_res):
    """DA3's upper_bound_resize (longer side to process_res) and then the nearest multiples of 14."""
    scale = process_res / max(height, width)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))

    def nearest(x, p=14):
        down = (x // p) * p
        return down + p if abs(down + p - x) <= abs(x - down) else down

    return nearest(h), nearest(w)


def fix_rope(net, max_position):
    """DA3's 2-D RoPE sizes its cos/sin tables from the data (int(positions.max()) + 1), which torch.export can't
    trace. The tables' rows don't depend on their length, so a constant length that covers every position of the
    fixed input size gives the same result. Computed without DA3's tensor cache (no traced tensors kept)."""
    import torch
    from depth_anything_3.model.dinov2.layers.rope import RotaryPositionEmbedding2D

    def forward(self, tokens, positions):
        dim = tokens.size(-1) // 2
        exponents = torch.arange(0, dim, 2, device=tokens.device).float() / dim
        inv_freq = 1.0 / (self.base_frequency ** exponents)
        angles = torch.einsum("i,j->ij", torch.arange(self.fixed_max_position, device=tokens.device,
                                                      dtype=inv_freq.dtype), inv_freq).to(tokens.dtype)
        angles = torch.cat((angles, angles), dim=-1)
        cos_comp, sin_comp = angles.cos().to(tokens.dtype), angles.sin().to(tokens.dtype)
        vertical, horizontal = tokens.chunk(2, dim=-1)
        vertical = self._apply_1d_rope(vertical, positions[..., 0], cos_comp, sin_comp)
        horizontal = self._apply_1d_rope(horizontal, positions[..., 1], cos_comp, sin_comp)
        return torch.cat((vertical, horizontal), dim=-1)

    RotaryPositionEmbedding2D.forward = forward
    for m in net.modules():
        if isinstance(m, RotaryPositionEmbedding2D):
            m.fixed_max_position = max_position


def build(handle, entry, height, width):
    import torch
    from torch import nn
    from torch.nn import functional as F

    net, device = handle["model"], handle["device"]
    ph, pw = process_size(height, width, entry["process_res"])
    # positions: the patch grid + 1 (0 for the special tokens), so up to max(grid); one spare row
    fix_rope(net, max(ph, pw) // 14 + 2)

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        def forward(self, image):
            x = image.permute(0, 3, 1, 2).to(torch.float32) / 255.0
            x = (x - self.mean) / self.std
            x = F.interpolate(x, size=(ph, pw), mode="bilinear", align_corners=False, antialias=True)
            depth = self.net(x[:, None])["depth"][:, 0]  # (1, ph, pw), one view
            return F.interpolate(depth[:, None], size=(height, width), mode="bilinear", align_corners=False)[:, 0]

    image = torch.zeros((1, height, width, 3), dtype=torch.uint8, device=device)
    return Wrapper().to(device).eval(), (image,), ["image"], ["depth"]


class Reference:
    """The same wrapper in PyTorch (float32): DA3's API has no float32 single-image path to compare with."""

    def __init__(self, handle, entry):
        self.handle, self.entry, self.module = handle, entry, None

    def __call__(self, rgb, K):
        import torch

        if self.module is None:
            self.module = build(self.handle, self.entry, rgb.shape[0], rgb.shape[1])[0]
        with torch.no_grad():
            x = torch.from_numpy(rgb)[None].to(self.handle["device"])
            return self.module(x)[0].cpu().numpy()
