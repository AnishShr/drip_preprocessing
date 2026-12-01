"""UniDepth V2 (ETH Zurich): metric depth from one image, with the camera's intrinsics given.

Replicates UniDepthV2.infer(rgb, camera=K) inside the graph: ImageNet normalisation, the resize to the model's pixel
budget (multiples of 14), the camera rays from K (pinhole, pixel centres), encoder and decoder, the points resized
back to the input size; depth = the points' z (metres along the optical axis).
Entry keys: backbone (vits | vitb | vitl).
"""
import json
import os

LICENSE_FILE = "LICENSE"  # CC BY-NC 4.0 (the repository's LICENSE)
METRIC = True
ENTRY_KEYS = ("backbone",)


def sys_paths(src):
    return [src]


def load(entry, device, src):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from unidepth.models import UniDepthV2

    with open(os.path.join(src, "configs", f"config_v2_{entry['backbone']}14.json")) as f:
        config = json.load(f)
    config["training"]["export"] = True  # plain attention in the DINOv2 backbone (no xformers), as UniDepth's export
    model = UniDepthV2(config)
    weights = load_file(hf_hub_download(f"lpiccinelli/unidepth-v2-{entry['backbone']}14", "model.safetensors"))
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"UniDepth weights: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return {"model": model.to(device).eval(), "device": device}


def window(entry):
    return 1


def _shapes(model, height, width):
    """UniDepthV2.infer's padding and resize for an image of height x width (constants of the export)."""
    from unidepth.models.unidepthv2.unidepthv2 import get_paddings, get_resize_factor

    constraints = model.shape_constraints
    paddings, (padded_h, padded_w) = get_paddings((height, width), constraints["ratio_bounds"])
    factor, (new_h, new_w) = get_resize_factor(
        (padded_h, padded_w), (constraints["pixels_min"], constraints["pixels_max"]))
    return paddings, (padded_h, padded_w), factor, (new_h, new_w)


def build(handle, entry, height, width):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from unidepth.utils.constants import IMAGENET_DATASET_MEAN, IMAGENET_DATASET_STD

    model, device = handle["model"], handle["device"]
    paddings, (padded_h, padded_w), factor, (new_h, new_w) = _shapes(model, height, width)
    pad_l, pad_r, pad_t, pad_b = paddings

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.register_buffer("mean", torch.tensor(IMAGENET_DATASET_MEAN).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor(IMAGENET_DATASET_STD).view(1, 3, 1, 1), persistent=False)
            # pixel centres of the resized image, as unidepth.utils.coordinate.coords_grid
            u = torch.linspace(0.5, new_w - 0.5, new_w).view(1, new_w).expand(new_h, new_w)
            v = torch.linspace(0.5, new_h - 0.5, new_h).view(new_h, 1).expand(new_h, new_w)
            self.register_buffer("u", u.reshape(1, 1, new_h, new_w).clone(), persistent=False)
            self.register_buffer("v", v.reshape(1, 1, new_h, new_w).clone(), persistent=False)

        def forward(self, image, intrinsics):
            rgb = image.permute(0, 3, 1, 2).to(torch.float32) / 255.0
            rgb = (rgb - self.mean) / self.std
            rgb = F.pad(rgb, (pad_l, pad_r, pad_t, pad_b), value=0.0)
            rgb = F.interpolate(rgb, size=(new_h, new_w), mode="bilinear", align_corners=False)
            # camera.crop(-pad) and camera.resize(factor), then the pinhole rays (K^-1 [u v 1], normalised)
            fx = intrinsics[:, 0, 0].view(-1, 1, 1, 1) * factor
            fy = intrinsics[:, 1, 1].view(-1, 1, 1, 1) * factor
            cx = (intrinsics[:, 0, 2].view(-1, 1, 1, 1) + pad_l) * factor
            cy = (intrinsics[:, 1, 2].view(-1, 1, 1, 1) + pad_t) * factor
            rays = torch.cat([(self.u - cx) / fx, (self.v - cy) / fy, torch.ones_like(self.u)], dim=1)
            rays = rays / torch.norm(rays, dim=1, keepdim=True).clamp(min=1e-4)
            _, outputs = self.model.encode_decode(inputs={"image": rgb, "rays": rays}, image_metas=[])
            points = F.interpolate(outputs["points"], size=(padded_h, padded_w), mode="bilinear",
                                   align_corners=False)
            points = points[..., pad_t: padded_h - pad_b, pad_l: padded_w - pad_r]
            return points[:, 2]

    image = torch.zeros((1, height, width, 3), dtype=torch.uint8, device=device)
    intrinsics = torch.tensor([[[400.0, 0, width / 2], [0, 400.0, height / 2], [0, 0, 1]]], device=device)
    return Wrapper().to(device).eval(), (image, intrinsics), ["image", "intrinsics"], ["depth"]


class Reference:
    """UniDepthV2.infer(rgb, camera=K), the model's own inference, in float32: infer itself runs under float16
    autocast on CUDA (its decorator), which the comparison unwraps. The float32 ONNX file differs from UniDepth's
    default float16 inference by about 0.1 % (median) and 1.4 % (99th percentile) on the D435i infrared frames."""

    def __init__(self, handle, entry):
        import inspect

        from unidepth.models import UniDepthV2

        self.handle = handle
        self.infer_float32 = inspect.unwrap(UniDepthV2.infer)  # without @torch.no_grad and @torch.autocast(float16)

    def __call__(self, rgb, K):
        import torch

        model, device = self.handle["model"], self.handle["device"]
        with torch.no_grad():
            x = torch.from_numpy(rgb).permute(2, 0, 1).to(device)
            out = self.infer_float32(model, x, camera=torch.from_numpy(K).to(device)[None])
        return out["depth"][0, 0].cpu().numpy()
