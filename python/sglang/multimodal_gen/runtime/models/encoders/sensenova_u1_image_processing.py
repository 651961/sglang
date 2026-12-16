# SPDX-License-Identifier: Apache-2.0
# Image preprocessing and patch coordinates adapted from OpenSenseNova/SenseNova-U1 at 79389c582. Upstream license:
# https://github.com/OpenSenseNova/SenseNova-U1/blob/79389c582e6afa887207f0a377762b31c305c5de/LICENSE
"""Native image preprocessing for CPU workers and U1 prompt encoding."""

import math

import torch
from PIL import Image

from sglang.multimodal_gen.configs.sensenova_u1 import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    RESOLUTION_ALIGNMENT,
)


def smart_resize(
    height: int,
    width: int,
    factor: int = RESOLUTION_ALIGNMENT,
    min_pixels: int = 65536,
    max_pixels: int = 4194304,
) -> tuple[int, int]:
    """Rescale so that H/W are divisible by `factor` and total pixels ∈ [min, max].

    Copied from https://github.com/QwenLM/Qwen2.5-VL/blob/main/qwen-vl-utils/src/qwen_vl_utils/vision_process.py#L60
    """
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def preprocess_pixel_values(pixel_values: torch.Tensor, patch_size: int = 16):
    c, h, w = pixel_values.shape
    grid_h = h // patch_size
    grid_w = w // patch_size

    flatten_pixel_values = (
        pixel_values.view(c, grid_h, patch_size, grid_w, patch_size)
        .permute(1, 3, 0, 2, 4)  # [grid_h, grid_w, c, patch_size, patch_size]
        .reshape(grid_h * grid_w, c * patch_size**2)
    )

    grid_hw = torch.tensor([[grid_h, grid_w]], device=pixel_values.device)
    return flatten_pixel_values, grid_hw


def load_image_native(
    image,
    patch_size: int = 16,
    downsample_ratio: float = 0.5,
    min_pixels: int = 65536,
    max_pixels: int = 4194304,
):
    """Load and preprocess an image: RGB convert, smart-resize, normalize, patchify."""
    from torchvision.transforms.functional import normalize, to_tensor

    if not isinstance(image, Image.Image):
        image = Image.open(image)
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, "white")
        background.paste(image, mask=image.getchannel("A"))
        image = background
    elif image.mode != "RGB":
        image = image.convert("RGB")

    height, width = smart_resize(
        image.height,
        image.width,
        factor=int(patch_size // downsample_ratio),
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    pixels = to_tensor(image.resize((width, height)))
    pixels = normalize(pixels, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return preprocess_pixel_values(pixels.float(), patch_size=patch_size)


def build_abs_positions_from_grid_hw(grid_hw: torch.Tensor, *, output_size=None):
    """Return row-major (x, y) patch coordinates, restarting at each image."""
    counts = grid_hw.prod(dim=1)
    image = torch.repeat_interleave(counts, output_size=output_size)
    starts = counts.cumsum(0) - counts
    offset = torch.arange(image.numel(), device=grid_hw.device) - starts[image]
    widths = grid_hw[image, 1]
    return offset % widths, offset // widths
