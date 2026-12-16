# SPDX-License-Identifier: Apache-2.0
"""Prepare native-resolution images and encode interleaved U1 conversations."""

from __future__ import annotations

import math
import re
from io import BytesIO
from pathlib import Path

import msgspec
import torch
from PIL import Image

from sglang.multimodal_gen.configs.sensenova_u1 import (
    EMPTY_THINK,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INTERLEAVE_SYSTEM_PROMPT,
    RESOLUTION_ALIGNMENT,
)
from sglang.multimodal_gen.runtime.models.encoders.sensenova_u1_image_processing import (
    build_abs_positions_from_grid_hw,
    load_image_native,
    preprocess_pixel_values,
)

from .sampling import guidance_branches


def calculate_image_size(
    pixel_budget: int, aspect_ratio: tuple[int, int] = (1, 1)
) -> tuple[int, int]:
    """Match SenseNova-U1's pixel bucket, rounding each side down to a full tile."""
    if type(pixel_budget) is not int or pixel_budget < RESOLUTION_ALIGNMENT**2:
        raise ValueError("pixel_budget must be an integer of at least 32*32")
    w, h = aspect_ratio
    if any(type(side) is not int or side <= 0 for side in (w, h)):
        raise ValueError(
            "Expected positive integer width and height for the aspect ratio"
        )
    width = RESOLUTION_ALIGNMENT * math.isqrt(
        pixel_budget * w // (RESOLUTION_ALIGNMENT**2 * h)
    )
    height = RESOLUTION_ALIGNMENT * math.isqrt(
        pixel_budget * h // (RESOLUTION_ALIGNMENT**2 * w)
    )
    if not width or not height:
        raise ValueError(
            f"pixel_budget={pixel_budget} cannot fit aspect ratio {w}:{h} on a 32px grid"
        )
    return width, height


def build_banned_tokens(tokenizer, device, *, think_mode=False):
    """Index shared token exclusions by whether images and tools are allowed."""
    added = tokenizer.get_added_vocab()
    banned = set(added.values()) - {tokenizer.eos_token_id}
    if think_mode:
        banned.difference_update((added.get("<think>"), added.get("</think>")))
    masks = {}
    for allow_image in (False, True):
        for allow_tools in (False, True):
            ids = banned.copy()
            if allow_image:
                ids.discard(added["<img>"])
            if allow_tools:
                ids.difference_update(
                    (added.get("<tool_call>"), added.get("</tool_call>"))
                )
            masks[allow_image, allow_tools] = torch.tensor(
                sorted(ids), dtype=torch.long, device=device
            )
    return masks


class Prefix(msgspec.Struct, frozen=True):
    ids: torch.Tensor
    pixels: torch.Tensor | None
    grid: torch.Tensor | None
    allow_image: bool = False
    allow_tools: bool = False
    allow_think: bool = False


class PromptEncoder:
    """Encode the same U1 prefixes for generation and replay."""

    def __init__(self, tokenizer, config, device, dtype):
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.dtype = dtype
        self.template = config["template"]
        self.patch_size = config["vision_config"]["patch_size"]
        self.downsample_ratio = config["downsample_ratio"]
        if self.patch_size != 16 or self.downsample_ratio != 0.5:
            raise ValueError("U1 replay requires 16-pixel patches and 2x downsampling")
        self.img_start_token_id, self.img_context_token_id, self.img_end_token_id = (
            self.tokenizer.convert_tokens_to_ids(["<img>", "<IMG_CONTEXT>", "</img>"])
        )
        self.token_masks = build_banned_tokens(tokenizer, self.device)
        self.think_token_masks = build_banned_tokens(
            tokenizer, self.device, think_mode=True
        )

    def banned_tokens(self, prefix: Prefix) -> torch.Tensor:
        masks = self.think_token_masks if prefix.allow_think else self.token_masks
        return masks[prefix.allow_image, prefix.allow_tools]

    def positions(self, ids, grid):
        image = ids == self.img_context_token_id
        # Input image patches share a temporal position between <img> and </img>.
        step = (~image).long()
        step[1:] += ids[:-1] == self.img_start_token_id
        coords = ids.new_zeros(len(ids), 3)
        coords[:, 0] = step.cumsum(0) - 1
        if grid is not None:
            col, row = build_abs_positions_from_grid_hw(
                grid // int(1 / self.downsample_ratio)
            )
            coords[image, 1] = row.to(ids)
            coords[image, 2] = col.to(ids)
        return image, coords

    def encode_image(self, prompt, cfg):
        """Build U1's conditional, image-only and empty prompts from one image decode."""
        return self.image_prefixes(self.encode(prompt, cfg), cfg)

    def encode_observation(
        self, text: str, *, think_mode: bool = False
    ) -> torch.Tensor:
        """Encode a tool reply after the assistant's sampled end-of-turn token."""
        continuation = self.tokenizer.apply_chat_template(
            [{"role": "tool", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=think_mode,
        )
        ids = self.tokenizer(
            "\n" + continuation, add_special_tokens=False, return_tensors="pt"
        )
        return ids["input_ids"][0].to(device=self.device, dtype=torch.long)

    def encode_interleaved(self, initial: Prefix, actions, cfg):
        """Rebuild the next text or image prefix from the exact preceding actions."""
        ids = [initial.ids]
        pixels = [] if initial.pixels is None else [initial.pixels]
        grids = [] if initial.grid is None else [initial.grid]
        image_count = 0
        generate = False
        for index, action in enumerate(actions):
            if "observation_ids" in action:
                observation = action["observation_ids"]
                if (
                    observation.ndim != 1
                    or observation.dtype != torch.long
                    or not observation.numel()
                ):
                    raise ValueError(
                        "Expected a nonempty vector of int64 observation IDs"
                    )
                ids.append(observation.to(self.device)[None])
                generate = False
            elif "sampled_token_ids" in action:
                tokens = action["sampled_token_ids"]
                tool_turn = (
                    index + 1 < len(actions) and "observation_ids" in actions[index + 1]
                )
                expected = (
                    self.tokenizer.eos_token_id
                    if tool_turn
                    else self.img_start_token_id
                )
                if not len(tokens) or tokens[-1].item() != expected:
                    raise ValueError(
                        "Expected a sampled EOS before a tool reply or <img> before an image"
                    )
                ids.append(tokens.to(initial.ids)[None])
                generate = not tool_turn
            else:
                if not generate:
                    raise ValueError("Expected a sampled <img> before image generation")
                endpoint = (
                    action["endpoint"].detach().to(device=self.device, dtype=self.dtype)
                )
                # U1 feeds the uncropped flow endpoint directly to the understanding encoder.
                mean = endpoint.new_tensor(IMAGENET_MEAN)[:, None, None]
                std = endpoint.new_tensor(IMAGENET_STD)[:, None, None]
                patches, grid = preprocess_pixel_values(
                    (endpoint * 0.5 + 0.5 - mean) / std, self.patch_size
                )
                pixels.append(patches)
                grids.append(grid)
                count = int(len(patches) * self.downsample_ratio**2)
                refill = initial.ids.new_full((1, count + 1), self.img_context_token_id)
                refill[0, -1] = self.img_end_token_id
                ids.append(refill)
                image_count += 1
                generate = False

        limit = cfg.max_images if cfg.rollout_mode == "interleaved" else 0
        if image_count + int(generate) > limit:
            raise ValueError("Interleaved trajectory exceeds max_images")
        prefix = Prefix(
            torch.cat(ids, dim=1),
            torch.cat(pixels) if pixels else None,
            torch.cat(grids) if grids else None,
            allow_image=image_count < limit,
            allow_tools=initial.allow_tools,
            allow_think=cfg.think_mode,
        )
        return self.image_prefixes(prefix, cfg) if generate else prefix

    def image_prefixes(self, positive: Prefix, cfg):
        from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.conversation import (
            get_conv_template,
        )

        edit = positive.grid is not None
        prefixes = {"cond": positive}
        for branch in guidance_branches(cfg, edit=edit)[1:]:
            # U1 negative branches omit the generation system message and think block.
            grid = positive.grid if branch == "image" else None
            pixels = positive.pixels if branch == "image" else None
            text = "".join(self._image_tokens(grid)) if grid is not None else ""
            template = get_conv_template(self.template)
            template.append_message(template.roles[0], text)
            template.append_message(template.roles[1], None)
            prefix = self._tokenize(template.get_prompt() + "<img>", pixels, grid)
            prefixes[branch] = prefix
        return prefixes

    def encode(self, prompt: dict, cfg) -> Prefix:
        from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.conversation import (
            get_conv_template,
        )
        from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.utils import (
            SYSTEM_MESSAGE_FOR_GEN,
        )

        conversation = prompt.get("prompt")
        tools = prompt.get("tools")
        if isinstance(conversation, str):
            messages = [{"role": "user", "content": conversation}]
        elif isinstance(conversation, list) and conversation:
            messages = [dict(message) for message in conversation]
        else:
            raise TypeError("Expected a string or a nonempty message list for prompt")
        images = prompt.get("image") or []
        if isinstance(images, (str, Path, bytes, Image.Image)):
            images = [images]
        placeholders = 0
        for message in messages:
            role = message.get("role")
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"Unsupported role {role!r}")
            if (
                role == "assistant"
                and message.get("tool_calls")
                and message.get("content") is None
            ):
                message["content"] = ""
            content = message.get("content")
            if not isinstance(content, str):
                raise TypeError("Expected normalized string message content")
            if any(token in content for token in ("<img>", "</img>", "<IMG_CONTEXT>")):
                raise ValueError("Use <image> placeholders for input images")
            placeholders += content.count("<image>")
        if images and not placeholders:
            user = next((m for m in messages if m["role"] == "user"), None)
            if user is None:
                raise ValueError(
                    "Input images require a user message or <image> placeholders"
                )
            user["content"] = "<image>\n" * len(images) + user["content"]
        elif placeholders != len(images):
            raise ValueError("Expected one <image> placeholder per input image")
        generate = cfg.rollout_mode == "image"
        pixels, grids = [], []
        for image in images:
            patches, shape = load_image_native(
                BytesIO(image) if isinstance(image, bytes) else image,
                self.patch_size,
                self.downsample_ratio,
                min_pixels=512**2 if generate else 256**2,
                max_pixels=min(2048**2, 4096**2 // len(images)),
            )
            pixels.append(patches)
            grids.append(shape)
        grid = torch.cat(grids) if grids else None
        if grid is not None:
            # Tool schemas and call arguments may also contain literal <image> strings.
            spans = self._image_tokens(grid)
            for message in messages:
                message["content"] = re.sub(
                    "<image>", lambda _: next(spans), message["content"]
                )

        template = get_conv_template(self.template)
        if generate:
            template.system_message = SYSTEM_MESSAGE_FOR_GEN
        elif cfg.rollout_mode == "interleaved":
            template.system_message = INTERLEAVE_SYSTEM_PROMPT
        if isinstance(conversation, str) and not tools:
            template.append_message(template.roles[0], messages[0]["content"])
            template.append_message(template.roles[1], None)
            query = template.get_prompt()
            if not cfg.think_mode:
                query += EMPTY_THINK
        else:
            if messages[0]["role"] != "system" and template.system_message:
                messages.insert(
                    0, {"role": "system", "content": template.system_message}
                )
            query = self.tokenizer.apply_chat_template(
                messages,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=cfg.think_mode,
            )
        if generate:
            query += "<think>\n" if cfg.think_mode else "<img>"
        return self._tokenize(
            query,
            torch.cat(pixels).to(device=self.device, dtype=self.dtype)
            if images
            else None,
            grid.to(self.device) if images else None,
            allow_tools=bool(tools),
        )

    def _image_tokens(self, grid):
        for count in (grid.prod(dim=1) * self.downsample_ratio**2).int().tolist():
            yield "<img>" + "<IMG_CONTEXT>" * count + "</img>"

    def _tokenize(self, query, pixels, grid, *, allow_tools=False):
        ids = self.tokenizer(query, add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ].to(self.device)
        return Prefix(ids, pixels, grid, allow_tools=allow_tools)
