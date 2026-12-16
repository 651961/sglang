# SPDX-License-Identifier: Apache-2.0
"""Text sampling and classifier-free guidance for SenseNova-U1."""

import torch

from sglang.multimodal_gen.configs.sensenova_u1 import (
    RESOLUTION_ALIGNMENT,
)

SUPPORT_FIELDS = (
    "rollout_support_ids",
    "rollout_support_log_probs",
    "rollout_support_lengths",
)


def _concat_support(steps):
    # Keep variable-length support per token without padding up to the vocabulary size.
    return {
        name: torch.cat(parts)
        for name, parts in zip(SUPPORT_FIELDS, zip(*steps, strict=True), strict=True)
    }


def _sample_distribution(
    logits: torch.Tensor, *, top_p: float, top_k: int
) -> torch.Tensor:
    vocab = logits.size(-1)
    if 0 < top_k < vocab:
        values, ids = logits.topk(top_k, sorted=top_p < 1)
    elif top_p < 1:
        values, ids = logits.sort(descending=True)
    else:
        return logits.log_softmax(-1)
    if top_p < 1:
        # SGLang's joint filter measures the nucleus on the original distribution.
        # The token that crosses the cutoff is still eligible.
        probs = logits.softmax(-1).gather(-1, ids)
        values = values.masked_fill(probs.cumsum(-1) - probs > top_p, -torch.inf)
    return torch.full_like(logits, -torch.inf).scatter_(-1, ids, values.log_softmax(-1))


@torch.no_grad()
def _pack_support(logp: torch.Tensor):
    """Store allowed tokens in ascending ID order, with one length per sampled row."""
    keep = logp != -torch.inf
    rows, ids = keep.nonzero(as_tuple=True)
    return ids.int(), logp[rows, ids].float(), keep.sum(-1, dtype=torch.int32)


def guidance_branches(cfg, *, edit: bool) -> tuple[str, ...]:
    """Return only the prefixes needed by this prompt, in evaluation order."""
    text = cfg.guidance_scale
    image = cfg.img_cfg_scale if edit else 1.0
    if text == image == 1:
        return ("cond",)
    if not edit or text == image:
        return ("cond", "uncond")
    if image == 1:
        return ("cond", "image")
    return ("cond", "image", "uncond")


def _project_base(cond, base):
    """CFG-Zero* projects the conditional velocity onto each baseline per sample."""
    dims = tuple(range(1, cond.ndim))
    negative = base.float()
    alpha = (cond.float() * negative).sum(dim=dims, keepdim=True) / (
        negative.square().sum(dim=dims, keepdim=True) + 1e-8
    )
    return base * alpha.to(base.dtype)


def apply_cfg(cond, base, scale, mode):
    if mode == "cfg_zero_star":
        base = _project_base(cond, base)
    guided = base + scale * (cond - base)
    if mode in ("none", "cfg_zero_star") or scale <= 1:
        return guided
    return _rescale(cond, guided, mode)


def _rescale(cond, guided, mode):
    shape = cond.shape
    if cond.ndim == 3:
        # Native T2I already packs each RGB patch into one row.
        dims = (1, 2) if mode == "global" else -1
    elif mode == "global":
        dims = (1, 2, 3)
    elif mode == "channel":
        # U1 treats each flattened RGB patch as one channel vector.
        b, c, h, w = shape
        if h % RESOLUTION_ALIGNMENT or w % RESOLUTION_ALIGNMENT:
            raise ValueError("Channel CFG requires complete 32x32 patches")
        tiles = (
            b,
            c,
            h // RESOLUTION_ALIGNMENT,
            RESOLUTION_ALIGNMENT,
            w // RESOLUTION_ALIGNMENT,
            RESOLUTION_ALIGNMENT,
        )
        cond, guided = cond.reshape(tiles), guided.reshape(tiles)
        dims = (1, 3, 5)
    else:
        raise ValueError(f"Unsupported cfg_norm: {mode!r}")
    dtype = (
        torch.float32
        if cond.ndim != 3 and cond.dtype in (torch.bfloat16, torch.float16)
        else cond.dtype
    )
    positive = torch.linalg.vector_norm(cond, dim=dims, keepdim=True, dtype=dtype)
    mixed = torch.linalg.vector_norm(guided, dim=dims, keepdim=True, dtype=dtype)
    scale = (positive / (mixed + 1e-8)).clamp(max=1)
    return (guided * scale.to(guided.dtype)).reshape(shape)


def guided_velocity(
    cfg,
    predictions: dict[str, torch.Tensor],
    times: torch.Tensor,
    *,
    edit: bool = False,
) -> torch.Tensor:
    """Combine [B,C,H,W] branch velocities at a separate U1 time per replay row."""
    cond = predictions["cond"]
    if len(predictions) == 1:
        return cond
    if (
        cond.ndim != 4
        or times.shape != (len(cond),)
        or any(v.shape != cond.shape for v in predictions.values())
    ):
        raise ValueError("Expected matching [B,C,H,W] predictions and [B] times")

    text = cfg.guidance_scale
    image = cfg.img_cfg_scale if "image" in predictions else 1.0
    if text == image == 1:
        return cond
    if "image" not in predictions or image == text or image == 1:
        base = (
            predictions["image"]
            if "image" in predictions and image != text
            else predictions["uncond"]
        )
        guided = apply_cfg(cond, base, text, cfg.cfg_norm)
    else:
        base, ref = predictions["uncond"], predictions["image"]
        if cfg.cfg_norm == "cfg_zero_star":
            base, ref = _project_base(cond, base), _project_base(cond, ref)
        guided = base + text * (cond - ref) + image * (ref - base)
        if cfg.cfg_norm in ("global", "channel") and max(text, image) > 1:
            guided = _rescale(cond, guided, cfg.cfg_norm)
    if cfg.cfg_norm == "cfg_zero_star":
        # Each generated image starts at t=0, including replayed rows.
        guided = guided.masked_fill(
            (times == 0).to(cond.device)[:, None, None, None], 0
        )
    lower, upper = cfg.cfg_interval
    if edit or cfg.rollout_mode == "interleaved":
        # U1 interleaved generation and editing use a zero start for full guidance.
        if lower == 0:
            return guided
        active = (times > lower) & (times < upper)
    else:
        # Native T2I includes both endpoints.
        if lower == 0 and upper == 1:
            return guided
        active = (times >= lower) & (times <= upper)
    return torch.where(active.to(cond.device)[:, None, None, None], guided, cond)


def sample_text(processor, request, generators, cfg, on_step, *, max_tokens):
    """Decode a text segment per generator, reusing slots in seed order."""
    limit = min(cfg.max_concurrent_samples, len(generators))
    first = request.start_decode(limit, max_tokens)
    group = getattr(request, "sampling_group", None)
    banned = request.banned_tokens
    stop = (processor.tokenizer.eos_token_id, processor.img_start_token_id)
    # Keep logprob widths fixed when image or tool tokens become eligible.
    width = first.size(-1) - processor.token_masks[False, False].numel()
    top_k = min(cfg.top_logprobs_num, width)
    shape = (limit, max_tokens)
    fields = {
        "sampled_token_ids": first.new_empty(shape, dtype=torch.long),
        "old_log_probs": first.new_empty(shape),
    }
    support = [[] for _ in range(limit)] if cfg.truncated else None
    if support is None and cfg.top_logprobs_num:
        fields["rollout_topk_token_ids"] = first.new_empty(
            (*shape, top_k), dtype=torch.long
        )
        fields["rollout_topk_log_probs"] = first.new_empty((*shape, top_k))

    active = {}
    ready = {}
    admitted = emitted = 0
    while emitted < len(generators):
        if on_step is not None:
            on_step()
        slots = sorted(active)
        if slots:
            positions = [active[s][2] - 1 for s in slots]
            last = fields["sampled_token_ids"][slots, positions]
            logits = request.decode(slots, last, positions)
        else:
            logits = first[:0]
        # Newly admitted seeds use the shared prefill for their first token.
        count = len(slots)
        for slot in range(limit):
            if slot not in active and admitted < len(generators):
                active[slot] = admitted, generators[admitted], 0
                admitted += 1
                slots.append(slot)
        if len(slots) > count:
            logits = torch.cat((logits, first.expand(len(slots) - count, -1)))
        logits.index_fill_(-1, banned, -torch.inf)
        if cfg.temperature == 0:
            # Greedy text must not advance the generator used for image noise.
            tokens = logits.argmax(-1)
        else:
            logp = _sample_distribution(
                logits / cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k
            )
            probs = logp.exp()
            tokens = torch.cat(
                [
                    torch.multinomial(probs[i], 1, generator=active[s][1])
                    for i, s in enumerate(slots)
                ]
            )
        # Advance each local RNG identically, then agree on stop/image tokens.
        if group is not None:
            tokens = group.broadcast(tokens)
        if cfg.temperature == 0:
            logp = torch.full_like(logits, -torch.inf).scatter_(1, tokens[:, None], 0)
        rows = slots, [active[s][2] for s in slots]
        fields["sampled_token_ids"][rows] = tokens
        fields["old_log_probs"][rows] = logp.gather(1, tokens[:, None]).squeeze(1)
        if support is not None:
            ids, values, lengths = _pack_support(logp)
            sizes = lengths.tolist()
            steps = zip(
                ids.split(sizes), values.split(sizes), lengths.split(1), strict=True
            )
            for slot, step in zip(slots, steps, strict=True):
                support[slot].append(step)
        elif "rollout_topk_token_ids" in fields:
            values, indices = logp.topk(top_k)
            fields["rollout_topk_token_ids"][rows] = indices
            fields["rollout_topk_log_probs"][rows] = values
        for slot, token in zip(slots, tokens.tolist(), strict=True):
            index, rng, length = active[slot]
            length += 1
            if token in stop or length == max_tokens:
                del active[slot]
                ready[index] = {k: v[slot, :length].clone() for k, v in fields.items()}
                if support is not None:
                    ready[index].update(_concat_support(support[slot]))
                    support[slot].clear()
            else:
                active[slot] = index, rng, length
        while emitted in ready:
            yield ready.pop(emitted)
            emitted += 1
