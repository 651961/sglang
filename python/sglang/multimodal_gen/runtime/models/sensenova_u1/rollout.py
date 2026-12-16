# SPDX-License-Identifier: Apache-2.0
"""SenseNova-U1 generation shared by the pipeline and local GPU callers."""

from collections.abc import Generator

import torch

from sglang.multimodal_gen.configs.sample.sensenova_u1 import SenseNovaU1SamplingParams
from sglang.multimodal_gen.runtime.post_training.flow_rollout_controller import (
    FlowRolloutController,
)

from .processing import calculate_image_size
from .sampling import sample_text


@torch.no_grad()
def generate(
    model,
    prompt: str | dict,
    cfg: SenseNovaU1SamplingParams,
    *,
    stream_turns: bool = False,
    on_step=None,
) -> Generator:
    """Yield trajectories in seed order, or resume one assistant turn via send()."""
    cfg.validate_rollout()
    if isinstance(prompt, str):
        prompt = {"prompt": prompt}
    if stream_turns and (cfg.rollout_mode == "image" or isinstance(cfg.seed, list)):
        raise ValueError("Tool turns require a single assistant text prefix")
    seeds = cfg.seed if isinstance(cfg.seed, list) else [cfg.seed]
    if stream_turns or cfg.rollout_mode == "interleaved":
        initial = model.processor.encode(prompt, cfg)
        for seed in seeds:
            turns = _turns(model, cfg, initial, seed, on_step)
            if stream_turns:
                yield from turns
            else:
                yield next(turns)[0]
        return

    generators = [
        torch.Generator(device=model.device).manual_seed(seed) for seed in seeds
    ]
    if cfg.rollout_mode == "image":
        requests = model.prefill(model.processor.encode_image(prompt, cfg))
        if cfg.think_mode:
            think_ids = model.extend_image_prefix(
                requests["cond"], cfg.max_new_tokens, on_step
            )
        limit = cfg.max_concurrent_samples
        for start in range(0, len(seeds), limit):
            batch = generators[start : start + limit]
            fields = _denoise(model, requests, batch, cfg, on_step)
            for i in range(len(batch)):
                image = {key: value[i] for key, value in fields.items()}
                if cfg.think_mode:
                    image["think_token_ids"] = think_ids
                yield [image]
    else:
        request = model.prefill(model.processor.encode(prompt, cfg))
        for text in sample_text(
            model.processor,
            request,
            generators,
            cfg,
            on_step,
            max_tokens=cfg.max_new_tokens,
        ):
            yield [text]


@torch.no_grad()
def _turns(model, cfg, initial, seed, on_step):
    prefix_seed = cfg.prefix_seed
    rng = torch.Generator(device=model.device).manual_seed(seed)
    text_rng = (
        torch.Generator(device=model.device).manual_seed(prefix_seed)
        if prefix_seed is not None
        else rng
    )
    remaining = cfg.max_new_tokens
    actions = []
    while remaining:
        prefix = model.processor.encode_interleaved(initial, actions, cfg)
        text = next(
            sample_text(
                model.processor,
                model.prefill(prefix),
                [text_rng],
                cfg,
                on_step,
                max_tokens=remaining,
            )
        )
        actions.append(text)
        tokens = text["sampled_token_ids"]
        remaining -= len(tokens)
        last = tokens[-1].item()
        text_rng = rng
        if last != model.processor.img_start_token_id:
            can_continue = bool(remaining and last == model.tokenizer.eos_token_id)
            observation = yield actions, can_continue
            if observation is None:
                return
            if not can_continue:
                raise ValueError("Cannot resume a completed generation")
            actions.append(
                {
                    "observation_ids": model.processor.encode_observation(
                        observation, think_mode=cfg.think_mode
                    )
                }
            )
            continue
        prefixes = model.processor.encode_interleaved(initial, actions, cfg)
        fields = _denoise(model, model.prefill(prefixes), [rng], cfg, on_step)
        actions.append({name: tensor[0] for name, tensor in fields.items()})
    yield actions, False


def _flow_controller(cfg, generators, grid, shape):
    indices = cfg.rollout_sde_step_indices
    if cfg.rollout_sde_type == "cps":
        # At sigma_next=0 CPS reduces to Euler. Its zero variance has no Gaussian density.
        last = cfg.num_inference_steps - 1
        indices = (
            list(range(last)) if indices is None else [i for i in indices if i != last]
        )

    def euler(model_output, sample, step_index):
        # Keep U1's exact time increments on the deterministic steps.
        return sample - (grid[step_index + 1] - grid[step_index]) * model_output

    return FlowRolloutController(
        sde_type=cfg.rollout_sde_type,
        noise_level=cfg.rollout_noise_level,
        log_prob_no_const=cfg.rollout_log_prob_no_const,
        debug_mode=cfg.rollout_debug_mode,
        sde_step_indices=indices,
        generator=generators,
        return_dit_trajectory=False,
        return_step_indices=None,
        # SP has already gathered the entire image before the pixel head.
        shard_for_sp=lambda _, x: x,
        gather_for_sp=lambda _, x: x,
        sigmas=1 - grid,
        latents_shape=tuple(shape),
        ode_transition=euler,
    )


def _denoise(model, requests, generators, cfg, on_step):
    steps = cfg.num_inference_steps
    selected = cfg.selected_steps
    width, height = cfg.width, cfg.height
    if cfg.pixel_budget is not None:
        width, height = calculate_image_size(cfg.pixel_budget, (width, height))
    device = model.device
    x = torch.stack(
        [
            torch.randn(3, height, width, generator=rng, device=device)
            for rng in generators
        ]
    )
    tile = int(model.patch_size / model.downsample_ratio)
    count = (height // tile) * (width // tile)
    x *= model._image_noise_scale(count)
    grid = torch.linspace(0, 1, steps + 1, device=device)
    if cfg.enable_timestep_shift:
        grid = model._apply_time_schedule(grid, count, cfg.timestep_shift)
    controller = None
    if cfg.rollout_sde_type != "ode":
        controller = _flow_controller(cfg, generators, grid, x.shape)
    offsets = {step: i for i, step in enumerate(selected)}
    fields = {}
    if selected:
        fields["sigmas"] = (1 - grid).expand(len(x), -1)
        fields["states"] = x.new_empty(len(x), len(selected), *x.shape[1:])
        fields["old_velocities"] = torch.empty_like(fields["states"])
        fields["times"] = x.new_empty(len(x), len(selected), 2)
    for step in range(steps):
        if on_step is not None:
            on_step()
        t, dt = grid[step], grid[step + 1] - grid[step]
        velocity = model.guided_velocities(requests, x, t.expand(len(x)), cfg)
        if step in offsets:
            index = offsets[step]
            fields["states"][:, index] = x
            fields["old_velocities"][:, index] = velocity
            fields["times"][:, index] = torch.stack((t, dt))
        if controller is None:
            x = x + dt * velocity
        else:
            # U1 predicts dx/dt. FlowRolloutController integrates dx/dsigma, sigma=1-t.
            x = controller.flow_sde_sampling(
                batch=None,
                model_output=-velocity,
                sample=x,
                current_sigma=controller.sigmas[step],
                next_sigma=controller.sigmas[step + 1],
                step_index=step,
            )
    if controller is not None:
        fields["rollout_log_probs"] = controller.collect_rollout_log_probs()
        if cfg.rollout_debug_mode:
            debug = controller.collect_rollout_debug_tensors(None)
            # Expose U1 velocities in the same convention as old_velocities.
            debug.rollout_model_outputs.neg_()
            fields.update(vars(debug))
    fields["endpoint"] = x
    return fields
