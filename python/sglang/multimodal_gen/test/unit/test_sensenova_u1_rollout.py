# SPDX-License-Identifier: Apache-2.0
"""CPU rollout tests using a tiny random U1 text backbone and an analytic flow."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.sensenova_u1 import (
    SenseNovaU1PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.sensenova_u1 import (
    SenseNovaU1SamplingParams,
)
from sglang.multimodal_gen.runtime.entrypoints.post_training import rollout_api
from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
    _build_response,
)
from sglang.multimodal_gen.runtime.entrypoints.post_training.utils import (
    _maybe_deserialize,
)
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify import (
    NEOChatModel,
    NEOLLMConfig,
    Qwen3ForCausalLM,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.processing import (
    Prefix,
    PromptEncoder,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.rollout import generate
from sglang.multimodal_gen.runtime.models.sensenova_u1.sampling import guided_velocity
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.sensenova_u1 import (
    SenseNovaU1GenerationStage,
)
from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
    select_output_rollout_trajectory,
)
from sglang.multimodal_gen.runtime.post_training.weights_updater import (
    _load_weights_into_module,
)


@pytest.fixture
def model():
    config = NEOLLMConfig(
        vocab_size=8,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=32,
        max_position_embeddings_hw=32,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        lm = Qwen3ForCausalLM(config).eval()
    # The analytic velocity below needs no vision tower or pixel decoder.
    model = NEOChatModel.__new__(NEOChatModel)
    torch.nn.Module.__init__(model)
    model.cfg_group = model.sp_group = None
    model.language_model = lm
    model.patch_size = 16
    model.downsample_ratio = 0.5
    model.noise_scale_mode = "resolution"
    model.noise_scale = model.noise_scale_max_value = 1.0
    model.noise_scale_base_image_seq_len = 1
    model.guided_velocities = Mock(
        side_effect=lambda requests, x, t, cfg: torch.ones_like(x)
    )
    special = {"<img>": 5, "<IMG_CONTEXT>": 6, "</img>": 7}
    model.tokenizer = SimpleNamespace(
        eos_token_id=0,
        get_added_vocab=lambda: special,
        convert_tokens_to_ids=lambda keys: [special[k] for k in keys],
    )
    model.processor = PromptEncoder(
        model.tokenizer,
        {
            "template": "test",
            "vision_config": {"patch_size": 16},
            "downsample_ratio": 0.5,
        },
        model.device,
        model.dtype,
    )
    return model.eval()


@pytest.mark.parametrize(
    "settings", [{"top_k": 3, "top_p": 0.9}, {"top_logprobs_num": 2}]
)
@pytest.mark.parametrize("limit", [1, 2])
def test_batch_matches_single_with_slot_reuse(model, settings, limit):
    model.processor.encode = Mock(
        return_value=Prefix(torch.tensor([[1, 2]]), None, None)
    )
    prompt = {"prompt": "test"}
    params = dict(rollout_mode="text", max_new_tokens=6, **settings)
    seeds = [2, 9, 1, 4, 7]
    model.prefill = Mock(wraps=model.prefill)
    cfg = SenseNovaU1SamplingParams(seed=seeds, max_concurrent_samples=limit, **params)
    batch = list(generate(model, prompt, cfg))
    model.processor.encode.assert_called_once_with(prompt, cfg)
    assert model.prefill.call_count == 1
    singles = [
        next(generate(model, prompt, SenseNovaU1SamplingParams(seed=seed, **params)))
        for seed in seeds
    ]
    torch.testing.assert_close(batch, singles, rtol=1e-5, atol=1e-6)
    for (action,) in batch:
        ids = action["sampled_token_ids"]
        assert not ids[:-1].eq(0).any()
        assert len(ids) == 6 or ids[-1] == 0
        assert (ids < 5).all()
        if "top_k" in settings:
            support = action["rollout_support_ids"].reshape(-1, 3)
            probs = action["rollout_support_log_probs"].reshape(-1, 3)
            assert action["rollout_support_lengths"].tolist() == [3] * len(ids)
            torch.testing.assert_close(probs.exp().sum(1), torch.ones(len(ids)))
            torch.testing.assert_close(
                probs[support == ids[:, None]], action["old_log_probs"]
            )
        else:
            assert action["rollout_topk_log_probs"].shape == (len(ids), 2)


def test_one_image_trajectory_per_seed(model):
    model.processor.encode_image = Mock(
        return_value={"cond": Prefix(torch.tensor([[1]]), None, None)}
    )
    seeds = [11, 2, 7]
    prompt = {"prompt": "test"}
    cfg = SenseNovaU1SamplingParams(
        seed=seeds,
        max_concurrent_samples=2,
        pixel_budget=32**2,
        num_inference_steps=2,
        guidance_scale=1,
        timestep_shift=1,
        rollout_return_step_indices=(0,),
    )
    results = list(generate(model, prompt, cfg))
    model.processor.encode_image.assert_called_once()
    for seed, (image,) in zip(seeds, results, strict=True):
        noise = torch.randn(3, 32, 32, generator=torch.Generator().manual_seed(seed))
        torch.testing.assert_close(image["states"], noise[None])
        torch.testing.assert_close(image["endpoint"], noise + 1)


def test_interleaved_tool_budget_and_selected_steps(model):
    initial = Prefix(torch.tensor([[1]]), None, None)
    processor = model.processor
    processor.encode = Mock(return_value=initial)
    processor.encode_observation = Mock(return_value=torch.tensor([2]))
    processor.image_prefixes = lambda prefix, cfg: {"cond": prefix}
    # Force <img>, EOS, then two text tokens after the tool reply.
    tokens = iter([5, 0, 3, 4])

    def logits(*args):
        return torch.nn.functional.one_hot(torch.tensor([next(tokens)]), 8).float()

    model.prefill = lambda prefix: SimpleNamespace(
        start_decode=logits,
        decode=logits,
        banned_tokens=torch.empty(0, dtype=torch.long),
    )
    cfg = SenseNovaU1SamplingParams(
        rollout_mode="interleaved",
        temperature=0,
        max_new_tokens=4,
        pixel_budget=32**2,
        num_inference_steps=4,
        timestep_shift=1,
        guidance_scale=1,
        rollout_return_step_indices=(2, 0),
    )
    turns = generate(model, {"prompt": "test"}, cfg, stream_turns=True)
    actions, can_continue = next(turns)
    assert can_continue
    text, image, eos = actions
    assert text["sampled_token_ids"].tolist() == [5]
    assert eos["sampled_token_ids"].tolist() == [0]
    torch.testing.assert_close(image["times"], torch.tensor([[0.5, 0.25], [0.0, 0.25]]))
    assert image["old_velocities"].eq(1).all()
    middle, start = image["states"]
    torch.testing.assert_close(middle, start + 0.5)
    torch.testing.assert_close(image["endpoint"], start + 1)
    actions, can_continue = turns.send("result")
    assert not can_continue
    assert actions[-2]["observation_ids"].tolist() == [2]
    assert actions[-1]["sampled_token_ids"].tolist() == [3, 4]
    processor.encode.assert_called_once()


@pytest.mark.parametrize("steps", [(1, 1), (-1,), (4,)])
def test_invalid_rollout_return_step_indices(steps):
    with pytest.raises(ValueError, match="rollout_return_step_indices"):
        SenseNovaU1SamplingParams(
            num_inference_steps=4, rollout_return_step_indices=steps
        )


def test_rollout_stops_before_cancelled_denoising_step(model):
    model.processor.encode_image = Mock(
        return_value={"cond": Prefix(torch.tensor([[1]]), None, None)}
    )
    on_step = Mock(side_effect=[None, RuntimeError("cancelled")])
    prompt = {"prompt": "test"}
    cfg = SenseNovaU1SamplingParams(pixel_budget=32**2, num_inference_steps=3)
    with pytest.raises(RuntimeError, match="cancelled"):
        next(generate(model, prompt, cfg, on_step=on_step))
    model.guided_velocities.assert_called_once()


@pytest.mark.parametrize(
    "interval, expected",
    [((0, 0.5), [2, 2, 2]), ((0.25, 0.75), [1, 2, 1])],
)
def test_interleaved_guidance_window(interval, expected):
    """U1 uses full guidance for a zero start and excludes both other endpoints."""
    cfg = SenseNovaU1SamplingParams(
        rollout_mode="interleaved", guidance_scale=2, cfg_interval=interval
    )
    cond = torch.ones(3, 1, 1, 1)
    predictions = {"cond": cond, "image": torch.zeros_like(cond)}
    velocity = guided_velocity(cfg, predictions, torch.tensor([0.25, 0.5, 0.75]))
    torch.testing.assert_close(
        velocity.flatten(), torch.tensor(expected, dtype=cond.dtype)
    )


def test_rollout_api_image_steps(model, monkeypatch):

    model.processor.encode_image = Mock(
        return_value={"cond": Prefix(torch.tensor([[1]]), None, None)}
    )
    stage = SenseNovaU1GenerationStage(model, model.tokenizer)
    args = SimpleNamespace(
        attention_backend_config=None,
        enable_trace=False,
        pipeline_config=SenseNovaU1PipelineConfig(),
    )

    async def forward(req):
        assert not args.pipeline_config.supports_dynamic_batching_for_request(req)
        return stage.forward(req, args)

    monkeypatch.setattr(rollout_api, "get_global_server_args", lambda: args)
    monkeypatch.setattr(
        rollout_api,
        "build_sampling_params",
        lambda request_id, **kw: SenseNovaU1SamplingParams(request_id=request_id, **kw),
    )
    monkeypatch.setattr(
        rollout_api, "async_scheduler_client", SimpleNamespace(forward=forward)
    )
    req = rollout_api.RolloutRequest(
        prompt="test",
        width=64,
        height=32,
        num_inference_steps=4,
        seed=5,
        guidance_scale=1,
        rollout_return_step_indices=[2, 0],
    )
    response = asyncio.run(rollout_api.rollout_generate(req))
    (sample,) = _maybe_deserialize(msgspec.msgpack.decode(response.body))
    assert "actions" not in sample
    trajectory = sample["dit_trajectory"]
    noise = torch.randn(3, 32, 64, generator=torch.Generator().manual_seed(5))
    mid, start, endpoint = trajectory["latents"]
    torch.testing.assert_close(start, noise)
    torch.testing.assert_close(mid, noise + 0.25)
    torch.testing.assert_close(endpoint, noise + 1)
    torch.testing.assert_close(trajectory["timesteps"], torch.tensor([0.25, 0.0]))
    assert trajectory["sigmas"].shape == (5,)
    assert sample["rollout_debug_tensors"]["rollout_model_outputs"].eq(1).all()
    torch.testing.assert_close(
        sample["generated_output"], ((endpoint + 1) / 2).clamp(0, 1)
    )


def test_text_output_merge_and_slice(model):

    model.processor.encode = Mock(
        return_value=Prefix(torch.tensor([[1, 2]]), None, None)
    )
    model.tokenizer.decode = lambda ids, **kwargs: str(ids.tolist())
    stage = SenseNovaU1GenerationStage(model, model.tokenizer)
    outputs = []
    for count in [1, 4]:
        cfg = SenseNovaU1SamplingParams(
            prompt="test",
            rollout=True,
            rollout_mode="text",
            max_new_tokens=count,
            temperature=0,
        )
        outputs.append(stage.forward(Req(sampling_params=cfg), SimpleNamespace()))
    merged = GPUWorker._merge_expanded_output_batches(outputs)
    samples = _build_response("id", "test", 42, True, merged)
    for i, sample in enumerate(samples):
        selected = select_output_rollout_trajectory(merged.rollout_trajectory_data, i)
        (action,) = _maybe_deserialize(sample.actions)
        torch.testing.assert_close([action], selected.actions[0])
        assert sample.generated_output == str(action["sampled_token_ids"].tolist())
        assert action["rollout_support_lengths"].eq(1).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rollout_sde_type": "sde", "rollout_noise_level": 0},
        {"rollout_sde_type": "cps", "rollout_noise_level": 1.1},
        {"rollout_sde_type": "sde", "rollout_sde_step_indices": [0, 0]},
        {"rollout_sde_type": "sde", "rollout_sde_step_indices": [-1]},
        {"rollout_sde_step_indices": [0]},
        {"rollout_return_denoising_env": True},
        {"rollout_mode": "unknown"},
        {"rollout_mode": "text", "think_mode": True},
        {"rollout_mode": "text", "rollout_sde_type": "sde"},
    ],
)
def test_unsupported_rollout_options(kwargs):
    with pytest.raises(ValueError):
        SenseNovaU1SamplingParams(rollout=True, **kwargs)


def test_reload_checks_all_weights_before_copy(model):
    state = model.state_dict()
    first, *_, last = state
    before = state[first].clone()
    replacement = {**state, first: before + 1, last: state[last].double()}
    with pytest.raises(ValueError, match="Incompatible tensor"):
        model.update_weights_from_tensor(replacement)
    torch.testing.assert_close(state[first], before)
    replacement[last] = state[last]
    model.update_weights_from_tensor(replacement)
    torch.testing.assert_close(state[first], before + 1)


def test_edit_preserves_input_and_disables_batching():
    pipeline = SenseNovaU1PipelineConfig()
    cfg = SenseNovaU1SamplingParams(image_path=["input.png"], width=64, height=32)
    assert cfg.resolve_task_type(pipeline).name == "TI2I"
    assert pipeline.calculate_condition_image_size(None, 64, 32) is None
    assert not pipeline.supports_dynamic_batching_for_request(Req(sampling_params=cfg))


@pytest.mark.parametrize(
    "mode, options, enabled, budget",
    [
        ("image", {}, False, 128),
        ("image", {"think_mode": True}, True, 1024),
        ("interleaved", {}, True, 8192),
        ("interleaved", {"think_mode": False}, False, 128),
        ("interleaved", {"max_new_tokens": 23}, True, 23),
    ],
)
def test_think_defaults_after_request_merge(mode, options, enabled, budget):
    args = dict(rollout=True, rollout_mode=mode, **options)
    direct = SenseNovaU1SamplingParams(**args)
    merged = SenseNovaU1SamplingParams()
    merged._merge_with_user_params(direct, explicit_fields=set(args))
    for cfg in (direct, merged):
        assert cfg.think_mode is enabled
        assert cfg.max_new_tokens == budget


def test_think_prompt_and_special_tokens(model):
    tokenizer = Mock(eos_token_id=0)
    added = {"<img>": 5, "<IMG_CONTEXT>": 6, "</img>": 7, "<think>": 3, "</think>": 4}
    tokenizer.get_added_vocab.return_value = added
    tokenizer.convert_tokens_to_ids.side_effect = lambda keys: [added[k] for k in keys]
    tokenizer.return_value = {"input_ids": torch.tensor([[1, 2]])}
    processor = PromptEncoder(
        tokenizer,
        {
            "template": "neo1_0",
            "vision_config": {"patch_size": 16},
            "downsample_ratio": 0.5,
        },
        model.device,
        model.dtype,
    )
    for enabled in (True, False):
        cfg = SenseNovaU1SamplingParams(rollout_mode="interleaved", think_mode=enabled)
        prompt = {"prompt": "test"}
        initial = processor.encode(prompt, cfg)
        query = tokenizer.call_args.args[0]
        assert query.endswith(
            "<|im_start|>assistant\n" if enabled else "<think>\n\n</think>\n\n"
        )
        prefix = processor.encode_interleaved(initial, [], cfg)
        banned = processor.banned_tokens(prefix).tolist()
        assert (3 in banned) == (4 in banned) == (not enabled)
        assert 5 not in banned and 6 in banned
        cfg = SenseNovaU1SamplingParams(think_mode=enabled, guidance_scale=1)
        processor.encode_image(prompt, cfg)
        assert tokenizer.call_args.args[0].endswith(
            "<think>\n" if enabled else "<think>\n\n</think>\n\n<img>"
        )


def test_edit_think_extends_only_positive_cache(model):
    model.template = "neo1_0"
    model.processor.encode_image = Mock(
        return_value={
            "cond": Prefix(torch.tensor([[1, 2]]), None, None),
            "image": Prefix(torch.tensor([[2]]), None, None),
        }
    )
    tokenizer = Mock()
    tokenizer.convert_tokens_to_ids.side_effect = {
        "<|im_end|>": 0,
        "</think>": 4,
    }.__getitem__
    tokenizer.return_value = {"input_ids": torch.tensor([[3, 5]])}
    model.tokenizer = tokenizer
    cfg = SenseNovaU1SamplingParams(
        rollout=True,
        think_mode=True,
        max_new_tokens=3,
        width=32,
        height=32,
        num_inference_steps=1,
        seed=[1, 2],
    )
    with torch.no_grad():
        model.language_model.lm_head.weight.zero_()
        model.language_model.lm_head.weight[4].copy_(
            model.prefill(Prefix(torch.tensor([[1, 2]]), None, None)).hidden[0]
        )
    results = list(generate(model, "test", cfg))
    assert [a[0]["think_token_ids"].tolist() for a in results] == [[4], [4]]
    tokenizer.assert_called_once_with(
        "\n\n<img>", return_tensors="pt", add_special_tokens=False
    )
    requests = model.guided_velocities.call_args.args[0]
    assert (
        requests["cond"].cache.get_seq_length()
        == requests["cond"].next_time.item()
        == 5
    )
    assert requests["image"].cache.get_seq_length() == 1


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("row", [False, True])
@torch.no_grad()
def test_tp_projections_and_refresh(fp8, row):
    from sglang.multimodal_gen.runtime.models.sensenova_u1.parallel import _projection
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        load_weights_into_model,
    )

    linear = torch.nn.Linear(32, 32, bias=False)
    x = torch.randn(2, 32)
    shards = []
    for rank in range(2):
        group = SimpleNamespace(
            world_size=2, rank_in_group=rank, all_reduce=lambda x: x
        )
        layer = _projection(linear, row, torch.device("cpu"), group, fp8)
        assert layer.weight.shape == ((32, 16) if row else (16, 32))
        if fp8:
            assert layer.weight.dtype == torch.float8_e4m3fn
        shards.append(layer)
    for step in range(2):
        if step:
            linear.weight.mul_(1.35)
            for layer in shards:
                load_weights_into_model(
                    linear.state_dict().items(), dict(layer.named_parameters())
                )
        parts = [
            layer(x.chunk(2, dim=-1)[rank] if row else x)
            for rank, layer in enumerate(shards)
        ]
        actual = sum(parts) if row else torch.cat(parts, dim=-1)
        expected = linear(x)
        if fp8:
            assert (
                torch.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
                > 0.995
            )
        else:
            torch.testing.assert_close(actual, expected)


def test_fp8_reload_and_cache(model):
    from sglang.multimodal_gen.runtime.models.sensenova_u1.parallel import (
        prepare_projections,
    )

    original = model.state_dict()
    prepare_projections(model, torch.device("cpu"), None, "fp8")
    prefix = Prefix(torch.tensor([[1, 2]]), None, None)
    before = model.prefill(prefix).hidden
    model.update_weights_from_tensor(original)
    torch.testing.assert_close(model.prefill(prefix).hidden, before)
    assert (
        model.language_model.model.layers[0].self_attn.q_proj_mot_gen.weight.dtype
        == torch.float8_e4m3fn
    )


def test_sequence_parallel_excludes_prompt_padding():
    from sglang.multimodal_gen.runtime.models.sensenova_u1.parallel import attend_image

    keys = torch.tensor([[1, 9, 9], [2, 3, 4]])[:, :, None, None]
    layer = SimpleNamespace(
        flash_prefix_len=3,
        flash_total_len=7,
        flash_actual_seq_lengths_kv=[5, 7],
        flash_k_cache=keys,
        flash_v_cache=keys,
        flash_cache_layout="BSND",
    )
    attention = SimpleNamespace(
        forward_with_replicated_kv_prefix=lambda q, pk, pv, k, v: (
            q + pv.sum(dim=1, keepdim=True)
        )
    )
    local = torch.zeros(2, 2, 1, 1)
    output = attend_image(attention, layer, local, local, local)
    assert output.flatten().tolist() == [1, 1, 9, 9]


def test_replica_synchronizes_text_stop(model):
    model.processor.encode = Mock(return_value=Prefix(torch.tensor([[1]]), None, None))
    group = SimpleNamespace(broadcast=Mock(side_effect=torch.zeros_like))
    model.language_model.sampling_group = group
    cfg = SenseNovaU1SamplingParams(
        rollout_mode="text", temperature=0, max_new_tokens=3
    )
    (text,) = next(generate(model, "test", cfg))
    group.broadcast.assert_called_once()
    assert text["sampled_token_ids"].tolist() == [0]
    assert text["old_log_probs"].tolist() == [0.0]


@pytest.mark.parametrize("mode", ["sde", "cps"])
def test_stochastic_rollout_per_seed_and_density(model, mode):
    model.processor.encode_image = Mock(
        return_value={"cond": Prefix(torch.tensor([[1]]), None, None)}
    )
    params = dict(
        rollout=True,
        width=32,
        height=32,
        num_inference_steps=4,
        rollout_sde_type=mode,
        rollout_sde_step_indices=[1, 3],
        rollout_debug_mode=True,
        rollout_return_dit_trajectory=True,
    )
    seeds = [7, 15]
    cfg = SenseNovaU1SamplingParams(seed=seeds, max_concurrent_samples=2, **params)
    results = list(generate(model, "test", cfg))
    for seed, (image,) in zip(seeds, results, strict=True):
        single = SenseNovaU1SamplingParams(seed=seed, **params)
        torch.testing.assert_close(image, next(generate(model, "test", single))[0])
        x = image["states"]
        mean = image["rollout_prev_sample_means"]
        std = image["rollout_noise_std_devs"].view(-1, 1, 1, 1)
        active = std.flatten() > 0
        assert active.tolist() == [False, True, False, mode == "sde"]
        y = torch.cat((x[1:], image["endpoint"][None]))
        torch.testing.assert_close(y, mean + std * image["rollout_variance_noises"])
        # The analytic U1 velocity is +1 in t and -1 in sigma.
        sigma, nxt = image["sigmas"][1:3]
        if mode == "sde":
            diffusion = cfg.rollout_noise_level**2 * sigma / (1 - sigma)
            drift = diffusion * x[1] / (2 * sigma) - (
                1 + diffusion * (1 - sigma) / (2 * sigma)
            )
            expected = x[1] + drift * (nxt - sigma)
        else:
            expected = (x[1] + sigma) * (1 - nxt) + (x[1] - (1 - sigma)) * (
                nxt.square() - std[1].square()
            ).sqrt()
        torch.testing.assert_close(mean[1], expected)
        logp = image["rollout_log_probs"]
        assert logp[~active].eq(0).all()
        density = torch.distributions.Normal(mean[active], std[active])
        torch.testing.assert_close(
            logp[active], density.log_prob(y[active]).mean((1, 2, 3))
        )
        torch.testing.assert_close(
            image["rollout_model_outputs"], image["old_velocities"]
        )


def test_cfg_zero_star_replay_and_edit():
    cfg = SenseNovaU1SamplingParams(
        rollout=True, cfg_norm="cfg_zero_star", guidance_scale=3, img_cfg_scale=2
    )
    cond = torch.tensor([2.0, 3.0]).repeat(2, 1).view(2, 1, 1, 2)
    pred = {"cond": cond, "uncond": torch.tensor([4.0, 0.0]).expand_as(cond)}
    times = torch.tensor([0.0, 0.5])
    velocity = guided_velocity(cfg, pred, times)
    torch.testing.assert_close(velocity.flatten(), torch.tensor([0.0, 0.0, 2.0, 9.0]))
    pred["image"] = torch.tensor([0.0, 5.0]).expand_as(cond)
    velocity = guided_velocity(cfg, pred, times)
    torch.testing.assert_close(velocity.flatten(), torch.tensor([0.0, 0.0, 4.0, 6.0]))

    cfg.cfg_interval = (0, 0.25)
    times = torch.tensor([0.25, 0.5])
    torch.testing.assert_close(
        guided_velocity(cfg, pred, times, edit=True).flatten(),
        torch.tensor([4.0, 6.0, 4.0, 6.0]),
    )
    del pred["image"]
    torch.testing.assert_close(
        guided_velocity(cfg, pred, times).flatten(), torch.tensor([2.0, 9.0, 2.0, 3.0])
    )


def test_stochastic_rollout_empty_steps_matches_ode(model):
    model.processor.encode_image = Mock(
        return_value={"cond": Prefix(torch.tensor([[1]]), None, None)}
    )
    params = dict(rollout=True, width=32, height=32, num_inference_steps=3, seed=9)
    ode = SenseNovaU1SamplingParams(**params)
    sde = SenseNovaU1SamplingParams(
        **params, rollout_sde_type="sde", rollout_sde_step_indices=[]
    )
    (expected,) = next(generate(model, "test", ode))
    (image,) = next(generate(model, "test", sde))
    assert torch.equal(image["endpoint"], expected["endpoint"])
    assert image["rollout_log_probs"].eq(0).all()


@pytest.mark.parametrize("comfy", [False, True])
def test_u16_lora_mapping_merge_and_restore(model, tmp_path, monkeypatch, comfy):
    from safetensors.torch import save_file

    from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
    from sglang.multimodal_gen.runtime.pipelines.sensenova_u1 import SenseNovaU1Pipeline
    from sglang.multimodal_gen.runtime.pipelines_core.lora import (
        pipeline as lora_pipeline,
    )

    monkeypatch.setattr(
        lora_pipeline, "get_local_torch_device", lambda: torch.device("cpu")
    )
    cfg = SenseNovaU1PipelineConfig()
    args = SimpleNamespace(
        stage_deployment=None,
        comfyui_mode=False,
        quantization=None,
        disagg_role=RoleType.MONOLITHIC,
        pipeline_config=cfg,
        tp_size=1,
        lora_path=None,
        lora_nickname="default",
        lora_paths=None,
        lora_target_modules=None,
        max_device_loras=2,
        allow_request_lora_paths=False,
        enable_torch_compile=False,
    )
    pipeline = SenseNovaU1Pipeline(
        str(tmp_path),
        args,
        loaded_modules={"model": model, "tokenizer": model.tokenizer},
        executor=Mock(),
    )
    layer = model.language_model.model.layers[0]
    original = layer.self_attn.q_proj_mot_gen.weight.detach().clone()
    text = layer.self_attn.q_proj.weight.detach().clone()
    prefix = "diffusion_model.layers.0." if comfy else "language_model.model.layers.0."
    adapter = {}
    for path, target in [
        (
            "self_attn.q_proj" if comfy else "self_attn.q_proj_mot_gen",
            layer.self_attn.q_proj_mot_gen,
        ),
        ("mlp.up_proj" if comfy else "mlp_mot_gen.up_proj", layer.mlp_mot_gen.up_proj),
    ]:
        key = prefix + path
        adapter[key + ".lora_down.weight"] = torch.ones(2, target.in_features)
        adapter[key + ".lora_up.weight"] = torch.ones(target.out_features, 2)
        adapter[key + ".alpha"] = torch.tensor(1.0)
    path = tmp_path / "lora.safetensors"
    save_file(adapter, str(path))
    pipeline.set_lora("test", str(path), strength=0.5, merge_mode="merge")
    torch.testing.assert_close(layer.self_attn.q_proj_mot_gen.weight, original + 0.5)
    torch.testing.assert_close(layer.self_attn.q_proj.weight, text)
    assert layer.mlp_mot_gen.up_proj.merged

    name = "language_model.model.layers.0.self_attn.q_proj_mot_gen.weight"
    with pytest.raises(ValueError, match="Unmerge LoRA"):
        _load_weights_into_module(model, [(name, text)])
    pipeline.unmerge_lora_weights()
    assert torch.equal(layer.self_attn.q_proj_mot_gen.weight, original)
    _load_weights_into_module(model, [(name, text)])
    assert torch.equal(layer.self_attn.q_proj_mot_gen.weight, text)


@pytest.mark.parametrize("row", [False, True])
@torch.no_grad()
def test_tp_fp8_lora_delta(row):
    from sglang.multimodal_gen.runtime.models.sensenova_u1.parallel import (
        U1FP8LinearWithLoRA,
        _projection,
    )

    layer = torch.nn.Linear(32, 32, bias=False)
    x = torch.randn(2, 32)
    down, up = torch.randn(2, 32), torch.randn(32, 2)
    parts = []
    for rank in range(2):
        group = SimpleNamespace(
            world_size=2, rank_in_group=rank, all_reduce=lambda y: y
        )
        proj = U1FP8LinearWithLoRA(
            _projection(layer, row, torch.device("cpu"), group, True)
        )
        inputs = x.chunk(2, dim=-1)[rank] if row else x
        base = proj(inputs)
        proj.set_lora_weights(down, up, merge_weights=False)
        parts.append(proj(inputs) - base)
    delta = sum(parts) if row else torch.cat(parts, dim=-1)
    torch.testing.assert_close(delta, x @ down.T @ up.T, atol=1e-5, rtol=1e-5)


def test_component_fp8_and_ignored_layers(model):
    from sglang.multimodal_gen.runtime.models.sensenova_u1.parallel import (
        prepare_projections,
    )

    prepare_projections(
        model, torch.device("cpu"), None, "fp8", ignored_layers=["self_attn.q_proj"]
    )
    attention = model.language_model.model.layers[0].self_attn
    assert attention.q_proj.weight.dtype == torch.float32
    assert attention.q_proj_mot_gen.weight.dtype == torch.float8_e4m3fn


@pytest.mark.parametrize("missing_scale", [False, True])
def test_serialized_fp8(model, tmp_path, missing_scale):
    import json

    from safetensors.torch import save_file

    from sglang.multimodal_gen.runtime.models.sensenova_u1.loader import _load_quantized

    prefix = "language_model.model.layers.0.self_attn.q_proj_mot_gen"
    metadata = dict(
        schema="sensenova-w8a8-v2",
        format="fp8",
        granularity="per_output_channel",
        layers={prefix: {}},
    )
    weights = model.state_dict()
    weight = torch.randn_like(weights[prefix + ".weight"]).to(torch.float8_e4m3fn)
    scale = torch.linspace(0.01, 0.02, weight.size(0))
    weights[prefix + ".weight"] = weight
    if not missing_scale:
        weights[prefix + ".weight_scale"] = scale[:, None]
    save_file(
        weights,
        tmp_path / "model.safetensors",
        metadata={"quantization": json.dumps(metadata)},
    )
    if missing_scale:
        with pytest.raises(ValueError, match="Missing U1 weights"):
            _load_quantized(model, tmp_path, torch.device("cpu"), None)
        return
    _load_quantized(model, tmp_path, torch.device("cpu"), None)
    layer = model.get_submodule(prefix)
    assert torch.equal(layer.weight.view(torch.uint8), weight.view(torch.uint8))
    torch.testing.assert_close(layer.weight_scale, scale)
    x = torch.randn(2, weight.size(1))
    torch.testing.assert_close(
        layer(x),
        torch.nn.functional.linear(x, weight.float() * scale[:, None], layer.bias),
    )

    # A live refresh must replace both FP8 bytes and scales under an active adapter.
    from sglang.multimodal_gen.runtime.models.sensenova_u1.parallel import (
        U1FP8LinearWithLoRA,
    )

    wrapped = U1FP8LinearWithLoRA(layer)
    model.set_submodule(prefix, wrapped)
    wrapped.set_lora_weights(torch.ones(1, 32), torch.ones(32, 1), merge_weights=False)
    delta = wrapped(x) - layer(x)
    assert delta.abs().max() > 0
    updated = torch.ones_like(weight, dtype=torch.bfloat16)
    _load_weights_into_module(model, [(prefix + ".weight", updated)])
    torch.testing.assert_close(
        wrapped(x), torch.nn.functional.linear(x, updated.float(), layer.bias) + delta
    )


def test_modelopt_nvfp4_weights(model, tmp_path, monkeypatch):
    import json

    from safetensors.torch import save_file

    from sglang.multimodal_gen.runtime.layers.quantization import modelopt_quant
    from sglang.multimodal_gen.runtime.models.sensenova_u1.loader import _load_quantized

    # Exercise the packed checkpoint loader on CPU up to backend-specific layout conversion.
    monkeypatch.setattr(
        modelopt_quant.current_platform, "get_device_capability", lambda: None
    )
    process = Mock()
    monkeypatch.setattr(
        modelopt_quant.ModelOptFp4LinearMethod, "_process_backend_weights", process
    )
    prefix = "language_model.model.layers.0.self_attn.q_proj_mot_gen"
    layers = [
        n
        for n, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear) and n != prefix
    ]
    config = dict(
        quantization_config=dict(quant_algo="NVFP4", group_size=16, ignore=layers)
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = model.state_dict()
    weights[prefix + ".weight"] = torch.full((32, 16), 0x12, dtype=torch.uint8)
    weights[prefix + ".weight_scale"] = torch.ones(32, 2).to(torch.float8_e4m3fn)
    weights[prefix + ".weight_scale_2"] = torch.tensor(0.5)
    weights[prefix + ".input_scale"] = torch.tensor(0.25)
    save_file(weights, tmp_path / "model.safetensors")
    _load_quantized(model, tmp_path, torch.device("cpu"), None)
    layer = model.get_submodule(prefix)
    process.assert_called_once()
    assert torch.equal(layer.weight, weights[prefix + ".weight"])
    assert layer.alpha.item() == 0.125
