# SPDX-License-Identifier: Apache-2.0
"""Tensor parallel and quantized projections for the dense U1 MoT backbone."""

import torch

from sglang.multimodal_gen.runtime.distributed import tensor_model_parallel_all_reduce
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import WeightOnlyFP8LinearWithLoRA
from sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8 import (
    FP8_WEIGHT_DTYPE,
    WeightOnlyFP8ColumnParallelLinear,
    WeightOnlyFP8Linear,
    WeightOnlyFP8RowParallelLinear,
)
from sglang.srt.layers.quantization.utils import is_layer_skipped

FP8_LINEAR_TYPES = (
    WeightOnlyFP8Linear,
    WeightOnlyFP8ColumnParallelLinear,
    WeightOnlyFP8RowParallelLinear,
)


def projection_output(module, args, output):
    # U1 consumes tensors, whereas SGLang parallel linears may return (output, bias).
    return output[0] if isinstance(output, tuple) else output


class U1FP8LinearWithLoRA(WeightOnlyFP8LinearWithLoRA):
    """Apply the local LoRA delta before reducing row-parallel outputs."""

    def __init__(self, layer):
        super().__init__(layer)
        self.row_parallel = isinstance(layer, WeightOnlyFP8RowParallelLinear)
        if self.row_parallel:
            layer.reduce_results = False

    def slice_lora_a_weights(self, A):
        layer = self.base_layer
        if self.row_parallel:
            return A.chunk(layer.tp_size, 1)[layer.tp_rank].contiguous()
        return A

    def slice_lora_b_weights(self, B):
        layer = self.base_layer
        if isinstance(layer, WeightOnlyFP8ColumnParallelLinear):
            return B.chunk(layer.tp_size, 0)[layer.tp_rank]
        return B

    def forward(self, x):
        # Keep FP8 storage dequantization outside the compiled LoRA GEMM.
        output = self.base_layer(x)
        if not self.disable_lora:
            output = self._add_lora_delta(output, x, self._runtime_lora_scale())
        if self.row_parallel:
            output = tensor_model_parallel_all_reduce(
                output, tp_group=self.base_layer.tp_group
            )
        return self._add_lora_output_offset(output)


@torch.no_grad()
def _load_fp8(layer, param, weight):
    """Quantize only the local shard, including on live BF16 weight refresh."""
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("U1 FP8 expects unquantized floating-point weights")
    if weight.shape != param.full_shape:
        raise ValueError(f"Expected {param.full_shape}, got {weight.shape}")
    if isinstance(layer, WeightOnlyFP8ColumnParallelLinear):
        weight = weight.chunk(layer.tp_size, 0)[layer.tp_rank]
    elif isinstance(layer, WeightOnlyFP8RowParallelLinear):
        weight = weight.chunk(layer.tp_size, 1)[layer.tp_rank]
    weight = weight.to(param.device).float()
    limit = torch.finfo(FP8_WEIGHT_DTYPE).max
    scale = (weight.abs().amax(dim=1) / limit).clamp_min_(1e-12)
    param.copy_((weight / scale[:, None]).clamp_(-limit, limit))
    layer.weight_scale.copy_(scale)


def _projection(
    source, row, device, group, fp8, *, serialized=False, prefix="", quant_config=None
):
    from functools import partial

    size = (source.in_features, source.out_features)
    dtype = source.weight.dtype
    bias = source.bias is not None
    with torch.device(device):
        if not fp8:
            kwargs = dict(
                bias=bias, params_dtype=dtype, prefix=prefix, quant_config=quant_config
            )
            if group is None:
                layer = ReplicatedLinear(*size, **kwargs)
            else:
                cls = RowParallelLinear if row else ColumnParallelLinear
                layer = cls(*size, tp_group=group, **kwargs)
            layer.register_forward_hook(projection_output)
        else:
            kwargs = dict(bias=bias, compute_dtype=dtype)
            if group is None:
                layer = WeightOnlyFP8Linear(*size, **kwargs)
            elif row:
                layer = WeightOnlyFP8RowParallelLinear(*size, tp_group=group, **kwargs)
            else:
                layer = WeightOnlyFP8ColumnParallelLinear(
                    *size, gather_output=False, tp_group=group, **kwargs
                )
            # The dequant cache replaces the Parameter and loses its live loader.
            layer._fp8_dequant_decided = True
            # Serialized FP8 uses the original loader for its packed bytes and scale.
            # Subsequent updates supply a full, unquantized projection.
            layer.weight.weight_update_loader = partial(_load_fp8, layer)
            layer.weight.weight_loader_dtype = dtype
    for name, value in source.named_parameters():
        param = getattr(layer, name)
        param.full_shape = value.shape
        if serialized:
            continue
        if fp8 and name == "weight":
            param.weight_update_loader(param, value)
        elif hasattr(param, "weight_loader"):
            param.weight_loader(param, value)
        else:
            param.copy_(value)
    return layer


@torch.no_grad()
def prepare_projections(
    model,
    device,
    tp_group,
    quantization,
    *,
    ignored_layers=None,
    fp8_layers=None,
    quant_config=None,
):
    """Shard on the host before moving the remaining replicated weights."""
    if quantization not in (None, "fp8"):
        raise ValueError("SenseNova-U1 only supports online fp8 quantization")
    tp = tp_group.world_size if tp_group is not None else 1
    config = model.language_model.config
    if any(
        n % tp
        for n in (
            config.num_attention_heads,
            config.num_key_value_heads,
            config.intermediate_size,
        )
    ):
        raise ValueError(
            "U1 attention heads, KV heads and MLP width must be divisible by tp_size"
        )
    blocks = model.language_model.model.layers
    serialized = fp8_layers is not None or quant_config is not None
    for name, source in list(blocks.named_modules()):
        if not isinstance(source, torch.nn.Linear):
            continue
        prefix = f"language_model.model.layers.{name}"
        fp8 = (
            prefix in fp8_layers
            if fp8_layers is not None
            else quantization == "fp8"
            and not is_layer_skipped(prefix, ignored_layers or [])
        )
        if not fp8 and tp_group is None and quant_config is None:
            continue
        row = name.endswith((".o_proj", ".o_proj_mot_gen", ".down_proj"))
        layer = _projection(
            source,
            row,
            device,
            tp_group,
            fp8,
            serialized=serialized,
            prefix=prefix,
            quant_config=quant_config,
        )
        blocks.set_submodule(name, layer)
    model.language_model.sampling_group = tp_group


def configure_parallelism(model, device, args):
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_cfg_group,
        get_replica_group,
        get_sp_group,
    )
    from sglang.multimodal_gen.runtime.layers.attention import USPAttention
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    from .neo_unify import effective_attn_backend

    model.language_model.sampling_group = get_replica_group()
    if args.enable_cfg_parallel:
        model.cfg_group = get_cfg_group()
    blocks = model.language_model.model.layers
    if args.sp_degree > 1:
        model.sp_group = get_sp_group()
        config = model.language_model.config
        heads = config.num_attention_heads // args.tp_size
        kv_heads = config.num_key_value_heads // args.tp_size
        if args.kv_gather_degree == 1 and kv_heads % args.ulysses_degree:
            raise ValueError(
                "U1 KV heads per TP rank must be divisible by ulysses_degree"
            )
        backend = None
        if args.ring_degree > 1:
            backend = AttentionBackendEnum.FA
        elif effective_attn_backend() == "sdpa":
            backend = AttentionBackendEnum.TORCH_SDPA
        for block in blocks:
            block.self_attn.sp_attention = USPAttention(
                heads,
                config.head_dim,
                num_kv_heads=kv_heads,
                global_num_heads=config.num_attention_heads,
                required_attention_backend=backend,
            )
    if args.use_fsdp_inference:
        from torch.distributed import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        # SGLang orders ranks with TP innermost. Only gather identical TP slices.
        mesh = init_device_mesh(
            device.type,
            (
                args.hsdp_replicate_dim,
                args.hsdp_shard_dim,
                args.tp_size,
            ),
            mesh_dim_names=("replicate", "shard", "tp"),
        )["replicate", "shard"]
        # Only decoder blocks run through __call__; embeddings and LM head are
        # also accessed directly by prefill and incremental decoding.
        for block in blocks:
            fully_shard(
                block.to(device).requires_grad_(False),
                mesh=mesh,
                reshard_after_forward=True,
            )
        # One root shares the all-gather streams between blocks. Keep the
        # directly accessed embeddings and norms outside the sharded groups.
        decoder = model.language_model.model
        replicated = set(decoder.parameters()) - set(blocks.parameters())
        fully_shard(
            decoder, mesh=mesh, ignored_params=replicated, reshard_after_forward=True
        )


def attend_image(attention, layer, q, k, v):
    """Attend to the valid prompt prefix and the distributed image tokens."""
    prefix = layer.flash_prefix_len
    lengths = layer.flash_actual_seq_lengths_kv
    keys, values = layer.flash_k_cache, layer.flash_v_cache
    right_aligned = layer.flash_cache_layout == "BNSD"
    if right_aligned:
        keys, values = keys.transpose(1, 2), values.transpose(1, 2)

    def attend(batch, length):
        span = slice(prefix - length, prefix) if right_aligned else slice(length)
        return attention.forward_with_replicated_kv_prefix(
            q[batch], keys[batch, span], values[batch, span], k[batch], v[batch]
        )

    # The cache includes room for the full image, even on sequence shards.
    if lengths is None or min(lengths) == layer.flash_total_len:
        return attend(slice(None), prefix)
    image_tokens = layer.flash_total_len - prefix
    return torch.cat(
        [
            attend(slice(i, i + 1), length - image_tokens)
            for i, length in enumerate(lengths)
        ]
    )
