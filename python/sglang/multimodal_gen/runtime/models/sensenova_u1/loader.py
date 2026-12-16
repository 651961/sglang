# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer

from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_tp_group,
)
from sglang.multimodal_gen.runtime.models import (  # noqa: F401
    sensenova_u1 as _sensenova_u1,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.precision_types import PRECISION_TO_TYPE


def load_model_and_tokenizer(
    model_path: str,
    server_args: ServerArgs,
) -> dict[str, Any]:
    dtype = PRECISION_TO_TYPE.get(
        server_args.pipeline_config.model_precision, torch.bfloat16
    )
    kwargs = {}
    if server_args.trust_remote_code:
        kwargs["trust_remote_code"] = True
    if server_args.revision is not None:
        kwargs["revision"] = server_args.revision
    device = get_local_torch_device()
    current_platform.set_device(device)
    return _load_modules(
        model_path,
        device,
        dtype,
        tp_group=get_tp_group() if server_args.tp_size > 1 else None,
        quantization=server_args.quantization,
        ignored_layers=server_args.quantization_ignored_layers,
        transformer_weights_path=server_args.transformer_weights_path,
        server_args=server_args,
        **kwargs,
    )


def _fp8_layers(path):
    with safe_open(path, framework="pt") as f:
        metadata = (f.metadata() or {}).get("quantization")
    if not metadata:
        return None
    config = json.loads(metadata)
    if not (
        config.get("schema") == "sensenova-w8a8-v2"
        and config.get("format") == "fp8"
        and config.get("granularity") == "per_output_channel"
        and config.get("layers")
    ):
        raise ValueError("Unsupported SenseNova-U1 quantization metadata")
    return set(config["layers"])


@torch.no_grad()
def _load_quantized(model, path, device, tp_group, *, fp8_layers=None):
    from sglang.multimodal_gen.runtime.loader.utils import _list_safetensors_files
    from sglang.multimodal_gen.runtime.loader.weight_utils import (
        default_weight_loader,
        safetensors_weights_iterator,
    )

    from .parallel import prepare_projections

    files = _list_safetensors_files(str(path))
    if not files:
        raise ValueError(f"Expected U1 safetensors weights at {path}")
    if fp8_layers is None:
        fp8_layers = _fp8_layers(files[0])
    quant_config = None
    if fp8_layers is None:
        from sglang.multimodal_gen.runtime.layers.quantization.modelopt_quant import (
            ModelOptFp4Config,
        )

        folder = Path(files[0]).parent
        for filename in ("hf_quant_config.json", "config.json"):
            config_path = folder / filename
            if config_path.is_file():
                config = json.loads(config_path.read_text())
                quant_config = ModelOptFp4Config.from_config(
                    config.get("quantization_config") or config
                )
                break
        if quant_config is None:
            raise ValueError("Expected U1 FP8 metadata or a ModelOpt NVFP4 config")
    prepare_projections(
        model, device, tp_group, None, fp8_layers=fp8_layers, quant_config=quant_config
    )
    params = dict(model.named_parameters())
    for name, tensor in safetensors_weights_iterator(files):
        param = params.pop(name, None)
        if param is None:
            raise ValueError(f"Unexpected or duplicate U1 weight: {name}")
        if fp8_layers and name.endswith(".weight_scale") and tensor.ndim == 2:
            tensor = tensor.squeeze(-1)
        if tensor.dtype != param.dtype and not {tensor.dtype, param.dtype} <= {
            torch.float32,
            torch.bfloat16,
            torch.float16,
        }:
            raise ValueError(f"Expected {param.dtype} for {name}, got {tensor.dtype}")
        loader = getattr(param, "weight_loader", default_weight_loader)
        loader(param, tensor)
    if params:
        raise ValueError(f"Missing U1 weights: {list(params)[:5]}")
    if quant_config is not None:
        for layer in model.language_model.model.layers.modules():
            if hasattr(layer, "quant_method"):
                layer.quant_method.process_weights_after_loading(layer)


def _load_modules(
    checkpoint,
    device,
    dtype,
    *,
    weights=None,
    strict=False,
    tp_group=None,
    quantization=None,
    ignored_layers=None,
    transformer_weights_path=None,
    server_args=None,
    **kwargs,
):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, **kwargs)
    fp8_layers = None
    if weights is None and not transformer_weights_path:
        # The upstream FP8 converter writes a single file with embedded metadata.
        local_file = Path(checkpoint) / "model.safetensors"
        if local_file.is_file() and (fp8_layers := _fp8_layers(local_file)):
            transformer_weights_path = local_file
    if transformer_weights_path and (weights is not None or quantization):
        raise ValueError(
            "U1 pre-quantized weights cannot be combined with live weights or online quantization"
        )
    if weights is None and not transformer_weights_path:
        model, info = AutoModel.from_pretrained(
            checkpoint, dtype=dtype, output_loading_info=True, **kwargs
        )
        if strict:
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
                if info.get(key):
                    raise ValueError(f"Incompatible U1 weights ({key}): {info[key]}")
    else:
        from transformers.initialization import no_init_weights

        from .neo_unify import NEOChatConfig, NEOChatModel

        # Build RoPE buffers on CPU without initializing a second set of weights.
        config = NEOChatConfig.from_pretrained(checkpoint, **kwargs)
        with no_init_weights():
            model = NEOChatModel._from_config(config, dtype=dtype)
        if transformer_weights_path:
            _load_quantized(
                model, transformer_weights_path, device, tp_group, fp8_layers=fp8_layers
            )
        else:
            state = {}
            for bucket in weights:
                for name, tensor in bucket.items():
                    if name in state:
                        raise ValueError(f"Duplicate weight: {name}")
                    state[name] = tensor.to(
                        "cpu" if tp_group is not None or quantization else device,
                        copy=True,
                    )
            model.load_state_dict(state, assign=True)
    if not transformer_weights_path and (
        tp_group is not None or quantization is not None
    ):
        from .parallel import prepare_projections

        prepare_projections(
            model, device, tp_group, quantization, ignored_layers=ignored_layers
        )
    if server_args is not None and server_args.num_gpus > 1:
        from sglang.multimodal_gen.runtime.loader.utils import set_default_torch_dtype

        from .parallel import configure_parallelism

        with set_default_torch_dtype(dtype):
            configure_parallelism(model, device, server_args)
    return {"model": model.to(device).eval(), "tokenizer": tokenizer}


def prepare_rollout_model(model, tokenizer):
    """Initialize U1.6-specific token masks only when rollout is requested."""
    from .processing import PromptEncoder

    if not (
        model.use_pixel_head
        and model.add_noise_scale_embedding
        and model.noise_scale_mode == "resolution"
    ):
        raise ValueError("Expected a U1.6 pixel head with resolution-dependent noise")
    model.tokenizer = tokenizer
    model.processor = PromptEncoder(
        tokenizer, model.config.to_dict(), model.device, model.dtype
    )


def load_rollout_model(
    checkpoint,
    *,
    weights=None,
    tp_group=None,
    quantization=None,
    transformer_weights_path=None,
):
    """Load a local checkpoint or live weight buckets on the current device."""
    modules = _load_modules(
        checkpoint,
        torch.device(current_platform.device_type),
        torch.bfloat16,
        weights=weights,
        tp_group=tp_group,
        quantization=quantization,
        transformer_weights_path=transformer_weights_path,
        strict=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    prepare_rollout_model(**modules)
    return modules["model"].requires_grad_(False)
