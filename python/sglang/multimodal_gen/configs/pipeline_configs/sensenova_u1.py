# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
from typing import ClassVar

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
    ModelDeploymentConfig,
)
from sglang.multimodal_gen.configs.sensenova_u1 import (
    RESOLUTION_ALIGNMENT,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType


def _component_residency_requests_offload(value) -> bool:
    if not value:
        return False
    if isinstance(value, dict):
        values = value.values()
    elif isinstance(value, str):
        values = value.split(",")
    else:
        values = value

    for raw_value in values:
        mode = str(raw_value).split("=", 1)[-1].strip().replace("_", "-").lower()
        if mode in ("component-offload", "layerwise-offload"):
            return True
    return False


def _set_compatible_runtime_defaults(server_args) -> None:
    compatible_defaults = {
        "component_residency": None,
        "cpu_offload_components": None,
        "dit_cpu_offload": False,
        "text_encoder_cpu_offload": False,
        "image_encoder_cpu_offload": False,
        "vae_cpu_offload": False,
        "dit_layerwise_offload": False,
        "layerwise_offload_components": None,
        "quantization_ignored_layers": None,
        "transformer_weights_path": None,
        "component_paths": {},
        "component_weights_paths": {},
        "component_quantizations": {},
        "component_quantization_ignored_layers": {},
        "component_precisions": {},
        "attention_backend": None,
        "component_attention_backends": {},
        "attention_backend_config": None,
    }
    for option, value in compatible_defaults.items():
        if not server_args.is_arg_explicitly_set(option):
            setattr(server_args, option, value)


def _resolve_transformer_options(server_args) -> None:
    # U1 shares one MoT decoder across text and image generation.
    for option, description in (
        ("component_paths", "component path overrides"),
        ("component_weights_paths", "component weight path overrides"),
        ("component_quantizations", "component quantization"),
        (
            "component_quantization_ignored_layers",
            "component quantization ignored layers",
        ),
    ):
        if set(getattr(server_args, option)) - {"transformer"}:
            raise ValueError(f"U1 {description} only support transformer")
    quant = server_args.component_quantizations.get("transformer")
    ignored = server_args.component_quantization_ignored_layers.get("transformer")
    if ignored and not quant:
        raise ValueError(
            "component quantization ignored layers require a component quantization"
        )
    if quant:
        if server_args.quantization not in (None, quant):
            raise ValueError("Conflicting U1 transformer quantization options")
        server_args.quantization = quant
    if ignored:
        server_args.quantization_ignored_layers = ignored
    online = server_args.quantization
    if server_args.quantization_ignored_layers and not online:
        raise ValueError("quantization ignored layers require online quantization")
    paths = {
        server_args.transformer_weights_path,
        server_args.component_paths.get("transformer"),
        server_args.component_weights_paths.get("transformer"),
    } - {None}
    if paths:
        if len(paths) != 1 or online:
            raise ValueError(
                "Specify one U1 checkpoint override without online quantization"
            )
        server_args.transformer_weights_path = paths.pop()
    if online not in (None, "fp8"):
        raise ValueError("SenseNova-U1 only supports online fp8 quantization")
    if server_args.quantization_overrides:
        raise ValueError("SenseNova-U1 does not support mixed quantization overrides")


@dataclass
class SenseNovaU1PipelineConfig(PipelineConfig):
    """Native SenseNova-U1 pipeline configuration."""

    task_type: ModelTaskType = ModelTaskType.T2I
    supported_task_types: ClassVar = (ModelTaskType.T2I, ModelTaskType.TI2I)
    model_precision: str = "bf16"
    should_use_guidance: bool = True
    supports_cfg_parallel: bool = True

    def calculate_condition_image_size(self, image, width, height):
        # U1 resizes each input to its patch grid during prompt encoding.
        return None

    def supports_dynamic_batching(self):
        return True

    def supports_dynamic_batching_for_request(self, batch) -> bool:
        params = batch.sampling_params
        return not (params.think_mode or params.rollout or params.image_path)

    def estimate_request_cost(self, batch) -> float:
        image_tokens = (int(batch.width) // RESOLUTION_ALIGNMENT) * (
            int(batch.height) // RESOLUTION_ALIGNMENT
        )
        cfg_branches = 2 if float(batch.guidance_scale) > 1 else 1
        return float(
            image_tokens
            * int(batch.num_inference_steps)
            * cfg_branches
            * int(batch.num_outputs_per_prompt)
        )

    def supports_disaggregation(self) -> bool:
        return False

    def supports_sequential_multi_output_inference(self):
        return True

    def validate_server_args(self, server_args) -> None:
        tp = server_args.tp_size or 1
        sp = server_args.sp_degree or 1
        cfg = (
            (server_args.cfg_parallel_degree or 2)
            if server_args.enable_cfg_parallel
            else 1
        )
        if tp * sp * cfg != server_args.num_gpus or cfg > 2 or tp not in (1, 2, 4, 8):
            raise ValueError(
                "SenseNova-U1 requires num_gpus = tp-size × sp-degree × CFG size (1 or 2)"
            )
        if server_args.use_fsdp_inference:
            replica = server_args.hsdp_replicate_dim
            shard = server_args.hsdp_shard_dim
            if shard is None or (
                shard == server_args.num_gpus
                and not server_args.is_arg_explicitly_set("hsdp_shard_dim")
            ):
                shard = server_args.num_gpus // (tp * replica)
            if shard < 2 or shard * replica * tp != server_args.num_gpus:
                raise ValueError(
                    "U1 FSDP requires at least two shards and num_gpus = HSDP replicas × shards × TP"
                )
            server_args.hsdp_shard_dim = shard
        if server_args.num_gpus > 1 and server_args.enable_breakable_cuda_graph:
            raise ValueError(
                "U1 multi-GPU inference does not support breakable CUDA graphs"
            )
        _set_compatible_runtime_defaults(server_args)
        _resolve_transformer_options(server_args)
        if server_args.enable_torch_compile:
            raise ValueError(
                "SenseNovaU1Pipeline does not support torch.compile yet. "
                "Please omit --enable-torch-compile."
            )
        if _component_residency_requests_offload(server_args.component_residency):
            raise ValueError(
                "SenseNovaU1Pipeline does not support component residency "
                "offload modes yet. Please omit --component-residency."
            )
        unsupported_runtime_options = {
            "cpu_offload_components": "CPU offload",
            "dit_cpu_offload": "DiT CPU offload",
            "text_encoder_cpu_offload": "text encoder CPU offload",
            "image_encoder_cpu_offload": "image encoder CPU offload",
            "vae_cpu_offload": "VAE CPU offload",
            "dit_layerwise_offload": "DiT layerwise offload",
            "layerwise_offload_components": "layerwise offload",
            "component_precisions": "component precision overrides",
            "attention_backend": "custom attention backends",
            "component_attention_backends": "component attention backends",
            "attention_backend_config": "attention backend config",
        }
        for option, description in unsupported_runtime_options.items():
            if getattr(server_args, option):
                raise ValueError(
                    f"SenseNovaU1Pipeline does not support {description} yet. "
                    f"Please omit --{option.replace('_', '-')}."
                )

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        return ModelDeploymentConfig(
            speed_mode_enable_torch_compile_by_default=False,
            keep_resident_min_available_gb=80,
            auto_enable_cfg_parallel=False,
            supports_cfg_parallel=True,
        )


def register():
    from sglang.multimodal_gen.configs.sample.sensenova_u1 import (
        SenseNovaU1SamplingParams,
    )
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=SenseNovaU1SamplingParams,
        pipeline_config_cls=SenseNovaU1PipelineConfig,
        hf_model_paths=[
            "sensenova/SenseNova-U1.5-8B-MoT",
            "sensenova/SenseNova-U1.6-8B-MoT",
        ],
    )
