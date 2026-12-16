# SPDX-License-Identifier: Apache-2.0
import math
from dataclasses import dataclass, field
from typing import Any

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.sensenova_u1 import (
    DEFAULT_CFG_INTERVAL,
    DEFAULT_CFG_NORM,
    DEFAULT_ENABLE_TIMESTEP_SHIFT,
    DEFAULT_T_EPS,
    DEFAULT_TIMESTEP_SHIFT,
    RESOLUTION_ALIGNMENT,
    SENSENOVA_U1_CFG_NORM_CHOICES,
    SENSENOVA_U1_REQUEST_EXTRA_KEY,
)
from sglang.multimodal_gen.configs.task_type import DataType

_PUBLIC_OVERRIDE_FIELDS = {
    "prompt",
    "prompt_path",
    "height",
    "width",
    "num_inference_steps",
    "guidance_scale",
    "num_outputs_per_prompt",
    "seed",
    "save_output",
    "output_path",
    "output_file_name",
    "output_quality",
    "output_compression",
    "quality",
    "profile",
    "profile_all_stages",
    "num_profiled_timesteps",
    "perf_dump_path",
}


@dataclass
class SenseNovaU1SamplingParams(SamplingParams):
    data_type: DataType = field(default=DataType.IMAGE, init=False)
    height: int = 2048
    width: int = 2048
    num_frames: int = 1
    fps: int = 1
    num_inference_steps: int = 50
    guidance_scale: float = 4.0
    cfg_norm: str = DEFAULT_CFG_NORM
    timestep_shift: float = DEFAULT_TIMESTEP_SHIFT
    enable_timestep_shift: bool = DEFAULT_ENABLE_TIMESTEP_SHIFT
    cfg_interval: tuple[float, float] = DEFAULT_CFG_INTERVAL
    t_eps: float = DEFAULT_T_EPS
    think_mode: bool | None = None
    negative_prompt: None = field(default=None, init=False)

    # Preserve the native U1 sampler unless stochastic rollout is requested.
    rollout_sde_type: str = "ode"
    rollout_mode: str = "image"
    max_images: int = 2
    prefix_seed: int | None = None
    max_concurrent_samples: int = 1
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_new_tokens: int | None = None
    top_logprobs_num: int = 0
    pixel_budget: int | None = None
    img_cfg_scale: float = 1.0

    @property
    def truncated(self):
        return self.temperature == 0 or self.top_p < 1.0 or self.top_k != -1

    @property
    def selected_steps(self) -> list[int] | range:
        if self.rollout_return_step_indices is not None:
            return self.rollout_return_step_indices
        return range(
            self.num_inference_steps if self.rollout_return_dit_trajectory else 0
        )

    @classmethod
    def supported_override_fields(cls) -> set[str]:
        return set(_PUBLIC_OVERRIDE_FIELDS)

    @classmethod
    def get_cli_args(cls, args):
        cli_args = super().get_cli_args(args)
        return {
            key: value
            for key, value in cli_args.items()
            if key in _PUBLIC_OVERRIDE_FIELDS
        }

    def __post_init__(self) -> None:
        # The HTTP merge starts with an already initialized image configuration.
        explicit = getattr(self, "_explicit_fields", None)
        if self.think_mode is None or (
            explicit is not None and "think_mode" not in explicit
        ):
            self.think_mode = self.rollout_mode == "interleaved"
        if self.max_new_tokens is None or (
            explicit is not None and "max_new_tokens" not in explicit
        ):
            self.max_new_tokens = 128
            if self.think_mode:
                self.max_new_tokens = (
                    8192 if self.rollout_mode == "interleaved" else 1024
                )
        if isinstance(self.cfg_interval, list):
            self.cfg_interval = tuple(float(x) for x in self.cfg_interval)
        super().__post_init__()

    def _validate(self) -> None:
        super()._validate()
        if self.temperature < 0 or not math.isfinite(self.temperature):
            raise ValueError("temperature must be finite and nonnegative")
        if self.rollout_mode not in ("image", "text", "interleaved"):
            raise ValueError("rollout_mode must be image, text or interleaved")
        if not isinstance(self.think_mode, bool):
            raise ValueError("think_mode must be a boolean")
        if self.rollout or self.image_path:
            self.validate_rollout()
        if self.pixel_budget is not None and (
            type(self.pixel_budget) is not int
            or self.pixel_budget < RESOLUTION_ALIGNMENT**2
        ):
            raise ValueError("pixel_budget must fit at least one 32x32 patch")
        if self.prefix_seed is not None and (
            type(self.prefix_seed) is not int or self.prefix_seed < 0
        ):
            raise ValueError("prefix_seed must be a nonnegative integer")
        if not 0 <= self.img_cfg_scale < math.inf:
            raise ValueError("img_cfg_scale must be finite and nonnegative")
        if (
            type(self.top_p) not in (float, int)
            or not 0 < self.top_p <= 1
            or type(self.top_k) is not int
            or (self.top_k != -1 and self.top_k < 1)
        ):
            raise ValueError("Expected top_p in (0, 1] and top_k positive or -1")
        for name in (
            "max_new_tokens",
            "max_images",
            "max_concurrent_samples",
            "top_logprobs_num",
        ):
            value = getattr(self, name)
            minimum = 0 if name == "top_logprobs_num" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.num_inference_steps is None or not 0 < self.timestep_shift < math.inf:
            raise ValueError("Expected positive num_inference_steps and timestep_shift")
        for name in ("rollout_return_step_indices", "rollout_sde_step_indices"):
            indices = getattr(self, name) or []
            if any(
                type(i) is not int or not 0 <= i < self.num_inference_steps
                for i in indices
            ) or len(set(indices)) != len(indices):
                raise ValueError(
                    f"{name} must be distinct zero-based denoising step indices"
                )

        if (
            self.width % RESOLUTION_ALIGNMENT != 0
            or self.height % RESOLUTION_ALIGNMENT != 0
        ):
            raise ValueError(
                "SenseNova-U1 requires width and height to be divisible by "
                f"{RESOLUTION_ALIGNMENT}, got "
                f"{self.width}x{self.height}."
            )
        if self.num_frames != 1:
            raise ValueError(
                f"SenseNova-U1 is an image model and requires num_frames=1, got {self.num_frames}."
            )
        if self.cfg_norm not in SENSENOVA_U1_CFG_NORM_CHOICES:
            raise ValueError(
                f"cfg_norm must be one of {SENSENOVA_U1_CFG_NORM_CHOICES}, "
                f"got {self.cfg_norm!r}"
            )
        if len(self.cfg_interval) != 2:
            raise ValueError("cfg_interval must contain exactly two values")
        start, end = self.cfg_interval
        if not 0.0 <= float(start) <= float(end) <= 1.0:
            raise ValueError(
                f"cfg_interval must satisfy 0 <= start <= end <= 1, got {self.cfg_interval!r}"
            )

    def _validate_with_pipeline_config(self, pipeline_config):
        super()._validate_with_pipeline_config(pipeline_config)
        if not self.rollout and self.rollout_mode != "image":
            raise ValueError(
                "Text and interleaved pipeline requests require rollout=True"
            )

    def validate_rollout(self) -> None:
        if self.rollout_sde_type == "ode":
            if self.rollout_sde_step_indices:
                raise ValueError("rollout_sde_step_indices requires sde or cps")
        elif self.rollout_mode == "text":
            raise ValueError(
                "Stochastic image rollout requires image or interleaved mode"
            )
        elif self.rollout_noise_level == 0 and not self.rollout_log_prob_no_const:
            raise ValueError(
                "Stochastic log probabilities require positive rollout_noise_level"
            )
        elif self.rollout_sde_type == "cps" and self.rollout_noise_level > 1:
            raise ValueError("CPS requires rollout_noise_level in [0, 1]")
        if self.rollout_return_denoising_env:
            raise ValueError(
                "SenseNova-U1 does not support rollout_return_denoising_env"
            )
        if self.think_mode and self.rollout_mode == "text":
            raise ValueError("think_mode requires image or interleaved generation")

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        extra[SENSENOVA_U1_REQUEST_EXTRA_KEY] = {
            "cfg_norm": self.cfg_norm,
            "timestep_shift": self.timestep_shift,
            "enable_timestep_shift": self.enable_timestep_shift,
            "cfg_interval": tuple(self.cfg_interval),
            "t_eps": self.t_eps,
            "think_mode": self.think_mode,
        }
        return extra
