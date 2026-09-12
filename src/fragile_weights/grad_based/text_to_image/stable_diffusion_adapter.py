"""Stable Diffusion 1.x adapter for fragile-weight experiments."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self, TypedDict, cast

import torch
import torch.nn as nn
from diffusers import StableDiffusionPipeline
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from fragile_weights.common import util
from fragile_weights.common.dataloader_params import TextToImageDataloaderParams
from fragile_weights.common.text_to_image_util import make_text_to_image_dataloader
from fragile_weights.common.util import log
from fragile_weights.grad_based.base.model_adapter import BaseModelAdapter
from fragile_weights.grad_based.base.parameter_filters import ParamFilter


class StableDiffusionBatch(TypedDict):
    noisy_latents: torch.Tensor
    timesteps: torch.Tensor
    encoder_hidden_states: torch.Tensor
    target: torch.Tensor


@dataclass(frozen=True)
class StableDiffusionAdapterConfig:
    dataset: str
    dataset_name: str | None
    dataset_split: str
    image_column: str
    caption_column: str
    streaming: bool
    streaming_cache_dir: Path
    streaming_cache_rounding: int
    prompt: str
    negative_prompt: str | None
    height: int
    width: int
    calib_samples: int
    calib_bs: int
    act_samples: int
    act_bs: int
    eval_samples: int
    eval_bs: int
    act_topk_k: int | None
    all_grads_on_collection: bool
    seed: int
    guidance_scale: float
    inference_steps: int

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any] | object
    ) -> StableDiffusionAdapterConfig:
        values = util.config_to_dict(config)
        result = cls(
            dataset=str(values.get("dataset", "reach-vb/pokemon-blip-captions")),
            dataset_name=values.get("dataset_name"),
            dataset_split=str(values.get("dataset_split", "train")),
            image_column=str(values.get("image_column", "image")),
            caption_column=str(values.get("caption_column", "text")),
            streaming=bool(values.get("streaming", False)),
            streaming_cache_dir=Path(
                values.get("streaming_cache_dir", ".dataset_cache")
            ),
            streaming_cache_rounding=int(values.get("streaming_cache_rounding", 1000)),
            prompt=str(values.get("prompt", "a photograph of an astronaut")),
            negative_prompt=values.get("negative_prompt"),
            height=int(values.get("height", 512)),
            width=int(values.get("width", 512)),
            calib_samples=int(values["calib_samples"]),
            calib_bs=int(values["calib_bs"]),
            act_samples=int(values["act_samples"]),
            act_bs=int(values["act_bs"]),
            eval_samples=int(values["eval_samples"]),
            eval_bs=int(values["eval_bs"]),
            act_topk_k=values["act_topk_k"],
            all_grads_on_collection=bool(values.get("all_grads_on_collection", False)),
            seed=int(values.get("seed", 0)),
            guidance_scale=float(values.get("guidance_scale", 7.5)),
            inference_steps=int(values.get("inference_steps", 20)),
        )
        result.validate()
        log.info("StableDiffusionAdapterConfig: %s", result)
        return result

    def dataloader_params(
        self, *, offset: int, n_samples: int, batch_size: int
    ) -> TextToImageDataloaderParams:
        return TextToImageDataloaderParams(
            path=self.dataset,
            name=self.dataset_name,
            split=self.dataset_split,
            image_column=self.image_column,
            caption_column=self.caption_column,
            offset=offset,
            n_samples=n_samples,
            batch_size=batch_size,
            seed=self.seed,
            streaming=self.streaming,
            streaming_cache_dir=self.streaming_cache_dir,
            streaming_cache_rounding=self.streaming_cache_rounding,
        )

    def validate(self) -> None:
        if self.calib_samples < 1:
            raise ValueError("calib_samples must be positive")
        for name, value in (
            ("calib_bs", self.calib_bs),
            ("act_bs", self.act_bs),
            ("eval_bs", self.eval_bs),
            ("inference_steps", self.inference_steps),
        ):
            if value < 1:
                raise ValueError(f"{name} must be positive")
        if self.act_samples < 0 or self.eval_samples < 0:
            raise ValueError("act_samples and eval_samples cannot be negative")
        if self.height < 8 or self.width < 8:
            raise ValueError("height and width must be at least 8")
        if self.height % 8 or self.width % 8:
            raise ValueError("height and width must be divisible by 8")
        if self.act_samples and self.act_topk_k is None:
            raise ValueError("act_topk_k is required when act collection is enabled")
        if self.streaming_cache_rounding < 1:
            raise ValueError("streaming_cache_rounding must be positive")


def stable_diffusion_dim_reduction(
    model_name: str, module_name: str, activations: torch.Tensor
) -> torch.Tensor:
    """Reduce batch and spatial/token dimensions while retaining channels."""
    del model_name
    if activations.ndim == 2:
        dims = (0,)
    elif activations.ndim == 3:
        dims = (0, 1)
    elif activations.ndim == 4:
        dims = (0, 2, 3)
    else:
        raise ValueError(
            f"unsupported activation shape for {module_name}: "
            f"{tuple(activations.shape)}"
        )
    return activations.abs().amax(dim=dims)


def _unet_device_and_dtype(unet: nn.Module) -> tuple[torch.device, torch.dtype]:
    parameter = next(unet.parameters())
    return parameter.device, parameter.dtype


def stable_diffusion_forward(
    unet: nn.Module, batch: StableDiffusionBatch
) -> torch.Tensor:
    device, dtype = _unet_device_and_dtype(unet)
    output = unet(
        batch["noisy_latents"].to(device=device, dtype=dtype),
        batch["timesteps"].to(device=device),
        encoder_hidden_states=batch["encoder_hidden_states"].to(
            device=device, dtype=dtype
        ),
        return_dict=True,
    )
    sample = getattr(output, "sample", None)
    if not isinstance(sample, torch.Tensor):
        raise TypeError("Stable Diffusion UNet did not return a tensor sample")
    return sample


def stable_diffusion_loss(pipeline: Any, batch: StableDiffusionBatch) -> torch.Tensor:
    prediction = stable_diffusion_forward(pipeline.unet, batch)
    target = batch["target"].to(device=prediction.device, dtype=prediction.dtype)
    return nn.functional.mse_loss(prediction.float(), target.float())


def evaluate_denoising_loss(
    unet: nn.Module, dataloader: Iterable[StableDiffusionBatch]
) -> dict[str, float | int]:
    total_loss = 0.0
    total_samples = 0
    was_training = unet.training
    unet.eval()
    try:
        with torch.inference_mode():
            for batch in dataloader:
                prediction = stable_diffusion_forward(unet, batch)
                target = batch["target"].to(
                    device=prediction.device, dtype=prediction.dtype
                )
                batch_size = prediction.shape[0]
                total_loss += (
                    float(
                        nn.functional.mse_loss(
                            prediction.float(), target.float(), reduction="mean"
                        )
                    )
                    * batch_size
                )
                total_samples += batch_size
    finally:
        unet.train(was_training)
    if total_samples == 0:
        raise ValueError("evaluation dataloader is empty")
    return {"denoising_mse": total_loss / total_samples, "n_samples": total_samples}


def _make_dataloader(
    samples: list[StableDiffusionBatch], batch_size: int
) -> DataLoader:
    # DataLoader supports indexable sequences at runtime, but its annotation
    # requires the nominal Dataset type.
    dataset = cast(Dataset[StableDiffusionBatch], samples)
    return DataLoader(dataset, batch_size=batch_size)


class StableDiffusionModelAdapter(BaseModelAdapter):
    """Adapter targeting the UNet in a Stable Diffusion 1.x pipeline."""

    def __init__(
        self,
        pipeline: StableDiffusionPipeline,
        param_filter: ParamFilter,
        config: StableDiffusionAdapterConfig,
        *,
        load_dataset: bool = True,
    ) -> None:
        # Diffusers exposes the pipeline through a conditional dummy/real-class
        # union whose dummy variant omits its dynamically registered components.
        self.pipeline: Any = pipeline
        self.config = config
        self.image_transform = transforms.Compose(
            [
                transforms.Resize(
                    (config.height, config.width),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ]
        )
        grad_dataloader: Iterable[StableDiffusionBatch] = ()
        act_dataloader = None
        self.eval_dataloader = None
        if load_dataset:
            grad_samples = self._make_samples(
                config.dataloader_params(
                    offset=0,
                    n_samples=config.calib_samples,
                    batch_size=config.calib_bs,
                )
            )
            grad_dataloader = _make_dataloader(grad_samples, config.calib_bs)
            if config.act_samples:
                act_samples = self._make_samples(
                    config.dataloader_params(
                        offset=config.calib_samples,
                        n_samples=config.act_samples,
                        batch_size=config.act_bs,
                    )
                )
                act_dataloader = _make_dataloader(act_samples, config.act_bs)
            if config.eval_samples:
                eval_samples = self._make_samples(
                    config.dataloader_params(
                        offset=config.calib_samples + config.act_samples,
                        n_samples=config.eval_samples,
                        batch_size=config.eval_bs,
                    )
                )
                self.eval_dataloader = _make_dataloader(eval_samples, config.eval_bs)
        super().__init__(
            full_model=self.pipeline,
            target_model=self.pipeline.unet,
            param_filter=param_filter,
            grad_dataloader=grad_dataloader,
            grad_loss_fn=stable_diffusion_loss,
            act_dataloader=act_dataloader,
            act_topk_k=config.act_topk_k,
            act_dim_reduction_fn=stable_diffusion_dim_reduction,
            act_forward_fn=stable_diffusion_forward,
            all_grads_on_collection=config.all_grads_on_collection,
        )

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | object,
        *,
        load_dataset: bool = True,
    ) -> Self:
        values = util.config_to_dict(config)
        adapter_config = StableDiffusionAdapterConfig.from_config(values)
        dtype = util.torch_dtype(values.get("dtype", "float32"))
        pipeline: Any = StableDiffusionPipeline.from_pretrained(
            str(values.get("model", "stable-diffusion-v1-5/stable-diffusion-v1-5")),
            dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        requested_device = str(values.get("device_map", "auto"))
        if requested_device == "auto":
            if torch.backends.mps.is_available():
                requested_device = "mps"
            elif torch.cuda.is_available():
                requested_device = "cuda"
            else:
                requested_device = "cpu"
        pipeline.to(requested_device)
        pipeline.set_progress_bar_config(disable=True)
        pipeline.unet.eval()
        pipeline.vae.eval()
        pipeline.text_encoder.eval()
        return cls(
            pipeline,
            ParamFilter.from_config(values),
            adapter_config,
            load_dataset=load_dataset,
        )

    def _encode_prompts(self, prompts: list[str]) -> torch.Tensor:
        tokenizer = self.pipeline.tokenizer
        input_ids = tokenizer(
            prompts,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids
        text_device = next(self.pipeline.text_encoder.parameters()).device
        with torch.inference_mode():
            hidden_states = self.pipeline.text_encoder(
                input_ids.to(text_device), return_dict=False
            )[0]
        return hidden_states.detach().cpu()

    def _make_samples(
        self, params: TextToImageDataloaderParams
    ) -> list[StableDiffusionBatch]:
        input_dataloader = make_text_to_image_dataloader(params, self.image_transform)
        generator = torch.Generator(device="cpu").manual_seed(
            self.config.seed + (params.offset or 0)
        )
        scheduler = cast(
            DDPMScheduler,
            DDPMScheduler.from_config(self.pipeline.scheduler.config),
        )
        vae_device, vae_dtype = _unet_device_and_dtype(self.pipeline.vae)
        scaling_factor = float(self.pipeline.vae.config.scaling_factor)
        samples: list[StableDiffusionBatch] = []
        for input_batch in input_dataloader:
            images = input_batch["images"].to(device=vae_device, dtype=vae_dtype)
            with torch.inference_mode():
                # Posterior mode avoids consuming global RNG state and keeps the
                # calibration examples identical across replayed model states.
                clean_latents = (
                    (
                        self.pipeline.vae.encode(images).latent_dist.mode()
                        * scaling_factor
                    )
                    .cpu()
                    .float()
                )
            hidden_states = self._encode_prompts(input_batch["captions"])
            noise = torch.randn(
                clean_latents.shape, generator=generator, dtype=clean_latents.dtype
            )
            timesteps = cast(
                torch.IntTensor,
                torch.randint(
                    0,
                    scheduler.config["num_train_timesteps"],
                    (clean_latents.shape[0],),
                    generator=generator,
                    dtype=torch.long,
                ),
            )
            noisy_latents = scheduler.add_noise(clean_latents, noise, timesteps)
            prediction_type = scheduler.config["prediction_type"]
            if prediction_type == "epsilon":
                target = noise
            elif prediction_type == "v_prediction":
                target = scheduler.get_velocity(clean_latents, noise, timesteps)
            else:
                raise ValueError(
                    f"unsupported scheduler prediction type: {prediction_type}"
                )
            samples.extend(
                StableDiffusionBatch(
                    noisy_latents=noisy_latents[index],
                    timesteps=timesteps[index],
                    encoder_hidden_states=hidden_states[index],
                    target=target[index],
                )
                for index in range(clean_latents.shape[0])
            )
        if len(samples) != params.n_samples:
            raise ValueError(
                f"dataset returned {len(samples)} samples, expected {params.n_samples}"
            )
        return samples

    def evaluate(self) -> dict[str, Any] | None:
        if self.eval_dataloader is None:
            return None
        return evaluate_denoising_loss(self.target_model, self.eval_dataloader)

    def generate_image(
        self,
        prompt: str | None = None,
        *,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> Image.Image:
        """Generate one image without consuming the replay removal RNG stream."""
        generator = torch.Generator(device="cpu").manual_seed(
            self.config.seed if seed is None else seed
        )
        with torch.inference_mode():
            result = self.pipeline(
                prompt or self.config.prompt,
                negative_prompt=(
                    self.config.negative_prompt
                    if negative_prompt is None
                    else negative_prompt
                ),
                height=self.config.height,
                width=self.config.width,
                num_inference_steps=self.config.inference_steps,
                guidance_scale=self.config.guidance_scale,
                generator=generator,
            )
        image = result.images[0]
        if not isinstance(image, Image.Image):
            raise TypeError("Stable Diffusion pipeline did not return a PIL image")
        return image
