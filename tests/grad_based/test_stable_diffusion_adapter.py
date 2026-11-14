import torch
from torch import nn

from fragile_weights.grad_based.dataset_config import materialize_dataset_config
from fragile_weights.grad_based.text_to_image.stable_diffusion_adapter import (
    StableDiffusionAdapterConfig,
    evaluate_denoising_loss,
    stable_diffusion_dim_reduction,
)


def test_stable_diffusion_config_from_mapping():
    config = StableDiffusionAdapterConfig.from_config(
        materialize_dataset_config(
            {
                "type": "stable-diffusion",
                "dataset": "reach-vb/pokemon-blip-captions",
                "dataset_name": None,
                "dataset_split": "train",
                "image_column": "image",
                "caption_column": "text",
                "streaming": True,
                "streaming_cache_dir": ".dataset_cache",
                "streaming_cache_rounding": 1000,
                "height": 512,
                "width": 512,
                "calib_samples": 2,
                "calib_bs": 1,
                "act_samples": 0,
                "act_bs": 1,
                "eval_samples": 1,
                "eval_bs": 1,
                "act_topk_k": 10,
                "all_grads_on_collection": False,
                "seed": 0,
            }
        )
    )
    assert config.calibration.path == "reach-vb/pokemon-blip-captions"
    assert config.calibration.streaming is True
    assert (config.height, config.width) == (512, 512)
    assert config.evaluation is not None
    assert config.evaluation.offset == 2
    assert config.evaluation.streaming is True


def test_stable_diffusion_dim_reduction_retains_channels():
    activations = torch.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
    reduced = stable_diffusion_dim_reduction("unet", "conv", activations)
    assert reduced.shape == (3,)
    assert torch.equal(reduced, activations.abs().amax(dim=(0, 2, 3)))


class FakeOutput:
    def __init__(self, sample):
        self.sample = sample


class FakeUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, noisy_latents, timesteps, encoder_hidden_states, return_dict):
        del timesteps, encoder_hidden_states, return_dict
        return FakeOutput(noisy_latents * self.scale)


def test_evaluate_denoising_loss():
    batch = {
        "noisy_latents": torch.ones(2, 4, 2, 2),
        "timesteps": torch.zeros(2, dtype=torch.long),
        "encoder_hidden_states": torch.zeros(2, 3, 4),
        "target": torch.zeros(2, 4, 2, 2),
    }
    result = evaluate_denoising_loss(FakeUNet(), [batch])
    assert result == {"denoising_mse": 1.0, "n_samples": 2}
