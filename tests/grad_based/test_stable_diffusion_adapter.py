import torch
from torch import nn

from fragile_weights.grad_based.text_to_image.stable_diffusion_adapter import (
    StableDiffusionAdapterConfig,
    evaluate_denoising_loss,
    stable_diffusion_dim_reduction,
)


def test_stable_diffusion_config_from_mapping():
    config = StableDiffusionAdapterConfig.from_config(
        {
            "prompt": "a cat",
            "calib_samples": 2,
            "calib_bs": 1,
            "act_samples": 0,
            "act_bs": 1,
            "eval_samples": 1,
            "eval_bs": 1,
            "act_topk_k": 10,
            "streaming": True,
        }
    )
    assert config.prompt == "a cat"
    assert config.dataset == "reach-vb/pokemon-blip-captions"
    assert config.streaming is True
    assert (config.height, config.width) == (512, 512)
    eval_params = config.dataloader_params(offset=2, n_samples=1, batch_size=1)
    assert eval_params.offset == 2
    assert eval_params.streaming is True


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
