from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset

from fragile_weights.common import dataset_util, image_classification_util
from fragile_weights.common.dataloader_params import (
    ImageClassificationDataloaderParams,
)
from fragile_weights.common.dataset_util import (
    rounded_streaming_cache_params,
    streaming_cache_path,
)
from fragile_weights.common.image_classification_util import (
    ImageClassificationBatch,
    make_image_classification_dataloader,
)
from fragile_weights.grad_based.add_args_dict import ADD_ARGS_DICT
from fragile_weights.grad_based.base.parameter_filters import FILTERS
from fragile_weights.grad_based.image_classification import (
    image_classification_adapter as image_adapter,
)
from fragile_weights.grad_based.image_classification.mnistmlp_adapter import (
    MNISTMLPModelAdapterConfig,
)
from fragile_weights.grad_based.image_classification.mnistmlp_model import (
    MnistMLP,
    load_from_checkpoint,
    mnist_mlp_transform,
)


class _Rows(Dataset):
    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def select(self, indices):
        return _Rows(self.rows[index] for index in indices)

    def shuffle(self, seed):
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(self), generator=generator).tolist()
        return self.select(indices)


class _StreamingRows(_Rows):
    features = None

    def skip(self, count):
        return _StreamingRows(self.rows[count:])

    def take(self, count):
        return _StreamingRows(self.rows[:count])


@pytest.mark.parametrize(("field", "value"), [("offset", -1), ("n_samples", -1)])
def test_dataloader_params_reject_negative_ranges(field, value):
    with pytest.raises(ValueError, match=f"{field} cannot be negative"):
        ImageClassificationDataloaderParams(path="example/images", **{field: value})


def test_dataloader_params_reject_nonpositive_cache_rounding():
    with pytest.raises(ValueError, match="streaming_cache_rounding must be positive"):
        ImageClassificationDataloaderParams(
            path="example/images", streaming_cache_rounding=0
        )


def test_image_dataloader_selects_and_collates(monkeypatch):
    dataset = _Rows(
        {"image": torch.tensor([float(index)]), "label": index % 2}
        for index in range(6)
    )

    def load_dataset(**kwargs):
        assert kwargs["split"] == "test"
        assert kwargs["streaming"] is False
        return dataset

    monkeypatch.setattr(image_classification_util, "load_dataset", load_dataset)
    params = ImageClassificationDataloaderParams(
        path="example/images",
        split="test",
        offset=2,
        n_samples=3,
        batch_size=2,
    )

    batches = list(make_image_classification_dataloader(params, lambda image: image))

    assert torch.equal(batches[0]["images"], torch.tensor([[2.0], [3.0]]))
    assert torch.equal(batches[0]["labels"], torch.tensor([0, 1]))
    assert torch.equal(batches[1]["images"], torch.tensor([[4.0]]))


def test_streaming_subset_is_materialized_and_reused(monkeypatch, tmp_path):
    source = _StreamingRows(
        {"image": [float(index)], "label": index % 2} for index in range(10)
    )
    load_calls = 0

    def load_dataset(**kwargs):
        nonlocal load_calls
        load_calls += 1
        assert kwargs["streaming"] is True
        return source

    monkeypatch.setattr(dataset_util, "IterableDataset", _StreamingRows)
    monkeypatch.setattr(image_classification_util, "IterableDataset", _StreamingRows)
    monkeypatch.setattr(image_classification_util, "load_dataset", load_dataset)
    params = ImageClassificationDataloaderParams(
        path="example/streaming-images",
        split="test",
        offset=2,
        n_samples=3,
        batch_size=2,
        streaming=True,
        streaming_cache_dir=tmp_path,
    )

    def transform(image):
        return torch.tensor(image)

    first = list(make_image_classification_dataloader(params, transform))
    contained_params = replace(params, offset=3, n_samples=2)
    second = list(make_image_classification_dataloader(contained_params, transform))

    assert load_calls == 1
    assert torch.equal(first[0]["images"], torch.tensor([[2.0], [3.0]]))
    assert torch.equal(second[0]["images"], torch.tensor([[3.0], [4.0]]))
    assert sum(len(batch["labels"]) for batch in second) == 2
    rounded_params = rounded_streaming_cache_params(params)
    assert (rounded_params.offset, rounded_params.n_samples) == (0, 1000)
    assert streaming_cache_path(rounded_params).exists()


def test_streaming_cache_rounding_covers_multiple_chunks():
    params = ImageClassificationDataloaderParams(
        path="example/images",
        offset=900,
        n_samples=200,
        streaming=True,
    )

    rounded = rounded_streaming_cache_params(params)

    assert (rounded.offset, rounded.n_samples) == (0, 2000)


def test_rgb_conversion_handles_grayscale_pil_images():
    grayscale = Image.new("L", (4, 3))

    converted = image_adapter._convert_pil_image_to_rgb(grayscale)

    assert converted.mode == "RGB"
    assert converted.size == grayscale.size
    tensor = torch.ones(1, 4, 3)
    assert image_adapter._convert_pil_image_to_rgb(tensor) is tensor


def test_image_dim_reduction_supports_mlp_vit_and_conv_layouts():
    mlp = torch.arange(2 * 3).reshape(2, 3).float()
    vit = torch.arange(2 * 4 * 3).reshape(2, 4, 3).float()
    conv = torch.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5).float()

    assert torch.equal(
        image_adapter.image_classification_dim_reduction("mlp", "fc", mlp),
        mlp.abs().amax(dim=0),
    )
    assert torch.equal(
        image_adapter.image_classification_dim_reduction("vit", "attention", vit),
        vit.abs().amax(dim=(0, 1)),
    )
    assert torch.equal(
        image_adapter.image_classification_dim_reduction("resnet", "conv", conv),
        conv.abs().amax(dim=(0, 2, 3)),
    )


class _Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(2))

    def forward(self, images):
        return SimpleNamespace(logits=self.linear(images))


def test_label_coverage_counts_unique_labels(caplog):
    batches: list[ImageClassificationBatch] = [
        {
            "images": torch.zeros(3, 2),
            "labels": torch.tensor([4, 4, 7]),
        },
        {
            "images": torch.zeros(2, 2),
            "labels": torch.tensor([9, 7]),
        },
    ]
    caplog.set_level("INFO")

    count = image_adapter.log_image_classification_label_coverage(batches, "calib")

    assert count == 3
    assert "calib label coverage: 3 unique labels across 5 samples" in caplog.text


def test_image_adapter_evaluates_model_output_with_logits():
    batches: list[ImageClassificationBatch] = [
        {
            "images": torch.tensor([[3.0, 1.0], [1.0, 4.0]]),
            "labels": torch.tensor([0, 1]),
        }
    ]
    adapter = image_adapter.ImageClassificationModelAdapter(
        _Classifier(),
        FILTERS["all"],
        grad_dataloader=batches,
        eval_dataloader=batches,
    )

    result = adapter.evaluate()

    assert result is not None
    assert result["accuracy"] == 1.0
    assert result["n_samples"] == 2


def test_cache_key_distinguishes_streaming_selection(tmp_path):
    params = ImageClassificationDataloaderParams(
        path="example/images",
        split="test",
        offset=0,
        n_samples=5,
        streaming_cache_dir=tmp_path,
    )
    assert streaming_cache_path(params) != streaming_cache_path(
        replace(params, streaming=True)
    )
    assert streaming_cache_path(params) == streaming_cache_path(
        replace(params, batch_size=8)
    )
    contained_path = streaming_cache_path(replace(params, offset=1, n_samples=2))
    assert contained_path != streaming_cache_path(params)
    assert contained_path.parent == streaming_cache_path(params).parent


@pytest.mark.parametrize("act_samples", [0, 3])
def test_mnist_config_uses_shared_split_construction(act_samples):
    config = MNISTMLPModelAdapterConfig.from_config(
        {
            "calib_samples": 4,
            "calib_bs": 2,
            "act_samples": act_samples,
            "act_bs": 1,
            "eval_samples": 5,
            "eval_bs": 2,
            "act_topk_k": 10,
        }
    )
    assert isinstance(config, MNISTMLPModelAdapterConfig)
    assert config.all_grads_on_collection
    assert config.calib_dataloader_params.path == "ylecun/mnist"
    assert config.calib_dataloader_params.split == "test"
    assert config.calib_dataloader_params.offset == 0
    assert config.eval_dataloader_params is not None
    assert config.eval_dataloader_params.offset == 4 + act_samples
    if act_samples:
        assert config.act_dataloader_params is not None
        assert config.act_dataloader_params.offset == 4
    else:
        assert config.act_dataloader_params is None


@pytest.mark.parametrize("key", [None, "state_dict", "model_state_dict", "model"])
def test_shared_checkpoint_loader_preserves_weights_and_options(tmp_path, key):
    original = MnistMLP(hidden_size=8, negative_slope=0.1)
    state = original.state_dict()
    path = tmp_path / "model.pt"
    torch.save(state if key is None else {key: state}, path)
    loaded = load_from_checkpoint(
        path,
        hidden_size=8,
        negative_slope=0.1,
        device_map="cpu",
        dtype=torch.float64,
    )
    assert not loaded.training
    assert loaded.negative_slope == 0.1
    for name, parameter in loaded.named_parameters():
        assert parameter.dtype == torch.float64
        assert torch.equal(parameter, state[name].double())


def test_mnist_transform_is_shared_and_does_not_mutate_input():
    image = torch.full((28, 28), 255, dtype=torch.uint8)
    assert torch.equal(mnist_mlp_transform(image), torch.ones(784))
    assert (image == 255).all()


def test_loss_moves_images_to_model_dtype_and_keeps_gradients():
    model = torch.nn.Linear(2, 2).double()
    batch: ImageClassificationBatch = {
        "images": torch.ones(3, 2),
        "labels": torch.tensor([0, 1, 0]),
    }
    loss = image_adapter.image_classification_loss(model, batch)
    expected = torch.nn.functional.cross_entropy(
        model(batch["images"].double()), batch["labels"], reduction="sum"
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert model.weight.grad is not None


def test_vit_and_resnet_share_argument_registration():
    assert ADD_ARGS_DICT["vit"] is ADD_ARGS_DICT["resnet"]
