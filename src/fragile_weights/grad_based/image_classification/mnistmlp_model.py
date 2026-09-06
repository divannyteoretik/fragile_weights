"""Small fully connected classifier used by the MNIST experiments."""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset, load_dataset
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from fragile_weights.common.image_classification_util import (
    make_image_classification_collate_fn,
)
from fragile_weights.common.util import log

from .image_classification_adapter import evaluate_image_classification

CHECKPOINT_ACCURACIES = (0.70, 0.80, 0.90)


def get_device(device_map: str = "auto") -> torch.device:
    if device_map != "auto":
        return torch.device(device_map)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MnistMLP(nn.Module):
    def __init__(self, hidden_size: int = 256, negative_slope: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 10)
        self.negative_slope = negative_slope

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = nn.functional.leaky_relu(
            self.fc1(inputs), negative_slope=self.negative_slope
        )
        inputs = nn.functional.leaky_relu(
            self.fc2(inputs), negative_slope=self.negative_slope
        )
        return self.fc3(inputs)


def evaluate_model(model: nn.Module, dataloader: DataLoader) -> float:
    """Return classification accuracy using the shared adapter evaluator."""
    metrics = evaluate_image_classification(model, dataloader)
    return float(metrics["accuracy"])


def checkpoint_model(
    model: MnistMLP,
    checkpoint_path: Path,
    *,
    epoch: int,
    batch: int,
    accuracy: float,
    optimizer_name: str,
    lr: float,
    seed: int,
) -> Path:
    """Save a portable checkpoint with enough metadata to identify the run."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
    }
    torch.save(
        {
            "state_dict": state_dict,
            "epoch": epoch,
            "batch": batch,
            "accuracy": accuracy,
            "optimizer": optimizer_name,
            "lr": lr,
            "seed": seed,
        },
        checkpoint_path,
    )
    log.info("saved MNIST checkpoint %s (accuracy=%.4f)", checkpoint_path, accuracy)
    return checkpoint_path


class OptimizerProtocol(Protocol):
    def __call__(self, params: Iterable[torch.Tensor], *, lr: float) -> Optimizer: ...


def train_model(
    checkpoint_dir: Path,
    optimizer: OptimizerProtocol,
    lr: float,
    batch_size: int = 64,
    checkpoint_at_acc: Sequence[float] = CHECKPOINT_ACCURACIES,
    epochs: int = 15,
    seed: int = 0,
) -> list[Path]:
    """Train one MLP and save the first checkpoint crossing each target.

    The final model is always saved, even when one or more accuracy targets are
    not reached. Returned paths are ordered by creation time, with ``final.pt``
    last.
    """
    if lr <= 0:
        raise ValueError("lr must be positive")
    if batch_size < 1 or epochs < 1:
        raise ValueError("batch_size and epochs must be positive")

    targets = sorted(set(float(target) for target in checkpoint_at_acc))
    if any(target < 0 or target > 1 for target in targets):
        raise ValueError("checkpoint accuracies must be between zero and one")

    # final.pt is the completion marker for this training run. Threshold
    # checkpoints may be absent when a run did not reach the requested accuracy.
    final_path = checkpoint_dir / "final.pt"
    if final_path.exists():
        saved_paths = [
            checkpoint_dir / f"accuracy_{target:.2f}.pt" for target in targets
        ]
        saved_paths = [path for path in saved_paths if path.exists()]
        saved_paths.append(final_path)
        log.info(
            "skipping completed MNIST training run; found checkpoint %s",
            final_path,
        )
        return saved_paths

    torch.manual_seed(seed)
    model = MnistMLP().to(get_device())
    optimizer_instance = optimizer(model.parameters(), lr=lr)
    optimizer_name = type(optimizer_instance).__name__.lower()

    train_split = load_dataset("ylecun/mnist", split="train")
    if not isinstance(train_split, Dataset):
        raise TypeError("expected the MNIST train split to be a Dataset")
    split = train_split.train_test_split(test_size=0.1, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    collate_mnist = make_image_classification_collate_fn(mnist_mlp_transform)
    train_loader = DataLoader(
        split["train"],
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate_mnist,
    )
    test_loader = DataLoader(
        split["test"],
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_mnist,
    )

    saved_paths: list[Path] = []
    pending_targets = list(targets)
    global_batch = 0
    last_accuracy = evaluate_model(model, test_loader)
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_index, batch in enumerate(train_loader, start=1):
            global_batch += 1
            parameter = next(model.parameters())
            images = batch["images"].to(device=parameter.device, dtype=parameter.dtype)
            labels = batch["labels"].to(device=parameter.device)

            optimizer_instance.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer_instance.step()

            if global_batch < 100:
                eval_every_n_batches = 5
            elif global_batch < 1000:
                eval_every_n_batches = 100
            elif global_batch < 10000:
                eval_every_n_batches = 1000
            else:
                eval_every_n_batches = 10000
            should_evaluate = global_batch % eval_every_n_batches == 0

            is_last_batch = epoch == epochs and batch_index == len(train_loader)
            if not should_evaluate and not is_last_batch:
                continue

            last_accuracy = evaluate_model(model, test_loader)
            log.info(
                "MNIST train optimizer=%s lr=%g epoch=%d batch=%d loss=%.6f "
                "accuracy=%.4f",
                optimizer_name,
                lr,
                epoch,
                global_batch,
                float(loss.detach()),
                last_accuracy,
            )
            reached = [target for target in pending_targets if last_accuracy >= target]
            for target in reached:
                path = checkpoint_dir / f"accuracy_{target:.2f}.pt"
                saved_paths.append(
                    checkpoint_model(
                        model,
                        path,
                        epoch=epoch,
                        batch=global_batch,
                        accuracy=last_accuracy,
                        optimizer_name=optimizer_name,
                        lr=lr,
                        seed=seed,
                    )
                )
                pending_targets.remove(target)

    saved_paths.append(
        checkpoint_model(
            model,
            final_path,
            epoch=epochs,
            batch=global_batch,
            accuracy=last_accuracy,
            optimizer_name=optimizer_name,
            lr=lr,
            seed=seed,
        )
    )
    return saved_paths


def mnist_mlp_transform(image: Any) -> torch.Tensor:
    """Convert a PIL/NumPy/tensor MNIST image to a normalized flat vector."""
    if isinstance(image, torch.Tensor):
        tensor = image.detach().clone()
    else:
        tensor = torch.from_numpy(np.array(image, copy=True))
    tensor = tensor.to(dtype=torch.float32)
    if tensor.numel() != 28 * 28:
        raise ValueError(f"expected a 28x28 MNIST image, got {tuple(tensor.shape)}")
    if tensor.max().item() > 1.0:
        tensor = tensor / 255.0
    return tensor.reshape(-1)


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, nn.Module):
        return checkpoint.state_dict()
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"unsupported checkpoint type: {type(checkpoint).__name__}")
    for key in ("state_dict", "model_state_dict", "model"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, nn.Module):
            return candidate.state_dict()
        if isinstance(candidate, Mapping) and all(
            isinstance(value, torch.Tensor) for value in candidate.values()
        ):
            return dict(candidate)
    if all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return dict(checkpoint)
    raise ValueError("checkpoint does not contain a model state_dict")


def load_from_checkpoint(
    checkpoint_path: Path,
    *,
    hidden_size: int = 256,
    negative_slope: float = 0.0,
    device_map: str = "auto",
    dtype: torch.dtype = torch.float32,
) -> MnistMLP:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MnistMLP(hidden_size=hidden_size, negative_slope=negative_slope)
    model.load_state_dict(_extract_state_dict(checkpoint), strict=True)
    model.to(device=get_device(device_map), dtype=dtype)
    model.eval()
    return model
