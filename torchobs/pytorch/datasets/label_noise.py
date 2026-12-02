"""Symmetric label noise for classification training sets.

Used through the ``label_noise`` problem param (see ``StandardRunner``): a
fraction of the training labels is replaced by a different class, drawn
uniformly. The corrupted labels are fixed for the whole run (not resampled
each epoch) and depend only on ``seed``, so every optimizer sees the same
corrupted training set. Test and train-eval data keep their clean labels.
"""

from typing import Sequence

import torch
from torch.utils.data import Dataset as TorchDataset

# Attributes where torchvision datasets keep their labels.
_LABEL_ATTRS = ("targets", "labels", "_labels")


def dataset_labels(dataset: TorchDataset) -> torch.Tensor:
    """Return all labels of a classification dataset without loading its inputs."""
    for attr in _LABEL_ATTRS:
        labels = getattr(dataset, attr, None)
        if labels is not None:
            return torch.as_tensor(labels, dtype=torch.long).clone()
    raise ValueError(
        f"label_noise needs a classification dataset with one of {_LABEL_ATTRS}; "
        f"{type(dataset).__name__} has none"
    )


def symmetric_noisy_labels(
    labels: Sequence[int], rate: float, num_classes: int, seed: int = 0
) -> torch.Tensor:
    """Replace round(rate * n) labels, chosen at random, with a different class.

    Args:
        labels: Clean labels (class indices).
        rate: Fraction of labels to corrupt, in [0, 1).
        num_classes: Number of classes (at least 2).
        seed: Seed of the corruption (independent of the training seed).

    Returns:
        torch.Tensor: The noisy labels (exactly ``round(rate * n)`` of them wrong).
    """
    if not 0.0 <= rate < 1.0:
        raise ValueError(f"label_noise must be in [0, 1), got {rate}")
    if num_classes < 2:
        raise ValueError("label_noise needs at least 2 classes")
    labels = torch.as_tensor(labels, dtype=torch.long).clone()
    gen = torch.Generator().manual_seed(seed)
    n_noisy = int(round(rate * len(labels)))
    idx = torch.randperm(len(labels), generator=gen)[:n_noisy]
    # A shift in 1..C-1 maps each chosen label to a uniformly random other class.
    shift = torch.randint(1, num_classes, (n_noisy,), generator=gen)
    labels[idx] = (labels[idx] + shift) % num_classes
    return labels


class NoisyLabels(TorchDataset):
    """Wrap a classification dataset and return fixed noisy labels.

    Args:
        dataset: The clean training dataset.
        rate: Fraction of labels to corrupt.
        seed: Seed of the corruption. Defaults to 0.
        num_classes: Number of classes; inferred from the labels if None.
    """

    def __init__(
        self, dataset: TorchDataset, rate: float, seed: int = 0, num_classes=None
    ):
        self.dataset = dataset
        clean = dataset_labels(dataset)
        if num_classes is None:
            num_classes = int(clean.max()) + 1
        self.rate = rate
        self.num_classes = num_classes
        self.clean_labels = clean
        self.labels = symmetric_noisy_labels(clean, rate, num_classes, seed)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        x, _ = self.dataset[i]
        return x, int(self.labels[i])
