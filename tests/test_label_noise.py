"""Symmetric label noise (``label_noise`` problem param)."""

import pytest
import torch
from torch.utils.data import Dataset

from torchobs.pytorch import config
from torchobs.pytorch.datasets.dataset import DataSet
from torchobs.pytorch.datasets.label_noise import NoisyLabels, symmetric_noisy_labels


class _Toy(Dataset):
    def __init__(self, n, num_classes=10):
        self.targets = torch.arange(n) % num_classes
        self.x = torch.arange(n, dtype=torch.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.x[i], int(self.targets[i])


class _ToyDataSet(DataSet):
    def _make_train_dataset(self):
        return _Toy(1000)

    def _make_test_dataset(self):
        return _Toy(200)


def test_exact_fraction_wrong_and_deterministic():
    clean = torch.arange(10_000) % 10
    noisy = symmetric_noisy_labels(clean, 0.4, 10, seed=3)
    assert (noisy != clean).sum().item() == 4000  # every chosen label changes class
    assert noisy.min() >= 0 and noisy.max() <= 9
    assert torch.equal(noisy, symmetric_noisy_labels(clean, 0.4, 10, seed=3))
    assert not torch.equal(noisy, symmetric_noisy_labels(clean, 0.4, 10, seed=4))


def test_wrong_labels_are_spread_over_other_classes():
    clean = torch.zeros(90_000, dtype=torch.long)
    noisy = symmetric_noisy_labels(clean, 0.5, 10, seed=0)
    counts = torch.bincount(noisy[noisy != 0], minlength=10)[1:]
    assert counts.min() > 0.9 * 5000 and counts.max() < 1.1 * 5000


def test_rate_out_of_range():
    with pytest.raises(ValueError):
        symmetric_noisy_labels([0, 1], 1.0, 2)


def test_dataset_wrapper_and_loader():
    old = config.get_num_workers()
    config.set_num_workers(0)
    try:
        ds = _ToyDataSet(batch_size=100, train_eval_size=100)
        clean_eval = [y for _, y in ds.train_eval_loader.dataset]
        ds.apply_label_noise(0.2, seed=0)
        assert isinstance(ds.train_loader.dataset, NoisyLabels)
        wrapped = ds.train_loader.dataset
        assert (wrapped.labels != wrapped.clean_labels).sum().item() == 200
        x, y = wrapped[5]
        assert x.item() == 5.0 and y == int(wrapped.labels[5])
        assert len(list(ds.train_loader)) == 10
        # train-eval and test keep the clean labels
        assert [y for _, y in ds.train_eval_loader.dataset] == clean_eval
        assert ds.test_loader.dataset.targets.equal(torch.arange(200) % 10)
    finally:
        config.set_num_workers(old)


def test_needs_labels():
    with pytest.raises(ValueError, match="classification"):
        NoisyLabels(torch.utils.data.TensorDataset(torch.zeros(4, 2)), 0.2)
