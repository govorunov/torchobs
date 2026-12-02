"""Base class for TorchOBS datasets."""

from abc import ABC, abstractmethod
from typing import Optional
import torch
from torch.utils.data import Dataset as TorchDataset, DataLoader

from .. import config


class DataSet(ABC):
    """Base class for TorchOBS datasets.

    This class provides a unified interface for loading and batching training,
    validation, and test data. Subclasses must implement the abstract methods
    to create the actual datasets.

    Args:
        batch_size (int): The mini-batch size to use.
        train_eval_size (int, optional): Number of training examples to use for
            evaluation during training. If None, uses the full training set.
        num_workers (int, optional): Number of subprocesses to use for data
            loading. Defaults to ``config.get_num_workers()`` (4 unless set).

    Attributes:
        batch_size (int): The mini-batch size.
        train_loader (DataLoader): DataLoader for training data (shuffled).
        train_eval_loader (DataLoader): DataLoader for training evaluation
            (not shuffled, limited size).
        test_loader (DataLoader): DataLoader for test data (not shuffled).
    """

    def __init__(
        self,
        batch_size: int,
        train_eval_size: Optional[int] = None,
        num_workers: Optional[int] = None,
        shuffle_train: bool = True,
    ):
        """Creates a new DataSet instance.

        Args:
            batch_size (int): The mini-batch size to use.
            train_eval_size (int, optional): Number of training examples to use
                for evaluation. If None, uses full training set.
            num_workers (int): Number of worker processes for data loading.
            shuffle_train (bool): Whether to shuffle the training loader each
                epoch. Set to False for sequential datasets such as PTB where
                order matters for stateful models. Defaults to True.
        """
        if num_workers is None:
            num_workers = config.get_num_workers()
        self._batch_size = batch_size
        self._train_eval_size = train_eval_size
        self._num_workers = num_workers
        self._shuffle_train = shuffle_train

        # Create the underlying datasets
        self._train_dataset = self._make_train_dataset()
        self._test_dataset = self._make_test_dataset()

        # Build train_eval dataset. Subclasses can override
        # _make_train_eval_dataset() to return a separate (e.g. non-augmented)
        # dataset; otherwise we fall back to a subset of the training dataset.
        train_eval_base = self._make_train_eval_dataset()
        if train_eval_base is None:
            train_eval_base = self._train_dataset

        if train_eval_size is not None:
            indices = list(range(min(train_eval_size, len(train_eval_base))))
            self._train_eval_dataset = torch.utils.data.Subset(
                train_eval_base, indices
            )
        else:
            self._train_eval_dataset = train_eval_base

        # Create data loaders
        # Pin memory for faster transfer to the GPU (default: CUDA only)
        use_pin_memory = config.get_pin_memory()

        self.train_loader = self._make_train_loader()

        self.train_eval_loader = DataLoader(
            self._train_eval_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=True,
            pin_memory=use_pin_memory
        )

        self.test_loader = DataLoader(
            self._test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=True,
            pin_memory=use_pin_memory
        )

    def _make_train_loader(self) -> DataLoader:
        return DataLoader(
            self._train_dataset,
            batch_size=self._batch_size,
            shuffle=self._shuffle_train,
            num_workers=self._num_workers,
            drop_last=True,  # Drop incomplete batches
            pin_memory=config.get_pin_memory(),
        )

    def apply_label_noise(self, rate: float, seed: int = 0) -> None:
        """Corrupt a fraction ``rate`` of the training labels (symmetric noise).

        Each chosen label is replaced by a uniformly drawn different class; the
        corruption is fixed for the run and depends only on ``seed``. Only the
        training loader changes: train-eval and test data keep clean labels.
        Classification datasets only. See ``label_noise.NoisyLabels``.
        """
        from .label_noise import NoisyLabels

        if rate <= 0:
            return
        self._train_dataset = NoisyLabels(self._train_dataset, rate, seed)
        self.train_loader = self._make_train_loader()

    @property
    def batch_size(self) -> int:
        """The batch size used by this dataset."""
        return self._batch_size

    @abstractmethod
    def _make_train_dataset(self) -> TorchDataset:
        """Creates the training dataset.

        Returns:
            torch.utils.data.Dataset: A PyTorch dataset yielding training data.
        """
        raise NotImplementedError(
            "'DataSet' is an abstract base class. "
            "Subclasses must implement '_make_train_dataset'."
        )

    @abstractmethod
    def _make_test_dataset(self) -> TorchDataset:
        """Creates the test dataset.

        Returns:
            torch.utils.data.Dataset: A PyTorch dataset yielding test data.
        """
        raise NotImplementedError(
            "'DataSet' is an abstract base class. "
            "Subclasses must implement '_make_test_dataset'."
        )

    def _make_train_eval_dataset(self) -> Optional[TorchDataset]:
        """Optionally creates a separate dataset for training evaluation.

        Override this in subclasses that need a different transform for the
        training evaluation set vs the training set (e.g. CIFAR where training
        uses random augmentation but evaluation should use deterministic
        transforms, matching the test set pipeline).

        Returns:
            torch.utils.data.Dataset or None: If None, the base class falls
                back to using a subset of the training dataset.
        """
        return None
