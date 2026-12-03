"""Base class for TorchOBS test problems."""

from abc import ABC, abstractmethod
from typing import Tuple, Optional
import torch


class TestProblem(ABC):
    """Base class for TorchOBS test problems.

    A test problem combines a dataset with a model architecture and defines
    how to compute loss and accuracy. This class provides a unified interface
    for training and evaluating models.

    Args:
        batch_size (int): Batch size to use.
        device (str or torch.device, optional): Device to use ('cpu', 'cuda', 'mps', or
            a torch.device object). Defaults to 'mps' if available on macOS, 'cuda' if available, else 'cpu'.

    Attributes:
        dataset: The TorchOBS dataset instance (datasets.DataSet).
        model (nn.Module): The PyTorch model/neural network.
        device (torch.device): The device where computations are performed.
    """

    def __init__(
        self,
        batch_size: int,
        device: Optional[str] = None
    ):
        """Creates a new test problem instance.

        Args:
            batch_size (int): Batch size to use.
            device (str or torch.device, optional): Device for computations.
        """
        self._batch_size = batch_size

        # Set device
        if device is None:
            # Prefer MPS on macOS if available, then CUDA, then CPU
            if torch.backends.mps.is_available():
                self.device = torch.device('mps')
            elif torch.cuda.is_available():
                self.device = torch.device('cuda')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)

        # Public attributes (set by subclasses in set_up method)
        self.dataset = None
        self.model = None

    @property
    def batch_size(self) -> int:
        """The batch size used by this test problem."""
        return self._batch_size

    @property
    def train_loader(self):
        """DataLoader for training data. None until set_up() is called."""
        return self.dataset.train_loader if self.dataset is not None else None

    @property
    def train_eval_loader(self):
        """DataLoader for train-eval data. None until set_up() is called."""
        return self.dataset.train_eval_loader if self.dataset is not None else None

    @property
    def test_loader(self):
        """DataLoader for test data. None until set_up() is called."""
        return self.dataset.test_loader if self.dataset is not None else None

    @abstractmethod
    def set_up(self) -> None:
        """Sets up the test problem.

        This method must:
        1. Create self.dataset (a DataSet instance)
        2. Create self.model (a nn.Module instance)
        3. Move model to self.device

        Subclasses must implement this method.
        """
        raise NotImplementedError(
            "'TestProblem' is an abstract base class. "
            "Subclasses must implement 'set_up'."
        )

    def get_batch_loss_and_accuracy(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor],
        reduction: str = 'none'
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute loss and accuracy for a batch.

        Args:
            batch (tuple): A tuple (inputs, targets) from a DataLoader.
            reduction (str): How to reduce the per-example losses. Options:
                - 'mean': Return mean loss (scalar)
                - 'none': Return per-example losses (vector)
                Defaults to 'mean'.

        Returns:
            tuple: (loss, accuracy) where:
                - loss is a torch.Tensor (scalar if reduction='mean', vector if 'none')
                - accuracy is a torch.Tensor (scalar) or None if not applicable
        """
        inputs, targets = batch
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)

        # Forward pass
        outputs = self.model(inputs)

        # Compute loss (implemented by subclass)
        loss = self._compute_loss(outputs, targets, reduction)

        # Compute accuracy (if applicable)
        accuracy = self._compute_accuracy(outputs, targets)
        if accuracy is not None:
            self._record_calibration(outputs, targets)

        return loss, accuracy

    # --- Calibration (expected calibration error) ---------------------------------

    def start_calibration(self, num_bins: int = 15) -> None:
        """Start collecting calibration statistics of the following batches.

        While collecting, every batch with an accuracy adds its predictions to
        ``num_bins`` equal-width bins of confidence (the largest softmax
        probability). :meth:`stop_calibration` returns the result. Problems without
        class logits (VAEs, quadratic, 2D) record nothing.
        """
        self._calibration = {"num_bins": num_bins}

    def stop_calibration(self) -> Optional[dict]:
        """Stop collecting; return ``{"ece", "confidence"}`` or None if nothing was recorded.

        ``ece`` is the expected calibration error: the bin-size-weighted mean of
        |accuracy - mean confidence| over the bins (Guo et al. 2017, "On
        calibration of modern neural networks"). ``confidence`` is the mean
        confidence; above the accuracy means overconfident. For sequence problems
        every predicted token counts as one prediction.
        """
        cal, self._calibration = getattr(self, "_calibration", None), None
        if not cal or "count" not in cal:
            return None
        count, conf, correct = cal["count"], cal["conf"], cal["correct"]
        n = count.sum()
        ece = ((conf - correct).abs().sum() / n).item()
        return {"ece": ece, "confidence": (conf.sum() / n).item()}

    def _record_calibration(self, outputs: torch.Tensor, targets: torch.Tensor) -> None:
        """Add a batch's predictions to the calibration bins (if collecting).

        ``outputs`` are logits with the classes in the last dimension, e.g.
        (batch, classes) or (batch, seq_len, vocab); ``targets`` are class indices
        of the leading shape, or one-hot.
        """
        cal = getattr(self, "_calibration", None)
        if (cal is None or not isinstance(outputs, torch.Tensor)
                or not torch.is_floating_point(outputs) or outputs.dim() < 2):
            return
        num_classes = outputs.size(-1)
        if targets.dim() == outputs.dim():  # one-hot
            targets = targets.argmax(dim=-1)
        if targets.shape != outputs.shape[:-1]:
            return
        probs = torch.softmax(outputs.detach().reshape(-1, num_classes).float(), dim=1)
        conf, pred = probs.max(dim=1)
        correct = (pred == targets.reshape(-1)).float()
        finite = torch.isfinite(conf)  # a diverging run has NaN logits
        conf, correct = conf[finite], correct[finite]
        bins = torch.clamp((conf * cal["num_bins"]).long(), max=cal["num_bins"] - 1)
        # Per-batch bin sums on the device (float32: MPS has no float64), then
        # accumulated across batches in float64 on the CPU.
        sums = torch.zeros(3, cal["num_bins"], device=conf.device)
        sums.index_add_(1, bins, torch.stack([torch.ones_like(conf), conf, correct]))
        sums = sums.cpu().double()
        for i, key in enumerate(("count", "conf", "correct")):
            cal[key] = cal[key] + sums[i] if key in cal else sums[i]

    @abstractmethod
    def _compute_loss(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """Compute loss for a batch.

        Args:
            outputs (torch.Tensor): Model outputs (logits).
            targets (torch.Tensor): Ground truth labels.
            reduction (str): 'mean' or 'none'.

        Returns:
            torch.Tensor: Loss value(s).
        """
        raise NotImplementedError(
            "Subclasses must implement '_compute_loss'."
        )

    def reset_state(self) -> None:
        """Reset any stateful components of this test problem.

        Called by the runner before each evaluation phase and before each
        training epoch so that e.g. LSTM hidden states do not leak between
        phases. The default implementation is a no-op; subclasses with
        persistent state (e.g. ptb_lstm) should override this.
        """
        pass

    def _compute_accuracy(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Compute accuracy for a batch.

        Default implementation for classification tasks. Subclasses can override
        if a different accuracy metric is needed.

        Args:
            outputs (torch.Tensor): Model outputs (logits).
            targets (torch.Tensor): Ground truth labels.

        Returns:
            torch.Tensor or None: Accuracy (scalar) or None if not applicable.
        """
        # Default: classification accuracy
        # Handle one-hot targets (convert to class indices)
        if targets.dim() == 2 and targets.size(1) > 1:
            targets = targets.argmax(dim=1)

        # Get predictions
        predictions = outputs.argmax(dim=1)

        # Compute accuracy
        correct = (predictions == targets).float()
        accuracy = correct.mean()

        return accuracy

