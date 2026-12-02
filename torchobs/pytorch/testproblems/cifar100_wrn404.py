"""Wide ResNet 40-4 architecture for CIFAR-100."""

import torch
import torch.nn.functional as F

from ._wrn import wrn_40_4
from ..datasets.cifar100 import CIFAR100
from .testproblem import TestProblem


class cifar100_wrn404(TestProblem):
    """TorchOBS test problem class for the Wide Residual Network 40-4 architecture
    for CIFAR-100.

    Details about the architecture can be found in the original paper:
    https://arxiv.org/abs/1605.07146

    Training settings recommended in the original paper:
    batch size = 128, num_epochs = 200 using the Momentum optimizer
    with mu = 0.9 and an initial learning rate of 0.1 with a decrease by
    0.2 after 60, 120 and 160 epochs.

    Args:
        batch_size (int): Batch size to use.
        device (str or torch.device, optional): Device to use.
    """

    def __init__(self, batch_size, device=None, bn_momentum=0.1):
        """Create a new WRN 40-4 test problem instance on Cifar-100.

        Args:
            batch_size (int): Batch size to use.
            device (str or torch.device, optional): Device to use.
            bn_momentum (float): Momentum for batch normalization layers.
                Defaults to 0.1 (equivalent to TensorFlow momentum 0.9).
        """
        super(cifar100_wrn404, self).__init__(batch_size, device)
        self._bn_momentum = bn_momentum

    def set_up(self):
        """Set up the Wide ResNet 40-4 test problem on Cifar-100."""
        # Initialize dataset
        self.dataset = CIFAR100(self._batch_size)

        # Initialize model
        self.model = wrn_40_4(num_outputs=100, bn_momentum=self._bn_momentum)
        self.model.to(self.device)

    def _compute_loss(self, outputs, targets, reduction='mean'):
        """Compute cross-entropy loss.

        Args:
            outputs (torch.Tensor): Model outputs (logits).
            targets (torch.Tensor): Ground truth labels (one-hot or class indices).
            reduction (str): 'mean' or 'none'.

        Returns:
            torch.Tensor: Loss value(s).
        """
        # Handle one-hot encoded targets
        if targets.dim() == 2 and targets.size(1) > 1:
            targets = targets.argmax(dim=1)

        return F.cross_entropy(outputs, targets, reduction=reduction)
