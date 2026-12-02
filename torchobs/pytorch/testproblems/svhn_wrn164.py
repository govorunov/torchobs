"""Wide ResNet 16-4 architecture for SVHN."""

import torch
import torch.nn.functional as F

from ._wrn import wrn_16_4
from ..datasets.svhn import SVHN
from .testproblem import TestProblem


class svhn_wrn164(TestProblem):
    """TorchOBS test problem class for the Wide Residual Network 16-4 architecture
    for SVHN.

    Details about the architecture can be found in the original paper:
    https://arxiv.org/abs/1605.07146

    Args:
        batch_size (int): Batch size to use.
        device (str or torch.device, optional): Device to use.
    """

    def __init__(self, batch_size, device=None, bn_momentum=0.1):
        """Create a new WRN 16-4 test problem instance on SVHN.

        Args:
            batch_size (int): Batch size to use.
            device (str or torch.device, optional): Device to use.
            bn_momentum (float): Momentum for batch normalization layers.
                Defaults to 0.1 (equivalent to TensorFlow momentum 0.9).
        """
        super(svhn_wrn164, self).__init__(batch_size, device)
        self._bn_momentum = bn_momentum

    def set_up(self):
        """Set up the Wide ResNet 16-4 test problem on SVHN."""
        # Initialize dataset
        self.dataset = SVHN(self._batch_size)

        # Initialize model
        self.model = wrn_16_4(num_outputs=10, bn_momentum=self._bn_momentum)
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
