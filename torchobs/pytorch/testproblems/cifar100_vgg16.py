"""VGG 16 architecture for CIFAR-100."""

import torch
import torch.nn.functional as F

from ._vgg import vgg16
from ..datasets.cifar100 import CIFAR100
from .testproblem import TestProblem


class cifar100_vgg16(TestProblem):
    """TorchOBS test problem class for the VGG 16 network on Cifar-100.

    The CIFAR-100 images are resized to 224 by 224 to fit the input
    dimension of the original VGG network, which was designed for ImageNet.

    Details about the architecture can be found in the original paper:
    https://arxiv.org/abs/1409.1556

    VGG 16 consists of 16 weight layers, of mostly convolutions. This version
    uses Batch Normalization after each convolutional layer (momentum=0.1) and
    reduced dropout (0.2) in the fully connected layers.

    The model uses cross-entropy loss.

    Args:
        batch_size (int): Batch size to use.
        device (str or torch.device, optional): Device to use.
    """

    def __init__(self, batch_size, device=None, dropout=0.2,
                 batch_norm=True, bn_momentum=0.1):
        """Create a new VGG 16 test problem instance on Cifar-100.

        Args:
            batch_size (int): Batch size to use.
            device (str or torch.device, optional): Device to use.
            dropout (float): Dropout probability for FC layers. Defaults to 0.2.
            batch_norm (bool): If True, add BatchNorm after each conv layer.
                Defaults to True.
            bn_momentum (float): Momentum for BatchNorm layers. Defaults to 0.1.
        """
        super(cifar100_vgg16, self).__init__(batch_size, device)
        self._dropout = dropout
        self._batch_norm = batch_norm
        self._bn_momentum = bn_momentum

    def set_up(self):
        """Set up the VGG 16 test problem on Cifar-100."""
        # Initialize dataset
        self.dataset = CIFAR100(self._batch_size)

        # Initialize model with BatchNorm and reduced dropout
        self.model = vgg16(num_outputs=100, input_size=(224, 224),
                           batch_norm=self._batch_norm, dropout=self._dropout,
                           bn_momentum=self._bn_momentum)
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
