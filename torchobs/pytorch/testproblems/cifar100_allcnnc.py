"""The all convolutional model All-CNN-C for CIFAR-100."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..datasets.cifar100 import CIFAR100
from .testproblem import TestProblem


class AllCNNC(nn.Module):
    """All Convolutional Neural Network C (All-CNN-C).

    Details about the architecture can be found in the original paper:
    https://arxiv.org/abs/1412.6806

    All-CNN-C uses only convolutional layers (no max pooling).
    Downsampling is achieved through strided convolutions.
    Progressive dropout is applied.

    Args:
        num_outputs (int): Number of output classes.
        dropout_input (float): Dropout probability applied before the first
            conv block. Defaults to 0.1.
        dropout_conv (float): Dropout probability applied before the second
            and third conv blocks. Defaults to 0.3.
    """

    def __init__(self, num_outputs=100, dropout_input=0.1, dropout_conv=0.3):
        super(AllCNNC, self).__init__()

        self.num_outputs = num_outputs

        # First block (input dropout)
        self.dropout1 = nn.Dropout2d(dropout_input)
        self.conv1_1 = nn.Conv2d(3, 96, kernel_size=3, padding=1)
        self.conv1_2 = nn.Conv2d(96, 96, kernel_size=3, padding=1)
        self.conv1_3 = nn.Conv2d(96, 96, kernel_size=3, stride=2, padding=1)

        # Second block
        self.dropout2 = nn.Dropout2d(dropout_conv)
        self.conv2_1 = nn.Conv2d(96, 192, kernel_size=3, padding=1)
        self.conv2_2 = nn.Conv2d(192, 192, kernel_size=3, padding=1)
        self.conv2_3 = nn.Conv2d(192, 192, kernel_size=3, stride=2, padding=1)

        # Third block
        self.dropout3 = nn.Dropout2d(dropout_conv)
        self.conv3_1 = nn.Conv2d(192, 192, kernel_size=3, padding=0)  # valid padding
        self.conv3_2 = nn.Conv2d(192, 192, kernel_size=1)
        self.conv3_3 = nn.Conv2d(192, num_outputs, kernel_size=1)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using Xavier/Glorot normal and constant bias."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.1)

    def forward(self, x):
        """Forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, 32, 32).

        Returns:
            torch.Tensor: Logits of shape (batch_size, num_outputs).
        """
        # First block with dropout 0.1
        x = self.dropout1(x)
        x = F.relu(self.conv1_1(x))
        x = F.relu(self.conv1_2(x))
        x = F.relu(self.conv1_3(x))  # Strided conv for downsampling

        # Second block with dropout 0.3
        x = self.dropout2(x)
        x = F.relu(self.conv2_1(x))
        x = F.relu(self.conv2_2(x))
        x = F.relu(self.conv2_3(x))  # Strided conv for downsampling

        # Third block with dropout 0.3
        x = self.dropout3(x)
        x = F.relu(self.conv3_1(x))
        x = F.relu(self.conv3_2(x))
        # Final conv produces logits — no activation, allowing negative values
        x = self.conv3_3(x)

        # Global average pooling -> logits
        x = torch.mean(x, dim=[2, 3])

        return x


class cifar100_allcnnc(TestProblem):
    """TorchOBS test problem class for the All Convolutional Neural Network C
    on Cifar-100.

    Details about the architecture can be found in the original paper:
    https://arxiv.org/abs/1412.6806

    The paper does not comment on initialization; here we use Xavier for conv
    filters and constant 0.1 for biases.

    The reference training parameters from the paper are batch size = 256,
    num_epochs = 350 using the Momentum optimizer with mu = 0.9 and
    an initial learning rate of alpha = 0.05 and decrease by a factor of
    10 after 200, 250 and 300 epochs.

    Args:
        batch_size (int): Batch size to use.
        device (str or torch.device, optional): Device to use.
    """

    def __init__(self, batch_size, device=None, dropout_input=0.1, dropout_conv=0.3):
        """Create a new All CNN C test problem instance on Cifar-100.

        Args:
            batch_size (int): Batch size to use.
            device (str or torch.device, optional): Device to use.
            dropout_input (float): Dropout probability before the first conv
                block. Defaults to 0.1.
            dropout_conv (float): Dropout probability before the second and
                third conv blocks. Defaults to 0.3.
        """
        super(cifar100_allcnnc, self).__init__(batch_size, device)
        self._dropout_input = dropout_input
        self._dropout_conv = dropout_conv

    def set_up(self):
        """Set up the All CNN C test problem on Cifar-100."""
        # Initialize dataset
        self.dataset = CIFAR100(self._batch_size)

        # Initialize model
        self.model = AllCNNC(num_outputs=100, dropout_input=self._dropout_input,
                             dropout_conv=self._dropout_conv)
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
