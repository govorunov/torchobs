"""ViT-Micro architecture for Food-101."""

import torch.nn.functional as F

from ._vit_micro import ViTMicro
from ..datasets.food101 import Food101
from .testproblem import TestProblem


class food101_vit_micro(TestProblem):
    """TorchOBS test problem class for ViT-Micro on Food-101.

    Food-101 consists of 101 food categories with 750 training and 250 test
    images per class (75,750 train / 25,250 test total).  Images are resized
    and cropped to 96×96 to suit the micro-scale ViT architecture.

    Architecture (ViT-Micro-192):

    - Patch size 16×16 → 36 non-overlapping patches per image
    - Embed dimension 192, 6 transformer encoder blocks, 3 attention heads
    - MLP expansion ratio 4 (hidden dim 768)
    - Learnable [CLS] token and positional embeddings
    - Classification head applied to the final [CLS] representation
    - Dropout 0.1 throughout
    - **~2.84 M parameters**

    The model is the first transformer-based (ViT) test problem in TorchOBS,
    providing a benchmark that exercises attention-based optimisation dynamics
    absent from all-convolutional and dense baselines.

    Loss function: cross-entropy.

    Reference training parameters:

    - Batch size: 128
    - Epochs: 50–100
    - AdamW with ``learning_rate ≈ 3e-4`` and ``weight_decay = 1e-4`` works
      well as a baseline.

    Args:
        batch_size (int): Batch size to use.
        device (str or torch.device, optional): Device to use. Defaults to
            ``'mps'`` on Apple Silicon, ``'cuda'`` if available, else
            ``'cpu'``.

    Attributes:
        dataset: The :class:`~torchobs.pytorch.datasets.food101.Food101`
            instance configured for 96×96 images.
        model: The :class:`~torchobs.pytorch.testproblems._vit_micro.ViTMicro`
            model (``nn.Module``).
        device: The device where computations are performed.
    """

    def __init__(self, batch_size, device=None, image_size=96, patch_size=16,
                 embed_dim=192, depth=6, num_heads=3, mlp_ratio=4.0, dropout=0.1):
        """Create a new ViT-Micro test problem instance on Food-101.

        Args:
            batch_size (int): Batch size to use.
            device (str or torch.device, optional): Device to use.
            image_size (int): Input image side length. Must be divisible by
                ``patch_size``. Defaults to 96.
            patch_size (int): Side length of each square patch. Defaults to 16.
            embed_dim (int): Token embedding dimension. Defaults to 192.
            depth (int): Number of transformer encoder blocks. Defaults to 6.
            num_heads (int): Number of attention heads. Defaults to 3.
            mlp_ratio (float): Ratio of MLP hidden dim to ``embed_dim``.
                Defaults to 4.0.
            dropout (float): Dropout probability throughout the model.
                Defaults to 0.1.
        """
        super(food101_vit_micro, self).__init__(batch_size, device)
        self._image_size = image_size
        self._patch_size = patch_size
        self._embed_dim = embed_dim
        self._depth = depth
        self._num_heads = num_heads
        self._mlp_ratio = mlp_ratio
        self._dropout = dropout

    def set_up(self):
        """Set up the ViT-Micro test problem on Food-101."""
        self.dataset = Food101(self._batch_size, target_size=self._image_size)

        self.model = ViTMicro(
            image_size=self._image_size,
            patch_size=self._patch_size,
            in_channels=3,
            num_classes=101,
            embed_dim=self._embed_dim,
            depth=self._depth,
            num_heads=self._num_heads,
            mlp_ratio=self._mlp_ratio,
            dropout=self._dropout,
        )
        self.model.to(self.device)

    def _compute_loss(self, outputs, targets, reduction='mean'):
        """Compute cross-entropy loss.

        Args:
            outputs (torch.Tensor): Model logits of shape
                ``(batch_size, num_classes)``.
            targets (torch.Tensor): Ground truth class indices of shape
                ``(batch_size,)``.
            reduction (str): ``'mean'`` or ``'none'``. Defaults to
                ``'mean'``.

        Returns:
            torch.Tensor: Scalar loss (``reduction='mean'``) or per-example
                losses of shape ``(batch_size,)`` (``reduction='none'``).
        """
        # Handle one-hot encoded targets
        if targets.dim() == 2 and targets.size(1) > 1:
            targets = targets.argmax(dim=1)

        return F.cross_entropy(outputs, targets, reduction=reduction)
