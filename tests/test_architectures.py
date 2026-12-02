"""Comprehensive tests for all TorchOBS PyTorch architectures."""

import pytest
import torch
import torch.nn as nn

from torchobs.pytorch.testproblems import (
    _logreg, _mlp, _2c2d, _3c3d, _vgg, _wrn,
    _inception_v3, _vae
)
from torchobs.pytorch.testproblems.cifar100_allcnnc import AllCNNC
from torchobs.pytorch.testproblems._gpt_micro import GPTMicro
from torchobs.pytorch.testproblems._vit_micro import ViTMicro
from test_utils import (
    set_seed, assert_shape, count_parameters,
    check_gpu_available, get_dummy_batch, get_dummy_sequence_batch
)


class TestLogisticRegression:
    """Tests for Logistic Regression architecture."""

    def test_model_creation(self):
        """Test model can be created."""
        model = _logreg.LogisticRegression(num_outputs=10)
        assert model is not None
        assert isinstance(model, nn.Module)

    def test_forward_pass(self):
        """Test forward pass with random input."""
        model = _logreg.LogisticRegression(num_outputs=10)
        x = torch.randn(32, 1, 28, 28)

        output = model(x)
        assert_shape(output, (32, 10), "logreg output")

    def test_parameter_count(self):
        """Test parameter count is reasonable."""
        model = _logreg.LogisticRegression(num_outputs=10)
        num_params = count_parameters(model)

        # 784 * 10 + 10 = 7850
        expected = 784 * 10 + 10
        assert num_params == expected

    def test_gradient_flow(self):
        """Test gradients flow through model."""
        model = _logreg.LogisticRegression(num_outputs=10)
        x = torch.randn(32, 1, 28, 28)
        y = torch.randint(0, 10, (32,))

        output = model(x)
        loss = nn.functional.cross_entropy(output, y)
        loss.backward()

        # Check all parameters have gradients
        for param in model.parameters():
            assert param.grad is not None


class TestMLP:
    """Tests for Multi-Layer Perceptron architecture."""

    def test_model_creation(self):
        """Test model can be created."""
        model = _mlp.MLP(num_outputs=10)
        assert model is not None

    def test_forward_pass(self):
        """Test forward pass with random input."""
        model = _mlp.MLP(num_outputs=10)
        x = torch.randn(32, 1, 28, 28)

        output = model(x)
        assert_shape(output, (32, 10), "MLP output")

    def test_different_batch_sizes(self):
        """Test with different batch sizes."""
        model = _mlp.MLP(num_outputs=10)

        for batch_size in [1, 16, 32, 64, 128]:
            x = torch.randn(batch_size, 1, 28, 28)
            output = model(x)
            assert_shape(output, (batch_size, 10), f"MLP output (batch={batch_size})")

    def test_parameter_count(self):
        """Test parameter count is reasonable."""
        model = _mlp.MLP(num_outputs=10)
        num_params = count_parameters(model)

        # Expected: 784*1000 + 1000 + 1000*500 + 500 + 500*100 + 100 + 100*10 + 10
        # = 784,000 + 1,000 + 500,000 + 500 + 50,000 + 100 + 1,000 + 10 = 1,336,610
        assert 1_336_000 < num_params < 1_337_000


class Test2C2D:
    """Tests for 2C2D architecture."""

    def test_model_creation(self):
        """Test model can be created."""
        model = _2c2d.TwoC2D(num_outputs=10)
        assert model is not None

    def test_forward_pass(self):
        """Test forward pass with random input."""
        model = _2c2d.TwoC2D(num_outputs=10)
        x = torch.randn(32, 1, 28, 28)

        output = model(x)
        assert_shape(output, (32, 10), "2C2D output")

    def test_gradient_flow(self):
        """Test gradients flow through conv and dense layers."""
        model = _2c2d.TwoC2D(num_outputs=10)
        x = torch.randn(32, 1, 28, 28)
        y = torch.randint(0, 10, (32,))

        output = model(x)
        loss = nn.functional.cross_entropy(output, y)
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"


class Test3C3D:
    """Tests for 3C3D architecture."""

    def test_model_creation(self):
        """Test model can be created."""
        model = _3c3d.ThreeC3D(num_outputs=10)
        assert model is not None

    def test_forward_pass(self):
        """Test forward pass with CIFAR-10 sized input."""
        model = _3c3d.ThreeC3D(num_outputs=10)
        x = torch.randn(32, 3, 32, 32)

        output = model(x)
        assert_shape(output, (32, 10), "3C3D output")

    def test_parameter_count(self):
        """Test parameter count is reasonable."""
        model = _3c3d.ThreeC3D(num_outputs=10)
        num_params = count_parameters(model)

        # Should be several hundred thousand parameters
        assert 100000 < num_params < 5000000


class TestVGG:
    """Tests for VGG architectures."""

    def test_vgg16_creation(self):
        """Test VGG16 can be created."""
        model = _vgg.vgg16(num_outputs=10)
        assert model is not None

    def test_vgg16_forward_pass(self):
        """Test VGG16 forward pass."""
        model = _vgg.vgg16(num_outputs=10)
        x = torch.randn(8, 3, 32, 32)  # Smaller batch for VGG

        output = model(x)
        assert_shape(output, (8, 10), "VGG16 output")

    def test_vgg19_creation(self):
        """Test VGG19 can be created."""
        model = _vgg.vgg19(num_outputs=10)
        assert model is not None

    def test_vgg19_forward_pass(self):
        """Test VGG19 forward pass."""
        model = _vgg.vgg19(num_outputs=10)
        x = torch.randn(8, 3, 32, 32)

        output = model(x)
        assert_shape(output, (8, 10), "VGG19 output")

    def test_vgg16_parameter_count(self):
        """Test VGG16 has more parameters than VGG19."""
        model16 = _vgg.vgg16(num_outputs=10)
        model19 = _vgg.vgg19(num_outputs=10)

        params16 = count_parameters(model16)
        params19 = count_parameters(model19)

        # VGG19 should have more parameters
        assert params19 > params16


class TestWRN:
    """Tests for Wide Residual Network."""

    def test_wrn_creation(self):
        """Test WRN can be created."""
        # WRN-16-4
        model = _wrn.wrn_16_4(num_outputs=10)
        assert model is not None

    def test_wrn_forward_pass(self):
        """Test WRN forward pass."""
        model = _wrn.wrn_16_4(num_outputs=10)
        x = torch.randn(16, 3, 32, 32)

        output = model(x)
        assert_shape(output, (16, 10), "WRN output")

    def test_wrn_train_mode(self):
        """Test WRN in train mode (batch norm)."""
        model = _wrn.wrn_16_4(num_outputs=10)
        model.train()

        x = torch.randn(16, 3, 32, 32)
        output = model(x)

        assert output is not None

    def test_wrn_eval_mode(self):
        """Test WRN in eval mode (batch norm)."""
        model = _wrn.wrn_16_4(num_outputs=10)
        model.eval()

        x = torch.randn(16, 3, 32, 32)
        output = model(x)

        assert output is not None


class TestInceptionV3:
    """Tests for Inception V3."""

    def test_inception_creation(self):
        """Test Inception V3 can be created."""
        model = _inception_v3.inception_v3(num_classes=1000, aux_logits=False)
        assert model is not None

    @pytest.mark.slow
    def test_inception_forward_pass(self):
        """Test Inception V3 forward pass."""
        model = _inception_v3.inception_v3(num_classes=1000, aux_logits=False)
        x = torch.randn(4, 3, 299, 299)  # Small batch, large input

        output = model(x)
        assert_shape(output, (4, 1000), "Inception V3 output")

    def test_inception_parameter_count(self):
        """Test Inception V3 has many parameters."""
        model = _inception_v3.inception_v3(num_classes=1000, aux_logits=False)
        num_params = count_parameters(model)

        # Inception V3 has ~20M+ parameters
        assert num_params > 10000000


class TestVAE:
    """Tests for Variational Autoencoder."""

    def test_vae_creation(self):
        """Test VAE can be created."""
        model = _vae.vae(n_latent=8)
        assert model is not None

    def test_vae_forward_pass(self):
        """Test VAE forward pass."""
        model = _vae.vae(n_latent=8)
        x = torch.randn(32, 1, 28, 28)

        reconstruction, mean, logvar = model(x)

        assert_shape(reconstruction, (32, 28, 28), "VAE reconstruction")
        assert_shape(mean, (32, 8), "VAE mean")  # latent_dim=8
        assert_shape(logvar, (32, 8), "VAE logvar")

    def test_vae_train_eval_modes(self):
        """Test VAE in train and eval modes."""
        model = _vae.vae(n_latent=8)
        x = torch.randn(32, 1, 28, 28)

        # Train mode
        model.train()
        recon_train, _, _ = model(x)
        assert recon_train is not None

        # Eval mode
        model.eval()
        recon_eval, _, _ = model(x)
        assert recon_eval is not None


class TestAllCNNC:
    """Tests for All-CNN-C architecture."""

    def test_allcnnc_creation(self):
        """Test All-CNN-C can be created."""
        model = AllCNNC(num_outputs=100)
        assert model is not None

    def test_allcnnc_forward_pass(self):
        """Test All-CNN-C forward pass."""
        model = AllCNNC(num_outputs=100)
        x = torch.randn(32, 3, 32, 32)

        output = model(x)
        assert_shape(output, (32, 100), "All-CNN-C output")

    def test_allcnnc_no_pooling(self):
        """Test that All-CNN-C uses strided conv instead of pooling."""
        model = AllCNNC(num_outputs=100)

        # Check that there are no MaxPool layers
        has_pooling = any(isinstance(m, nn.MaxPool2d) for m in model.modules())
        assert not has_pooling, "All-CNN-C should not have max pooling layers"


class TestGPTMicro:
    """Tests for GPT-Micro architecture."""

    def test_model_creation(self):
        """Test model can be created."""
        model = GPTMicro()
        assert model is not None
        assert isinstance(model, torch.nn.Module)

    def test_forward_pass(self):
        """Test forward pass with random integer input."""
        model = GPTMicro()
        model.eval()
        B, T = 4, 64
        x = torch.randint(0, 256, (B, T))

        with torch.no_grad():
            out = model(x)

        assert_shape(out, (B, T, 256), "GPTMicro output")

    def test_parameter_count(self):
        """Test parameter count is in the 1.2M–1.3M range."""
        model = GPTMicro()
        # Weight tying: lm_head shares weights with token_emb, so
        # count_parameters (which uses requires_grad) will count them once.
        # Use numel() across all unique parameter tensors instead.
        unique_params = {id(p): p for p in model.parameters()}
        num_params = sum(p.numel() for p in unique_params.values())
        assert 1_200_000 <= num_params <= 1_300_000, (
            f"Expected 1.2M–1.3M params, got {num_params:,}"
        )

    def test_gradient_flow(self):
        """Test gradients flow through all parameters."""
        model = GPTMicro()
        model.train()
        B, T = 2, 32
        x = torch.randint(0, 256, (B, T))
        targets = torch.randint(0, 256, (B, T))

        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, 256), targets.view(-1)
        )
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_causal_mask(self):
        """Test that changing a future token does not affect earlier logits."""
        model = GPTMicro()
        model.eval()

        B, T = 1, 16
        x1 = torch.randint(0, 256, (B, T))
        x2 = x1.clone()
        # Modify position 8 onwards — should not affect logits at position 7
        x2[:, 8:] = torch.randint(0, 256, (B, T - 8))

        with torch.no_grad():
            out1 = model(x1)
            out2 = model(x2)

        # Logits at position 7 must be identical (causality)
        assert torch.allclose(out1[:, :8, :], out2[:, :8, :]), (
            "Causal mask violation: logits at earlier positions changed "
            "when only future tokens were modified."
        )


# Parametrized tests for all architectures
@pytest.mark.parametrize("model_fn,input_shape,output_size", [
    (_logreg.LogisticRegression, (16, 1, 28, 28), 10),
    (_mlp.MLP, (16, 1, 28, 28), 10),
    (_2c2d.TwoC2D, (16, 1, 28, 28), 10),
    (_3c3d.ThreeC3D, (16, 3, 32, 32), 10),
    (AllCNNC, (16, 3, 32, 32), 100),
])
def test_architecture_backward_pass(model_fn, input_shape, output_size):
    """Test that backward pass works for all architectures."""
    model = model_fn(num_outputs=output_size)
    x = torch.randn(*input_shape)
    y = torch.randint(0, output_size, (input_shape[0],))

    output = model(x)
    loss = nn.functional.cross_entropy(output, y)
    loss.backward()

    # Verify all parameters have gradients
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"


@pytest.mark.skipif(not check_gpu_available(), reason="CUDA not available")
@pytest.mark.parametrize("model_fn,input_shape,output_size", [
    (_logreg.LogisticRegression, (16, 1, 28, 28), 10),
    (_mlp.MLP, (16, 1, 28, 28), 10),
    (_2c2d.TwoC2D, (16, 1, 28, 28), 10),
])
def test_architecture_gpu(model_fn, input_shape, output_size):
    """Test architectures work on GPU."""
    device = torch.device('cuda')
    model = model_fn(num_outputs=output_size).to(device)
    x = torch.randn(*input_shape).to(device)

    output = model(x)
    assert output.device.type == 'cuda'


class TestViTMicro:
    """Tests for ViT-Micro (Vision Transformer) architecture."""

    def test_model_creation(self):
        """Test model can be created with default hyperparameters."""
        model = ViTMicro(num_classes=101)
        assert model is not None
        assert isinstance(model, nn.Module)

    def test_forward_pass_default(self):
        """Test forward pass with default 96×96 input."""
        set_seed(42)
        model = ViTMicro(image_size=96, patch_size=16, num_classes=101)
        x = torch.randn(4, 3, 96, 96)
        out = model(x)
        assert_shape(out, (4, 101), "ViTMicro output")

    def test_forward_pass_custom(self):
        """Test forward pass with custom image size and patch size."""
        set_seed(42)
        model = ViTMicro(image_size=64, patch_size=8, num_classes=10,
                         embed_dim=96, depth=2, num_heads=3)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        assert_shape(out, (2, 10), "ViTMicro custom output")

    def test_parameter_count(self):
        """Test parameter count is in the 1–3M range."""
        model = ViTMicro(
            image_size=96, patch_size=16, num_classes=101,
            embed_dim=192, depth=6, num_heads=3, mlp_ratio=4.0,
        )
        n_params = count_parameters(model)
        # Expect ~2.84M parameters
        assert 2_500_000 < n_params < 3_200_000, (
            f"Parameter count {n_params:,} is outside the expected 2.5M–3.2M range"
        )

    def test_gradient_flow(self):
        """Test gradients flow through the full model."""
        set_seed(42)
        model = ViTMicro(image_size=96, patch_size=16, num_classes=101)
        x = torch.randn(2, 3, 96, 96)
        y = torch.randint(0, 101, (2,))

        out = model(x)
        loss = nn.functional.cross_entropy(out, y)
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_patch_assertion(self):
        """Test that image_size not divisible by patch_size raises AssertionError."""
        with pytest.raises(AssertionError):
            ViTMicro(image_size=95, patch_size=16, num_classes=10)

    def test_batch_size_one(self):
        """Test forward pass with batch size 1 (edge case)."""
        model = ViTMicro(image_size=96, patch_size=16, num_classes=101)
        x = torch.randn(1, 3, 96, 96)
        out = model(x)
        assert_shape(out, (1, 101), "ViTMicro batch=1 output")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
