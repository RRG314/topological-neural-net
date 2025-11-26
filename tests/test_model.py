"""
Unit tests for Topological Neural Network.

Run with: pytest tests/
"""

import torch
import pytest
from topological_nn import TopologicalNeuralNetwork


class TestTopologicalNeuralNetwork:
    """Test suite for TNN model."""

    def test_model_initialization(self):
        """Test that model initializes with correct parameters."""
        model = TopologicalNeuralNetwork(
            input_dim=784,
            hidden_dim=512,
            output_dim=10,
            lambda_topo=1.0
        )

        assert model.lambda_topo == 1.0
        assert model.fc1.in_features == 784
        assert model.fc1.out_features == 512
        assert model.fc3.out_features == 10

    def test_forward_pass_shape(self):
        """Test that forward pass produces correct output shape."""
        model = TopologicalNeuralNetwork(input_dim=784, output_dim=10)
        batch_size = 32

        x = torch.randn(batch_size, 784)
        output = model(x)

        assert output.shape == (batch_size, 10)

    def test_forward_pass_multidim_input(self):
        """Test that model handles multi-dimensional input correctly."""
        model = TopologicalNeuralNetwork(input_dim=784, output_dim=10)

        # Input as image shape (batch, channels, height, width)
        x = torch.randn(16, 1, 28, 28)
        output = model(x)

        assert output.shape == (16, 10)

    def test_topological_state(self):
        """Test that topological state is computed and accessible."""
        model = TopologicalNeuralNetwork()

        x = torch.randn(8, 784)
        _ = model(x)

        state = model.get_topological_state()

        assert "Energy" in state
        assert "Coupling" in state
        assert "Stability" in state
        assert isinstance(state["Energy"], float)
        assert isinstance(state["Coupling"], float)
        assert isinstance(state["Stability"], float)

    def test_stability_computation(self):
        """Test that stability is |E - C|."""
        model = TopologicalNeuralNetwork()

        x = torch.randn(16, 784)
        _ = model(x)

        state = model.get_topological_state()
        expected_stability = abs(state["Energy"] - state["Coupling"])

        assert pytest.approx(state["Stability"], abs=1e-6) == expected_stability

    def test_gradient_flow(self):
        """Test that gradients flow through the model."""
        model = TopologicalNeuralNetwork()

        x = torch.randn(4, 784)
        target = torch.randint(0, 10, (4,))

        output = model(x)
        loss = torch.nn.functional.cross_entropy(output, target)
        loss.backward()

        # Check that gradients exist
        for param in model.parameters():
            assert param.grad is not None

    def test_different_lambda_values(self):
        """Test that different lambda_topo values affect outputs."""
        x = torch.randn(8, 784)

        model1 = TopologicalNeuralNetwork(lambda_topo=0.0)
        model2 = TopologicalNeuralNetwork(lambda_topo=10.0)

        # Copy weights to make them identical
        model2.load_state_dict(model1.state_dict())

        with torch.no_grad():
            out1 = model1(x)
            out2 = model2(x)

        # Outputs should differ due to different lambda_topo
        assert not torch.allclose(out1, out2, atol=1e-4)

    def test_reproducibility(self):
        """Test that model produces same outputs for same inputs."""
        torch.manual_seed(42)
        model = TopologicalNeuralNetwork()

        x = torch.randn(8, 784)

        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)

        assert torch.allclose(out1, out2)


if __name__ == "__main__":
    # Simple test runner if pytest is not available
    print("Running basic tests...")

    test = TestTopologicalNeuralNetwork()

    try:
        test.test_model_initialization()
        print("✓ Model initialization test passed")

        test.test_forward_pass_shape()
        print("✓ Forward pass shape test passed")

        test.test_topological_state()
        print("✓ Topological state test passed")

        test.test_gradient_flow()
        print("✓ Gradient flow test passed")

        print("\nAll basic tests passed!")

    except Exception as e:
        print(f"✗ Test failed: {e}")
        raise
