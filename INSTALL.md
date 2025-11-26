# Installation Guide

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install torch torchvision numpy matplotlib
```

### 2. Install the Package

For development (editable install):

```bash
pip install -e .
```

For regular installation:

```bash
pip install .
```

### 3. Verify Installation

```python
import torch
from topological_nn import TopologicalNeuralNetwork

# Create model
model = TopologicalNeuralNetwork(
    input_dim=784,
    hidden_dim=512,
    output_dim=10,
    lambda_topo=1.0
)

# Test forward pass
x = torch.randn(32, 784)
output = model(x)

print("Output shape:", output.shape)
print("Topological state:", model.get_topological_state())
```

## Running Examples

### Basic Usage Example

```bash
python examples/basic_usage.py
```

This will train a TNN on MNIST for 5 epochs and display topological metrics.

### Full Benchmark Suite

```bash
python examples/benchmark.py
```

This runs comprehensive benchmarks on MNIST, Fashion-MNIST, KMNIST, and CIFAR-10, comparing TNN against a baseline MLP. Results are saved to `./outputs/`.

## Package Structure

```
topological-neural-net/
├── topological_nn/          # Main package
│   ├── __init__.py
│   └── model.py             # TopologicalNeuralNetwork class
├── examples/                # Usage examples
│   ├── basic_usage.py       # Simple training example
│   └── benchmark.py         # Multi-dataset benchmark
├── tests/                   # Test suite
│   └── __init__.py
├── docs/                    # Reference documentation
├── setup.py                 # Package installation config
├── requirements.txt         # Dependencies
├── README.md               # Main documentation
└── LICENSE                 # MIT License
```

## Troubleshooting

### CUDA Support

If you have a CUDA-capable GPU and want to use it:

```bash
# Install PyTorch with CUDA support (adjust version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Import Errors

If you get import errors, make sure you're in the repository root directory and have installed the package:

```bash
cd /path/to/topological-neural-net
pip install -e .
```

Or add the repository to your Python path:

```python
import sys
sys.path.insert(0, '/path/to/topological-neural-net')
from topological_nn import TopologicalNeuralNetwork
```
