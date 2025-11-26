"""
Topological Neural Network (TNN) with MHD Closure
==================================================

A physics-inspired deep learning framework that integrates magnetohydrodynamic
field closure into neural network learning.

Example usage:
    >>> from topological_nn import TopologicalNeuralNetwork
    >>> import torch
    >>>
    >>> model = TopologicalNeuralNetwork(input_dim=784, hidden_dim=512, output_dim=10)
    >>> x = torch.randn(32, 784)
    >>> output = model(x)
    >>> print(model.get_topological_state())

Author: Steven Reid
Version: 1.0.0
License: MIT
"""

from .model import TopologicalNeuralNetwork

__version__ = "1.0.0"
__author__ = "Steven Reid"
__all__ = ["TopologicalNeuralNetwork"]
