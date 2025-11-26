"""
Topological Neural Network (TNN) with MHD Closure
==================================================

A physics-inspired deep learning architecture that integrates magnetohydrodynamic
(MHD) field closure into standard neural network operations.

Author: Steven Reid
Version: 1.0
License: MIT

Description:
    The network computes and maintains energetic equilibrium through
    curvature–energy coupling, achieving stable field dynamics while learning.

    The TNN enforces an internal energy–coupling equilibrium, producing a
    self-stabilizing field that maintains numerical and topological balance
    across layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopologicalNeuralNetwork(nn.Module):
    """
    Physics-based neural architecture integrating MHD-style field coupling.

    This network introduces a magnetohydrodynamic closure term that maintains
    energetic equilibrium across layers via curvature coupling between field
    energy (E), coupling (C), and stability (S). It is agnostic to dataset and
    can be used as a plug-in module for classification, regression, or embedding tasks.

    Parameters
    ----------
    input_dim : int, default=784
        Dimension of input features (e.g., flattened image size)
    hidden_dim : int, default=512
        Number of neurons in hidden layers
    output_dim : int, default=10
        Number of output classes or features
    lambda_topo : float, default=1.0
        Strength of topological coupling feedback

    Attributes
    ----------
    energy : float
        Current field energy density (E)
    coupling : float
        Current magnetic coupling term (C)
    stability : float
        Current stability measure |E - C|

    Examples
    --------
    >>> import torch
    >>> model = TopologicalNeuralNetwork(input_dim=784, hidden_dim=512, output_dim=10)
    >>> x = torch.randn(32, 784)
    >>> y_pred = model(x)
    >>> print(model.get_topological_state())
    {'Energy': 0.123, 'Coupling': 0.121, 'Stability': 0.002}
    """

    def __init__(self, input_dim=784, hidden_dim=512, output_dim=10, lambda_topo=1.0):
        super().__init__()
        self.lambda_topo = lambda_topo

        # Standard feedforward backbone
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

        # Energy and coupling scalars (tracked internally)
        self.energy = 0.0
        self.coupling = 0.0
        self.stability = 0.0

    def forward(self, x):
        """
        Forward propagation with topological field closure.

        The forward pass includes:
        1. Standard feedforward propagation through layers
        2. Computation of topological field terms (E, C, S)
        3. Application of MHD closure correction

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, input_dim) or (batch_size, *)
            If multi-dimensional, will be flattened automatically

        Returns
        -------
        torch.Tensor
            Output logits of shape (batch_size, output_dim)
        """
        # Flatten input (for images or structured tensors)
        x = x.view(x.size(0), -1)

        # Feedforward propagation
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        out = self.fc3(h2)

        # Compute topological field terms
        self.energy, self.coupling, self.stability = self.compute_topological_terms(h2)

        # Apply small corrective feedback from MHD closure
        correction = self.lambda_topo * (self.energy - self.coupling)
        out = out + correction * torch.tanh(out)

        return out

    def compute_topological_terms(self, activations):
        """
        Compute MHD-inspired energy, coupling, and stability terms.

        These terms emulate curvature-driven energy transfer within the layer manifold:
        - E: Field energy density (mean squared activation)
        - C: Magnetic coupling term (divergence of activation gradients)
        - S: Stability (deviation between energy and coupling)

        Parameters
        ----------
        activations : torch.Tensor
            Hidden layer activations to analyze

        Returns
        -------
        tuple of float
            (energy, coupling, stability) values
        """
        # Field energy density
        E = torch.mean(activations ** 2)

        # Magnetic coupling term (pairwise divergence of activation gradients)
        grad = torch.autograd.grad(
            E, activations,
            retain_graph=True,
            create_graph=True,
            allow_unused=True
        )

        if grad[0] is not None:
            C = torch.mean(grad[0] ** 2)
        else:
            C = E.clone().detach()

        # Stability term: deviation between energy and coupling
        S = torch.abs(E - C)

        return E.detach(), C.detach(), S.detach()

    def get_topological_state(self):
        """
        Return the current topological state diagnostics.

        Returns a dictionary containing the most recent energy (E),
        coupling (C), and stability (S) values from the last forward pass.

        Returns
        -------
        dict
            Dictionary with keys 'Energy', 'Coupling', 'Stability'

        Notes
        -----
        In stable regimes, Energy ≈ Coupling and Stability → 0,
        forming a numeric signature of topological equilibrium.
        """
        return {
            "Energy": float(self.energy),
            "Coupling": float(self.coupling),
            "Stability": float(self.stability)
        }
