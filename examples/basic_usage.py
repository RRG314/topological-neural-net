#!/usr/bin/env python3
"""
Basic Usage Example for Topological Neural Network
===================================================

This script demonstrates how to use the TNN in a simple training loop.

Author: Steven Reid
License: MIT
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from topological_nn.model import TopologicalNeuralNetwork


def main():
    """Run a simple MNIST training example with TNN."""

    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 128
    learning_rate = 0.001
    epochs = 5

    print("="*70)
    print("Topological Neural Network - Basic Usage Example")
    print("="*70)
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Epochs: {epochs}")
    print()

    # Load MNIST dataset
    print("Loading MNIST dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = datasets.MNIST(
        root='/tmp',
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root='/tmp',
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"✓ Training samples: {len(train_dataset)}")
    print(f"✓ Test samples: {len(test_dataset)}")
    print()

    # Initialize model
    print("Initializing Topological Neural Network...")
    model = TopologicalNeuralNetwork(
        input_dim=784,      # 28x28 flattened MNIST images
        hidden_dim=512,     # Hidden layer size
        output_dim=10,      # 10 digit classes
        lambda_topo=1.0     # Topological coupling strength
    ).to(device)

    print(f"✓ Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()

    # Setup optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    print("Starting training...")
    print("-" * 70)

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            # Forward pass
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Track metrics
            train_loss += loss.item() * data.size(0)
            pred = output.argmax(dim=1, keepdim=True)
            train_correct += pred.eq(target.view_as(pred)).sum().item()
            train_total += data.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        # Evaluate
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)

                test_loss += loss.item() * data.size(0)
                pred = output.argmax(dim=1, keepdim=True)
                test_correct += pred.eq(target.view_as(pred)).sum().item()
                test_total += data.size(0)

        test_loss /= test_total
        test_acc = test_correct / test_total

        # Get topological state
        topo_state = model.get_topological_state()

        # Print progress
        print(f"Epoch {epoch}/{epochs}")
        print(f"  Train: Loss={train_loss:.4f}, Acc={train_acc:.4f}")
        print(f"  Test:  Loss={test_loss:.4f}, Acc={test_acc:.4f}")
        print(f"  Topological State:")
        print(f"    Energy:    {topo_state['Energy']:.6f}")
        print(f"    Coupling:  {topo_state['Coupling']:.6f}")
        print(f"    Stability: {topo_state['Stability']:.6f}")
        print()

    print("-" * 70)
    print("✓ Training complete!")
    print(f"Final test accuracy: {test_acc:.2%}")
    print()

    # Demonstrate inference with topological monitoring
    print("Demonstrating inference with topological state monitoring...")
    model.eval()

    with torch.no_grad():
        # Get a single batch
        data, target = next(iter(test_loader))
        data, target = data.to(device), target.to(device)

        # Forward pass
        output = model(data)
        predictions = output.argmax(dim=1)

        # Show a few predictions
        print(f"\nSample predictions (first 10):")
        for i in range(min(10, len(target))):
            print(f"  True: {target[i].item()}, Predicted: {predictions[i].item()}")

        # Show topological state
        state = model.get_topological_state()
        print(f"\nTopological state during inference:")
        print(f"  Energy:    {state['Energy']:.6f}")
        print(f"  Coupling:  {state['Coupling']:.6f}")
        print(f"  Stability: {state['Stability']:.6f}")
        print()
        print("Note: Low stability (|E - C| ≈ 0) indicates topological equilibrium")

    print("="*70)
    print("Example complete!")
    print("="*70)


if __name__ == "__main__":
    main()
