import torch

from Task2.utils.model import BaselineCNN

# Create model
model = BaselineCNN()

# Test input
dummy_input = torch.randn(4, 1, 48, 48)

# Forward pass
output = model(dummy_input)

# Count parameters
total_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Model created successfully!")
print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)
print("Trainable parameters:", total_params)

print("Model architecture:")
print(model)