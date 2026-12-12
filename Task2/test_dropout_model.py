import torch

from Task2.models.dropout_model import DropoutCNN

model = DropoutCNN(num_classes=7, dropout_rate=0.5)

dummy_input = torch.randn(4, 1, 48, 48)

output = model(dummy_input)

print("Dropout Model Created Successfully!")

print("Input Shape:", dummy_input.shape)

print("Output Shape:", output.shape)

print(
    "Trainable Parameters:",
    sum(p.numel() for p in model.parameters() if p.requires_grad)
)

print(model)