import torch

from Task2.utils.batch_norm_model import BatchNormCNN

model = BatchNormCNN()

dummy_input = torch.randn(4, 1, 48, 48)

output = model(dummy_input)

total_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Batch Normalization Model Created Successfully!")
print("Input Shape:", dummy_input.shape)
print("Output Shape:", output.shape)
print("Trainable Parameters:", total_params)

print(model)