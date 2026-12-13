import torch
import torch.nn as nn
import torch.optim as optim

import pandas as pd
import matplotlib.pyplot as plt

# Reproducibility
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

from tqdm import tqdm
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from Task2.utils.dataset import load_datasets
from Task2.utils.batch_norm_model import BatchNormCNN


# Configuration
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Loading dataset...")

train_dataset, val_dataset, test_dataset, classes = load_datasets()

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Dataset loaded successfully!")
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Device:", DEVICE)


# Initialize model
model = BatchNormCNN().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nBatch Normalization CNN initialized!")


# History
history = []

best_accuracy = 0.0


# Training function
def train_one_epoch():

    model.train()

    running_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(train_loader, desc="Training"):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    loss = running_loss / total

    return loss, accuracy


# Validation function
def validate():

    model.eval()

    running_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in tqdm(val_loader, desc="Validation"):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predicted = torch.max(outputs, 1)[1]

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    loss = running_loss / total

    return loss, accuracy


# Training loop
print("\nStarting Batch Normalization Training...\n")

for epoch in range(EPOCHS):

    print(f"\nEpoch [{epoch+1}/{EPOCHS}]")

    train_loss, train_acc = train_one_epoch()

    val_loss, val_acc = validate()

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_acc:.2f}%")

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_acc:.2f}%")

    history.append({
        "Epoch": epoch + 1,
        "Train Loss": train_loss,
        "Validation Loss": val_loss,
        "Train Accuracy": train_acc,
        "Validation Accuracy": val_acc
    })

    if val_acc > best_accuracy:

        best_accuracy = val_acc

        torch.save(
            model.state_dict(),
            "Task2/models/batch_norm_best.pth"
        )

        print("Best Batch Normalization Model Saved!")


# Save training history
df = pd.DataFrame(history)

df.to_csv(
    "Task2/results/batch_norm_training_history.csv",
    index=False
)


# Load best model
print("\nLoading best Batch Normalization model...")

model.load_state_dict(
    torch.load(
        "Task2/models/batch_norm_best.pth",
        map_location=DEVICE
    )
)

model.eval()


# Classification report
all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())


report = classification_report(
    all_labels,
    all_predictions,
    target_names=classes
)

print("\n========== BATCH NORMALIZATION RESULTS ==========")

print("Best Validation Accuracy:", best_accuracy)

print("\nClassification Report:")
print(report)


with open(
    "Task2/results/batch_norm_classification_report.txt",
    "w"
) as f:

    f.write(report)


# Accuracy graph
plt.figure(figsize=(8, 5))

plt.plot(df["Epoch"], df["Train Accuracy"], label="Training")
plt.plot(df["Epoch"], df["Validation Accuracy"], label="Validation")

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Batch Normalization Accuracy")

plt.legend()
plt.savefig("Task2/graphs/batch_norm_accuracy.png")
plt.close()


# Loss graph
plt.figure(figsize=(8, 5))

plt.plot(df["Epoch"], df["Train Loss"], label="Training")
plt.plot(df["Epoch"], df["Validation Loss"], label="Validation")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Batch Normalization Loss")

plt.legend()
plt.savefig("Task2/graphs/batch_norm_loss.png")
plt.close()


print("\n================================")
print("BATCH NORMALIZATION COMPLETED!")
print("================================")
