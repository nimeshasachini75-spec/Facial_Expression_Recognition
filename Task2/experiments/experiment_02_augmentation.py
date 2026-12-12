
import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report
from tqdm import tqdm

from Task2.utils.dataset import load_datasets
from Task2.utils.model import BaselineCNN


# Configuration

BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(RANDOM_SEED)


# Output folders

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# Data Augmentation Transforms
augmentation = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor()
])


# Load Dataset
train_dataset, val_dataset, test_dataset, class_names = load_datasets(
    augmentation=True
)

print("\nLoading dataset...")



train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Dataset loaded successfully!")
print("Classes:", class_names)
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Device:", DEVICE)


# Initialize Model

model = BaselineCNN(num_classes=len(class_names)).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nAugmentation CNN initialized!")
print("Trainable parameters:",
      sum(p.numel() for p in model.parameters() if p.requires_grad))


# Training Function

def train_one_epoch():

    model.train()

    running_loss = 0.0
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

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, 100 * correct / total


# Validation Function

def validate():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in tqdm(val_loader, desc="Validation"):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    return (
        running_loss / total,
        100 * correct / total,
        all_labels,
        all_predictions
    )


# Training Loop

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": []
}

best_accuracy = 0.0

model_path = os.path.join(
    MODELS_DIR,
    "augmentation_best.pth"
)

print("\nStarting Data Augmentation Training...\n")

for epoch in range(EPOCHS):

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    train_loss, train_acc = train_one_epoch()

    val_loss, val_acc, _, _ = validate()

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    history["train_accuracy"].append(train_acc)
    history["val_accuracy"].append(val_acc)

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_acc:.2f}%")

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_acc:.2f}%")

    if val_acc > best_accuracy:

        best_accuracy = val_acc

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "epoch": epoch + 1,
            "validation_accuracy": best_accuracy
        }, model_path)

        print("Best Augmentation Model Saved!")


# Save Training History

csv_path = os.path.join(
    RESULTS_DIR,
    "augmentation_training_history.csv"
)

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Epoch",
        "Train Loss",
        "Validation Loss",
        "Train Accuracy",
        "Validation Accuracy"
    ])

    for i in range(EPOCHS):

        writer.writerow([
            i + 1,
            history["train_loss"][i],
            history["val_loss"][i],
            history["train_accuracy"][i],
            history["val_accuracy"][i]
        ])


# Plot Accuracy

plt.figure(figsize=(8, 5))

plt.plot(history["train_accuracy"], label="Training Accuracy")
plt.plot(history["val_accuracy"], label="Validation Accuracy")

plt.title("Data Augmentation - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(GRAPHS_DIR, "augmentation_accuracy.png")
)

plt.close()


# Plot Loss

plt.figure(figsize=(8, 5))

plt.plot(history["train_loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")

plt.title("Data Augmentation - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(GRAPHS_DIR, "augmentation_loss.png")
)

plt.close()


# Evaluate Best Model

print("\nLoading best augmentation model...")

checkpoint = torch.load(
    model_path,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])

val_loss, val_acc, y_true, y_pred = validate()

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4,
    zero_division=0
)

report_path = os.path.join(
    RESULTS_DIR,
    "augmentation_classification_report.txt"
)

with open(report_path, "w") as file:
    file.write(report)


# Final Results

print("\n========== AUGMENTATION RESULTS ==========")

print("Best Epoch:", checkpoint["epoch"])

print(f"Best Validation Accuracy: {val_acc:.2f}%")

print(f"Validation Loss: {val_loss:.4f}")

print("\nClassification Report:")
print(report)

print("\n================================")
print("AUGMENTATION EXPERIMENT COMPLETED!")
print("================================")

print("\nSaved Files:")
print("Best Model:", model_path)
print("Training History:", csv_path)
print("Classification Report:", report_path)
print("Accuracy Graph: Task2/graphs/augmentation_accuracy.png")
print("Loss Graph: Task2/graphs/augmentation_loss.png")

