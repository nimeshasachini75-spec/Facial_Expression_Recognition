import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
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

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)



# Create output folders


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# Load Dataset


print("\nLoading dataset...")

train_dataset, val_dataset, test_dataset, class_names = load_datasets()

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

print("\nBaseline CNN initialized!")
print("Trainable parameters:",
      sum(p.numel() for p in model.parameters() if p.requires_grad))



# Training Function


def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(loader, desc="Training")

    for images, labels in progress_bar:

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

        progress_bar.set_postfix(loss=loss.item())

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy



# Validation Function


def validate_model(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in tqdm(loader, desc="Validation"):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    return (
        epoch_loss,
        epoch_accuracy,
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

best_val_accuracy = 0.0

best_model_path = os.path.join(
    MODELS_DIR,
    "baseline_best.pth"
)

print("\nStarting Baseline CNN Training...\n")

for epoch in range(EPOCHS):

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    train_loss, train_accuracy = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    val_loss, val_accuracy, _, _ = validate_model(
        model,
        val_loader,
        criterion
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    history["train_accuracy"].append(train_accuracy)
    history["val_accuracy"].append(val_accuracy)

    print(f"\nTraining Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    # Save best model using validation accuracy
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "epoch": epoch + 1,
                "validation_accuracy": best_val_accuracy
            },
            best_model_path
        )

        print("Best model saved!")



# Save Training History


csv_path = os.path.join(
    RESULTS_DIR,
    "baseline_training_history.csv"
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

plt.plot(
    history["train_accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Baseline CNN - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(GRAPHS_DIR, "baseline_accuracy.png")
)

plt.close()



# Plot Loss


plt.figure(figsize=(8, 5))

plt.plot(
    history["train_loss"],
    label="Training Loss"
)

plt.plot(
    history["val_loss"],
    label="Validation Loss"
)

plt.title("Baseline CNN - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(GRAPHS_DIR, "baseline_loss.png")
)

plt.close()


# Evaluate Best Model
# Using Validation Dataset


print("\nLoading best model for evaluation...")

checkpoint = torch.load(
    best_model_path,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])

val_loss, val_accuracy, y_true, y_pred = validate_model(
    model,
    val_loader,
    criterion
)

print("\n========== BASELINE RESULTS ==========")

print(f"Best Epoch: {checkpoint['epoch']}")
print(f"Best Validation Accuracy: {val_accuracy:.2f}%")
print(f"Validation Loss: {val_loss:.4f}")

print("\nClassification Report:")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4,
    zero_division=0
)

print(report)

# Save classification report
report_path = os.path.join(
    RESULTS_DIR,
    "baseline_classification_report.txt"
)

with open(report_path, "w") as file:
    file.write(report)



# Confusion Matrix


cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(9, 9))

disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Baseline CNN - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(GRAPHS_DIR, "baseline_confusion_matrix.png")
)

plt.close()


print("\n======================================")
print("BASELINE TRAINING COMPLETED!")
print("======================================")

print("\nSaved files:")
print("Best Model:", best_model_path)
print("Training History:", csv_path)
print("Classification Report:", report_path)
print("Accuracy Graph: Task2/graphs/baseline_accuracy.png")
print("Loss Graph: Task2/graphs/baseline_loss.png")
print("Confusion Matrix: Task2/graphs/baseline_confusion_matrix.png")