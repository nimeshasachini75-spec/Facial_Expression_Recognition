import csv
import os
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from Task2.utils.dataset import load_datasets
from Task2.utils.model import BaselineCNN


# -----------------------------
# Configuration
# -----------------------------

EPOCHS = 20
BATCH_SIZE = 64

LEARNING_RATES = [0.0001, 0.001, 0.01]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULTS_DIR = "Task2/results"
GRAPHS_DIR = "Task2/graphs"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)


# -----------------------------
# Reproducibility
# -----------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------
# Load Dataset
# -----------------------------

print("Loading dataset...")

train_dataset, val_dataset, test_dataset, class_names = load_datasets(
    augmentation=False
)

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
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Test samples:", len(test_dataset))
print("Device:", DEVICE)


# -----------------------------
# Training Function
# -----------------------------

def train_model(learning_rate):

    set_seed(42)

    model = BaselineCNN().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    best_val_acc = 0.0

    model_path = os.path.join(
        RESULTS_DIR,
        f"learning_rate_{learning_rate}.pth"
    )

    print("\n" + "=" * 55)
    print(f"Training with Learning Rate: {learning_rate}")
    print("=" * 55)

    for epoch in range(EPOCHS):

        # Training
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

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

        train_loss = running_loss / total
        train_acc = 100 * correct / total

        # Validation
        model.eval()

        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * images.size(0)

                _, predicted = torch.max(outputs, 1)

                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_running_loss / val_total
        val_acc = 100 * val_correct / val_total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}"
        )

        # Save best validation model
        if val_acc > best_val_acc:

            best_val_acc = val_acc

            torch.save(model.state_dict(), model_path)

    best_epoch = history["val_acc"].index(best_val_acc) + 1

    print("\nBest Validation Accuracy:", round(best_val_acc, 2), "%")
    print("Best Epoch:", best_epoch)

    return history, best_val_acc, best_epoch


# -----------------------------
# Run Learning Rate Experiments
# -----------------------------

all_results = {}

for lr in LEARNING_RATES:

    history, best_acc, best_epoch = train_model(lr)

    all_results[lr] = {
        "history": history,
        "best_acc": best_acc,
        "best_epoch": best_epoch
    }


# -----------------------------
# Save Learning Rate Comparison
# -----------------------------

comparison_path = os.path.join(
    RESULTS_DIR,
    "learning_rate_comparison.csv"
)

with open(comparison_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Learning Rate",
        "Best Validation Accuracy",
        "Best Epoch"
    ])

    for lr, result in all_results.items():

        writer.writerow([
            lr,
            result["best_acc"],
            result["best_epoch"]
        ])


# -----------------------------
# Save Training History
# -----------------------------

history_path = os.path.join(
    RESULTS_DIR,
    "learning_rate_training_history.csv"
)

with open(history_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Learning Rate",
        "Epoch",
        "Train Loss",
        "Validation Loss",
        "Train Accuracy",
        "Validation Accuracy"
    ])

    for lr, result in all_results.items():

        history = result["history"]

        for epoch in range(EPOCHS):

            writer.writerow([
                lr,
                epoch + 1,
                history["train_loss"][epoch],
                history["val_loss"][epoch],
                history["train_acc"][epoch],
                history["val_acc"][epoch]
            ])


# -----------------------------
# Save Comparison Report
# -----------------------------

report_path = os.path.join(
    RESULTS_DIR,
    "learning_rate_report.txt"
)

with open(report_path, "w") as file:

    file.write("LEARNING RATE EXPERIMENT REPORT\n")
    file.write("=" * 50 + "\n\n")

    for lr, result in all_results.items():

        file.write(f"Learning Rate: {lr}\n")
        file.write(
            f"Best Validation Accuracy: {result['best_acc']:.2f}%\n"
        )
        file.write(
            f"Best Epoch: {result['best_epoch']}\n\n"
        )


# -----------------------------
# Generate Graphs
# -----------------------------

plt.figure(figsize=(8, 5))

for lr, result in all_results.items():

    plt.plot(
        range(1, EPOCHS + 1),
        result["history"]["val_acc"],
        marker="o",
        label=f"LR = {lr}"
    )

plt.title("Learning Rate - Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy (%)")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(GRAPHS_DIR, "learning_rate_accuracy.png")
)

plt.close()


plt.figure(figsize=(8, 5))

for lr, result in all_results.items():

    plt.plot(
        range(1, EPOCHS + 1),
        result["history"]["val_loss"],
        label=f"LR = {lr}"
    )

plt.title("Learning Rate - Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(GRAPHS_DIR, "learning_rate_loss.png")
)

plt.close()


print("\nLearning Rate Experiment Completed!")

print("Comparison CSV:", comparison_path)
print("Training History CSV:", history_path)
print("Report:", report_path)

print("Graphs saved in:", GRAPHS_DIR)