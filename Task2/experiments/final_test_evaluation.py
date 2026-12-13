import os
import csv
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from Task2.utils.dataset import load_datasets
from Task2.utils.model import BaselineCNN


# --------------------------------
# Configuration
# --------------------------------

BATCH_SIZE = 64

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)


MODEL_PATH = os.path.join(
    MODELS_DIR,
    "augmentation_best.pth"
)


# --------------------------------
# Load Dataset
# --------------------------------

print("\nLoading Test Dataset...")

_, _, test_dataset, dataset_classes = load_datasets(
    augmentation=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test Dataset Loaded!")
print("Test Samples:", len(test_dataset))
print("Classes:", dataset_classes)
print("Device:", DEVICE)


# --------------------------------
# Load Best Model
# --------------------------------

print("\nLoading Best Augmentation Model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

class_names = checkpoint["class_names"]

if class_names != dataset_classes:
    raise ValueError("Model and dataset class order do not match!")

model = BaselineCNN(
    num_classes=len(class_names)
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Model Loaded Successfully!")
print("Best Epoch:", checkpoint["epoch"])
print(
    "Best Validation Accuracy:",
    checkpoint["validation_accuracy"]
)


# --------------------------------
# Test Evaluation
# --------------------------------

print("\nStarting Final Test Evaluation...\n")

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        y_true.extend(labels.tolist())
        y_pred.extend(predictions.cpu().tolist())


# --------------------------------
# Calculate Metrics
# --------------------------------

accuracy = accuracy_score(y_true, y_pred)

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4,
    zero_division=0
)

print("\n========== FINAL TEST RESULTS ==========")

print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(report)


# --------------------------------
# Save Classification Report
# --------------------------------

report_path = os.path.join(
    RESULTS_DIR,
    "final_test_classification_report.txt"
)

with open(report_path, "w") as file:

    file.write("FINAL TEST DATASET EVALUATION\n\n")

    file.write(
        f"Best Epoch: {checkpoint['epoch']}\n"
    )

    file.write(
        f"Validation Accuracy: "
        f"{checkpoint['validation_accuracy']:.2f}%\n"
    )

    file.write(
        f"Test Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    file.write(report)


# --------------------------------
# Save Metrics CSV
# --------------------------------

metrics_path = os.path.join(
    RESULTS_DIR,
    "final_test_metrics.csv"
)

with open(metrics_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["Metric", "Value"])

    writer.writerow([
        "Test Accuracy",
        round(accuracy * 100, 2)
    ])

    writer.writerow([
        "Best Epoch",
        checkpoint["epoch"]
    ])

    writer.writerow([
        "Validation Accuracy",
        checkpoint["validation_accuracy"]
    ])

    writer.writerow([
        "Test Samples",
        len(test_dataset)
    ])


# --------------------------------
# Confusion Matrix
# --------------------------------

cm = confusion_matrix(
    y_true,
    y_pred
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(9, 8))

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Final Test - Confusion Matrix")
plt.tight_layout()

cm_path = os.path.join(
    GRAPHS_DIR,
    "final_test_confusion_matrix.png"
)

plt.savefig(cm_path, dpi=300)

plt.close()


# --------------------------------
# Completed
# --------------------------------

print("\n===================================")
print("FINAL TEST EVALUATION COMPLETED!")
print("===================================")

print("\nSaved Files:")

print("Report:", report_path)

print("Metrics:", metrics_path)

print("Confusion Matrix:", cm_path)