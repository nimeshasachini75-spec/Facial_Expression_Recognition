import os
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

from Task2.utils.dataset import load_datasets
from Task2.utils.model import BaselineCNN

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = "Task2/results"

LEARNING_RATES = [0.0001, 0.001, 0.01]

# Load validation dataset
print("Loading dataset...")

train_dataset, val_dataset, test_dataset, class_names = load_datasets(
    augmentation=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

print("Dataset loaded!")

# Evaluate each saved model
for lr in LEARNING_RATES:

    print(f"\nEvaluating Learning Rate: {lr}")

    model = BaselineCNN().to(DEVICE)

    model_path = os.path.join(
        RESULTS_DIR,
        f"learning_rate_{lr}.pth"
    )

    state_dict = torch.load(
        model_path,
        map_location=DEVICE
    )

    model.load_state_dict(state_dict)
    model.eval()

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
        target_names=class_names,
        digits=4,
        zero_division=0
    )

    report_path = os.path.join(
        RESULTS_DIR,
        f"learning_rate_{lr}_classification_report.txt"
    )

    with open(report_path, "w") as file:
        file.write(report)

    print(report)
    print("Saved:", report_path)

print("\nAll learning rate reports generated!")