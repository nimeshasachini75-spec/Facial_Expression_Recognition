import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm

from Task2.utils.dataset import load_datasets
from Task2.models.dropout_model import DropoutCNN


# Configuration
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(42)


# Directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


# Initialize Model
model = DropoutCNN(
    num_classes=len(class_names),
    dropout_rate=DROPOUT_RATE
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# Training Function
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

    return running_loss / total, 100 * correct / total


# Validation Function
def validate():

    model.eval()

    running_loss = 0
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

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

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

best_accuracy = 0

model_path = os.path.join(
    MODELS_DIR,
    "dropout_best.pth"
)

print("\nStarting Dropout CNN Training...\n")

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

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "epoch": epoch + 1,
                "validation_accuracy": best_accuracy
            },
            model_path
        )

        print("Best Dropout Model Saved!")


# Save CSV
csv_path = os.path.join(
    RESULTS_DIR,
    "dropout_training_history.csv"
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


# Accuracy Graph
plt.figure(figsize=(8, 5))

plt.plot(history["train_accuracy"], label="Training Accuracy")
plt.plot(history["val_accuracy"], label="Validation Accuracy")

plt.title("Dropout CNN - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(GRAPHS_DIR, "dropout_accuracy.png")
)

plt.close()


# Loss Graph
plt.figure(figsize=(8, 5))

plt.plot(history["train_loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")

plt.title("Dropout CNN - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(GRAPHS_DIR, "dropout_loss.png")
)

plt.close()


# Evaluate Best Model
checkpoint = torch.load(
    model_path,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])

_, final_accuracy, y_true, y_pred = validate()

print("\n========== DROPOUT RESULTS ==========")

print("Best Epoch:", checkpoint["epoch"])
print(f"Best Validation Accuracy: {final_accuracy:.2f}%")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4,
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open(
    os.path.join(RESULTS_DIR, "dropout_classification_report.txt"),
    "w"
) as file:
    file.write(report)


# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(9, 9))

disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)

plt.title("Dropout CNN - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(GRAPHS_DIR, "dropout_confusion_matrix.png")
)

plt.close()


print("\n================================")
print("DROPOUT EXPERIMENT COMPLETED!")
print("================================")

print("Best Model:", model_path)
print("Training History:", csv_path)