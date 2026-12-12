import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project folders
RESULTS_DIR = Path("Task2/results")
GRAPHS_DIR = Path("Task2/graphs")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. MAIN MODEL COMPARISON
# ==========================================

data = {
    "Model": [
        "Baseline CNN",
        "Dropout CNN",
        "Data Augmentation CNN",
        "Weight Decay CNN",
        "Batch Normalization CNN"
    ],

    "Best Epoch": [7, 14, 13, 5, 8],

    "Training Accuracy": [
        74.93, 73.07, 64.07, 61.66, 97.51
    ],

    "Validation Accuracy": [
        52.35, 53.95, 56.50, 52.42, 54.06
    ],

    "Validation Loss": [
        1.4346, 1.4328, 1.2193, 1.2738, 1.9436
    ],

    "Generalization Gap": [
        22.58, 19.12, 7.57, 9.24, 43.45
    ]
}

df = pd.DataFrame(data)

# Save main comparison table
df.to_csv(
    RESULTS_DIR / "experiment_07_final_comparison.csv",
    index=False
)

print("\n========== FINAL MODEL COMPARISON ==========\n")
print(df.to_string(index=False))


# ==========================================
# 2. BEST VALIDATION ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(11, 6))

plt.bar(df["Model"], df["Validation Accuracy"])

plt.title("Best Validation Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Validation Accuracy (%)")
plt.xticks(rotation=20, ha="right")
plt.ylim(0, 70)

for i, value in enumerate(df["Validation Accuracy"]):
    plt.text(i, value + 0.5, f"{value:.2f}%", ha="center")

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "experiment_07_validation_accuracy.png"
)

plt.close()


# ==========================================
# 3. GENERALIZATION GAP GRAPH
# ==========================================

plt.figure(figsize=(11, 6))

plt.bar(df["Model"], df["Generalization Gap"])

plt.title("Generalization Gap Comparison")
plt.xlabel("Model")
plt.ylabel("Generalization Gap (%)")
plt.xticks(rotation=20, ha="right")

for i, value in enumerate(df["Generalization Gap"]):
    plt.text(i, value + 0.5, f"{value:.2f}%", ha="center")

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "experiment_07_generalization_gap.png"
)

plt.close()


# ==========================================
# 4. VALIDATION LOSS GRAPH
# ==========================================

plt.figure(figsize=(11, 6))

plt.bar(df["Model"], df["Validation Loss"])

plt.title("Validation Loss Comparison")
plt.xlabel("Model")
plt.ylabel("Validation Loss")
plt.xticks(rotation=20, ha="right")

for i, value in enumerate(df["Validation Loss"]):
    plt.text(i, value + 0.02, f"{value:.4f}", ha="center")

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "experiment_07_validation_loss.png"
)

plt.close()


# ==========================================
# 5. TRAINING VS VALIDATION ACCURACY
# ==========================================

plt.figure(figsize=(12, 6))

x = range(len(df))
width = 0.35

plt.bar(
    [i - width / 2 for i in x],
    df["Training Accuracy"],
    width,
    label="Training Accuracy"
)

plt.bar(
    [i + width / 2 for i in x],
    df["Validation Accuracy"],
    width,
    label="Validation Accuracy"
)

plt.title("Training vs Validation Accuracy")
plt.xlabel("Model")
plt.ylabel("Accuracy (%)")

plt.xticks(
    list(x),
    df["Model"],
    rotation=20,
    ha="right"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "experiment_07_train_vs_validation.png"
)

plt.close()


# ==========================================
# 6. LEARNING RATE COMPARISON
# ==========================================

lr_data = {
    "Learning Rate": [0.0001, 0.001, 0.01],
    "Best Validation Accuracy": [49.55, 52.35, 40.67],
    "Best Epoch": [20, 7, 14]
}

lr_df = pd.DataFrame(lr_data)

lr_df.to_csv(
    RESULTS_DIR / "experiment_07_learning_rate_comparison.csv",
    index=False
)

print("\n========== LEARNING RATE COMPARISON ==========\n")
print(lr_df.to_string(index=False))

plt.figure(figsize=(8, 5))

plt.bar(
    lr_df["Learning Rate"].astype(str),
    lr_df["Best Validation Accuracy"]
)

plt.title("Learning Rate Optimization Comparison")
plt.xlabel("Learning Rate")
plt.ylabel("Best Validation Accuracy (%)")
plt.ylim(0, 60)

for i, value in enumerate(lr_df["Best Validation Accuracy"]):
    plt.text(i, value + 0.5, f"{value:.2f}%", ha="center")

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "experiment_07_learning_rate.png"
)

plt.close()


# ==========================================
# 7. BEST MODEL IDENTIFICATION
# ==========================================

best_model = df.loc[
    df["Validation Accuracy"].idxmax()
]

print("\n========== BEST MODEL ==========")

print("Best Model:", best_model["Model"])
print("Validation Accuracy:", best_model["Validation Accuracy"], "%")
print("Best Epoch:", best_model["Best Epoch"])
print("Validation Loss:", best_model["Validation Loss"])
print("Generalization Gap:", best_model["Generalization Gap"], "%")

print("\nAll comparison tables and graphs generated successfully!")