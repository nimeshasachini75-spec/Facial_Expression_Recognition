import os
import pandas as pd
import matplotlib.pyplot as plt



# CONFIGURATION


RESULTS_DIR = "Task2/results"

EXPERIMENTS = {
    "Baseline CNN": "baseline_training_history.csv",
    "Dropout CNN": "dropout_training_history.csv",
    "Data Augmentation CNN": "augmentation_training_history.csv"
}

# Output directory
os.makedirs(RESULTS_DIR, exist_ok=True)


# LOAD TRAINING HISTORIES


histories = {}

for experiment_name, filename in EXPERIMENTS.items():

    file_path = os.path.join(RESULTS_DIR, filename)

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Missing file: {file_path}"
        )

    df = pd.read_csv(file_path)

    histories[experiment_name] = df

    print(f"\nLoaded: {experiment_name}")
    print(f"Total epochs: {len(df)}")


# FIND BEST RESULTS


comparison_results = []

for experiment_name, df in histories.items():

    # Find epoch with highest validation accuracy
    best_index = df["Validation Accuracy"].idxmax()

    best_row = df.loc[best_index]

    train_accuracy = best_row["Train Accuracy"]
    validation_accuracy = best_row["Validation Accuracy"]

    generalization_gap = (
        train_accuracy - validation_accuracy
    )

    comparison_results.append({
        "Model": experiment_name,
        "Best Epoch": int(best_row["Epoch"]),
        "Training Accuracy (%)": round(train_accuracy, 2),
        "Validation Accuracy (%)": round(validation_accuracy, 2),
        "Validation Loss": round(
            best_row["Validation Loss"], 4
        ),
        "Generalization Gap (%)": round(
            generalization_gap, 2
        )
    })



# CREATE COMPARISON DATAFRAME


comparison_df = pd.DataFrame(comparison_results)

comparison_path = os.path.join(
    RESULTS_DIR,
    "experiment_03_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)

print("\n====================================")
print("COMBINED EXPERIMENT COMPARISON")
print("====================================")

print(comparison_df.to_string(index=False))


# GRAPH 1: TRAINING AND VALIDATION ACCURACY


plt.figure(figsize=(12, 7))

for experiment_name, df in histories.items():

    plt.plot(
        df["Epoch"],
        df["Train Accuracy"],
        linestyle="--",
        marker="o",
        label=f"{experiment_name} - Training"
    )

    plt.plot(
        df["Epoch"],
        df["Validation Accuracy"],
        marker="o",
        label=f"{experiment_name} - Validation"
    )

plt.title("Training and Validation Accuracy Comparison")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "experiment_03_accuracy_comparison.png"
    )
)

plt.close()



# GRAPH 2: TRAINING AND VALIDATION LOSS


plt.figure(figsize=(12, 7))

for experiment_name, df in histories.items():

    plt.plot(
        df["Epoch"],
        df["Train Loss"],
        linestyle="--",
        marker="o",
        label=f"{experiment_name} - Training"
    )

    plt.plot(
        df["Epoch"],
        df["Validation Loss"],
        marker="o",
        label=f"{experiment_name} - Validation"
    )

plt.title("Training and Validation Loss Comparison")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "experiment_03_loss_comparison.png"
    )
)

plt.close()


# GRAPH 3: BEST VALIDATION ACCURACY


plt.figure(figsize=(9, 6))

plt.bar(
    comparison_df["Model"],
    comparison_df["Validation Accuracy (%)"]
)

plt.title("Best Validation Accuracy Comparison")
plt.xlabel("CNN Experiment")
plt.ylabel("Validation Accuracy (%)")

plt.xticks(rotation=15)

plt.grid(axis="y")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "experiment_03_best_accuracy.png"
    )
)

plt.close()


# GRAPH 4: GENERALIZATION GAP


plt.figure(figsize=(9, 6))

plt.bar(
    comparison_df["Model"],
    comparison_df["Generalization Gap (%)"]
)

plt.title("Generalization Gap Comparison")
plt.xlabel("CNN Experiment")
plt.ylabel("Generalization Gap (%)")

plt.xticks(rotation=15)

plt.grid(axis="y")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "experiment_03_generalization_gap.png"
    )
)

plt.close()


# FINAL SUMMARY


best_model = comparison_df.loc[
    comparison_df["Validation Accuracy (%)"].idxmax()
]

smallest_gap_model = comparison_df.loc[
    comparison_df["Generalization Gap (%)"].idxmin()
]

print("\n====================================")
print("EXPERIMENT 03 COMPLETED!")
print("====================================")

print(
    f"Best Validation Accuracy: "
    f"{best_model['Model']} "
    f"({best_model['Validation Accuracy (%)']}%)"
)

print(
    f"Smallest Generalization Gap: "
    f"{smallest_gap_model['Model']} "
    f"({smallest_gap_model['Generalization Gap (%)']}%)"
)

print("\nGenerated files:")

print("- experiment_03_comparison.csv")
print("- experiment_03_accuracy_comparison.png")
print("- experiment_03_loss_comparison.png")
print("- experiment_03_best_accuracy.png")
print("- experiment_03_generalization_gap.png")