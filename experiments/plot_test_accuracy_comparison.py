
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# --------------------------------------------------
# 1. Set project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

results_path = (
    PROJECT_ROOT / "results" /
    "all_configurations_test_summary.csv"
)

figures_dir = PROJECT_ROOT / "results" / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load existing test results
# --------------------------------------------------

df = pd.read_csv(results_path)

# Convert accuracy from decimal to percentage.
df["test_accuracy_mean"] *= 100
df["test_accuracy_std"] *= 100

# Preserve the order in the CSV file.
configurations = df["name"]
mean_accuracy = df["test_accuracy_mean"]
std_accuracy = df["test_accuracy_std"]


# --------------------------------------------------
# 3. Generate the comparison figure
# --------------------------------------------------

plt.figure(figsize=(15, 7))

plt.bar(
    configurations,
    mean_accuracy,
    yerr=std_accuracy,
    capsize=4,
    error_kw={"elinewidth": 1.2, "capthick": 1.2}
)

plt.xlabel(
    "Data Augmentation Configuration",
    fontsize=12
)

plt.ylabel(
    "Test Accuracy (%)",
    fontsize=12
)

plt.title(
    "Comparison of Test Accuracy Across Configurations",
    fontsize=14
)

plt.xticks(
    rotation=60,
    ha="right",
    fontsize=9
)

# Focus on the range containing the observed accuracies.
plt.ylim(94, 100)

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

plt.tight_layout()


# --------------------------------------------------
# 4. Save the figure
# --------------------------------------------------

output_path = (
    figures_dir / "figure_3_test_accuracy.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nFigure generated successfully!")
print(f"Saved to: {output_path}")


# --------------------------------------------------
# 5. Display the numerical results
# --------------------------------------------------

print("\nTest Accuracy (Mean ± SD):")

for _, row in df.iterrows():

    print(
        f"{row['name']:25s}: "
        f"{row['test_accuracy_mean']:.3f}% "
        f"± {row['test_accuracy_std']:.3f}%"
    )
