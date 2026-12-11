import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path


# Create directory for saving figures
output_dir = Path("phase2/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# Evaluation metrics
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

# Final experimental results
results = {
    "Gradient Boosting": [
        0.6807, 0.5200, 0.3333, 0.4062, 0.6747
    ],

    "Random Forest": [
        0.6975, 0.5556, 0.3846, 0.4545, 0.6433
    ],

    "GB + Feature Selection": [
        0.7059, 0.5769, 0.3846, 0.4615, 0.6798
    ],

    "RF + Feature Selection": [
        0.7227, 0.6000, 0.4615, 0.5217, 0.6671
    ],

    "Stacking Ensemble": [
        0.6639, 0.4898, 0.6154, 0.5455, 0.6724
    ],

    "Neural Network": [
        0.6134, 0.4364, 0.6154, 0.5106, 0.6587
    ]
}


# Function to generate model comparison graphs
def plot_comparison(models, title, filename):

    x = np.arange(len(metrics))
    width = 0.8 / len(models)

    plt.figure(figsize=(12, 6))

    for i, model in enumerate(models):

        offset = (i - (len(models) - 1) / 2) * width

        bars = plt.bar(
            x + offset,
            results[model],
            width,
            label=model
        )

        if len(models) <= 4:
            plt.bar_label(
                bars,
                fmt="%.3f",
                fontsize=8
            )

    plt.xticks(x, metrics)
    plt.ylabel("Score")
    plt.title(title)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# Figure 1: Feature dimensionality reduction
# --------------------------------------------------

features = ["Original Features", "Selected Features"]
counts = [56, 15]

plt.figure(figsize=(7, 5))

bars = plt.bar(features, counts)

plt.bar_label(bars, fontsize=12)

plt.ylabel("Number of Features")
plt.title("Feature Dimensionality Reduction")
plt.ylim(0, 65)

plt.text(
    0.5,
    60,
    "Feature Reduction: 73.21%",
    ha="center",
    fontsize=11
)

plt.tight_layout()

plt.savefig(
    output_dir / "feature_reduction.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# Figure 2: Impact of feature selection
# --------------------------------------------------

plot_comparison(
    [
        "Gradient Boosting",
        "GB + Feature Selection",
        "Random Forest",
        "RF + Feature Selection"
    ],
    "Impact of Feature Selection on Model Performance",
    "feature_selection_performance.png"
)


# --------------------------------------------------
# Figure 3: Stacking ensemble performance
# --------------------------------------------------

plot_comparison(
    [
        "Gradient Boosting",
        "Random Forest",
        "Stacking Ensemble"
    ],
    "Stacking Ensemble vs Baseline Models",
    "stacking_performance.png"
)


# --------------------------------------------------
# Figure 4: Neural network performance
# --------------------------------------------------

plot_comparison(
    [
        "Gradient Boosting",
        "Random Forest",
        "Neural Network"
    ],
    "Neural Network vs Baseline Models",
    "neural_network_performance.png"
)


# --------------------------------------------------
# Figure 5: Overall performance comparison
# --------------------------------------------------

plot_comparison(
    list(results.keys()),
    "Overall Model Performance Comparison",
    "overall_performance.png"
)


# --------------------------------------------------
# Figure 6: At-risk student detection
# --------------------------------------------------

model_names = [
    "Gradient Boosting",
    "Random Forest",
    "GB + FS",
    "RF + FS",
    "Stacking",
    "Neural Network"
]

# Number of correctly identified at-risk students
detected = [13, 15, 15, 18, 24, 24]

total_at_risk = 39

plt.figure(figsize=(11, 6))

bars = plt.bar(model_names, detected)

plt.bar_label(bars, fontsize=10)

plt.axhline(
    y=total_at_risk,
    linestyle="--",
    label="Total At-Risk Students (39)"
)

plt.ylabel("Correctly Identified At-Risk Students")
plt.title("At-Risk Student Detection Comparison")
plt.ylim(0, 45)
plt.xticks(rotation=15)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "at_risk_detection.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("All six final graphs generated successfully.")
print("Figures saved in:", output_dir)