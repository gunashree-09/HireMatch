import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

print("=" * 60)
print("5-Fold Cross Validation")
print("=" * 60)

# ==========================================================
# Load Dataset
# ==========================================================

df = pd.read_csv("data/training_pairs.csv")

print("\nDataset Shape")
print(df.shape)

print("\nLabel Distribution")
print(df["label"].value_counts())

# ==========================================================
# Features
# ==========================================================

feature_columns = [
    "tfidf_norm",
    "sbert_norm",
    "glove_norm",
    "combined_score",
]

X = df[feature_columns]

# ==========================================================
# Encode Labels
# ==========================================================

label_encoder = LabelEncoder()

y = label_encoder.fit_transform(df["label"])

print("\nLabel Mapping")

for i, label in enumerate(label_encoder.classes_):
    print(f"{label} --> {i}")

# ==========================================================
# Random Forest
# ==========================================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
)

# ==========================================================
# 5 Fold Cross Validation
# ==========================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision_weighted",
    "recall": "recall_weighted",
    "f1": "f1_weighted",
}

results = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=scoring,
    return_train_score=False,
)

# ==========================================================
# Print Fold Results
# ==========================================================

print("\n" + "=" * 60)
print("Fold-wise Results")
print("=" * 60)

for i in range(5):

    print(f"\nFold {i+1}")

    print(f"Accuracy : {results['test_accuracy'][i]:.4f}")
    print(f"Precision: {results['test_precision'][i]:.4f}")
    print(f"Recall   : {results['test_recall'][i]:.4f}")
    print(f"F1 Score : {results['test_f1'][i]:.4f}")

# ==========================================================
# Mean Performance
# ==========================================================

print("\n" + "=" * 60)
print("Average Performance")
print("=" * 60)

print(f"Accuracy : {results['test_accuracy'].mean():.4f} ± {results['test_accuracy'].std():.4f}")

print(f"Precision: {results['test_precision'].mean():.4f} ± {results['test_precision'].std():.4f}")

print(f"Recall   : {results['test_recall'].mean():.4f} ± {results['test_recall'].std():.4f}")

print(f"F1 Score : {results['test_f1'].mean():.4f} ± {results['test_f1'].std():.4f}")

# ==========================================================
# Save Results
# ==========================================================

summary = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
    ],
    "Mean": [
        results['test_accuracy'].mean(),
        results['test_precision'].mean(),
        results['test_recall'].mean(),
        results['test_f1'].mean(),
    ],
    "Std": [
        results['test_accuracy'].std(),
        results['test_precision'].std(),
        results['test_recall'].std(),
        results['test_f1'].std(),
    ]
})

summary.to_csv(
    "results/cross_validation_results.csv",
    index=False,
)

print("\nSaved to:")
print("results/cross_validation_results.csv")