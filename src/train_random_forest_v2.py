import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

import matplotlib.pyplot as plt

print("=" * 60)
print("Random Forest Training (V2)")
print("=" * 60)

# -------------------------------------------------------
# Load Dataset
# -------------------------------------------------------

df = pd.read_csv("data/training_pairs_v2.csv")

print("\nDataset Shape :", df.shape)

# -------------------------------------------------------
# Features
# -------------------------------------------------------

X = df[
    [
        "tfidf_norm",
        "sbert_norm",
        "glove_norm"
    ]
]

y = df["label"]

print("\nFeatures Used")
print(X.columns.tolist())

print("\nLabel Distribution")
print(y.value_counts())

# -------------------------------------------------------
# Train Test Split
# -------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# -------------------------------------------------------
# Random Forest
# -------------------------------------------------------

print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)

rf.fit(X_train, y_train)

print("Training Complete!")

# -------------------------------------------------------
# Prediction
# -------------------------------------------------------

y_pred = rf.predict(X_test)

# -------------------------------------------------------
# Metrics
# -------------------------------------------------------

acc = accuracy_score(y_test, y_pred)

prec = precision_score(
    y_test,
    y_pred,
)

rec = recall_score(
    y_test,
    y_pred,
)

f1 = f1_score(
    y_test,
    y_pred,
)

print("\n" + "=" * 60)
print("Evaluation")
print("=" * 60)

print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["No Fit", "Good Fit"],
    )
)

# -------------------------------------------------------
# Feature Importance
# -------------------------------------------------------

importance = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": rf.feature_importances_,
    }
)

importance = importance.sort_values(
    "Importance",
    ascending=False,
)

print("\nFeature Importance\n")

print(importance)

# -------------------------------------------------------
# Save Feature Importance
# -------------------------------------------------------

importance.to_csv(
    "results/feature_importance_v2.csv",
    index=False,
)

# -------------------------------------------------------
# Confusion Matrix
# -------------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 5))

plt.imshow(cm)

plt.title("Confusion Matrix")

plt.colorbar()

plt.xticks([0, 1], ["No Fit", "Good Fit"])

plt.yticks([0, 1], ["No Fit", "Good Fit"])

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            fontsize=12,
        )

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix_v2.png",
    dpi=300,
)

plt.close()

# -------------------------------------------------------
# Save Model
# -------------------------------------------------------

joblib.dump(
    rf,
    "models/random_forest_v2.pkl",
)

print("\nSaved")

print("models/random_forest_v2.pkl")

print("results/feature_importance_v2.csv")

print("results/confusion_matrix_v2.png")