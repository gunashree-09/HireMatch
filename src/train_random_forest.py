import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

print("=" * 60)
print("Random Forest Training")
print("=" * 60)

# ==========================================================
# Create folders
# ==========================================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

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
# Train-Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ==========================================================
# Train Model
# ==========================================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
)

print("\nTraining Random Forest...")

model.fit(X_train, y_train)

print("Training Complete!")

# ==========================================================
# Prediction
# ==========================================================

y_pred = model.predict(X_test)

# ==========================================================
# Evaluation Metrics
# ==========================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("\n" + "=" * 60)
print("Evaluation Metrics")
print("=" * 60)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nClassification Report\n")

report = classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_,
)

print(report)

# Save report

with open("results/classification_report.txt", "w") as f:

    f.write("Random Forest Evaluation\n\n")

    f.write(f"Accuracy : {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall   : {recall:.4f}\n")
    f.write(f"F1 Score : {f1:.4f}\n\n")

    f.write(report)

# ==========================================================
# Confusion Matrix
# ==========================================================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=label_encoder.classes_,
)

fig, ax = plt.subplots(figsize=(6, 6))

disp.plot(ax=ax, cmap="Blues")

plt.title("Random Forest Confusion Matrix")

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print("\nConfusion Matrix saved.")

# ==========================================================
# Feature Importance
# ==========================================================

importance = pd.DataFrame(
    {
        "Feature": feature_columns,
        "Importance": model.feature_importances_,
    }
)

importance = importance.sort_values(
    by="Importance",
    ascending=False,
)

print("\nFeature Importance\n")

print(importance)

importance.to_csv(
    "results/feature_importance.csv",
    index=False,
)

plt.figure(figsize=(8, 5))

plt.bar(
    importance["Feature"],
    importance["Importance"],
)

plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("Random Forest Feature Importance")

plt.savefig(
    "results/feature_importance.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print("Feature Importance saved.")

# ==========================================================
# Save Model
# ==========================================================

joblib.dump(
    model,
    "models/random_forest.pkl",
)

joblib.dump(
    label_encoder,
    "models/label_encoder.pkl",
)

print("\nModel Saved Successfully!")

print("models/random_forest.pkl")
print("models/label_encoder.pkl")

print("\nResults saved inside results/")
print("=" * 60)