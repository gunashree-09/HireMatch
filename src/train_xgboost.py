import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from xgboost import XGBClassifier

print("=" * 60)
print("XGBoost Training")
print("=" * 60)

# =====================================================
# Create folders
# =====================================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# =====================================================
# Load Dataset
# =====================================================

df = pd.read_csv("data/training_pairs.csv")

feature_columns = [
    "tfidf_norm",
    "sbert_norm",
    "glove_norm",
    "combined_score",
]

X = df[feature_columns]

# =====================================================
# Encode Labels
# =====================================================

label_encoder = LabelEncoder()

y = label_encoder.fit_transform(df["label"])

print("\nLabel Mapping")

for i, label in enumerate(label_encoder.classes_):
    print(f"{label} --> {i}")

# =====================================================
# Train Test Split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# =====================================================
# Train XGBoost
# =====================================================

model = XGBClassifier(
    objective="multi:softmax",
    num_class=3,

    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,

    subsample=0.8,
    colsample_bytree=0.8,

    random_state=42,

    eval_metric="mlogloss",
)

print("\nTraining XGBoost...")

model.fit(X_train, y_train)

print("Training Complete!")

# =====================================================
# Prediction
# =====================================================

y_pred = model.predict(X_test)

# =====================================================
# Evaluation
# =====================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("\n" + "=" * 60)
print("Evaluation")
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

with open("results/xgboost_report.txt", "w") as f:

    f.write(f"Accuracy : {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall   : {recall:.4f}\n")
    f.write(f"F1 Score : {f1:.4f}\n\n")

    f.write(report)

# =====================================================
# Confusion Matrix
# =====================================================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=label_encoder.classes_,
)

fig, ax = plt.subplots(figsize=(6, 6))

disp.plot(ax=ax, cmap="Blues")

plt.title("XGBoost Confusion Matrix")

plt.savefig(
    "results/xgboost_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()

# =====================================================
# Feature Importance
# =====================================================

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
    "results/xgboost_feature_importance.csv",
    index=False,
)

plt.figure(figsize=(8, 5))

plt.bar(
    importance["Feature"],
    importance["Importance"],
)

plt.xlabel("Feature")

plt.ylabel("Importance")

plt.title("XGBoost Feature Importance")

plt.savefig(
    "results/xgboost_feature_importance.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()

# =====================================================
# Save Model
# =====================================================

joblib.dump(
    model,
    "models/xgboost_model.pkl",
)

print("\nSaved")

print("models/xgboost_model.pkl")