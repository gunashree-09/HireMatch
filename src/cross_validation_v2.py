import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("=" * 60)
print("5-Fold Cross Validation (V2)")
print("=" * 60)

# -------------------------------------------------------
# Load Dataset
# -------------------------------------------------------

df = pd.read_csv("data/training_pairs_v2.csv")

X = df[
    [
        "tfidf_norm",
        "sbert_norm",
        "glove_norm"
    ]
]

y = df["label"]

# -------------------------------------------------------
# Cross Validation
# -------------------------------------------------------

kf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

fold = 1

for train_idx, test_idx in kf.split(X, y):

    print(f"\nFold {fold}")

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    prec = precision_score(y_test, pred)

    rec = recall_score(y_test, pred)

    f1 = f1_score(y_test, pred)

    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")

    results.append([acc, prec, rec, f1])

    fold += 1

# -------------------------------------------------------
# Summary
# -------------------------------------------------------

results = pd.DataFrame(
    results,
    columns=[
        "Accuracy",
        "Precision",
        "Recall",
        "F1"
    ]
)

print("\n" + "="*60)
print("Average Performance")
print("="*60)

print(results.mean())

print("\nStandard Deviation")

print(results.std())

results.to_csv(
    "results/cross_validation_results_v2.csv",
    index=False
)

print("\nSaved")
print("results/cross_validation_results_v2.csv")