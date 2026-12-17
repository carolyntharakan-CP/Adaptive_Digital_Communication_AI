import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data/hybrid/ai_training_dataset.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
GRAPH_DIR = ROOT / "graphs"

for directory in [MODEL_DIR, RESULTS_DIR, GRAPH_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEATURES = [
    "Estimated_SNR_dB",
    "Normalized_Channel_Gain_Mean",
    "Normalized_Channel_Gain_Std",
    "Channel_Gain_CV"
]

TARGET = "Best_Modulation"

CLASSES = [
    "Outage",
    "BPSK",
    "QPSK",
    "16QAM"
]

print("AI-DRIVEN MODULATION SELECTION")
print("=" * 60)

df = pd.read_csv(DATA_FILE)

required_columns = FEATURES + [TARGET]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError("Dataset contains missing values.")

X = df[FEATURES].copy()
y = df[TARGET].copy()

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Dataset contains non-finite features.")

if set(y.unique()) != set(CLASSES):
    raise ValueError("Missing or invalid modulation classes.")

print("Total samples:", len(df))
print("Input features:", len(FEATURES))

print("\nClass distribution:")
print(y.value_counts())

if y.value_counts().min() < 10:
    raise ValueError(
        "Insufficient samples for reliable stratified training."
    )

# External DeepMIMO test data remains untouched.

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nDATASET SPLIT")
print("=" * 60)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

print("\nTRAINING RANDOM FOREST MODEL")
print("=" * 60)

model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_val_pred = model.predict(X_val)

train_accuracy = accuracy_score(
    y_train,
    y_train_pred
)

val_accuracy = accuracy_score(
    y_val,
    y_val_pred
)

balanced_accuracy = balanced_accuracy_score(
    y_val,
    y_val_pred
)

macro_f1 = f1_score(
    y_val,
    y_val_pred,
    labels=CLASSES,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_val,
    y_val_pred,
    average="weighted",
    zero_division=0
)

print("\nMODEL PERFORMANCE")
print("=" * 60)

print(f"Training accuracy: {train_accuracy:.4f}")
print(f"Validation accuracy: {val_accuracy:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")
print(f"Macro F1-score: {macro_f1:.4f}")
print(f"Weighted F1-score: {weighted_f1:.4f}")

report = classification_report(
    y_val,
    y_val_pred,
    labels=CLASSES,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print("=" * 60)
print(report)

# Cross-validation is performed only on training data.

n_splits = min(
    5,
    int(y_train.value_counts().min())
)

cv = StratifiedKFold(
    n_splits=n_splits,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="f1_macro",
    n_jobs=1
)

print("\nCROSS-VALIDATION RESULTS")
print("=" * 60)

print("Fold scores:", cv_scores)
print(f"Mean macro F1: {cv_scores.mean():.4f}")
print(f"Standard deviation: {cv_scores.std():.4f}")

# Confusion matrix

cm = confusion_matrix(
    y_val,
    y_val_pred,
    labels=CLASSES
)

fig, ax = plt.subplots(figsize=(8, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASSES
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

ax.set_title(
    "Random Forest Modulation Selection\n"
    "Validation Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "ai_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Feature importance

importance = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print("=" * 60)
print(importance.to_string(index=False))

importance.to_csv(
    RESULTS_DIR / "ai_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 5))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.gca().invert_yaxis()
plt.xlabel("Feature Importance")
plt.title("Random Forest Feature Importance")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "ai_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Training and validation accuracy comparison

plt.figure(figsize=(7, 5))

plt.bar(
    ["Training", "Validation"],
    [train_accuracy * 100, val_accuracy * 100]
)

plt.ylabel("Accuracy (%)")
plt.title("Training vs Validation Accuracy")
plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.3)

for index, value in enumerate(
    [train_accuracy, val_accuracy]
):
    plt.text(
        index,
        value * 100 + 1,
        f"{value * 100:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "ai_accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Save validation predictions

predictions = X_val.copy()

predictions["Actual_Modulation"] = y_val
predictions["Predicted_Modulation"] = y_val_pred

predictions["Correct_Prediction"] = (
    predictions["Actual_Modulation"]
    == predictions["Predicted_Modulation"]
)

predictions.to_csv(
    RESULTS_DIR / "ai_validation_predictions.csv",
    index=False
)

# Save model

joblib.dump(
    model,
    MODEL_DIR / "random_forest_modulation.pkl"
)

# Preserve development split for subsequent optimization.

pd.DataFrame({
    "Development_Row_Index": X_train.index
}).to_csv(
    RESULTS_DIR / "ai_training_indices.csv",
    index=False
)

pd.DataFrame({
    "Development_Row_Index": X_val.index
}).to_csv(
    RESULTS_DIR / "ai_validation_indices.csv",
    index=False
)

metadata = {
    "model": "RandomForestClassifier",
    "features": FEATURES,
    "classes": CLASSES,
    "target_ber": 0.01,
    "random_state": RANDOM_STATE,
    "training_samples": len(X_train),
    "validation_samples": len(X_val),
    "training_accuracy": float(train_accuracy),
    "validation_accuracy": float(val_accuracy),
    "balanced_accuracy": float(balanced_accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "cross_validation_f1_mean": float(cv_scores.mean()),
    "cross_validation_f1_std": float(cv_scores.std()),
    "external_test_used": False,
    "model_parameters": model.get_params(),
    "limitations": [
        "Initial Random Forest baseline; not yet optimized.",
        "Validation uses simulated development scenarios.",
        "External DeepMIMO evaluation remains pending.",
        "Feature importance is not causal.",
        "Normalized gain features are mathematically related.",
        "Classification accuracy alone does not establish BER compliance."
    ]
}

with open(
    MODEL_DIR / "model_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

report_text = (
    "AI MODULATION SELECTION TRAINING REPORT\n"
    + "=" * 60
    + f"\nTraining samples: {len(X_train)}"
    + f"\nValidation samples: {len(X_val)}"
    + f"\nTraining accuracy: {train_accuracy:.6f}"
    + f"\nValidation accuracy: {val_accuracy:.6f}"
    + f"\nBalanced accuracy: {balanced_accuracy:.6f}"
    + f"\nMacro F1-score: {macro_f1:.6f}"
    + f"\nWeighted F1-score: {weighted_f1:.6f}"
    + f"\nCross-validation F1: {cv_scores.mean():.6f}"
    + f"\nCross-validation std: {cv_scores.std():.6f}"
    + "\n\nClassification Report:\n"
    + report
    + "\n\nFeature Importance:\n"
    + importance.to_string(index=False)
    + "\n\nExternal test dataset has not been used."
)

(RESULTS_DIR / "ai_training_report.txt").write_text(
    report_text,
    encoding="utf-8"
)

print("\nMODEL TRAINING COMPLETED")
print("=" * 60)

print("Saved model:")
print(MODEL_DIR / "random_forest_modulation.pkl")

print("\nSaved metadata:")
print(MODEL_DIR / "model_metadata.json")

print("\nSaved results:")
print(RESULTS_DIR / "ai_training_report.txt")
print(RESULTS_DIR / "ai_validation_predictions.csv")
print(RESULTS_DIR / "ai_feature_importance.csv")

print("\nSaved graphs:")
print(GRAPH_DIR / "ai_confusion_matrix.png")
print(GRAPH_DIR / "ai_feature_importance.png")
print(GRAPH_DIR / "ai_accuracy_comparison.png")

print("\nExternal DeepMIMO testing remains pending.")
print("AI model training completed successfully.")