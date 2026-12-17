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
    RandomizedSearchCV,
    StratifiedKFold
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

CLASSES = ["Outage", "BPSK", "QPSK", "16QAM"]


def evaluate_model(model, X, y):

    predictions = model.predict(X)

    return {
        "Accuracy": float(
            accuracy_score(y, predictions)
        ),
        "Balanced_Accuracy": float(
            balanced_accuracy_score(y, predictions)
        ),
        "Macro_F1": float(
            f1_score(
                y,
                predictions,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )
        ),
        "Weighted_F1": float(
            f1_score(
                y,
                predictions,
                average="weighted",
                zero_division=0
            )
        )
    }


def main():

    print("AI MODEL OPTIMIZATION")
    print("=" * 60)

    df = pd.read_csv(DATA_FILE)

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid feature values detected.")

    if set(y.unique()) != set(CLASSES):
        raise ValueError("Missing or invalid modulation classes.")

    train_indices = pd.read_csv(
        RESULTS_DIR / "ai_training_indices.csv"
    )["Development_Row_Index"].to_numpy(dtype=int)

    val_indices = pd.read_csv(
        RESULTS_DIR / "ai_validation_indices.csv"
    )["Development_Row_Index"].to_numpy(dtype=int)

    if len(np.unique(train_indices)) != len(train_indices):
        raise ValueError("Duplicate training indices.")

    if len(np.unique(val_indices)) != len(val_indices):
        raise ValueError("Duplicate validation indices.")

    if np.intersect1d(train_indices, val_indices).size:
        raise ValueError("Training and validation overlap.")

    if not np.array_equal(
        np.sort(np.concatenate([train_indices, val_indices])),
        np.arange(len(df))
    ):
        raise ValueError("Invalid development dataset split.")

    X_train = X.iloc[train_indices]
    y_train = y.iloc[train_indices]

    X_val = X.iloc[val_indices]
    y_val = y.iloc[val_indices]

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))

    baseline_model = joblib.load(
        MODEL_DIR / "random_forest_modulation.pkl"
    )

    baseline_metrics = evaluate_model(
        baseline_model,
        X_val,
        y_val
    )

    parameter_grid = {
        "n_estimators": [100, 200, 300, 400, 500],
        "max_depth": [8, 12, 15, 20, None],
        "min_samples_split": [2, 5, 10, 15],
        "min_samples_leaf": [1, 2, 4, 6],
        "max_features": ["sqrt", "log2", None],
        "class_weight": [
            "balanced",
            "balanced_subsample",
            None
        ],
        "criterion": ["gini", "entropy"]
    }

    n_splits = min(
        5,
        int(y_train.value_counts().min())
    )

    if n_splits < 2:
        raise ValueError(
            "Insufficient samples for cross-validation."
        )

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    model = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=parameter_grid,
        n_iter=25,
        scoring="f1_macro",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=2,
        refit=True,
        return_train_score=True,
        error_score="raise"
    )

    print("\nHYPERPARAMETER OPTIMIZATION")
    print("=" * 60)

    search.fit(X_train, y_train)

    optimized_model = search.best_estimator_

    optimized_metrics = evaluate_model(
        optimized_model,
        X_val,
        y_val
    )

    print("\nBEST HYPERPARAMETERS")
    print("=" * 60)

    for parameter, value in search.best_params_.items():
        print(f"{parameter}: {value}")

    print(
        f"\nBest cross-validation F1: "
        f"{search.best_score_:.6f}"
    )

    comparison = pd.DataFrame(
        [
            baseline_metrics,
            optimized_metrics
        ],
        index=[
            "Baseline Random Forest",
            "Optimized Random Forest"
        ]
    )

    print("\nMODEL PERFORMANCE COMPARISON")
    print("=" * 60)
    print(comparison.round(6).to_string())

    comparison.to_csv(
        RESULTS_DIR / "model_optimization_comparison.csv"
    )

    # Select the model using development validation
    # macro F1-score, not external test performance.

    if (
        optimized_metrics["Macro_F1"]
        > baseline_metrics["Macro_F1"]
    ):
        selected_model = optimized_model
        selected_name = "Optimized Random Forest"

    else:
        selected_model = baseline_model
        selected_name = "Baseline Random Forest"

    selected_metrics = evaluate_model(
        selected_model,
        X_val,
        y_val
    )

    predictions = selected_model.predict(X_val)

    report = classification_report(
        y_val,
        predictions,
        labels=CLASSES,
        zero_division=0
    )

    print("\nSELECTED MODEL")
    print("=" * 60)
    print(selected_name)

    print("\nCLASSIFICATION REPORT")
    print(report)

    joblib.dump(
        optimized_model,
        MODEL_DIR / "optimized_random_forest.pkl"
    )

    joblib.dump(
        selected_model,
        MODEL_DIR / "final_modulation_model.pkl"
    )

    cv_results = pd.DataFrame(search.cv_results_)

    cv_results.sort_values(
        "rank_test_score"
    ).to_csv(
        RESULTS_DIR / "hyperparameter_search_results.csv",
        index=False
    )

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=CLASSES
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASSES
    ).plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title(
        f"{selected_name}\n"
        "Validation Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "optimized_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    ax = comparison.T.plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_title(
        "Baseline vs Optimized Random Forest"
    )

    ax.set_ylabel("Performance Score")
    ax.set_ylim(0, 1.1)

    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "model_optimization_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": selected_model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    importance.to_csv(
        RESULTS_DIR / "final_model_feature_importance.csv",
        index=False
    )

    prediction_results = X_val.copy()

    prediction_results["Actual_Modulation"] = y_val
    prediction_results["Predicted_Modulation"] = predictions

    prediction_results["Correct_Prediction"] = (
        prediction_results["Actual_Modulation"]
        == prediction_results["Predicted_Modulation"]
    )

    prediction_results.to_csv(
        RESULTS_DIR / "optimized_validation_predictions.csv",
        index=False
    )

    metadata = {
        "selected_model": selected_name,
        "features": FEATURES,
        "classes": CLASSES,
        "target_ber": 0.01,
        "best_hyperparameters": search.best_params_,
        "selected_model_parameters": selected_model.get_params(),
        "best_cross_validation_f1": float(
            search.best_score_
        ),
        "baseline_metrics": baseline_metrics,
        "optimized_metrics": optimized_metrics,
        "selected_model_metrics": selected_metrics,
        "external_test_used": False,
        "limitations": [
            "Hyperparameters selected using development training data.",
            "Validation data used for final model selection.",
            "Validation scores are not independent final test scores.",
            "External DeepMIMO testing remains pending.",
            "Classification performance does not guarantee BER compliance.",
            "Receiver-location independence requires separate verification."
        ]
    }

    with open(
        MODEL_DIR / "final_model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    report_text = (
        "AI MODEL OPTIMIZATION REPORT\n"
        + "=" * 60
        + f"\nSelected model: {selected_name}"
        + f"\nBest CV F1: {search.best_score_:.6f}"
        + "\n\nBest hyperparameters:\n"
        + json.dumps(search.best_params_, indent=4)
        + "\n\nPerformance comparison:\n"
        + comparison.to_string()
        + "\n\nClassification report:\n"
        + report
        + "\n\nExternal test dataset remains untouched."
    )

    (RESULTS_DIR / "model_optimization_report.txt").write_text(
        report_text,
        encoding="utf-8"
    )

    print("\nMODEL OPTIMIZATION COMPLETED")
    print("=" * 60)

    print("Selected model:", selected_name)

    print(
        f"Final validation accuracy: "
        f"{selected_metrics['Accuracy']:.6f}"
    )

    print(
        f"Final macro F1-score: "
        f"{selected_metrics['Macro_F1']:.6f}"
    )

    print("\nSaved model:")
    print(MODEL_DIR / "final_modulation_model.pkl")

    print("\nSaved metadata:")
    print(MODEL_DIR / "final_model_metadata.json")

    print("\nSaved report:")
    print(RESULTS_DIR / "model_optimization_report.txt")

    print("\nExternal DeepMIMO testing remains pending.")
    print("AI model optimization completed successfully.")


if __name__ == "__main__":
    main()