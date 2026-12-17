import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "models/final_modulation_model.pkl"
METADATA_FILE = ROOT / "models/final_model_metadata.json"

TEST_FILE = ROOT / "data/hybrid/external_test_dataset.csv"

RESULTS_DIR = ROOT / "results"
GRAPH_DIR = ROOT / "graphs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

TARGET_BER = 0.01

CLASSES = ["Outage", "BPSK", "QPSK", "16QAM"]

EFFICIENCY_MAP = {
    "Outage": 0,
    "BPSK": 1,
    "QPSK": 2,
    "16QAM": 4
}

BER_MAP = {
    "BPSK": "BPSK_BER",
    "QPSK": "QPSK_BER",
    "16QAM": "16QAM_BER"
}


def main():

    print("EXTERNAL DEEPMIMO MODEL TESTING")
    print("=" * 60)

    model = joblib.load(MODEL_FILE)

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    features = metadata["features"]

    df = pd.read_csv(TEST_FILE)

    required_columns = features + [
        "Best_Modulation",
        "Data_Source",
        "Split",
        "Target_BER",
        "BPSK_BER",
        "QPSK_BER",
        "16QAM_BER"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("External test dataset is empty.")

    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values detected.")

    if not df["Data_Source"].eq("DeepMIMO").all():
        raise ValueError("Invalid external data source.")

    if not df["Split"].eq("External_Test").all():
        raise ValueError("Invalid external test split.")

    if not np.allclose(df["Target_BER"], TARGET_BER):
        raise ValueError("Inconsistent BER target.")

    if not df["Best_Modulation"].isin(CLASSES).all():
        raise ValueError("Invalid modulation labels.")

    for column in BER_MAP.values():

        if not df[column].between(0, 1).all():
            raise ValueError(f"Invalid BER values: {column}")

    X_test = df[features].copy()
    y_test = df["Best_Modulation"].copy()

    if not np.isfinite(X_test.to_numpy()).all():
        raise ValueError("Invalid input feature values.")

    print("Selected model:", metadata["selected_model"])
    print("External test samples:", len(df))

    print("\nACTUAL MODULATION DISTRIBUTION")
    print("=" * 60)
    print(y_test.value_counts())

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("\nEXTERNAL TEST PERFORMANCE")
    print("=" * 60)

    print(f"Accuracy: {accuracy:.6f}")
    print(f"Balanced accuracy: {balanced_accuracy:.6f}")
    print(f"Macro precision: {precision:.6f}")
    print(f"Macro recall: {recall:.6f}")
    print(f"Macro F1-score: {macro_f1:.6f}")
    print(f"Weighted F1-score: {weighted_f1:.6f}")

    report = classification_report(
        y_test,
        predictions,
        labels=CLASSES,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")
    print("=" * 60)
    print(report)

    # Prediction results

    results = df.copy()

    results["Actual_Modulation"] = y_test

    results["Predicted_Modulation"] = predictions

    results["Prediction_Confidence"] = (
        probabilities.max(axis=1)
    )

    results["Correct_Prediction"] = (
        results["Actual_Modulation"]
        == results["Predicted_Modulation"]
    )

    results["Actual_Spectral_Efficiency"] = (
        results["Actual_Modulation"].map(EFFICIENCY_MAP)
    )

    results["Predicted_Spectral_Efficiency"] = (
        results["Predicted_Modulation"].map(EFFICIENCY_MAP)
    )

    # Evaluate the BER of the AI-selected modulation.
    # Outage means no transmission, so BER is undefined.

    results["Selected_Modulation_BER"] = np.nan

    for modulation, column in BER_MAP.items():

        mask = (
            results["Predicted_Modulation"] == modulation
        )

        results.loc[
            mask,
            "Selected_Modulation_BER"
        ] = results.loc[mask, column]

    transmitted = (
        results["Predicted_Modulation"] != "Outage"
    )

    compliant = (
        transmitted
        & (
            results["Selected_Modulation_BER"]
            <= TARGET_BER
        )
    )

    violations = (
        transmitted
        & (
            results["Selected_Modulation_BER"]
            > TARGET_BER
        )
    )

    results["BER_Compliant_Transmission"] = compliant

    results["BER_Target_Violation"] = violations

    results["Unnecessary_Outage"] = (
        (results["Predicted_Modulation"] == "Outage")
        & (results["Actual_Modulation"] != "Outage")
    )

    results["Unsafe_Transmission"] = (
        transmitted
        & (results["Actual_Modulation"] == "Outage")
    )

    total_transmissions = int(transmitted.sum())

    total_outages = int((~transmitted).sum())

    compliant_count = int(compliant.sum())

    violation_count = int(violations.sum())

    ber_compliance_rate = (
        compliant_count / total_transmissions
        if total_transmissions > 0
        else None
    )

    mean_selected_ber = (
        float(
            results.loc[
                transmitted,
                "Selected_Modulation_BER"
            ].mean()
        )
        if total_transmissions > 0
        else None
    )

    # Nominal spectral efficiency in bits per symbol.
    # Includes pilot overhead: 32 data symbols + 4 pilots.

    pilot_efficiency = 32 / 36

    results["Estimated_Goodput"] = 0.0

    results.loc[
        transmitted,
        "Estimated_Goodput"
    ] = (
        results.loc[
            transmitted,
            "Predicted_Spectral_Efficiency"
        ]
        * (
            1 - results.loc[
                transmitted,
                "Selected_Modulation_BER"
            ]
        )
        * pilot_efficiency
    )

    mean_predicted_efficiency = float(
        results["Predicted_Spectral_Efficiency"].mean()
    )

    mean_oracle_efficiency = float(
        results["Actual_Spectral_Efficiency"].mean()
    )

    mean_goodput = float(
        results["Estimated_Goodput"].mean()
    )

    print("\nCOMMUNICATION PERFORMANCE")
    print("=" * 60)

    print("Total transmissions:", total_transmissions)
    print("Predicted outages:", total_outages)
    print("BER-compliant transmissions:", compliant_count)
    print("BER target violations:", violation_count)

    if ber_compliance_rate is not None:

        print(
            f"BER compliance rate: "
            f"{ber_compliance_rate * 100:.2f}%"
        )

        print(
            f"Mean selected modulation BER: "
            f"{mean_selected_ber:.6f}"
        )

    else:
        print("BER compliance rate: Undefined")

    print(
        "Unnecessary outages:",
        int(results["Unnecessary_Outage"].sum())
    )

    print(
        "Unsafe transmissions:",
        int(results["Unsafe_Transmission"].sum())
    )

    print(
        f"Mean AI spectral efficiency: "
        f"{mean_predicted_efficiency:.6f} bits/symbol"
    )

    print(
        f"Mean oracle spectral efficiency: "
        f"{mean_oracle_efficiency:.6f} bits/symbol"
    )

    print(
        f"Estimated goodput: "
        f"{mean_goodput:.6f} correct bits/channel use"
    )

    # External test confusion matrix

    cm = confusion_matrix(
        y_test,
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
        "External DeepMIMO Test Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "external_test_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Actual vs predicted modulation distribution

    distribution = pd.DataFrame({
        "Actual": y_test.value_counts().reindex(
            CLASSES,
            fill_value=0
        ),
        "Predicted": pd.Series(predictions).value_counts().reindex(
            CLASSES,
            fill_value=0
        )
    })

    ax = distribution.plot(
        kind="bar",
        figsize=(9, 6)
    )

    ax.set_title(
        "Actual vs AI-Predicted Modulation Distribution"
    )

    ax.set_xlabel("Modulation")
    ax.set_ylabel("Number of scenarios")

    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "external_modulation_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # BER compliance graph

    plt.figure(figsize=(8, 5))

    plt.bar(
        [
            "BER Compliant",
            "BER Violation",
            "Outage"
        ],
        [
            compliant_count,
            violation_count,
            total_outages
        ]
    )

    plt.ylabel("Number of scenarios")
    plt.title("AI Modulation BER Compliance")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "external_ber_compliance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Spectral efficiency comparison

    plt.figure(figsize=(8, 5))

    plt.bar(
        ["BER-Constrained Oracle", "AI Model"],
        [
            mean_oracle_efficiency,
            mean_predicted_efficiency
        ]
    )

    plt.ylabel("Nominal bits/symbol")
    plt.title("External Test Spectral Efficiency")
    plt.ylim(0, 4.5)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "external_spectral_efficiency.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Prediction confidence distribution

    plt.figure(figsize=(8, 5))

    plt.hist(
        results["Prediction_Confidence"],
        bins=20,
        edgecolor="black"
    )

    plt.xlabel("Maximum predicted class probability")
    plt.ylabel("Number of scenarios")
    plt.title("AI Prediction Confidence Distribution")
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "external_prediction_confidence.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Save results

    results.to_csv(
        RESULTS_DIR / "external_test_predictions.csv",
        index=False
    )

    distribution.to_csv(
        RESULTS_DIR / "external_modulation_distribution.csv"
    )

    metrics = {
        "model": metadata["selected_model"],
        "test_samples": len(df),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "target_ber": TARGET_BER,
        "total_transmissions": total_transmissions,
        "total_outages": total_outages,
        "ber_compliant_transmissions": compliant_count,
        "ber_target_violations": violation_count,
        "ber_compliance_rate": ber_compliance_rate,
        "mean_selected_ber": mean_selected_ber,
        "unnecessary_outages": int(
            results["Unnecessary_Outage"].sum()
        ),
        "unsafe_transmissions": int(
            results["Unsafe_Transmission"].sum()
        ),
        "mean_ai_spectral_efficiency": (
            mean_predicted_efficiency
        ),
        "mean_oracle_spectral_efficiency": (
            mean_oracle_efficiency
        ),
        "estimated_goodput": mean_goodput,
        "pilot_efficiency": pilot_efficiency,
        "external_dataset": "DeepMIMO",
        "missing_test_classes": sorted(
            set(CLASSES) - set(y_test.unique())
        ),
        "limitations": [
            "Testing uses ray-tracing-derived simulated channels.",
            "External test users originate from the same DeepMIMO scenario.",
            "Receiver-location independence has not been independently verified.",
            "BER is obtained from previously simulated modulation outcomes.",
            "Goodput is estimated from uncoded bit errors, not measured network throughput.",
            "Pilot overhead assumes 32 data symbols and 4 pilots.",
            "Nominal spectral efficiency excludes bandwidth and protocol overhead.",
            "AI spectral efficiency may exceed the oracle when the AI violates the BER target.",
            "Random Forest probabilities are not necessarily calibrated.",
            "Zero-channel users were excluded during dataset generation.",
            "External test results must not be used for further model tuning."
        ]
    }

    with open(
        RESULTS_DIR / "external_test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

    report_text = (
        "EXTERNAL DEEPMIMO TEST REPORT\n"
        + "=" * 60
        + "\n\nPERFORMANCE METRICS\n"
        + json.dumps(metrics, indent=4)
        + "\n\nCLASSIFICATION REPORT\n"
        + report
        + "\n\nMODULATION DISTRIBUTION\n"
        + distribution.to_string()
    )

    (
        RESULTS_DIR / "external_test_report.txt"
    ).write_text(
        report_text,
        encoding="utf-8"
    )

    print("\nEXTERNAL MODEL TESTING COMPLETED")
    print("=" * 60)

    print("\nSaved results:")
    print(RESULTS_DIR / "external_test_predictions.csv")
    print(RESULTS_DIR / "external_test_metrics.json")
    print(RESULTS_DIR / "external_test_report.txt")

    print("\nSaved graphs:")
    print(GRAPH_DIR / "external_test_confusion_matrix.png")
    print(GRAPH_DIR / "external_modulation_distribution.png")
    print(GRAPH_DIR / "external_ber_compliance.png")
    print(GRAPH_DIR / "external_spectral_efficiency.png")
    print(GRAPH_DIR / "external_prediction_confidence.png")

    print("\nExternal model testing completed successfully.")


if __name__ == "__main__":
    main()