import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data/hybrid"
RESULTS_DIR = ROOT / "results"
GRAPH_DIR = ROOT / "graphs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

TARGET_BER = 0.01
PILOT_EFFICIENCY = 32 / 36

EFFICIENCY = {
    "Outage": 0,
    "BPSK": 1,
    "QPSK": 2,
    "16QAM": 4
}

BER_COLUMNS = {
    "BPSK": "BPSK_BER",
    "QPSK": "QPSK_BER",
    "16QAM": "16QAM_BER"
}

METHODS = [
    "Fixed BPSK",
    "Fixed QPSK",
    "Fixed 16QAM",
    "SNR-Based Adaptive",
    "AI-Based Adaptive",
    "BER-Constrained Oracle"
]


def select_snr_modulation(snr, thresholds):

    t1, t2, t3 = thresholds

    return np.select(
        [
            snr >= t3,
            snr >= t2,
            snr >= t1
        ],
        [
            "16QAM",
            "QPSK",
            "BPSK"
        ],
        default="Outage"
    )


def evaluate_strategy(df, selections, method):

    selections = np.asarray(selections)

    if len(selections) != len(df):
        raise ValueError("Selection count mismatch.")

    if not np.isin(
        selections,
        list(EFFICIENCY)
    ).all():
        raise ValueError("Invalid modulation selection.")

    results = pd.DataFrame({
        "Method": method,
        "Hybrid_Sample_ID": df["Hybrid_Sample_ID"],
        "Estimated_SNR_dB": df["Estimated_SNR_dB"],
        "Actual_Modulation": df["Best_Modulation"],
        "Selected_Modulation": selections
    })

    results["Spectral_Efficiency"] = (
        results["Selected_Modulation"].map(EFFICIENCY)
    )

    results["BER"] = np.nan

    for modulation, column in BER_COLUMNS.items():

        mask = selections == modulation

        results.loc[mask, "BER"] = (
            df.loc[mask, column].to_numpy()
        )

    results["Transmission_Active"] = (
        selections != "Outage"
    )

    results["BER_Compliant"] = (
        results["Transmission_Active"]
        & (results["BER"] <= TARGET_BER)
    )

    results["BER_Violation"] = (
        results["Transmission_Active"]
        & (results["BER"] > TARGET_BER)
    )

    results["Goodput"] = (
        results["Spectral_Efficiency"]
        * (1 - results["BER"].fillna(0))
        * PILOT_EFFICIENCY
    )

    results["BER_Constrained_Goodput"] = np.where(
        results["BER_Compliant"],
        results["Goodput"],
        0.0
    )

    results["Unnecessary_Outage"] = (
        (selections == "Outage")
        & (df["Best_Modulation"].to_numpy() != "Outage")
    )

    results["Correct_Selection"] = (
        selections == df["Best_Modulation"].to_numpy()
    )

    return results


def summarize(results):

    active = results[
        results["Transmission_Active"]
    ]

    total = len(results)

    transmitted = len(active)

    compliant = int(
        results["BER_Compliant"].sum()
    )

    violations = int(
        results["BER_Violation"].sum()
    )

    if transmitted > 0:

        weights = active[
            "Spectral_Efficiency"
        ].to_numpy()

        overall_ber = np.average(
            active["BER"].to_numpy(),
            weights=weights
        )

        compliance_rate = compliant / transmitted

    else:

        overall_ber = np.nan
        compliance_rate = np.nan

    return {
        "Method": results["Method"].iloc[0],
        "Total_Scenarios": total,
        "Active_Transmissions": transmitted,
        "Outages": total - transmitted,
        "Outage_Rate": (total - transmitted) / total,
        "Overall_BER": overall_ber,
        "BER_Compliant_Transmissions": compliant,
        "BER_Target_Violations": violations,
        "BER_Compliance_Rate": compliance_rate,
        "Reliable_Transmission_Rate": compliant / total,
        "Mean_Spectral_Efficiency": (
            results["Spectral_Efficiency"].mean()
        ),
        "Mean_Goodput": (
            results["Goodput"].mean()
        ),
        "BER_Constrained_Goodput": (
            results["BER_Constrained_Goodput"].mean()
        ),
        "Modulation_Selection_Accuracy": (
            results["Correct_Selection"].mean()
        ),
        "Unnecessary_Outages": int(
            results["Unnecessary_Outage"].sum()
        )
    }


def optimize_snr_thresholds(development):

    print("\nOPTIMIZING CONVENTIONAL SNR THRESHOLDS")
    print("=" * 65)

    snr = development[
        "Estimated_SNR_dB"
    ].to_numpy()

    ber = {
        modulation: development[column].to_numpy()
        for modulation, column in BER_COLUMNS.items()
    }

    candidates = np.arange(-5, 46, 1)

    best_score = None
    best_thresholds = None

    # Thresholds are optimized using development data only.
    # External test results are not used for calibration.

    for i, t1 in enumerate(candidates[:-2]):

        for j in range(i + 1, len(candidates) - 1):

            t2 = candidates[j]

            for t3 in candidates[j + 1:]:

                bpsk = (snr >= t1) & (snr < t2)
                qpsk = (snr >= t2) & (snr < t3)
                qam = snr >= t3

                goodput = np.zeros(len(snr))

                violations = 0
                compliant_count = 0

                for modulation, mask in [
                    ("BPSK", bpsk),
                    ("QPSK", qpsk),
                    ("16QAM", qam)
                ]:

                    compliant = (
                        mask
                        & (ber[modulation] <= TARGET_BER)
                    )

                    violations += int(
                        (
                            mask
                            & (ber[modulation] > TARGET_BER)
                        ).sum()
                    )

                    compliant_count += int(
                        compliant.sum()
                    )

                    goodput[compliant] = (
                        EFFICIENCY[modulation]
                        * (1 - ber[modulation][compliant])
                        * PILOT_EFFICIENCY
                    )

                active_count = int(
                    (bpsk | qpsk | qam).sum()
                )

                # Prefer reliable throughput while penalizing
                # transmissions exceeding the BER target.

                score = (
                    goodput.mean()
                    - 4.0 * violations / len(snr)
                )

                ranking = (
                    score,
                    -violations,
                    compliant_count,
                    active_count
                )

                if best_score is None or ranking > best_score:

                    best_score = ranking

                    best_thresholds = (
                        float(t1),
                        float(t2),
                        float(t3)
                    )

    print("Optimized thresholds:")

    print(
        f"Outage to BPSK: "
        f"{best_thresholds[0]:.2f} dB"
    )

    print(
        f"BPSK to QPSK: "
        f"{best_thresholds[1]:.2f} dB"
    )

    print(
        f"QPSK to 16QAM: "
        f"{best_thresholds[2]:.2f} dB"
    )

    return best_thresholds


def save_bar_chart(
    summary,
    column,
    ylabel,
    title,
    filename,
    percentage=False
):

    values = summary[column].to_numpy()

    if percentage:
        values = values * 100

    plt.figure(figsize=(12, 6))

    bars = plt.bar(
        summary["Method"],
        values
    )

    plt.ylabel(ylabel)
    plt.title(title)

    plt.xticks(
        rotation=20,
        ha="right"
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    for bar, value in zip(bars, values):

        if np.isfinite(value):

            label = (
                f"{value:.2f}%"
                if percentage
                else f"{value:.4f}"
            )

            plt.annotate(
                label,
                (
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height()
                ),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center"
            )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def main():

    print("COMMUNICATION PERFORMANCE COMPARISON")
    print("=" * 65)

    development = pd.read_csv(
        DATA_DIR / "development_dataset.csv"
    )

    external = pd.read_csv(
        DATA_DIR / "external_test_dataset.csv"
    )

    model = joblib.load(
        MODEL_DIR / "final_modulation_model.pkl"
    )

    with open(
        MODEL_DIR / "final_model_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    features = metadata["features"]

    required_columns = features + [
        "Hybrid_Sample_ID",
        "Best_Modulation",
        "Data_Source",
        "Split",
        "Target_BER",
        "BPSK_BER",
        "QPSK_BER",
        "16QAM_BER"
    ]

    for name, df in [
        ("Development", development),
        ("External", external)
    ]:

        missing = set(required_columns) - set(df.columns)

        if missing:
            raise ValueError(
                f"{name}: Missing columns {missing}"
            )

        if df.empty:
            raise ValueError(
                f"{name}: Empty dataset."
            )

        if df[required_columns].isnull().any().any():
            raise ValueError(
                f"{name}: Missing values."
            )

        if not np.isfinite(
            df[features].to_numpy()
        ).all():
            raise ValueError(
                f"{name}: Invalid features."
            )

        if not np.allclose(
            df["Target_BER"],
            TARGET_BER
        ):
            raise ValueError(
                f"{name}: Invalid BER target."
            )

        for column in BER_COLUMNS.values():

            if not df[column].between(0, 1).all():
                raise ValueError(
                    f"{name}: Invalid BER values."
                )

    if not development["Split"].eq("Development").all():
        raise ValueError("Invalid development split.")

    if not external["Split"].eq("External_Test").all():
        raise ValueError("Invalid external split.")

    if not external["Data_Source"].eq("DeepMIMO").all():
        raise ValueError("Invalid external data source.")

    overlap = set(
        development["Hybrid_Sample_ID"]
    ).intersection(
        external["Hybrid_Sample_ID"]
    )

    if overlap:
        raise ValueError("Dataset overlap detected.")

    thresholds = optimize_snr_thresholds(
        development
    )

    external = external.reset_index(drop=True)

    total = len(external)

    snr = external[
        "Estimated_SNR_dB"
    ].to_numpy()

    ai_predictions = model.predict(
        external[features]
    )

    selections = {
        "Fixed BPSK": np.full(total, "BPSK"),
        "Fixed QPSK": np.full(total, "QPSK"),
        "Fixed 16QAM": np.full(total, "16QAM"),
        "SNR-Based Adaptive": select_snr_modulation(
            snr,
            thresholds
        ),
        "AI-Based Adaptive": ai_predictions,
        "BER-Constrained Oracle": external[
            "Best_Modulation"
        ].to_numpy()
    }

    all_results = []
    summaries = []

    for method in METHODS:

        print(f"\nEvaluating: {method}")

        result = evaluate_strategy(
            external,
            selections[method],
            method
        )

        all_results.append(result)

        summaries.append(
            summarize(result)
        )

    detailed_results = pd.concat(
        all_results,
        ignore_index=True
    )

    summary = pd.DataFrame(summaries)

    detailed_results.to_csv(
        RESULTS_DIR
        / "communication_comparison_detailed.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR
        / "communication_performance_comparison.csv",
        index=False
    )

    print("\nFINAL PERFORMANCE COMPARISON")
    print("=" * 65)

    print(
        summary.round(6).to_string(index=False)
    )

    # Graph 1: Overall BER

    plt.figure(figsize=(12, 6))

    valid = summary[
        summary["Overall_BER"].notna()
    ]

    # Zero observed BER is shown at a plotting floor.
    # The actual numerical results remain unchanged.

    plt.bar(
        valid["Method"],
        np.maximum(
            valid["Overall_BER"],
            1e-8
        )
    )

    plt.axhline(
        TARGET_BER,
        linestyle="--",
        label="Target BER = 0.01"
    )

    plt.yscale("log")
    plt.ylabel("Overall Bit Error Rate")
    plt.title("BER Comparison of Communication Strategies")
    plt.xticks(rotation=20, ha="right")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "final_ber_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Graph 2: Spectral efficiency

    save_bar_chart(
        summary,
        "Mean_Spectral_Efficiency",
        "Nominal Bits per Symbol",
        "Spectral Efficiency Comparison",
        "final_spectral_efficiency_comparison.png"
    )

    # Graph 3: Goodput

    save_bar_chart(
        summary,
        "Mean_Goodput",
        "Correct Bits per Channel Use",
        "Communication Goodput Comparison",
        "final_goodput_comparison.png"
    )

    # Graph 4: BER-constrained goodput

    save_bar_chart(
        summary,
        "BER_Constrained_Goodput",
        "Reliable Correct Bits per Channel Use",
        "BER-Constrained Goodput Comparison",
        "final_reliable_goodput_comparison.png"
    )

    # Graph 5: BER compliance

    save_bar_chart(
        summary,
        "BER_Compliance_Rate",
        "BER Compliance Rate (%)",
        "Reliability of Active Transmissions",
        "final_ber_compliance_comparison.png",
        percentage=True
    )

    # Graph 6: Outage rate

    save_bar_chart(
        summary,
        "Outage_Rate",
        "Outage Rate (%)",
        "Communication Outage Comparison",
        "final_outage_comparison.png",
        percentage=True
    )

    # Graph 7: Reliable transmission rate

    save_bar_chart(
        summary,
        "Reliable_Transmission_Rate",
        "Reliable Transmission Rate (%)",
        "Reliable Transmission Comparison",
        "final_reliable_transmission_comparison.png",
        percentage=True
    )

    # Graph 8: SNR versus BER-constrained goodput

    detailed_results["SNR_Bin"] = (
        np.floor(
            detailed_results["Estimated_SNR_dB"] / 5
        ) * 5
    )

    snr_summary = (
        detailed_results.groupby(
            ["Method", "SNR_Bin"]
        )["BER_Constrained_Goodput"]
        .mean()
        .reset_index()
    )

    snr_summary.to_csv(
        RESULTS_DIR / "snr_goodput_comparison.csv",
        index=False
    )

    plt.figure(figsize=(12, 7))

    for method in METHODS:

        subset = snr_summary[
            snr_summary["Method"] == method
        ].sort_values("SNR_Bin")

        plt.plot(
            subset["SNR_Bin"] + 2.5,
            subset["BER_Constrained_Goodput"],
            marker="o",
            label=method
        )

    plt.xlabel("Estimated SNR (dB)")
    plt.ylabel("Reliable Correct Bits per Channel Use")
    plt.title("SNR vs BER-Constrained Goodput")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "final_snr_goodput_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # AI improvement relative to conventional adaptation

    ai = summary.loc[
        summary["Method"] == "AI-Based Adaptive"
    ].iloc[0]

    conventional = summary.loc[
        summary["Method"] == "SNR-Based Adaptive"
    ].iloc[0]

    def percentage_change(new, old):

        if not np.isfinite(new) or not np.isfinite(old):
            return None

        if old == 0:
            return None

        return float(
            (new - old) / old * 100
        )

    improvement = {
        "Spectral_Efficiency_Change_Percent": (
            percentage_change(
                ai["Mean_Spectral_Efficiency"],
                conventional["Mean_Spectral_Efficiency"]
            )
        ),
        "Goodput_Change_Percent": (
            percentage_change(
                ai["Mean_Goodput"],
                conventional["Mean_Goodput"]
            )
        ),
        "Reliable_Goodput_Change_Percent": (
            percentage_change(
                ai["BER_Constrained_Goodput"],
                conventional["BER_Constrained_Goodput"]
            )
        ),
        "BER_Compliance_Change_Percentage_Points": (
            float(
                (
                    ai["BER_Compliance_Rate"]
                    - conventional["BER_Compliance_Rate"]
                ) * 100
            )
            if np.isfinite(ai["BER_Compliance_Rate"])
            and np.isfinite(
                conventional["BER_Compliance_Rate"]
            )
            else None
        ),
        "Outage_Rate_Change_Percentage_Points": float(
            (
                ai["Outage_Rate"]
                - conventional["Outage_Rate"]
            ) * 100
        )
    }

    print("\nAI VS CONVENTIONAL ADAPTIVE MODULATION")
    print("=" * 65)

    for metric, value in improvement.items():

        if value is None:
            print(f"{metric}: Undefined")

        else:
            print(f"{metric}: {value:.4f}")

    metrics = {
        "Model": metadata["selected_model"],
        "Target_BER": TARGET_BER,
        "Development_Samples": len(development),
        "External_Test_Samples": len(external),
        "Pilot_Efficiency": PILOT_EFFICIENCY,
        "SNR_Thresholds_dB": {
            "BPSK": thresholds[0],
            "QPSK": thresholds[1],
            "16QAM": thresholds[2]
        },
        "AI_vs_Conventional": improvement,
        "Limitations": [
            "Evaluation uses simulated DeepMIMO channel outcomes.",
            "All strategies are evaluated on identical test scenarios.",
            "SNR thresholds are calibrated using development data only.",
            "Threshold search uses a 1 dB resolution.",
            "BER violation penalty of 4.0 is a chosen design parameter.",
            "The oracle has access to simulated BER outcomes.",
            "The oracle is not a deployable prediction algorithm.",
            "Goodput is an uncoded bit-level estimate.",
            "BER-constrained goodput excludes scenarios exceeding target BER.",
            "Spectral efficiency represents nominal bits per symbol.",
            "Physical bandwidth and protocol overhead are excluded.",
            "AI superiority is not assumed and must follow measured results.",
            "External data originate from the same DeepMIMO environment.",
            "Receiver-location independence is not independently verified.",
            "This script has not been executed against the local project files."
        ]
    }

    with open(
        RESULTS_DIR / "final_comparison_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False
        )

    report = (
        "FINAL COMMUNICATION PERFORMANCE REPORT\n"
        + "=" * 65
        + "\n\nSYSTEM INFORMATION\n"
        + json.dumps(metrics, indent=4)
        + "\n\nPERFORMANCE COMPARISON\n"
        + summary.round(6).to_string(index=False)
    )

    (
        RESULTS_DIR / "final_performance_report.txt"
    ).write_text(
        report,
        encoding="utf-8"
    )

    print("\nPERFORMANCE EVALUATION COMPLETED")
    print("=" * 65)

    print("\nGenerated results:")

    print("communication_comparison_detailed.csv")
    print("communication_performance_comparison.csv")
    print("snr_goodput_comparison.csv")
    print("final_comparison_metrics.json")
    print("final_performance_report.txt")

    print("\nGenerated graphs:")

    print("final_ber_comparison.png")
    print("final_spectral_efficiency_comparison.png")
    print("final_goodput_comparison.png")
    print("final_reliable_goodput_comparison.png")
    print("final_ber_compliance_comparison.png")
    print("final_outage_comparison.png")
    print("final_reliable_transmission_comparison.png")
    print("final_snr_goodput_comparison.png")

    print("\nPerformance comparison completed successfully.")


if __name__ == "__main__":
    main()