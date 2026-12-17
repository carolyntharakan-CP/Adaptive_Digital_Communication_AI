import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "models/final_modulation_model.pkl"
METADATA_FILE = ROOT / "models/final_model_metadata.json"

RESULTS_DIR = ROOT / "results"
GRAPH_DIR = ROOT / "graphs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 2027

NUM_BLOCKS = 512
NUM_PILOTS = 4
NUM_DATA_SYMBOLS = 32
NUM_SCENARIOS = 500

TARGET_BER = 0.01

MODULATIONS = {
    "Outage": 0,
    "BPSK": 1,
    "QPSK": 2,
    "16QAM": 4
}

rng = np.random.default_rng(RANDOM_STATE)


def complex_noise(shape, noise_power):

    return np.sqrt(noise_power / 2) * (
        rng.standard_normal(shape)
        + 1j * rng.standard_normal(shape)
    )


def modulate(bits, modulation):

    bits = np.asarray(bits, dtype=np.int8)

    if modulation == "BPSK":

        return (2 * bits - 1).astype(complex)

    if modulation == "QPSK":

        return (
            (1 - 2 * bits[..., 1])
            + 1j * (1 - 2 * bits[..., 0])
        ) / np.sqrt(2)

    if modulation == "16QAM":

        levels = np.array([-3, -1, 3, 1])

        i_index = (
            2 * bits[..., 0]
            + bits[..., 1]
        )

        q_index = (
            2 * bits[..., 2]
            + bits[..., 3]
        )

        return (
            levels[i_index]
            + 1j * levels[q_index]
        ) / np.sqrt(10)

    raise ValueError("Unsupported modulation.")


def demodulate(symbols, modulation):

    if modulation == "BPSK":

        return (
            symbols.real >= 0
        ).astype(np.int8)

    if modulation == "QPSK":

        return np.stack(
            [
                symbols.imag < 0,
                symbols.real < 0
            ],
            axis=-1
        ).astype(np.int8)

    if modulation == "16QAM":

        levels = np.array(
            [-3, -1, 3, 1]
        ) / np.sqrt(10)

        i_index = np.argmin(
            np.abs(
                symbols.real[..., None] - levels
            ),
            axis=-1
        )

        q_index = np.argmin(
            np.abs(
                symbols.imag[..., None] - levels
            ),
            axis=-1
        )

        return np.stack(
            [
                i_index // 2,
                i_index % 2,
                q_index // 2,
                q_index % 2
            ],
            axis=-1
        ).astype(np.int8)

    raise ValueError("Unsupported modulation.")


def generate_channel(channel_type, num_blocks):

    if channel_type == "AWGN":

        return np.ones(
            num_blocks,
            dtype=complex
        )

    if channel_type == "Rayleigh":

        return (
            rng.standard_normal(num_blocks)
            + 1j * rng.standard_normal(num_blocks)
        ) / np.sqrt(2)

    if channel_type == "Rician":

        k_factor_db = 5

        k_factor = 10 ** (
            k_factor_db / 10
        )

        los = np.sqrt(
            k_factor / (k_factor + 1)
        )

        nlos = np.sqrt(
            1 / (k_factor + 1)
        ) * (
            rng.standard_normal(num_blocks)
            + 1j * rng.standard_normal(num_blocks)
        ) / np.sqrt(2)

        return los + nlos

    raise ValueError("Unsupported channel type.")


def estimate_channel(channel, noise_power):

    pilots = np.ones(
        (NUM_BLOCKS, NUM_PILOTS),
        dtype=complex
    )

    received_pilots = (
        channel[:, None] * pilots
        + complex_noise(
            pilots.shape,
            noise_power
        )
    )

    estimated_channel = np.mean(
        received_pilots,
        axis=1
    )

    residual = (
        received_pilots
        - estimated_channel[:, None]
    )

    estimated_noise_power = max(
        float(
            np.sum(np.abs(residual) ** 2)
            / (NUM_BLOCKS * (NUM_PILOTS - 1))
        ),
        1e-30
    )

    estimated_signal_power = max(
        float(
            np.mean(
                np.abs(estimated_channel) ** 2
            )
            - estimated_noise_power / NUM_PILOTS
        ),
        1e-30
    )

    estimated_snr_db = 10 * np.log10(
        estimated_signal_power
        / estimated_noise_power
    )

    mse = np.mean(
        np.abs(channel - estimated_channel) ** 2
    )

    return (
        estimated_channel,
        estimated_snr_db,
        estimated_noise_power,
        float(mse)
    )


def extract_features(
    estimated_channel,
    estimated_snr_db
):

    magnitude = np.abs(
        estimated_channel
    )

    gain_mean = np.mean(magnitude)
    gain_std = np.std(magnitude)

    rms_gain = max(
        np.sqrt(
            gain_mean ** 2 + gain_std ** 2
        ),
        1e-30
    )

    return {
        "Estimated_SNR_dB": float(
            estimated_snr_db
        ),
        "Normalized_Channel_Gain_Mean": float(
            gain_mean / rms_gain
        ),
        "Normalized_Channel_Gain_Std": float(
            gain_std / rms_gain
        ),
        "Channel_Gain_CV": float(
            gain_std / max(gain_mean, 1e-30)
        )
    }


def transmit_data(
    modulation,
    channel,
    estimated_channel,
    noise_power
):

    bits_per_symbol = MODULATIONS[modulation]

    if modulation == "Outage":

        return {
            "BER": np.nan,
            "Total_Bits": 0,
            "Bit_Errors": 0,
            "Spectral_Efficiency": 0,
            "Goodput": 0.0
        }

    if modulation == "BPSK":

        bit_shape = (
            NUM_BLOCKS,
            NUM_DATA_SYMBOLS
        )

    else:

        bit_shape = (
            NUM_BLOCKS,
            NUM_DATA_SYMBOLS,
            bits_per_symbol
        )

    transmitted_bits = rng.integers(
        0,
        2,
        size=bit_shape,
        dtype=np.int8
    )

    transmitted_symbols = modulate(
        transmitted_bits,
        modulation
    )

    received_symbols = (
        channel[:, None]
        * transmitted_symbols
        + complex_noise(
            transmitted_symbols.shape,
            noise_power
        )
    )

    equalized_symbols = (
        received_symbols
        * np.conj(estimated_channel[:, None])
        / (
            np.abs(
                estimated_channel[:, None]
            ) ** 2
            + 1e-30
        )
    )

    received_bits = demodulate(
        equalized_symbols,
        modulation
    )

    bit_errors = int(
        np.count_nonzero(
            transmitted_bits != received_bits
        )
    )

    total_bits = transmitted_bits.size

    ber = bit_errors / total_bits

    total_channel_uses = NUM_BLOCKS * (
        NUM_DATA_SYMBOLS + NUM_PILOTS
    )

    goodput = (
        total_bits - bit_errors
    ) / total_channel_uses

    return {
        "BER": float(ber),
        "Total_Bits": int(total_bits),
        "Bit_Errors": bit_errors,
        "Spectral_Efficiency": bits_per_symbol,
        "Goodput": float(goodput)
    }


def main():

    print("AI-DRIVEN ADAPTIVE COMMUNICATION SYSTEM")
    print("=" * 65)

    model = joblib.load(MODEL_FILE)

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    feature_names = metadata["features"]

    print("AI model:", metadata["selected_model"])
    print("Simulation scenarios:", NUM_SCENARIOS)
    print("Target BER:", TARGET_BER)
    print("Pilot symbols:", NUM_PILOTS)
    print("Data symbols:", NUM_DATA_SYMBOLS)

    records = []

    channel_types = [
        "AWGN",
        "Rayleigh",
        "Rician"
    ]

    for scenario in range(NUM_SCENARIOS):

        channel_type = channel_types[
            scenario % len(channel_types)
        ]

        snr_db = rng.uniform(-5, 45)

        noise_power = 10 ** (
            -snr_db / 10
        )

        channel = generate_channel(
            channel_type,
            NUM_BLOCKS
        )

        actual_snr_db = 10 * np.log10(
            max(
                np.mean(np.abs(channel) ** 2),
                1e-30
            ) / noise_power
        )

        (
            estimated_channel,
            estimated_snr_db,
            estimated_noise_power,
            estimation_mse
        ) = estimate_channel(
            channel,
            noise_power
        )

        features = extract_features(
            estimated_channel,
            estimated_snr_db
        )

        model_input = pd.DataFrame(
            [features],
            columns=feature_names
        )

        selected_modulation = str(
            model.predict(model_input)[0]
        )

        confidence = float(
            model.predict_proba(
                model_input
            ).max()
        )

        transmission = transmit_data(
            selected_modulation,
            channel,
            estimated_channel,
            noise_power
        )

        transmitted = (
            selected_modulation != "Outage"
        )

        ber_compliant = (
            transmitted
            and transmission["BER"] <= TARGET_BER
        )

        record = {
            "Scenario_ID": scenario + 1,
            "Channel_Type": channel_type,
            "Nominal_SNR_dB": float(snr_db),
            "Actual_SNR_dB": float(actual_snr_db),
            **features,
            "Estimated_Noise_Power": (
                estimated_noise_power
            ),
            "Channel_Estimation_MSE": (
                estimation_mse
            ),
            "Selected_Modulation": (
                selected_modulation
            ),
            "Prediction_Confidence": confidence,
            "Transmission_Active": transmitted,
            "BER_Compliant": ber_compliant,
            **transmission
        }

        records.append(record)

        if (scenario + 1) % 50 == 0:

            print(
                f"Completed scenarios: "
                f"{scenario + 1}/{NUM_SCENARIOS}"
            )

    results = pd.DataFrame(records)

    results.to_csv(
        RESULTS_DIR
        / "adaptive_system_results.csv",
        index=False
    )

    active = results[
        results["Transmission_Active"]
    ]

    total_bits = int(
        results["Total_Bits"].sum()
    )

    total_errors = int(
        results["Bit_Errors"].sum()
    )

    overall_ber = (
        total_errors / total_bits
        if total_bits > 0
        else None
    )

    compliance_rate = (
        float(active["BER_Compliant"].mean())
        if not active.empty
        else None
    )

    print("\nADAPTIVE SYSTEM PERFORMANCE")
    print("=" * 65)

    print("Total scenarios:", len(results))
    print("Active transmissions:", len(active))

    print(
        "Outage scenarios:",
        len(results) - len(active)
    )

    print("Total transmitted bits:", total_bits)
    print("Total bit errors:", total_errors)

    if overall_ber is not None:

        print(
            f"Overall BER: {overall_ber:.8f}"
        )

    if compliance_rate is not None:

        print(
            f"BER compliance rate: "
            f"{compliance_rate * 100:.2f}%"
        )

    print(
        f"Average spectral efficiency: "
        f"{results['Spectral_Efficiency'].mean():.6f}"
        f" bits/symbol"
    )

    print(
        f"Average goodput: "
        f"{results['Goodput'].mean():.6f}"
        f" correct bits/channel use"
    )

    print("\nMODULATION DISTRIBUTION")
    print("=" * 65)

    distribution = (
        results["Selected_Modulation"]
        .value_counts()
        .reindex(
            list(MODULATIONS),
            fill_value=0
        )
    )

    print(distribution.to_string())

    # Channel-wise performance

    channel_summary = []

    for channel_type, group in results.groupby(
        "Channel_Type"
    ):

        active_group = group[
            group["Transmission_Active"]
        ]

        bits = group["Total_Bits"].sum()
        errors = group["Bit_Errors"].sum()

        channel_summary.append({
            "Channel_Type": channel_type,
            "Scenarios": len(group),
            "Active_Transmissions": len(active_group),
            "Outages": len(group) - len(active_group),
            "Overall_BER": (
                errors / bits
                if bits > 0
                else np.nan
            ),
            "BER_Compliance_Rate": (
                active_group["BER_Compliant"].mean()
                if not active_group.empty
                else np.nan
            ),
            "Mean_Spectral_Efficiency": (
                group["Spectral_Efficiency"].mean()
            ),
            "Mean_Goodput": (
                group["Goodput"].mean()
            ),
            "Mean_Channel_Estimation_MSE": (
                group["Channel_Estimation_MSE"].mean()
            )
        })

    summary_df = pd.DataFrame(
        channel_summary
    )

    summary_df.to_csv(
        RESULTS_DIR
        / "adaptive_channel_comparison.csv",
        index=False
    )

    print("\nCHANNEL PERFORMANCE COMPARISON")
    print("=" * 65)
    print(summary_df.round(6).to_string(index=False))

    # Graph 1: Adaptive modulation selection

    plt.figure(figsize=(11, 6))

    for modulation, efficiency in MODULATIONS.items():

        subset = results[
            results["Selected_Modulation"]
            == modulation
        ]

        plt.scatter(
            subset["Estimated_SNR_dB"],
            subset["Spectral_Efficiency"],
            label=modulation,
            alpha=0.65,
            s=20
        )

    plt.xlabel("Estimated SNR (dB)")
    plt.ylabel("Selected modulation")

    plt.yticks(
        [0, 1, 2, 4],
        ["Outage", "BPSK", "QPSK", "16QAM"]
    )

    plt.title("AI-Driven Adaptive Modulation Selection")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "adaptive_modulation_selection.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Graph 2: BER performance

    plt.figure(figsize=(11, 6))

    for channel_type in channel_types:

        subset = active[
            active["Channel_Type"] == channel_type
        ]

        # Zero observed errors are displayed at
        # half the reciprocal of the transmitted
        # bit count for logarithmic visualization.

        plot_ber = np.maximum(
            subset["BER"],
            0.5 / subset["Total_Bits"]
        )

        plt.scatter(
            subset["Estimated_SNR_dB"],
            plot_ber,
            label=channel_type,
            alpha=0.65,
            s=20
        )

    plt.axhline(
        TARGET_BER,
        linestyle="--",
        label="Target BER"
    )

    plt.yscale("log")
    plt.xlabel("Estimated SNR (dB)")
    plt.ylabel("BER")
    plt.title("Adaptive Communication BER Performance")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "adaptive_ber_performance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Graph 3: Channel estimation performance

    plt.figure(figsize=(10, 6))

    for channel_type in channel_types:

        subset = results[
            results["Channel_Type"] == channel_type
        ]

        plt.scatter(
            subset["Actual_SNR_dB"],
            subset["Channel_Estimation_MSE"],
            label=channel_type,
            alpha=0.65,
            s=20
        )

    plt.yscale("log")
    plt.xlabel("Actual SNR (dB)")
    plt.ylabel("Channel Estimation MSE")
    plt.title("Intelligent Channel Estimation Performance")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "adaptive_channel_estimation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Graph 4: Modulation distribution

    plt.figure(figsize=(8, 5))

    plt.bar(
        distribution.index,
        distribution.values
    )

    plt.xlabel("Selected Modulation")
    plt.ylabel("Number of Scenarios")
    plt.title("AI Modulation Selection Distribution")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "adaptive_modulation_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Graph 5: Goodput comparison

    plt.figure(figsize=(8, 5))

    plt.bar(
        summary_df["Channel_Type"],
        summary_df["Mean_Goodput"]
    )

    plt.xlabel("Channel Type")
    plt.ylabel("Correct Bits per Channel Use")
    plt.title("Adaptive Communication Goodput")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "adaptive_goodput_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Graph 6: Spectral efficiency comparison

    plt.figure(figsize=(8, 5))

    plt.bar(
        summary_df["Channel_Type"],
        summary_df["Mean_Spectral_Efficiency"]
    )

    plt.xlabel("Channel Type")
    plt.ylabel("Nominal Bits per Symbol")
    plt.title("Adaptive Spectral Efficiency")
    plt.ylim(0, 4.5)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "adaptive_spectral_efficiency.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    metrics = {
        "Model": metadata["selected_model"],
        "Total_Scenarios": len(results),
        "Active_Transmissions": len(active),
        "Outage_Scenarios": len(results) - len(active),
        "Total_Transmitted_Bits": total_bits,
        "Total_Bit_Errors": total_errors,
        "Overall_BER": overall_ber,
        "Target_BER": TARGET_BER,
        "BER_Compliance_Rate": compliance_rate,
        "Mean_Spectral_Efficiency": float(
            results["Spectral_Efficiency"].mean()
        ),
        "Mean_Goodput": float(
            results["Goodput"].mean()
        ),
        "Mean_Channel_Estimation_MSE": float(
            results["Channel_Estimation_MSE"].mean()
        ),
        "Channel_Types": channel_types,
        "Modulation_Distribution": {
            str(key): int(value)
            for key, value in distribution.items()
        },
        "Limitations": [
            "Simulation-based implementation.",
            "No physical hardware transmission.",
            "Channel estimation uses pilot-based least squares.",
            "AI optimizes modulation selection, not channel estimation.",
            "AWGN and Rician channels are additional generalization tests.",
            "Rician K-factor is assumed to be 5 dB.",
            "500 scenarios and SNR range of -5 to 45 dB are simulation design choices.",
            "Modulation selection occurs once per scenario.",
            "Prediction probabilities are not calibrated.",
            "Goodput includes pilot overhead but excludes protocol and feedback overhead.",
            "BER compliance is evaluated after transmission.",
            "No guarantee of target BER for every scenario.",
            "External DeepMIMO test results are not used for model tuning."
        ]
    }

    with open(
        RESULTS_DIR / "adaptive_system_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    report = (
        "AI-DRIVEN ADAPTIVE COMMUNICATION SYSTEM\n"
        + "=" * 65
        + "\n\nSYSTEM PERFORMANCE\n"
        + json.dumps(metrics, indent=4)
        + "\n\nCHANNEL PERFORMANCE COMPARISON\n"
        + summary_df.to_string(index=False)
    )

    (
        RESULTS_DIR / "adaptive_system_report.txt"
    ).write_text(
        report,
        encoding="utf-8"
    )

    print("\nSYSTEM INTEGRATION COMPLETED")
    print("=" * 65)

    print("\nGenerated results:")
    print("adaptive_system_results.csv")
    print("adaptive_channel_comparison.csv")
    print("adaptive_system_metrics.json")
    print("adaptive_system_report.txt")

    print("\nGenerated graphs:")
    print("adaptive_modulation_selection.png")
    print("adaptive_ber_performance.png")
    print("adaptive_channel_estimation.png")
    print("adaptive_modulation_distribution.png")
    print("adaptive_goodput_comparison.png")
    print("adaptive_spectral_efficiency.png")

    print(
        "\nAI-driven adaptive communication "
        "system integration completed successfully."
    )


if __name__ == "__main__":
    main()