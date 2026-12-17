import numpy as np
import pandas as pd
from pathlib import Path

from generate_deepmimo_labeled_dataset import (
    calculate_ber,
    complex_noise,
    select_modulation,
    MODULATIONS,
    NUM_BLOCKS,
    NUM_PILOTS,
    TARGET_BER
)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_FILE = ROOT / "data/rayleigh_labeled_dataset.csv"

rng = np.random.default_rng(2026)

NUM_SCENARIOS = 3000
SNR_RANGE = (-5, 45)

records = []

print("GENERATING RAYLEIGH LABELED DATASET")
print("=" * 60)

for scenario in range(NUM_SCENARIOS):

    snr_db = rng.uniform(*SNR_RANGE)

    noise_variance = 10 ** (-snr_db / 10)

    h = (
        rng.standard_normal(NUM_BLOCKS)
        + 1j * rng.standard_normal(NUM_BLOCKS)
    ) / np.sqrt(2)

    pilots = np.ones(
        (NUM_BLOCKS, NUM_PILOTS),
        dtype=complex
    )

    received_pilots = (
        h[:, None] * pilots
        + complex_noise(
            pilots.shape,
            noise_variance
        )
    )

    h_est = np.mean(
        received_pilots,
        axis=1
    )

    residual = received_pilots - h_est[:, None]

    estimated_noise_power = (
        np.sum(np.abs(residual) ** 2)
        / (NUM_BLOCKS * (NUM_PILOTS - 1))
    )

    estimated_signal_power = max(
        np.mean(np.abs(h_est) ** 2)
        - estimated_noise_power / NUM_PILOTS,
        1e-30
    )

    estimated_snr_db = 10 * np.log10(
        estimated_signal_power
        / max(estimated_noise_power, 1e-30)
    )

    actual_snr_db = 10 * np.log10(
        max(np.mean(np.abs(h) ** 2), 1e-30)
        / noise_variance
    )

    ber_results = {
        modulation: calculate_ber(
            h,
            h_est,
            noise_variance,
            modulation
        )
        for modulation in MODULATIONS
    }

    best_modulation = select_modulation(
        ber_results
    )

    spectral_efficiency = MODULATIONS.get(
        best_modulation,
        0
    )

    records.append({
        "Scenario_ID": scenario + 1,
        "Tx_SNR_dB": snr_db,
        "Actual_SNR_dB": actual_snr_db,
        "Estimated_SNR_dB": estimated_snr_db,
        "Estimated_Channel_Gain_Mean": np.mean(
            np.abs(h_est)
        ),
        "Estimated_Channel_Gain_Std": np.std(
            np.abs(h_est)
        ),
        "Estimated_Channel_Power": estimated_signal_power,
        "Estimated_Noise_Power": estimated_noise_power,
        "Channel_Estimation_MSE": np.mean(
            np.abs(h - h_est) ** 2
        ),
        "BPSK_BER": ber_results["BPSK"],
        "QPSK_BER": ber_results["QPSK"],
        "16QAM_BER": ber_results["16QAM"],
        "Target_BER": TARGET_BER,
        "Best_Modulation": best_modulation,
        "Spectral_Efficiency": spectral_efficiency,
        "Data_Source": "Rayleigh",
        "Split": "Development"
    })

    if (scenario + 1) % 100 == 0:
        print(
            f"Completed {scenario + 1}/{NUM_SCENARIOS}"
        )

df = pd.DataFrame(records)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nDATASET GENERATION COMPLETED")
print("=" * 60)

print("Total scenarios:", len(df))

print("\nModulation distribution:")
print(df["Best_Modulation"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset saved:")
print(OUTPUT_FILE)