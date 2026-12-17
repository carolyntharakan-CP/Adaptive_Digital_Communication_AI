import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/deepmimo/channel_coefficients.npy"
OUTPUT_FILE = ROOT / "data/deepmimo/labeled_dataset.csv"

rng = np.random.default_rng(42)

NUM_SCENARIOS = 3000
NUM_BLOCKS = 512
NUM_DATA_SYMBOLS = 32
NUM_PILOTS = 4
TARGET_BER = 0.01

# Assumed transmit SNR before propagation loss.
# Swept for simulation, not measured transmitter power.
TX_SNR_RANGE = (100, 190)

channels = np.load(INPUT_FILE, mmap_mode="r")
channels = channels.reshape(len(channels), -1)

valid = np.isfinite(channels).all(axis=1)
valid &= np.any(np.abs(channels) > 0, axis=1)

valid_ids = np.flatnonzero(valid)

if len(valid_ids) == 0:
    raise ValueError("No valid DeepMIMO channels found.")

MODULATIONS = {
    "BPSK": 1,
    "QPSK": 2,
    "16QAM": 4
}

LEVELS = np.array([-3, -1, 3, 1]) / np.sqrt(10)


def complex_noise(shape, variance):
    return np.sqrt(variance / 2) * (
        rng.standard_normal(shape)
        + 1j * rng.standard_normal(shape)
    )


def modulate(bits, modulation):

    if modulation == "BPSK":
        return 2 * bits[..., 0] - 1

    if modulation == "QPSK":
        i = 1 - 2 * bits[..., 1]
        q = 1 - 2 * bits[..., 0]

        return (i + 1j * q) / np.sqrt(2)

    if modulation == "16QAM":
        i_index = 2 * bits[..., 0] + bits[..., 1]
        q_index = 2 * bits[..., 2] + bits[..., 3]

        return LEVELS[i_index] + 1j * LEVELS[q_index]

    raise ValueError("Unsupported modulation")


def demodulate(symbols, modulation):

    if modulation == "BPSK":
        return (symbols.real >= 0).astype(int)[..., None]

    if modulation == "QPSK":
        return np.stack(
            [
                (symbols.imag < 0).astype(int),
                (symbols.real < 0).astype(int)
            ],
            axis=-1
        )

    if modulation == "16QAM":
        i_index = np.argmin(
            np.abs(symbols.real[..., None] - LEVELS),
            axis=-1
        )

        q_index = np.argmin(
            np.abs(symbols.imag[..., None] - LEVELS),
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
        )

    raise ValueError("Unsupported modulation")


def calculate_ber(h, h_est, noise_variance, modulation):

    bits_per_symbol = MODULATIONS[modulation]

    bits = rng.integers(
        0,
        2,
        size=(
            NUM_BLOCKS,
            NUM_DATA_SYMBOLS,
            bits_per_symbol
        )
    )

    transmitted = modulate(bits, modulation)

    noise = complex_noise(
        transmitted.shape,
        noise_variance
    )

    received = h[:, None] * transmitted + noise

    equalized = (
        received * np.conj(h_est[:, None])
        / (
            np.abs(h_est[:, None]) ** 2
            + 1e-30
        )
    )

    recovered = demodulate(
        equalized,
        modulation
    )

    return float(np.mean(bits != recovered))


def select_modulation(ber_results):

    for modulation in ["16QAM", "QPSK", "BPSK"]:

        if ber_results[modulation] <= TARGET_BER:
            return modulation

    return "Outage"


records = []

print("GENERATING DEEPMIMO LABELED DATASET")
print("=" * 60)
print("Available valid users:", len(valid_ids))
print("Total scenarios:", NUM_SCENARIOS)

# Keep separate user groups for future validation.
shuffled_ids = rng.permutation(valid_ids)

split_index = int(0.8 * len(shuffled_ids))

development_ids = shuffled_ids[:split_index]
validation_ids = shuffled_ids[split_index:]

for scenario in range(NUM_SCENARIOS):

    split = (
        "Development"
        if scenario < int(0.8 * NUM_SCENARIOS)
        else "External_Test"
    )

    user_pool = (
        development_ids
        if split == "Development"
        else validation_ids
    )

    selected_ids = rng.choice(
        user_pool,
        size=NUM_BLOCKS,
        replace=True
    )

    # SISO approximation: use one antenna coefficient
    # per independently sampled receiver location.
    h = channels[selected_ids, 0].astype(np.complex128)

    tx_snr_db = rng.uniform(*TX_SNR_RANGE)

    noise_variance = 10 ** (-tx_snr_db / 10)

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

    h_est = np.mean(received_pilots, axis=1)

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

    best_modulation = select_modulation(ber_results)

    spectral_efficiency = MODULATIONS.get(
        best_modulation,
        0
    )

    records.append({
        "Scenario_ID": scenario + 1,
        "Tx_SNR_dB": tx_snr_db,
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
        "Data_Source": "DeepMIMO",
        "Split": split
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

df.to_csv(OUTPUT_FILE, index=False)

print("\nDATASET GENERATION COMPLETED")
print("=" * 60)

print("Total scenarios:", len(df))

print("\nModulation distribution:")
print(df["Best_Modulation"].value_counts())

print("\nDistribution by dataset split:")
print(pd.crosstab(df["Split"], df["Best_Modulation"]))

print("\nMissing values:", df.isnull().sum().sum())

print("\nFirst five samples:")
print(df.head())

print("\nDataset saved successfully:")
print(OUTPUT_FILE)

# BER values, actual SNR and estimation MSE are diagnostic
# fields and must not be used as AI prediction features.
# The existing Rayleigh dataset must be regenerated using
# matching pilot, SNR and modulation configurations before
# combining the two datasets.
# Zero-channel users are excluded in this initial experiment;
# complete coverage evaluation must account for them later.