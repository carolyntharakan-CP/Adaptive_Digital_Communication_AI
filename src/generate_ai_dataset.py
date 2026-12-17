
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------------------
# 1. PROJECT FOLDER PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = BASE_DIR / "graphs"

rng = np.random.default_rng(42)

# -----------------------------------------
# 2. SIMULATION SETTINGS
# -----------------------------------------

num_scenarios = 120
num_blocks = 1000
block_size = 10

pilot_symbols_per_block = 1
data_symbols_per_block = block_size - 1

target_ber = 0.01

# Each scenario represents a different channel condition
ebn0_values = np.linspace(0, 35, num_scenarios)

# -----------------------------------------
# 3. MODULATION FUNCTIONS
# -----------------------------------------

levels = np.array([-3, -1, 3, 1]) / np.sqrt(10)

def generate_symbols(modulation, num_symbols):

    if modulation == "BPSK":

        bits = rng.integers(0, 2, num_symbols)
        symbols = 2 * bits - 1

    elif modulation == "QPSK":

        bits = rng.integers(0, 2, num_symbols * 2)
        pairs = bits.reshape(-1, 2)

        I = 1 - 2 * pairs[:, 1]
        Q = 1 - 2 * pairs[:, 0]

        symbols = (I + 1j * Q) / np.sqrt(2)

    else:

        bits = rng.integers(0, 2, num_symbols * 4)
        groups = bits.reshape(-1, 4)

        I_index = 2 * groups[:, 0] + groups[:, 1]
        Q_index = 2 * groups[:, 2] + groups[:, 3]

        I = levels[I_index]
        Q = levels[Q_index]

        symbols = I + 1j * Q

    return bits, symbols


# -----------------------------------------
# 4. DEMODULATION FUNCTIONS
# -----------------------------------------

def demodulate(modulation, received_symbols):

    if modulation == "BPSK":

        bits = (received_symbols.real >= 0).astype(int)

    elif modulation == "QPSK":

        first_bit = (received_symbols.imag < 0).astype(int)
        second_bit = (received_symbols.real < 0).astype(int)

        bits = np.column_stack(
            (first_bit, second_bit)
        ).flatten()

    else:

        I_index = np.argmin(
            np.abs(received_symbols.real[:, None] - levels),
            axis=1
        )

        Q_index = np.argmin(
            np.abs(received_symbols.imag[:, None] - levels),
            axis=1
        )

        lookup = np.array([
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1]
        ])

        I_bits = lookup[I_index]
        Q_bits = lookup[Q_index]

        bits = np.column_stack(
            (I_bits, Q_bits)
        ).flatten()

    return bits


# -----------------------------------------
# 5. SIMULATE ONE MODULATION
# -----------------------------------------

def simulate_modulation(modulation, ebn0_db,
                        h_actual, h_estimated):

    bits_per_symbol = {
        "BPSK": 1,
        "QPSK": 2,
        "16QAM": 4
    }

    k = bits_per_symbol[modulation]

    num_symbols = num_blocks * data_symbols_per_block

    # Generate information bits and modulated symbols
    transmitted_bits, symbols = generate_symbols(
        modulation, num_symbols
    )

    # Convert Eb/N0 into linear scale
    ebn0_linear = 10 ** (ebn0_db / 10)

    # For unit average symbol energy:
    # Es = k * Eb
    N0 = 1 / (k * ebn0_linear)

    # Repeat channel coefficients for data symbols
    h_data = np.repeat(h_actual, data_symbols_per_block)
    h_estimated_data = np.repeat(
        h_estimated, data_symbols_per_block
    )

    # Generate complex AWGN
    noise = np.sqrt(N0 / 2) * (
        rng.standard_normal(num_symbols)
        + 1j * rng.standard_normal(num_symbols)
    )

    # Pass signal through Rayleigh fading channel
    received_signal = h_data * symbols + noise

    # Equalize using pilot-based channel estimate
    equalized_signal = (
        received_signal / h_estimated_data
    )

    # Recover information bits
    received_bits = demodulate(
        modulation, equalized_signal
    )

    # Calculate BER
    errors = np.sum(transmitted_bits != received_bits)
    ber = errors / len(transmitted_bits)

    return ber


# -----------------------------------------
# 6. GENERATE AI TRAINING DATASET
# -----------------------------------------

dataset_rows = []

print("GENERATING AI TRAINING DATASET")
print("--------------------------------")

for scenario, ebn0_db in enumerate(ebn0_values):

    # Generate one Rayleigh fading coefficient per block
    h_actual = (
        rng.standard_normal(num_blocks)
        + 1j * rng.standard_normal(num_blocks)
    ) / np.sqrt(2)

    # Pilot transmission uses BPSK pilot energy = 1
    pilot_N0 = 1 / (10 ** (ebn0_db / 10))

    pilot_noise = np.sqrt(pilot_N0 / 2) * (
        rng.standard_normal(num_blocks)
        + 1j * rng.standard_normal(num_blocks)
    )

    # LS channel estimation
    h_estimated = h_actual + pilot_noise

    # Receiver-observable channel features
    estimated_gain_mean = np.mean(np.abs(h_estimated) ** 2)
    estimated_gain_std = np.std(np.abs(h_estimated))

    # Evaluate all three modulation schemes
    bpsk_ber = simulate_modulation(
        "BPSK", ebn0_db, h_actual, h_estimated
    )

    qpsk_ber = simulate_modulation(
        "QPSK", ebn0_db, h_actual, h_estimated
    )

    qam16_ber = simulate_modulation(
        "16QAM", ebn0_db, h_actual, h_estimated
    )

    # Select highest-rate modulation satisfying target BER
    candidates = []

    if bpsk_ber <= target_ber:
        candidates.append(("BPSK", 1))

    if qpsk_ber <= target_ber:
        candidates.append(("QPSK", 2))

    if qam16_ber <= target_ber:
        candidates.append(("16QAM", 4))

    if candidates:
        best_modulation = max(
            candidates, key=lambda item: item[1]
        )[0]

        spectral_efficiency = max(
            item[1] for item in candidates
        )

    else:
        best_modulation = "Outage"
        spectral_efficiency = 0

    # Store one row for each channel scenario
    dataset_rows.append({
        "EbN0_dB": ebn0_db,
        "Estimated_Channel_Gain_Mean": estimated_gain_mean,
        "Estimated_Channel_Gain_Std": estimated_gain_std,
        "BPSK_BER": bpsk_ber,
        "QPSK_BER": qpsk_ber,
        "16QAM_BER": qam16_ber,
        "Target_BER": target_ber,
        "Best_Modulation": best_modulation,
        "Spectral_Efficiency": spectral_efficiency
    })

    if (scenario + 1) % 10 == 0:
        print(
            f"Completed {scenario + 1}/{num_scenarios} scenarios"
        )


# -----------------------------------------
# 7. SAVE DATASET
# -----------------------------------------

df = pd.DataFrame(dataset_rows)

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

dataset_path = DATA_DIR / "ai_training_dataset.csv"

df.to_csv(dataset_path, index=False)


# -----------------------------------------
# 8. DISPLAY DATASET INFORMATION
# -----------------------------------------

print("\nDATASET GENERATION COMPLETED")
print("--------------------------------")
print(f"Total scenarios: {len(df)}")
print(f"Target BER: {target_ber}")

print("\nModulation label distribution:")
print(df["Best_Modulation"].value_counts())

print("\nFirst five dataset rows:")
print(df.head())

# -----------------------------------------
# 9. PLOT BER PERFORMANCE
# -----------------------------------------

plt.figure(figsize=(10, 6))

for column, label in [
    ("BPSK_BER", "BPSK"),
    ("QPSK_BER", "QPSK"),
    ("16QAM_BER", "16-QAM")
]:

    valid = df[column] > 0

    plt.scatter(
        df.loc[valid, "EbN0_dB"],
        df.loc[valid, column],
        label=label,
        alpha=0.7
    )

plt.axhline(
    target_ber,
    linestyle="--",
    label="Target BER (1%)"
)

plt.yscale("log")
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("Bit Error Rate")
plt.title("BER Performance for AI Dataset")
plt.legend()
plt.grid(True)

plt.savefig(
    GRAPHS_DIR / "ai_dataset_ber.png"
)

plt.close()

# -----------------------------------------
# 10. PLOT MODULATION LABEL DISTRIBUTION
# -----------------------------------------

plt.figure(figsize=(8, 5))

df["Best_Modulation"].value_counts().plot(
    kind="bar"
)

plt.title("AI Training Dataset Label Distribution")
plt.xlabel("Selected Modulation")
plt.ylabel("Number of Scenarios")
plt.xticks(rotation=0)
plt.grid(axis="y")

plt.savefig(
    GRAPHS_DIR / "modulation_label_distribution.png"
)

plt.close()

print("\nFiles saved successfully!")
print("Dataset: data/ai_training_dataset.csv")
print("Graphs: graphs/ai_dataset_ber.png")
print("        graphs/modulation_label_distribution.png")
