
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Project folder paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = BASE_DIR / "graphs"

np.random.seed(42)

# Simulation settings
num_blocks = 10000
block_size = 10
pilot_value = 1.0
data_symbols_per_block = block_size - 1
ebn0_db = 10

# Calculate noise power
ebn0_linear = 10 ** (ebn0_db / 10)
N0 = 1 / ebn0_linear

# Generate random data bits
total_bits = num_blocks * data_symbols_per_block
transmitted_bits = np.random.randint(0, 2, total_bits)

# BPSK modulation
data_symbols = 2 * transmitted_bits - 1

# Arrange data into blocks
data_blocks = data_symbols.reshape(
    num_blocks, data_symbols_per_block
)

# Generate Rayleigh fading coefficients
# Each block has one constant channel coefficient
h_actual = (
    np.random.randn(num_blocks)
    + 1j * np.random.randn(num_blocks)
) / np.sqrt(2)

# Generate pilot symbols
pilots = np.full(
    (num_blocks, 1),
    pilot_value,
    dtype=complex
)

# Generate noise for pilot symbols
pilot_noise = np.sqrt(N0 / 2) * (
    np.random.randn(num_blocks, 1)
    + 1j * np.random.randn(num_blocks, 1)
)

# Transmit pilots through the channel
received_pilots = (
    h_actual.reshape(-1, 1) * pilots
    + pilot_noise
)

# Estimate the channel using LS method
h_estimated = (
    received_pilots / pilots
).flatten()

# Transmit data through the same block fading channel
data_noise = np.sqrt(N0 / 2) * (
    np.random.randn(num_blocks, data_symbols_per_block)
    + 1j * np.random.randn(num_blocks, data_symbols_per_block)
)

received_data = (
    h_actual.reshape(-1, 1) * data_blocks
    + data_noise
)

# Equalization using perfect channel knowledge
perfect_equalized = (
    received_data / h_actual.reshape(-1, 1)
)

# Equalization using estimated channel knowledge
estimated_equalized = (
    received_data / h_estimated.reshape(-1, 1)
)

# BPSK demodulation
perfect_received_bits = (
    perfect_equalized.real >= 0
).astype(int)

estimated_received_bits = (
    estimated_equalized.real >= 0
).astype(int)

# Calculate BER for perfect channel knowledge
perfect_errors = np.sum(
    transmitted_bits != perfect_received_bits.flatten()
)

perfect_ber = perfect_errors / total_bits

# Calculate BER for estimated channel knowledge
estimated_errors = np.sum(
    transmitted_bits != estimated_received_bits.flatten()
)

estimated_ber = estimated_errors / total_bits

# Calculate channel estimation MSE
mse = np.mean(np.abs(h_actual - h_estimated) ** 2)

# Save results
np.save(
    DATA_DIR / "perfect_equalized.npy",
    perfect_equalized
)

np.save(
    DATA_DIR / "estimated_equalized.npy",
    estimated_equalized
)

np.save(
    DATA_DIR / "perfect_received_bits.npy",
    perfect_received_bits
)

np.save(
    DATA_DIR / "estimated_received_bits.npy",
    estimated_received_bits
)

with open(
    RESULTS_DIR / "channel_equalization.txt", "w"
) as file:
    file.write(f"Eb/N0: {ebn0_db} dB\n")
    file.write(f"Total data bits: {total_bits}\n")
    file.write(f"Perfect CSI BER: {perfect_ber:.6f}\n")
    file.write(f"Estimated CSI BER: {estimated_ber:.6f}\n")
    file.write(f"Channel estimation MSE: {mse:.6f}\n")

# Display results
print("CHANNEL EQUALIZATION COMPARISON")
print("--------------------------------")
print(f"Eb/N0: {ebn0_db} dB")
print(f"Number of channel blocks: {num_blocks}")
print(f"Symbols per block: {block_size}")
print(f"Pilot symbols per block: 1")
print(f"Data symbols per block: {data_symbols_per_block}")
print(f"Total transmitted data bits: {total_bits}")
print()
print("PERFORMANCE RESULTS")
print(f"Perfect CSI bit errors: {perfect_errors}")
print(f"Perfect CSI BER: {perfect_ber:.6f}")
print()
print(f"Estimated CSI bit errors: {estimated_errors}")
print(f"Estimated CSI BER: {estimated_ber:.6f}")
print()
print(f"Channel estimation MSE: {mse:.6f}")

# Plot BER comparison
plt.figure(figsize=(8, 5))

plt.bar(
    ["Perfect CSI", "Estimated CSI"],
    [perfect_ber, estimated_ber]
)

plt.title("BER Comparison: Perfect vs Estimated CSI")
plt.ylabel("Bit Error Rate")
plt.grid(axis="y")

plt.savefig(
    GRAPHS_DIR / "channel_equalization_ber.png"
)
plt.close()

# Plot actual and estimated channel magnitudes
plt.figure(figsize=(10, 5))

plt.plot(
    np.abs(h_actual[:100]),
    label="Actual Channel"
)

plt.plot(
    np.abs(h_estimated[:100]),
    label="Estimated Channel"
)

plt.title("Actual vs Estimated Channel Magnitude")
plt.xlabel("Channel Block")
plt.ylabel("Magnitude")
plt.legend()
plt.grid(True)

plt.savefig(
    GRAPHS_DIR / "channel_equalization_estimation.png"
)
plt.close()

print("\nFiles saved successfully!")
print("Graphs saved in graphs/")
print("Results saved in results/channel_equalization.txt")
