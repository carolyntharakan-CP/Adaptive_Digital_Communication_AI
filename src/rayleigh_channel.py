
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Project folder paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = BASE_DIR / "graphs"

# Load transmitted bits
transmitted_bits = np.load(DATA_DIR / "transmitted_bits.npy")

# BPSK modulation
bpsk_symbols = 2 * transmitted_bits - 1

# Set random seed for reproducible results
np.random.seed(42)

# Define Eb/N0
ebn0_db = 10
ebn0_linear = 10 ** (ebn0_db / 10)

# Calculate noise power
N0 = 1 / ebn0_linear

# Generate Rayleigh fading channel coefficients
h = (
    np.random.randn(len(bpsk_symbols))
    + 1j * np.random.randn(len(bpsk_symbols))
) / np.sqrt(2)

# Generate complex AWGN
noise = np.sqrt(N0 / 2) * (
    np.random.randn(len(bpsk_symbols))
    + 1j * np.random.randn(len(bpsk_symbols))
)

# Transmit signal through Rayleigh fading channel
received_signal = h * bpsk_symbols + noise

# Ideal channel equalization
equalized_signal = received_signal / h

# BPSK demodulation
received_bits = (equalized_signal.real >= 0).astype(int)

# Calculate BER
errors = np.sum(transmitted_bits != received_bits)
ber = errors / len(transmitted_bits)

# Save results
np.save(DATA_DIR / "rayleigh_received.npy", received_signal)
np.save(DATA_DIR / "rayleigh_channel_coefficients.npy", h)
np.save(DATA_DIR / "received_bits_rayleigh.npy", received_bits)

with open(RESULTS_DIR / "rayleigh_ber.txt", "w") as file:
    file.write(f"Eb/N0: {ebn0_db} dB\n")
    file.write(f"Total bits: {len(transmitted_bits)}\n")
    file.write(f"Bit errors: {errors}\n")
    file.write(f"BER: {ber:.6f}\n")

# Display results
print("RAYLEIGH FADING CHANNEL")
print("-----------------------")
print(f"Eb/N0: {ebn0_db} dB")
print(f"Total transmitted bits: {len(transmitted_bits)}")
print(f"Bit errors: {errors}")
print(f"BER: {ber:.6f}")

# Plot channel magnitude
plt.figure(figsize=(10, 5))
plt.plot(np.abs(h))
plt.title("Rayleigh Fading Channel Magnitude")
plt.xlabel("Symbol Index")
plt.ylabel("Channel Magnitude")
plt.grid(True)

plt.savefig(GRAPHS_DIR / "rayleigh_channel.png")
plt.close()

# Plot equalized received BPSK symbols
plt.figure(figsize=(8, 5))
plt.scatter(
    equalized_signal.real,
    equalized_signal.imag,
    alpha=0.5
)
plt.title("BPSK Symbols After Rayleigh Channel Equalization")
plt.xlabel("In-phase Component")
plt.ylabel("Quadrature Component")
plt.grid(True)

plt.savefig(GRAPHS_DIR / "rayleigh_equalized.png")
plt.close()

print("\nFiles saved successfully!")
print("Graph: graphs/rayleigh_channel.png")
print("Graph: graphs/rayleigh_equalized.png")
print("Results: results/rayleigh_ber.txt")
