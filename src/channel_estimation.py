
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# Project folder paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = BASE_DIR / "graphs"

# Reproducible simulation
np.random.seed(42)

# Simulation settings
num_blocks = 1000
block_size = 10
pilot_value = 1.0
ebn0_db = 10

# Convert Eb/N0 from dB to linear scale
ebn0_linear = 10 ** (ebn0_db / 10)

# Calculate noise power for BPSK
N0 = 1 / ebn0_linear

# Generate Rayleigh fading coefficients
# One channel coefficient for each block
h_actual = (
    np.random.randn(num_blocks)
    + 1j * np.random.randn(num_blocks)
) / np.sqrt(2)

# Generate pilot symbols
pilots = np.full(num_blocks, pilot_value, dtype=complex)

# Transmit pilots through the fading channel
pilot_noise = np.sqrt(N0 / 2) * (
    np.random.randn(num_blocks)
    + 1j * np.random.randn(num_blocks)
)

received_pilots = h_actual * pilots + pilot_noise

# Least Squares (LS) channel estimation
h_estimated = received_pilots / pilots

# Calculate channel estimation error
estimation_error = h_actual - h_estimated

mse = np.mean(np.abs(estimation_error) ** 2)

# Calculate channel magnitude error
magnitude_error = np.mean(
    np.abs(np.abs(h_actual) - np.abs(h_estimated))
)

# Save channel data
np.save(DATA_DIR / "actual_channel.npy", h_actual)
np.save(DATA_DIR / "estimated_channel.npy", h_estimated)
np.save(DATA_DIR / "received_pilots.npy", received_pilots)

# Save estimation results
results = pd.DataFrame({
    "Actual_Magnitude": np.abs(h_actual),
    "Estimated_Magnitude": np.abs(h_estimated),
    "Real_Actual": h_actual.real,
    "Imag_Actual": h_actual.imag,
    "Real_Estimated": h_estimated.real,
    "Imag_Estimated": h_estimated.imag
})

results.to_csv(
    RESULTS_DIR / "channel_estimation.csv",
    index=False
)

# Display results
print("PILOT-BASED CHANNEL ESTIMATION")
print("--------------------------------")
print(f"Number of channel blocks: {num_blocks}")
print(f"Pilot symbols per block: {block_size}")
print(f"Eb/N0: {ebn0_db} dB")
print(f"Mean Squared Error (MSE): {mse:.6f}")
print(f"Mean Magnitude Error: {magnitude_error:.6f}")

# Plot actual and estimated channel magnitudes
plt.figure(figsize=(11, 5))

plt.plot(
    np.abs(h_actual[:100]),
    label="Actual Channel",
    marker="o",
    markersize=3
)

plt.plot(
    np.abs(h_estimated[:100]),
    label="Estimated Channel",
    marker="x",
    markersize=3
)

plt.title("Actual vs Estimated Rayleigh Channel")
plt.xlabel("Channel Block")
plt.ylabel("Channel Magnitude")
plt.legend()
plt.grid(True)

plt.savefig(GRAPHS_DIR / "channel_estimation.png")
plt.close()

# Plot estimation error
plt.figure(figsize=(9, 5))

plt.plot(np.abs(estimation_error[:100]))

plt.title("Channel Estimation Error")
plt.xlabel("Channel Block")
plt.ylabel("Absolute Estimation Error")
plt.grid(True)

plt.savefig(GRAPHS_DIR / "channel_estimation_error.png")
plt.close()

print("\nFiles saved successfully!")
print("Graphs: channel_estimation.png")
print("        channel_estimation_error.png")
print("Results: channel_estimation.csv")
