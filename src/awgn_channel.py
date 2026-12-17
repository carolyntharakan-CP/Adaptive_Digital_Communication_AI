
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Locate project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load BPSK symbols
bpsk_symbols = np.load(
    project_folder / "data" / "bpsk_symbols.npy"
)

# 3. Define SNR values
snr_db = 10

# 4. Calculate signal power
signal_power = np.mean(np.abs(bpsk_symbols) ** 2)

# 5. Calculate noise power
snr_linear = 10 ** (snr_db / 10)
noise_power = signal_power / snr_linear

# 6. Generate Gaussian noise
np.random.seed(42)

noise = np.sqrt(noise_power) * np.random.randn(
    len(bpsk_symbols)
)

# 7. Add noise to transmitted signal
received_signal = bpsk_symbols + noise

# 8. Display results
print("AWGN CHANNEL SIMULATION")
print("-----------------------------")

print("Number of transmitted symbols:", len(bpsk_symbols))
print("Selected SNR:", snr_db, "dB")
print("Signal power:", signal_power)
print("Noise power:", noise_power)

print("\nFirst 10 transmitted symbols:")
print(bpsk_symbols[:10])

print("\nFirst 10 received symbols:")
print(received_signal[:10])

# 9. Save received signal
np.save(
    project_folder / "data" / "received_bpsk_awgn.npy",
    received_signal
)

# 10. Plot transmitted and received signals
plt.figure(figsize=(12, 5))

plt.plot(
    bpsk_symbols[:50],
    marker="o",
    label="Transmitted signal"
)

plt.plot(
    received_signal[:50],
    marker="x",
    label="Received signal with noise"
)

plt.title("BPSK Signal Through AWGN Channel")
plt.xlabel("Symbol Index")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)

plt.savefig(
    project_folder / "graphs" / "awgn_channel.png"
)

plt.show()

print("\nAWGN simulation completed successfully!")
print("Received signal saved successfully!")
