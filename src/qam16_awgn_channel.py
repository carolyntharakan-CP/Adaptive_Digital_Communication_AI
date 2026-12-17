
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Locate project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load 16-QAM symbols
qam16_symbols = np.load(
    project_folder / "data" / "qam16_symbols.npy"
)

# 3. Define SNR
snr_db = 10

# 4. Calculate signal power
signal_power = np.mean(np.abs(qam16_symbols) ** 2)

# 5. Calculate noise power
snr_linear = 10 ** (snr_db / 10)
noise_power = signal_power / snr_linear

# 6. Generate complex Gaussian noise
np.random.seed(42)

noise = np.sqrt(noise_power / 2) * (
    np.random.randn(len(qam16_symbols))
    + 1j * np.random.randn(len(qam16_symbols))
)

# 7. Add noise to transmitted symbols
received_signal = qam16_symbols + noise

# 8. Display results
print("16-QAM AWGN CHANNEL SIMULATION")
print("-----------------------------")

print("Transmitted symbols:", len(qam16_symbols))
print("Selected SNR:", snr_db, "dB")
print("Signal power:", signal_power)
print("Noise power:", noise_power)

print("\nFirst 10 transmitted symbols:")
print(qam16_symbols[:10])

print("\nFirst 10 received symbols:")
print(received_signal[:10])

# 9. Save received signal
np.save(
    project_folder / "data" / "received_qam16_awgn.npy",
    received_signal
)

# 10. Plot received constellation
plt.figure(figsize=(7, 7))

plt.scatter(
    np.real(received_signal),
    np.imag(received_signal),
    alpha=0.7,
    label="Received symbols"
)

plt.title("16-QAM Constellation Through AWGN Channel")
plt.xlabel("In-phase (I)")
plt.ylabel("Quadrature (Q)")

plt.axhline(0, color="black")
plt.axvline(0, color="black")

plt.grid(True)
plt.axis("equal")
plt.legend()

plt.savefig(
    project_folder / "graphs" / "qam16_awgn_constellation.png"
)

plt.show()

print("\n16-QAM AWGN simulation completed successfully!")
print("Received signal saved successfully!")
