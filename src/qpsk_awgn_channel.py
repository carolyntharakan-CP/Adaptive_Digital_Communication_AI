
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Locate project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load QPSK symbols
qpsk_symbols = np.load(
    project_folder / "data" / "qpsk_symbols.npy"
)

# 3. Define SNR
snr_db = 10

# 4. Calculate signal power
signal_power = np.mean(np.abs(qpsk_symbols) ** 2)

# 5. Calculate noise power
snr_linear = 10 ** (snr_db / 10)
noise_power = signal_power / snr_linear

# 6. Generate complex Gaussian noise
np.random.seed(42)

noise = np.sqrt(noise_power / 2) * (
    np.random.randn(len(qpsk_symbols))
    + 1j * np.random.randn(len(qpsk_symbols))
)

# 7. Add noise to QPSK symbols
received_signal = qpsk_symbols + noise

# 8. Display results
print("QPSK AWGN CHANNEL SIMULATION")
print("-----------------------------")

print("Transmitted QPSK symbols:", len(qpsk_symbols))
print("Selected SNR:", snr_db, "dB")
print("Signal power:", signal_power)
print("Noise power:", noise_power)

print("\nFirst 10 transmitted symbols:")
print(qpsk_symbols[:10])

print("\nFirst 10 received symbols:")
print(received_signal[:10])

# 9. Save received symbols
np.save(
    project_folder / "data" / "received_qpsk_awgn.npy",
    received_signal
)

# 10. Plot received constellation
plt.figure(figsize=(7, 7))

plt.scatter(
    np.real(received_signal),
    np.imag(received_signal),
    label="Received symbols",
    alpha=0.7
)

plt.title("QPSK Constellation Through AWGN Channel")
plt.xlabel("In-phase (I)")
plt.ylabel("Quadrature (Q)")
plt.axhline(0, color="black")
plt.axvline(0, color="black")
plt.grid(True)
plt.axis("equal")
plt.legend()

plt.savefig(
    project_folder / "graphs" / "qpsk_awgn_constellation.png"
)

plt.show()

print("\nQPSK AWGN simulation completed successfully!")
