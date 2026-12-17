
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Simulation settings
NUMBER_OF_BITS = 200000
snr_values = np.arange(0, 15, 2)

np.random.seed(42)

# 3. Generate binary data
bits = np.random.randint(0, 2, NUMBER_OF_BITS)

# 4. Store BER results
ber_bpsk = []
ber_qpsk = []
ber_16qam = []

# 5. BPSK modulation
bpsk_symbols = 2 * bits - 1

# 6. QPSK modulation
qpsk_pairs = bits.reshape(-1, 2)

I = 1 - 2 * qpsk_pairs[:, 1]
Q = 1 - 2 * qpsk_pairs[:, 0]

qpsk_symbols = (I + 1j * Q) / np.sqrt(2)

# 7. 16-QAM modulation
qam_groups = bits.reshape(-1, 4)

levels = np.array([-3, -1, 3, 1])

I_index = qam_groups[:, 0] * 2 + qam_groups[:, 1]
Q_index = qam_groups[:, 2] * 2 + qam_groups[:, 3]

I_qam = levels[I_index]
Q_qam = levels[Q_index]

qam_symbols = (I_qam + 1j * Q_qam) / np.sqrt(10)

# 8. Test different Eb/N0 values
for ebn0_db in snr_values:

    ebn0_linear = 10 ** (ebn0_db / 10)

    # Noise spectral density for unit average symbol energy
    N0_bpsk = 1 / ebn0_linear
    N0_qpsk = 1 / (2 * ebn0_linear)
    N0_qam = 1 / (4 * ebn0_linear)

    # ---------------- BPSK ----------------

    noise_bpsk = np.sqrt(N0_bpsk / 2) * np.random.randn(
        len(bpsk_symbols)
    )

    received_bpsk = bpsk_symbols + noise_bpsk

    detected_bpsk = (received_bpsk >= 0).astype(int)

    errors_bpsk = np.sum(bits != detected_bpsk)

    ber_bpsk.append(errors_bpsk / NUMBER_OF_BITS)

    # ---------------- QPSK ----------------

    noise_qpsk = np.sqrt(N0_qpsk / 2) * (
        np.random.randn(len(qpsk_symbols))
        + 1j * np.random.randn(len(qpsk_symbols))
    )

    received_qpsk = qpsk_symbols + noise_qpsk

    detected_first = (np.imag(received_qpsk) < 0).astype(int)
    detected_second = (np.real(received_qpsk) < 0).astype(int)

    detected_qpsk = np.column_stack(
        (detected_first, detected_second)
    ).flatten()

    errors_qpsk = np.sum(bits != detected_qpsk)

    ber_qpsk.append(errors_qpsk / NUMBER_OF_BITS)

    # ---------------- 16-QAM ----------------

    noise_qam = np.sqrt(N0_qam / 2) * (
        np.random.randn(len(qam_symbols))
        + 1j * np.random.randn(len(qam_symbols))
    )

    received_qam = qam_symbols + noise_qam

    received_I = np.real(received_qam) * np.sqrt(10)
    received_Q = np.imag(received_qam) * np.sqrt(10)

    I_detected = np.argmin(
        np.abs(received_I[:, None] - levels[None, :]),
        axis=1
    )

    Q_detected = np.argmin(
        np.abs(received_Q[:, None] - levels[None, :]),
        axis=1
    )

    I_bits = np.column_stack(
        (I_detected // 2, I_detected % 2)
    )

    Q_bits = np.column_stack(
        (Q_detected // 2, Q_detected % 2)
    )

    detected_qam = np.column_stack(
        (I_bits, Q_bits)
    ).flatten()

    errors_qam = np.sum(bits != detected_qam)

    ber_16qam.append(errors_qam / NUMBER_OF_BITS)

    print(
        f"Eb/N0: {ebn0_db:2d} dB | "
        f"BPSK BER: {ber_bpsk[-1]:.6f} | "
        f"QPSK BER: {ber_qpsk[-1]:.6f} | "
        f"16-QAM BER: {ber_16qam[-1]:.6f}"
    )

# 9. Save BER results
results = np.column_stack(
    (snr_values, ber_bpsk, ber_qpsk, ber_16qam)
)

np.savetxt(
    project_folder / "results" / "ber_comparison.csv",
    results,
    delimiter=",",
    header="EbN0_dB,BPSK_BER,QPSK_BER,16QAM_BER",
    comments=""
)

# 10. Plot BER comparison
plt.figure(figsize=(9, 6))

for values, label, marker in [
    (ber_bpsk, "BPSK", "o"),
    (ber_qpsk, "QPSK", "s"),
    (ber_16qam, "16-QAM", "^")
]:
    values = np.array(values)
    valid = values > 0

    plt.semilogy(
        snr_values[valid],
        values[valid],
        marker=marker,
        label=label
    )

plt.title("BER Performance Comparison")
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("Bit Error Rate (BER)")
plt.grid(True, which="both")
plt.legend()

plt.savefig(
    project_folder / "graphs" / "ber_comparison.png"
)

plt.show()

print("\nBER comparison completed successfully!")
print("Results saved in results/ber_comparison.csv")
print("Graph saved in graphs/ber_comparison.png")
