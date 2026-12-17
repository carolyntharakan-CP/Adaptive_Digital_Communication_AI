
import numpy as np
from pathlib import Path

# 1. Locate project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load original transmitted bits
transmitted_bits = np.load(
    project_folder / "data" / "transmitted_bits.npy"
)

# 3. Load received BPSK signal
received_signal = np.load(
    project_folder / "data" / "received_bpsk_awgn.npy"
)

# 4. Perform BPSK demodulation
received_bits = (received_signal >= 0).astype(int)

# 5. Compare transmitted and received bits
errors = np.sum(transmitted_bits != received_bits)

# 6. Calculate Bit Error Rate
total_bits = len(transmitted_bits)
ber = errors / total_bits

# 7. Display results
print("BPSK DEMODULATION")
print("-----------------------------")

print("Total transmitted bits:", total_bits)

print("\nFirst 20 transmitted bits:")
print(transmitted_bits[:20])

print("\nFirst 20 received bits:")
print(received_bits[:20])

print("\nNumber of bit errors:", errors)
print("Total bits:", total_bits)

print("\nBit Error Rate (BER):", ber)
print("BER percentage:", ber * 100, "%")

# 8. Save recovered bits
np.save(
    project_folder / "data" / "received_bits_bpsk.npy",
    received_bits
)

print("\nBPSK demodulation completed successfully!")
print("Recovered bits saved successfully!")
