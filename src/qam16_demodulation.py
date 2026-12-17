
import numpy as np
from pathlib import Path

# 1. Locate project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load original transmitted bits
transmitted_bits = np.load(
    project_folder / "data" / "transmitted_bits.npy"
)

# 3. Load received 16-QAM symbols
received_symbols = np.load(
    project_folder / "data" / "received_qam16_awgn.npy"
)

# 4. Define normalized 16-QAM levels
levels = np.array([-3, -1, 3, 1]) / np.sqrt(10)

# 5. Extract I and Q components
I_received = np.real(received_symbols)
Q_received = np.imag(received_symbols)

# 6. Find the nearest constellation level
I_indices = np.argmin(
    np.abs(I_received[:, None] - levels[None, :]),
    axis=1
)

Q_indices = np.argmin(
    np.abs(Q_received[:, None] - levels[None, :]),
    axis=1
)

# 7. Recover the original bit pairs
I_bits = np.column_stack((
    I_indices // 2,
    I_indices % 2
))

Q_bits = np.column_stack((
    Q_indices // 2,
    Q_indices % 2
))

# 8. Reconstruct received bit groups
received_bit_groups = np.column_stack((
    I_bits,
    Q_bits
))

# 9. Convert groups into a single bit sequence
received_bits = received_bit_groups.flatten()

# 10. Calculate bit errors
errors = np.sum(transmitted_bits != received_bits)

total_bits = len(transmitted_bits)

# 11. Calculate BER
ber = errors / total_bits

# 12. Display results
print("16-QAM DEMODULATION")
print("-----------------------------")

print("Total transmitted bits:", total_bits)
print("Total received symbols:", len(received_symbols))

print("\nFirst 20 transmitted bits:")
print(transmitted_bits[:20])

print("\nFirst 20 received bits:")
print(received_bits[:20])

print("\nNumber of bit errors:", errors)
print("Total bits:", total_bits)

print("\nBit Error Rate (BER):", ber)
print("BER percentage:", ber * 100, "%")

# 13. Save recovered bits
np.save(
    project_folder / "data" / "received_bits_qam16.npy",
    received_bits
)

print("\n16-QAM demodulation completed successfully!")
print("Recovered bits saved successfully!")
