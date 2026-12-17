
import numpy as np
from pathlib import Path

# 1. Locate project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load original transmitted bits
transmitted_bits = np.load(
    project_folder / "data" / "transmitted_bits.npy"
)

# 3. Load received QPSK symbols
received_symbols = np.load(
    project_folder / "data" / "received_qpsk_awgn.npy"
)

# 4. Extract I and Q components
I_received = np.real(received_symbols)
Q_received = np.imag(received_symbols)

# 5. Perform QPSK demodulation
# Our mapping:
# I = 1 - 2 * second_bit
# Q = 1 - 2 * first_bit

first_bit = (Q_received < 0).astype(int)
second_bit = (I_received < 0).astype(int)

# 6. Reconstruct received bit pairs
received_bit_pairs = np.column_stack(
    (first_bit, second_bit)
)

# 7. Convert pairs into a single bit sequence
received_bits = received_bit_pairs.flatten()

# 8. Calculate bit errors
errors = np.sum(transmitted_bits != received_bits)

total_bits = len(transmitted_bits)

# 9. Calculate BER
ber = errors / total_bits

# 10. Display results
print("QPSK DEMODULATION")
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

# 11. Save recovered bits
np.save(
    project_folder / "data" / "received_bits_qpsk.npy",
    received_bits
)

print("\nQPSK demodulation completed successfully!")
print("Recovered bits saved successfully!")
