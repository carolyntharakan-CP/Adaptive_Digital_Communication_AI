
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load the previously generated binary data
project_folder = Path(__file__).resolve().parent.parent

transmitted_bits = np.load(
    project_folder / "data" / "transmitted_bits.npy"
)

# 2. Perform BPSK modulation
# Bit 0 -> -1
# Bit 1 -> +1

bpsk_symbols = 2 * transmitted_bits - 1

# 3. Display the results
print("BPSK MODULATION")
print("-----------------------------")

print("First 20 transmitted bits:")
print(transmitted_bits[:20])

print("\nFirst 20 BPSK symbols:")
print(bpsk_symbols[:20])

# 4. Save the modulated symbols
np.save(
    project_folder / "data" / "bpsk_symbols.npy",
    bpsk_symbols
)

# 5. Plot the BPSK signal
plt.figure(figsize=(10, 4))

plt.stem(
    range(20),
    bpsk_symbols[:20]
)

plt.title("BPSK Modulated Signal")
plt.xlabel("Bit Index")
plt.ylabel("Signal Amplitude")
plt.yticks([-1, 1], ["-1 (Bit 0)", "+1 (Bit 1)"])
plt.grid(True)

# 6. Save the graph
plt.savefig(
    project_folder / "graphs" / "bpsk_signal.png"
)

plt.show()

print("\nBPSK modulation completed successfully!")
print("Modulated data saved in data/bpsk_symbols.npy")
print("Graph saved in graphs/bpsk_signal.png")

