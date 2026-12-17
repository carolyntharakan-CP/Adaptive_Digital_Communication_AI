
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Locate project folders
project_folder = Path(__file__).resolve().parent.parent

# 2. Load transmitted binary data
transmitted_bits = np.load(
    project_folder / "data" / "transmitted_bits.npy"
)

# 3. Group bits into pairs
bit_pairs = transmitted_bits.reshape(-1, 2)

# 4. Separate I and Q components
I = 1 - 2 * bit_pairs[:, 1]
Q = 1 - 2 * bit_pairs[:, 0]

# 5. Generate normalized QPSK symbols
qpsk_symbols = (I + 1j * Q) / np.sqrt(2)

# 6. Display results
print("QPSK MODULATION")
print("-----------------------------")

print("Total transmitted bits:", len(transmitted_bits))
print("Total QPSK symbols:", len(qpsk_symbols))

print("\nFirst 10 bit pairs:")
print(bit_pairs[:10])

print("\nFirst 10 QPSK symbols:")
print(qpsk_symbols[:10])

# 7. Save QPSK symbols
np.save(
    project_folder / "data" / "qpsk_symbols.npy",
    qpsk_symbols
)

# 8. Plot QPSK constellation diagram
plt.figure(figsize=(6, 6))

plt.scatter(
    np.real(qpsk_symbols[:1000]),
    np.imag(qpsk_symbols[:1000]),
    marker="o"
)

plt.axhline(0, color="black", linewidth=0.8)
plt.axvline(0, color="black", linewidth=0.8)

plt.title("QPSK Constellation Diagram")
plt.xlabel("In-phase (I)")
plt.ylabel("Quadrature (Q)")
plt.grid(True)
plt.axis("equal")

# 9. Save graph
plt.savefig(
    project_folder / "graphs" / "qpsk_constellation.png"
)

plt.show()

print("\nQPSK modulation completed successfully!")
print("Data saved in data/qpsk_symbols.npy")
print("Graph saved in graphs/qpsk_constellation.png")
