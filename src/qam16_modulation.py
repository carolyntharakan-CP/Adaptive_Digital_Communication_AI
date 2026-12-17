
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Locate project folders
project_folder = Path(__file__).resolve().parent.parent

# 2. Load binary data
transmitted_bits = np.load(
    project_folder / "data" / "transmitted_bits.npy"
)

# 3. Group bits into groups of four
bit_groups = transmitted_bits.reshape(-1, 4)

# 4. Gray-coded 4-PAM mapping
levels = np.array([-3, -1, 3, 1])

# First two bits determine I
I_index = bit_groups[:, 0] * 2 + bit_groups[:, 1]
I = levels[I_index]

# Last two bits determine Q
Q_index = bit_groups[:, 2] * 2 + bit_groups[:, 3]
Q = levels[Q_index]

# 5. Generate normalized 16-QAM symbols
qam16_symbols = (I + 1j * Q) / np.sqrt(10)

# 6. Display results
print("16-QAM MODULATION")
print("-----------------------------")

print("Total transmitted bits:", len(transmitted_bits))
print("Total 16-QAM symbols:", len(qam16_symbols))

print("\nFirst 10 bit groups:")
print(bit_groups[:10])

print("\nFirst 10 16-QAM symbols:")
print(qam16_symbols[:10])

# 7. Save modulated symbols
np.save(
    project_folder / "data" / "qam16_symbols.npy",
    qam16_symbols
)

# 8. Plot constellation diagram
plt.figure(figsize=(7, 7))

plt.scatter(
    np.real(qam16_symbols),
    np.imag(qam16_symbols),
    marker="o"
)

plt.axhline(0, color="black", linewidth=0.8)
plt.axvline(0, color="black", linewidth=0.8)

plt.title("16-QAM Constellation Diagram")
plt.xlabel("In-phase (I)")
plt.ylabel("Quadrature (Q)")
plt.grid(True)
plt.axis("equal")

plt.savefig(
    project_folder / "graphs" / "qam16_constellation.png"
)

plt.show()

print("\n16-QAM modulation completed successfully!")
print("Data saved in data/qam16_symbols.npy")
print("Graph saved in graphs/qam16_constellation.png")
