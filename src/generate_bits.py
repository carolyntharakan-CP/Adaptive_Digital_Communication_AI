
import numpy as np
from pathlib import Path

# 1. Set the number of bits to transmit
NUMBER_OF_BITS = 1000

# 2. Generate random binary data
np.random.seed(42)

transmitted_bits = np.random.randint(
    0, 2, NUMBER_OF_BITS
)

# 3. Display the generated bits
print("DIGITAL COMMUNICATION SYSTEM")
print("-----------------------------")

print("Number of transmitted bits:", len(transmitted_bits))

print("\nFirst 50 transmitted bits:")
print(transmitted_bits[:50])

# 4. Calculate the number of zeros and ones
zeros = np.sum(transmitted_bits == 0)
ones = np.sum(transmitted_bits == 1)

print("\nNumber of zeros:", zeros)
print("Number of ones:", ones)

# 5. Save the generated data
project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"

data_folder.mkdir(exist_ok=True)

np.save(data_folder / "transmitted_bits.npy", transmitted_bits)

print("\nBinary data saved successfully!")
print("File: data/transmitted_bits.npy")
