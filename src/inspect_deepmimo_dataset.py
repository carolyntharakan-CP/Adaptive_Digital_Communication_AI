import deepmimo as dm
import numpy as np
from pathlib import Path

SCENARIO = "asu_campus_3p5"

dataset = dm.load(SCENARIO)

print("DEEPMIMO DATASET INSPECTION")
print("=" * 60)

print(dataset)

print("\nAvailable dataset attributes:")

for attribute in dir(dataset):
    if not attribute.startswith("_"):
        print(attribute)

print("\nGenerating channel coefficients...")

dataset.compute_channels()

channels = np.asarray(dataset.channel)

print("\nCHANNEL CHARACTERISTICS")
print("=" * 60)

print("Channel shape:", channels.shape)
print("Data type:", channels.dtype)
print("Total channel coefficients:", channels.size)
print("Mean channel magnitude:", np.mean(np.abs(channels)))
print("Maximum channel magnitude:", np.max(np.abs(channels)))
print("Minimum channel magnitude:", np.min(np.abs(channels)))
print("Average channel power:", np.mean(np.abs(channels) ** 2))
print("Standard deviation:", np.std(np.abs(channels)))
print("Contains NaN:", np.isnan(channels).any())
print("Contains infinity:", np.isinf(channels).any())

output_dir = Path("data/deepmimo")
output_dir.mkdir(parents=True, exist_ok=True)

np.save(output_dir / "channel_coefficients.npy", channels)

print("\nChannel coefficients saved successfully.")
print("Location: data/deepmimo/channel_coefficients.npy")