import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/deepmimo/channel_coefficients.npy"
OUTPUT_FILE = ROOT / "data/deepmimo/channel_features.csv"

channels = np.load(INPUT_FILE, mmap_mode="r")

print("DEEPMIMO CHANNEL FEATURE EXTRACTION")
print("=" * 60)
print("Channel shape:", channels.shape)

features = []
skipped = 0

for user_id, channel in enumerate(channels):

    coefficients = np.asarray(channel).flatten()

    if not np.isfinite(coefficients).all():
        skipped += 1
        continue

    magnitude = np.abs(coefficients)
    power = magnitude ** 2

    if magnitude.size == 0 or np.max(magnitude) == 0:
        skipped += 1
        continue

    average_power = np.mean(power)

    features.append({
        "User_ID": user_id,
        "Channel_Gain_Mean": np.mean(magnitude),
        "Channel_Gain_Std": np.std(magnitude),
        "Channel_Gain_Max": np.max(magnitude),
        "Channel_Gain_Min": np.min(magnitude),
        "Channel_Gain_Median": np.median(magnitude),
        "Channel_Power_Mean": average_power,
        "Channel_Power_Std": np.std(power),
        "Channel_Power_dB": 10 * np.log10(
            max(average_power, 1e-30)
        ),
        "Channel_Coefficient_Count": coefficients.size,
        "Data_Source": "DeepMIMO"
    })

df = pd.DataFrame(features)

if df.empty:
    raise ValueError("No valid channel samples found.")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)

print("\nFEATURE EXTRACTION COMPLETED")
print("=" * 60)

print("Total valid samples:", len(df))
print("Skipped samples:", skipped)
print("Total columns:", len(df.columns))

print("\nFirst five samples:")
print(df.head())

print("\nStatistical summary:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset saved:", OUTPUT_FILE)

# These are raw channel features.
# Pilot-based estimation and BER-based modulation labels
# will be generated separately before hybrid integration.