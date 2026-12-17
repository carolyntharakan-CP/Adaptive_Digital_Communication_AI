import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAYLEIGH_FILE = ROOT / "data/rayleigh_labeled_dataset.csv"
DEEPMIMO_FILE = ROOT / "data/deepmimo/labeled_dataset.csv"

OUTPUT_DIR = ROOT / "data/hybrid"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_BER = 0.01

CLASSES = ["Outage", "BPSK", "QPSK", "16QAM"]

REQUIRED_COLUMNS = [
    "Estimated_SNR_dB",
    "Estimated_Channel_Gain_Mean",
    "Estimated_Channel_Gain_Std",
    "Estimated_Channel_Power",
    "Estimated_Noise_Power",
    "BPSK_BER",
    "QPSK_BER",
    "16QAM_BER",
    "Target_BER",
    "Best_Modulation",
    "Spectral_Efficiency",
    "Data_Source",
    "Split"
]

FEATURE_COLUMNS = [
    "Estimated_SNR_dB",
    "Normalized_Channel_Gain_Mean",
    "Normalized_Channel_Gain_Std",
    "Channel_Gain_CV"
]

print("HYBRID DATASET PREPARATION")
print("=" * 60)

rayleigh = pd.read_csv(RAYLEIGH_FILE)
deepmimo = pd.read_csv(DEEPMIMO_FILE)

print("Rayleigh samples:", len(rayleigh))
print("DeepMIMO samples:", len(deepmimo))

for name, dataset in [
    ("Rayleigh", rayleigh),
    ("DeepMIMO", deepmimo)
]:
    missing = set(REQUIRED_COLUMNS) - set(dataset.columns)

    if missing:
        raise ValueError(
            f"{name} missing columns: {missing}"
        )

    if not np.allclose(dataset["Target_BER"], TARGET_BER):
        raise ValueError(
            f"{name} contains incompatible BER targets."
        )

    if not dataset["Best_Modulation"].isin(CLASSES).all():
        raise ValueError(
            f"{name} contains invalid modulation labels."
        )

    ber_columns = ["BPSK_BER", "QPSK_BER", "16QAM_BER"]

    if not dataset[ber_columns].apply(
        lambda col: col.between(0, 1)
    ).all().all():
        raise ValueError(f"{name} contains invalid BER values.")

hybrid = pd.concat(
    [rayleigh, deepmimo],
    ignore_index=True
)

initial_count = len(hybrid)

hybrid.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)

hybrid.dropna(
    subset=REQUIRED_COLUMNS,
    inplace=True
)

hybrid.drop_duplicates(inplace=True)

hybrid = hybrid[
    (hybrid["Estimated_Channel_Power"] > 0)
    & (hybrid["Estimated_Noise_Power"] > 0)
    & (hybrid["Estimated_Channel_Gain_Mean"] > 0)
    & (hybrid["Estimated_Channel_Gain_Std"] >= 0)
].copy()

# Normalize channel magnitudes using estimated RMS gain.
# This reduces differences in absolute channel scale
# between Rayleigh and DeepMIMO.

rms_gain = np.sqrt(
    hybrid["Estimated_Channel_Gain_Mean"] ** 2
    + hybrid["Estimated_Channel_Gain_Std"] ** 2
)

hybrid["Normalized_Channel_Gain_Mean"] = (
    hybrid["Estimated_Channel_Gain_Mean"] / rms_gain
)

hybrid["Normalized_Channel_Gain_Std"] = (
    hybrid["Estimated_Channel_Gain_Std"] / rms_gain
)

hybrid["Channel_Gain_CV"] = (
    hybrid["Estimated_Channel_Gain_Std"]
    / hybrid["Estimated_Channel_Gain_Mean"]
)


def validate_label(row):

    if row["16QAM_BER"] <= TARGET_BER:
        return "16QAM"

    if row["QPSK_BER"] <= TARGET_BER:
        return "QPSK"

    if row["BPSK_BER"] <= TARGET_BER:
        return "BPSK"

    return "Outage"


expected_labels = hybrid.apply(
    validate_label,
    axis=1
)

invalid_labels = (
    hybrid["Best_Modulation"] != expected_labels
).sum()

if invalid_labels > 0:
    raise ValueError(
        f"Found {invalid_labels} inconsistent modulation labels."
    )

efficiency_map = {
    "Outage": 0,
    "BPSK": 1,
    "QPSK": 2,
    "16QAM": 4
}

hybrid["Spectral_Efficiency"] = (
    hybrid["Best_Modulation"].map(efficiency_map)
)

hybrid.reset_index(drop=True, inplace=True)

hybrid.insert(
    0,
    "Hybrid_Sample_ID",
    np.arange(1, len(hybrid) + 1)
)

# Preserve independent DeepMIMO validation users.
# External test samples must not enter model training.

development = hybrid[
    hybrid["Split"] == "Development"
].copy()

external_test = hybrid[
    (hybrid["Split"] == "External_Test")
    & (hybrid["Data_Source"] == "DeepMIMO")
].copy()

if development.empty:
    raise ValueError("Development dataset is empty.")

if external_test.empty:
    raise ValueError("External test dataset is empty.")

hybrid.to_csv(
    OUTPUT_DIR / "hybrid_complete_dataset.csv",
    index=False
)

development.to_csv(
    OUTPUT_DIR / "development_dataset.csv",
    index=False
)

external_test.to_csv(
    OUTPUT_DIR / "external_test_dataset.csv",
    index=False
)

# Export only observable features and target labels.
# BER measurements and actual channel information
# are excluded to prevent data leakage.

model_columns = FEATURE_COLUMNS + ["Best_Modulation"]

development[model_columns].to_csv(
    OUTPUT_DIR / "ai_training_dataset.csv",
    index=False
)

external_test[model_columns].to_csv(
    OUTPUT_DIR / "ai_external_test_dataset.csv",
    index=False
)

print("\nDATASET PREPARATION COMPLETED")
print("=" * 60)

print("Initial samples:", initial_count)
print("Removed samples:", initial_count - len(hybrid))
print("Total valid samples:", len(hybrid))
print("Development samples:", len(development))
print("External test samples:", len(external_test))

print("\nOverall modulation distribution:")
print(hybrid["Best_Modulation"].value_counts())

print("\nDevelopment modulation distribution:")
print(development["Best_Modulation"].value_counts())

print("\nExternal test modulation distribution:")
print(external_test["Best_Modulation"].value_counts())

print("\nDistribution by data source:")
print(pd.crosstab(
    hybrid["Data_Source"],
    hybrid["Best_Modulation"]
))

print("\nAI input features:")

for feature in FEATURE_COLUMNS:
    print("-", feature)

print("\nMissing classes in development dataset:")

missing_classes = (
    set(CLASSES)
    - set(development["Best_Modulation"])
)

print(missing_classes if missing_classes else "None")

print("\nClass distribution percentages:")

print(
    development["Best_Modulation"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print(file.name)

print("\nHybrid dataset preparation successful.")