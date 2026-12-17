import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/hybrid"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Complete": DATA_DIR / "hybrid_complete_dataset.csv",
    "Development": DATA_DIR / "development_dataset.csv",
    "External_Test": DATA_DIR / "external_test_dataset.csv"
}

FEATURES = [
    "Estimated_SNR_dB",
    "Normalized_Channel_Gain_Mean",
    "Normalized_Channel_Gain_Std",
    "Channel_Gain_CV"
]

CLASSES = ["Outage", "BPSK", "QPSK", "16QAM"]

TARGET = "Best_Modulation"
TARGET_BER = 0.01

errors = []
warnings = []
report = []
datasets = {}


def log(message):
    print(message)
    report.append(str(message))


log("HYBRID DATASET VALIDATION")
log("=" * 60)

for name, file in FILES.items():

    if not file.exists():
        raise FileNotFoundError(file)

    df = pd.read_csv(file)
    datasets[name] = df

    log(f"\n{name.upper()} DATASET")
    log("-" * 60)

    log(f"Total samples: {len(df)}")
    log(f"Total columns: {len(df.columns)}")
    log(f"Missing values: {df.isnull().sum().sum()}")
    log(f"Duplicate rows: {df.duplicated().sum()}")

    required = FEATURES + [
        TARGET,
        "Hybrid_Sample_ID",
        "Data_Source",
        "Split",
        "BPSK_BER",
        "QPSK_BER",
        "16QAM_BER",
        "Target_BER",
        "Spectral_Efficiency"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        errors.append(f"{name}: Missing columns {missing}")
        continue

    if df.empty:
        errors.append(f"{name}: Empty dataset")

    if df.isnull().any().any():
        errors.append(f"{name}: Missing values detected")

    numeric = df.select_dtypes(include=np.number)

    if not np.isfinite(numeric.to_numpy()).all():
        errors.append(f"{name}: Non-finite values detected")

    if df.duplicated().any():
        errors.append(f"{name}: Duplicate rows detected")

    if df["Hybrid_Sample_ID"].duplicated().any():
        errors.append(f"{name}: Duplicate sample IDs")

    if not df[TARGET].isin(CLASSES).all():
        errors.append(f"{name}: Invalid modulation labels")

    if not np.allclose(df["Target_BER"], TARGET_BER):
        errors.append(f"{name}: Inconsistent target BER")

    ber_columns = [
        "BPSK_BER",
        "QPSK_BER",
        "16QAM_BER"
    ]

    for column in ber_columns:

        if not df[column].between(0, 1).all():
            errors.append(f"{name}: Invalid {column}")

    expected_labels = np.select(
        [
            df["16QAM_BER"] <= TARGET_BER,
            df["QPSK_BER"] <= TARGET_BER,
            df["BPSK_BER"] <= TARGET_BER
        ],
        ["16QAM", "QPSK", "BPSK"],
        default="Outage"
    )

    if not np.array_equal(
        expected_labels,
        df[TARGET].to_numpy()
    ):
        errors.append(f"{name}: Incorrect modulation labels")

    efficiency_map = {
        "Outage": 0,
        "BPSK": 1,
        "QPSK": 2,
        "16QAM": 4
    }

    expected_efficiency = df[TARGET].map(efficiency_map)

    if not np.array_equal(
        expected_efficiency.to_numpy(),
        df["Spectral_Efficiency"].to_numpy()
    ):
        errors.append(f"{name}: Invalid spectral efficiency")

    normalized_power = (
        df["Normalized_Channel_Gain_Mean"] ** 2
        + df["Normalized_Channel_Gain_Std"] ** 2
    )

    if not np.allclose(normalized_power, 1, atol=1e-6):
        errors.append(f"{name}: Invalid channel normalization")

    if (df["Channel_Gain_CV"] < 0).any():
        errors.append(f"{name}: Invalid channel gain CV")

    log("\nModulation distribution:")

    counts = df[TARGET].value_counts().reindex(
        CLASSES,
        fill_value=0
    )

    log(counts.to_string())

    log("\nClass distribution percentages:")

    percentages = (
        counts / max(len(df), 1) * 100
    ).round(2)

    log(percentages.to_string())

    log("\nData source distribution:")
    log(df["Data_Source"].value_counts().to_string())

    if name == "Development":

        for modulation in CLASSES:

            if counts[modulation] == 0:
                errors.append(
                    f"Development: Missing class {modulation}"
                )

            elif counts[modulation] < 50:
                warnings.append(
                    f"Development: Insufficient samples "
                    f"for {modulation}"
                )

    if name == "External_Test":

        for modulation in CLASSES:

            if counts[modulation] == 0:
                warnings.append(
                    f"External test: Missing class {modulation}"
                )


log("\nDATASET SPLIT VALIDATION")
log("=" * 60)

complete = datasets["Complete"]
development = datasets["Development"]
external = datasets["External_Test"]

development_ids = set(development["Hybrid_Sample_ID"])
external_ids = set(external["Hybrid_Sample_ID"])
complete_ids = set(complete["Hybrid_Sample_ID"])

overlap = development_ids.intersection(external_ids)

log(f"Overlapping sample IDs: {len(overlap)}")

if overlap:
    errors.append("Development and external test overlap")

if development_ids.union(external_ids) != complete_ids:
    errors.append("Dataset split does not match complete dataset")

if not development["Split"].eq("Development").all():
    errors.append("Invalid development split")

if not external["Split"].eq("External_Test").all():
    errors.append("Invalid external test split")

if not external["Data_Source"].eq("DeepMIMO").all():
    errors.append("External test contains non-DeepMIMO samples")


log("\nAI FEATURE VALIDATION")
log("=" * 60)

model_files = {
    "Training": (
        DATA_DIR / "ai_training_dataset.csv",
        development
    ),
    "External_Test": (
        DATA_DIR / "ai_external_test_dataset.csv",
        external
    )
}

for name, (file, reference) in model_files.items():

    model_df = pd.read_csv(file)

    expected_columns = FEATURES + [TARGET]

    if list(model_df.columns) != expected_columns:
        errors.append(f"{name}: Unexpected AI feature columns")
        continue

    if len(model_df) != len(reference):
        errors.append(f"{name}: Model dataset size mismatch")
        continue

    if not np.allclose(
        model_df[FEATURES].to_numpy(),
        reference[FEATURES].to_numpy()
    ):
        errors.append(f"{name}: Feature values mismatch")

    if not np.array_equal(
        model_df[TARGET].to_numpy(),
        reference[TARGET].to_numpy()
    ):
        errors.append(f"{name}: Target labels mismatch")

    log(f"{name} samples: {len(model_df)}")

log("\nSelected AI input features:")

for feature in FEATURES:
    log(f"- {feature}")

log("\nTarget variable:")
log(TARGET)

log("\nVALIDATION SUMMARY")
log("=" * 60)

log(f"Total samples: {len(complete)}")
log(f"Development samples: {len(development)}")
log(f"External test samples: {len(external)}")
log(f"Errors: {len(errors)}")
log(f"Warnings: {len(warnings)}")

for error in errors:
    log(f"ERROR: {error}")

for warning in warnings:
    log(f"WARNING: {warning}")

# Sample-ID checks do not independently establish
# receiver-location independence. That depends on
# the original DeepMIMO generation procedure.
log("\nLimitation: Raw receiver-location independence "
    "has not been independently verified.")

if errors:
    log("\nVALIDATION FAILED")

elif warnings:
    log("\nVALIDATION PASSED WITH WARNINGS")
    log("Review warnings before model training.")

else:
    log("\nVALIDATION PASSED")
    log("Dataset ready for model training.")

report_file = RESULTS_DIR / "hybrid_dataset_validation.txt"

report_file.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print(f"\nValidation report saved: {report_file}")

if errors:
    raise SystemExit(1)