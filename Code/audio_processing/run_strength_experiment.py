from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from audio_processing.denoise import denoise_file

MANIFEST = Path("manifests/dev_sample_30.csv")
OUTPUT_ROOT = Path("data/denoising_strength_experiment_dev")

STRENGTHS = [0.5, 1.0]
EXPECTED_ROWS = 270
EXPECTED_UTTERANCES = 30
EXPECTED_NOISE_TYPES = 3
EXPECTED_SNR_LEVELS = 3
SAMPLE_RATE = 16000

KEY_COLUMNS = ["split", "utt_id", "noise_type", "snr_db"]


def validate_manifest(df):
    required = KEY_COLUMNS + ["path"]
    missing_columns = set(required) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing manifest columns: {missing_columns}")

    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Expected 270 manifest rows, found {len(df)}")

    if df[required].isna().any().any():
        raise ValueError("Manifest contains missing required values.")

    if not (df["split"] == "dev").all():
        raise ValueError("Manifest must contain development data only.")

    if df.duplicated(subset=KEY_COLUMNS).any():
        raise ValueError("Duplicate utterance/noise/SNR records found.")

    if df["utt_id"].nunique() != EXPECTED_UTTERANCES:
        raise ValueError("Expected exactly 30 unique utterances.")

    if df["noise_type"].nunique() != EXPECTED_NOISE_TYPES:
        raise ValueError("Expected exactly 3 noise types.")

    if df["snr_db"].nunique() != EXPECTED_SNR_LEVELS:
        raise ValueError("Expected exactly 3 SNR levels.")

    combinations = df.drop_duplicates(
        ["utt_id", "noise_type", "snr_db"]
    ).groupby("utt_id").size()

    if len(combinations) != EXPECTED_UTTERANCES or not (
        combinations == EXPECTED_NOISE_TYPES * EXPECTED_SNR_LEVELS
    ).all():
        raise ValueError("Each utterance must have all 9 noise/SNR combinations.")

    missing_inputs = [
        path for path in df["path"]
        if not Path(path).is_file()
    ]

    if missing_inputs:
        raise FileNotFoundError(
            f"{len(missing_inputs)} input audio files are missing. "
            f"First missing file: {missing_inputs[0]}"
        )

    print("Manifest validation passed: 270 unique development records.")


def validate_output(output_path):
    if not output_path.is_file():
        raise FileNotFoundError(f"Output file missing: {output_path}")

    audio, sample_rate = sf.read(output_path, dtype="float32")

    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Incorrect sample rate: {output_path}")

    if audio.ndim != 1:
        raise ValueError(f"Audio is not mono: {output_path}")

    if audio.size == 0:
        raise ValueError(f"Audio is empty: {output_path}")

    if not np.isfinite(audio).all():
        raise ValueError(f"Audio contains non-finite values: {output_path}")

    return audio, sample_rate


def main():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    df = pd.read_csv(MANIFEST)
    validate_manifest(df)

    records = []

    for strength in STRENGTHS:
        print(f"\nGenerating audio at strength {strength}...")

        for _, row in df.iterrows():
            output_path = (
                OUTPUT_ROOT
                / f"prop_{strength}"
                / "noisy"
                / row["split"]
                / row["noise_type"]
                / f"snr{row['snr_db']}"
                / f"{row['utt_id']}.wav"
            )

            denoise_file(
                Path(row["path"]),
                output_path,
                prop_decrease=strength
            )

            audio, sample_rate = validate_output(output_path)

            records.append({
                "prop_decrease": strength,
                "split": row["split"],
                "utt_id": row["utt_id"],
                "noise_type": row["noise_type"],
                "snr_db": row["snr_db"],
                "input": row["path"],
                "output": str(output_path),
                "sample_rate": sample_rate,
                "duration_seconds": len(audio) / sample_rate
            })

        print(f"Strength {strength}: {len(df)} files validated.")

    metadata = pd.DataFrame(records)

    if len(metadata) != EXPECTED_ROWS * len(STRENGTHS):
        raise ValueError("Unexpected total number of metadata records.")

    if metadata.duplicated(
        subset=["prop_decrease"] + KEY_COLUMNS
    ).any():
        raise ValueError("Duplicate output metadata records found.")

    for strength in STRENGTHS:
        strength_metadata = metadata[
            metadata["prop_decrease"] == strength
        ]

        output_dir = OUTPUT_ROOT / f"prop_{strength}"
        wav_count = len(list(output_dir.rglob("*.wav")))

        if len(strength_metadata) != EXPECTED_ROWS:
            raise ValueError(
                f"Expected 270 metadata records for {strength}, "
                f"found {len(strength_metadata)}"
            )

        if wav_count != EXPECTED_ROWS:
            raise ValueError(
                f"Expected 270 WAV files for {strength}, found {wav_count}"
            )

        print(
            f"Strength {strength}: {wav_count} WAV files, "
            f"{len(strength_metadata)} metadata records."
        )

    metadata_path = OUTPUT_ROOT / "experiment_metadata.csv"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(metadata_path, index=False)

    print("\nEXPERIMENT GENERATION AND VALIDATION COMPLETE")
    print(f"Total files: {len(records)}")
    print(f"Metadata: {metadata_path}")
    print("All validation checks passed.")


if __name__ == "__main__":
    main()
