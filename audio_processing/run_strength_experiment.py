from pathlib import Path
import pandas as pd
import soundfile as sf

from denoise import denoise_file

MANIFEST = Path("data/denoising_strength_pilot/dev_sample_30.csv")
OUTPUT_ROOT = Path("data/denoising_strength_experiment_dev")
STRENGTHS = [0.5, 1.0]

df = pd.read_csv(MANIFEST)
records = []

for strength in STRENGTHS:
    print(f"\nGenerating denoised audio at strength {strength}...")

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

        audio, sample_rate = sf.read(output_path)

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

    print(f"Completed strength {strength}: {len(df)} files")

metadata_path = OUTPUT_ROOT / "experiment_metadata.csv"
metadata_path.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(records).to_csv(metadata_path, index=False)

print("\nEXPERIMENT GENERATION COMPLETE")
print("Total files:", len(records))
print("Metadata:", metadata_path)
