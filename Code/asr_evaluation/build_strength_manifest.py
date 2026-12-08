"""
Build and validate the matched manifest for the denoising-strength experiment (development data only).

Each of the 270 development mixtures in manifests/dev_sample_30.csv (30 utterances x 3 noise types x 3 SNRs)
is paired with its denoised version at three noisereduce strengths (prop_decrease):

  0.5, 1.0  data/denoising_strength_experiment_dev/experiment_metadata.csv  (output column)
  0.8       data/denoised/denoised_metadata.csv, audio_type == "noisy"     (existing baseline)

Rows are matched on (split, utt_id, noise_type, snr_db). The build fails, listing the offending rows, if any
row is not from the dev split, a key is duplicated, a key is missing for any strength, the metadata names a
different input mixture than the sample, a transcript disagrees with data/prepared/mixtures.csv, or an
audio file is missing, unreadable, empty, non-mono, not 16 kHz or contains non-finite samples.

The output has one row per (strength, key): 3 x 270 = 810 rows. It is written under data/ (git-ignored).

  python -m asr_evaluation.build_strength_manifest

No model is loaded and no audio is generated or modified.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from asr_evaluation import evaluate_asr as ev

DEFAULT_SAMPLE = Path("manifests/dev_sample_30.csv")
DEFAULT_STRENGTH_METADATA = Path("data/denoising_strength_experiment_dev/experiment_metadata.csv")
DEFAULT_BASELINE_METADATA = ev.DEFAULT_DENOISED_METADATA  # data/denoised/denoised_metadata.csv
DEFAULT_MIXTURES = ev.DEFAULT_MIXTURES  # data/prepared/mixtures.csv
DEFAULT_OUTPUT = Path("data/asr/denoising_strength_dev_manifest.csv")

SPLIT = "dev"
CONDITION = "denoised_noisy"
BASELINE_STRENGTH = "0.8"
NEW_STRENGTHS = ("0.5", "1.0")
STRENGTHS = ("0.5", "0.8", "1.0")
EXPECTED_KEYS = 270
KEYS = ev.JOIN_KEYS  # split, utt_id, noise_type, snr_db

OUTPUT_COLUMNS = [
    "record_id", "split", "utt_id", "speaker", "condition", "prop_decrease", "noise_type", "snr_db",
    "audio_path", "noisy_path", "reference",
]


# --------------------------------------------------------------------------- helpers
def _read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        ev._fail(f"Input file not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _key_str(df: pd.DataFrame) -> pd.Series:
    return df["split"] + "/" + df["utt_id"] + "/" + df["noise_type"] + "/snr" + df["snr_db"].astype(str)


def _normalise_keys(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df = df.copy()
    for c in ("split", "utt_id", "noise_type"):
        df[c] = df[c].str.strip()
    df["snr_db"] = ev.coerce_snr(df["snr_db"], f"{name} snr_db")
    blank = df[KEYS].isna().any(axis=1) | (df[["split", "utt_id", "noise_type"]] == "").any(axis=1)
    if blank.any():
        ev._fail(f"{name} has rows with blank key values", df.index[blank] + 2)
    return df


def _reject_non_dev(df: pd.DataFrame, name: str) -> None:
    bad = df["split"] != SPLIT
    if bad.any():
        ev._fail(f"{name} contains non-dev rows; only development data may be used",
                 _key_str(df[bad]).tolist())


def _reject_duplicates(df: pd.DataFrame, cols: Sequence[str], name: str) -> None:
    dup = df.duplicated(list(cols), keep=False)
    if dup.any():
        ev._fail(f"{name} has duplicate {'/'.join(cols)} rows", _key_str(df[dup]).drop_duplicates().tolist())


def _format_strength(values: pd.Series, name: str) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any():
        ev._fail(f"{name} has non-numeric prop_decrease values", values[numeric.isna()].unique())
    return numeric.map(lambda v: f"{v:.1f}")


def _match(sample: pd.DataFrame, meta: pd.DataFrame, strength: str, name: str) -> pd.DataFrame:
    """Join one strength's metadata onto the sample keys; every sample key must match exactly one row."""
    merged = sample.merge(meta[[*KEYS, "input", "output"]], on=KEYS, how="left", indicator=True)
    missing = merged["_merge"] == "left_only"
    if missing.any():
        ev._fail(f"Strength {strength}: {name} has no row for these sample keys", _key_str(merged[missing]).tolist())
    wrong_input = merged["input"].str.strip() != merged["path"].str.strip()
    if wrong_input.any():
        ev._fail(f"Strength {strength}: {name} input mixture differs from the sample path",
                 [f"{k}: {i} != {p}" for k, i, p in zip(_key_str(merged[wrong_input]),
                                                       merged.loc[wrong_input, "input"],
                                                       merged.loc[wrong_input, "path"])])
    out = merged.drop(columns=["_merge", "input"]).rename(columns={"output": "audio_path", "path": "noisy_path"})
    out["prop_decrease"] = strength
    return out


# --------------------------------------------------------------------------- build
def build_strength_manifest(sample_csv: Path = DEFAULT_SAMPLE,
                            strength_csv: Path = DEFAULT_STRENGTH_METADATA,
                            baseline_csv: Path = DEFAULT_BASELINE_METADATA,
                            mixtures_csv: Path | None = DEFAULT_MIXTURES,
                            expected_keys: int = EXPECTED_KEYS) -> pd.DataFrame:
    """Return the validated (strength x key) manifest. Raises ev.ValidationError on any problem."""
    # Development sample: the 270 keys and their reference transcripts.
    sample = _read(sample_csv)
    ev.require_columns(sample, [*KEYS, "speaker", "path", "transcript"], str(sample_csv))
    sample = _normalise_keys(sample, str(sample_csv))
    _reject_non_dev(sample, str(sample_csv))
    _reject_duplicates(sample, KEYS, str(sample_csv))
    if len(sample) != expected_keys:
        ev._fail(f"{sample_csv} has {len(sample)} keys, expected {expected_keys}")
    empty_ref = sample["transcript"].str.strip() == ""
    if empty_ref.any():
        ev._fail(f"{sample_csv} has empty transcripts", _key_str(sample[empty_ref]).tolist())
    sample = sample[[*KEYS, "speaker", "path", "transcript"]].rename(columns={"transcript": "reference"})

    # Cross-check transcripts and mixture paths against the prepared mixtures, when available.
    if mixtures_csv is not None:
        mix = _read(mixtures_csv)
        ev.require_columns(mix, [*KEYS, "path", "transcript"], str(mixtures_csv))
        mix = _normalise_keys(mix, str(mixtures_csv))
        mix = mix[mix["split"] == SPLIT]
        _reject_duplicates(mix, KEYS, f"{mixtures_csv} (dev rows)")
        chk = sample.merge(mix[[*KEYS, "path", "transcript"]], on=KEYS, how="left", suffixes=("", "_mix"),
                           indicator=True)
        absent = chk["_merge"] == "left_only"
        if absent.any():
            ev._fail(f"Sample keys not found in {mixtures_csv}", _key_str(chk[absent]).tolist())
        bad = (chk["reference"] != chk["transcript"]) | (chk["path"] != chk["path_mix"])
        if bad.any():
            ev._fail(f"Sample transcript or mixture path differs from {mixtures_csv}",
                     _key_str(chk[bad]).tolist())

    # Strengths 0.5 and 1.0 (experiment metadata contains only dev rows for these two strengths).
    exp = _read(strength_csv)
    ev.require_columns(exp, ["prop_decrease", *KEYS, "input", "output"], str(strength_csv))
    exp = _normalise_keys(exp, str(strength_csv))
    exp["prop_decrease"] = _format_strength(exp["prop_decrease"], str(strength_csv))
    _reject_non_dev(exp, str(strength_csv))
    unexpected = sorted(set(exp["prop_decrease"]) - set(NEW_STRENGTHS))
    if unexpected:
        ev._fail(f"{strength_csv} has unexpected prop_decrease values {unexpected}; expected {list(NEW_STRENGTHS)}")
    _reject_duplicates(exp, ["prop_decrease", *KEYS], str(strength_csv))

    # Strength 0.8 baseline: the shared denoising metadata also holds clean and test rows by design;
    # only its dev noisy rows are candidates.
    base = _read(baseline_csv)
    ev.require_columns(base, [*ev.DENOISED_COLUMNS, "input"], str(baseline_csv))
    base = base[(base["audio_type"].str.strip() == "noisy") & (base["split"].str.strip() == SPLIT)]
    base = _normalise_keys(base, f"{baseline_csv} (dev noisy rows)")
    _reject_duplicates(base, KEYS, f"{baseline_csv} (dev noisy rows)")

    parts = []
    for strength in STRENGTHS:
        if strength == BASELINE_STRENGTH:
            parts.append(_match(sample, base, strength, str(baseline_csv)))
            continue
        meta = exp[exp["prop_decrease"] == strength]
        extra = meta.merge(sample[KEYS], on=KEYS, how="left", indicator=True)["_merge"] == "left_only"
        if extra.any():
            ev._fail(f"Strength {strength}: {strength_csv} has rows not in the development sample",
                     _key_str(meta[extra.to_numpy()]).tolist())
        parts.append(_match(sample, meta, strength, str(strength_csv)))

    manifest = pd.concat(parts, ignore_index=True)
    manifest["condition"] = CONDITION
    manifest["record_id"] = [
        f"{s}/{CONDITION}_p{p}/{nt}/snr{int(snr)}/{u}"
        for s, p, nt, snr, u in manifest[["split", "prop_decrease", "noise_type", "snr_db", "utt_id"]].itertuples(
            index=False)
    ]
    manifest = manifest[OUTPUT_COLUMNS]
    validate_strength_manifest(manifest, expected_keys)
    return manifest


def validate_strength_manifest(manifest: pd.DataFrame, expected_keys: int = EXPECTED_KEYS) -> dict[str, int]:
    """Structural checks on the built manifest; returns rows per strength."""
    _reject_non_dev(manifest, "Strength manifest")
    counts = manifest["prop_decrease"].value_counts().to_dict()
    if sorted(counts) != sorted(STRENGTHS) or any(n != expected_keys for n in counts.values()):
        ev._fail(f"Rows per strength {counts}; expected {expected_keys} for each of {list(STRENGTHS)}")
    _reject_duplicates(manifest, ["prop_decrease", *KEYS], "Strength manifest")
    for col in ("record_id", "audio_path"):
        dup = manifest[col].duplicated(keep=False)
        if dup.any():
            ev._fail(f"Strength manifest has duplicate {col} values", manifest.loc[dup, col].unique())
    keysets = {p: set(map(tuple, g[KEYS].astype(str).to_numpy())) for p, g in manifest.groupby("prop_decrease")}
    first = keysets[STRENGTHS[0]]
    for p, ks in keysets.items():
        if ks != first:
            ev._fail(f"Strength {p} covers different keys from strength {STRENGTHS[0]}",
                     sorted("/".join(k) for k in ks ^ first))
    refs = manifest.groupby(KEYS)["reference"].nunique()
    if (refs > 1).any():
        ev._fail("Reference transcripts differ across strengths", ["/".join(map(str, k)) for k in refs[refs > 1].index])
    return {p: int(counts[p]) for p in STRENGTHS}


# --------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    p.add_argument("--strength-metadata", type=Path, default=DEFAULT_STRENGTH_METADATA)
    p.add_argument("--baseline-metadata", type=Path, default=DEFAULT_BASELINE_METADATA)
    p.add_argument("--mixtures", type=Path, default=DEFAULT_MIXTURES,
                   help="prepared mixtures CSV used to cross-check transcripts")
    p.add_argument("--no-mixtures-check", action="store_true", help="skip the transcript cross-check")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--root", type=Path, default=Path("."), help="directory that relative audio paths start from")
    args = p.parse_args(argv)
    try:
        manifest = build_strength_manifest(args.sample, args.strength_metadata, args.baseline_metadata,
                                           None if args.no_mixtures_check else args.mixtures)
        audio = ev.validate_audio_files(manifest, root=args.root, read_samples=True)
    except ev.ValidationError as exc:
        raise SystemExit(f"Validation failed: {exc}") from exc
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False)
    counts = manifest["prop_decrease"].value_counts().sort_index()
    print(f"wrote {args.output}: {len(manifest)} rows, {manifest.groupby(KEYS).ngroups} keys, "
          f"{manifest['utt_id'].nunique()} utterances, {manifest['speaker'].nunique()} speakers")
    for strength, n in counts.items():
        print(f"  prop_decrease {strength}: {n} rows")
    print(f"audio files checked: {audio['files_checked']} (exist, readable, 16 kHz, mono, non-empty, finite)")


if __name__ == "__main__":
    main()
