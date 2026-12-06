"""
ASR runner for the denoising-strength experiment (development data only).

Transcribes data/asr/denoising_strength_dev_manifest.csv (from build_strength_manifest: 270 dev mixtures x
prop_decrease 0.5 / 0.8 / 1.0 = 810 rows) with the models, decoding, text normalisation and WER/CER scoring
of asr_evaluation.evaluate_asr, which is imported and not modified. Each prediction row carries the
evaluator's standard columns plus prop_decrease, mixture_key (split/utt_id/noise_type/snrN) and noisy_path,
so the strengths can be paired per mixture later.

  python -m asr_evaluation.evaluate_strength run --model whisper-small --smoke
  python -m asr_evaluation.evaluate_strength run --model whisper-small
  python -m asr_evaluation.evaluate_strength verify

The manifest is fully checked (dev rows only, one row per strength and key, identical keys and references
across strengths, audio headers) before CUDA is touched or a model is loaded. Runs are resumable; a
run_info.json beside each predictions file records the configuration and refuses mismatched resumes.
Outputs go to results/denoising_strength/dev/ so existing predictions under results/asr/ are never touched.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from asr_evaluation import build_strength_manifest as bsm
from asr_evaluation import evaluate_asr as ev

DEFAULT_MANIFEST = bsm.DEFAULT_OUTPUT  # data/asr/denoising_strength_dev_manifest.csv
OUTPUT_DIR = Path("results/denoising_strength/dev")
PINNED_REVISIONS = {
    "whisper-small": "973afd24965f72e36ca33b3055d56a652f456b4d",
    "wav2vec2-base-960h": "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
}
EXPERIMENT = "denoising_strength"
EXTRA_COLUMNS = ["prop_decrease", "mixture_key", "noisy_path"]
STRENGTH_PREDICTION_COLUMNS = [*ev.PREDICTION_COLUMNS, *EXTRA_COLUMNS]
# One key per noise type, each at a different SNR, for the first utterance; every strength is included.
SMOKE_CELLS = (("speech", 0), ("music", 10), ("noise", 20))


# --------------------------------------------------------------------------- manifest
def load_strength_manifest(path: Path, expected_keys: int = bsm.EXPECTED_KEYS) -> pd.DataFrame:
    """Read and validate the experiment manifest. Non-dev rows are rejected here, before any model work."""
    if not path.is_file():
        ev._fail(f"Manifest not found: {path}. Build it with python -m asr_evaluation.build_strength_manifest")
    m = pd.read_csv(path, dtype=str, keep_default_na=False)
    ev.require_columns(m, bsm.OUTPUT_COLUMNS, str(path))
    bad = m["split"] != bsm.SPLIT
    if bad.any():
        ev._fail(f"{path} contains non-dev rows; only development data may be used", m.loc[bad, "record_id"])
    if set(m["condition"]) != {bsm.CONDITION}:
        ev._fail(f"{path} has conditions {sorted(set(m['condition']))}; expected only {bsm.CONDITION!r}")
    m["snr_db"] = ev.coerce_snr(m["snr_db"])
    bsm.validate_strength_manifest(m, expected_keys)
    m["mixture_key"] = mixture_key(m)
    return m


def mixture_key(df: pd.DataFrame) -> pd.Series:
    return df["split"] + "/" + df["utt_id"] + "/" + df["noise_type"] + "/snr" + df["snr_db"].astype(int).astype(str)


def select_smoke(manifest: pd.DataFrame) -> pd.DataFrame:
    """A few mixtures of the first utterance, at every strength, so the smoke run is matched too."""
    utt = min(manifest["utt_id"].unique())
    cells = pd.DataFrame(SMOKE_CELLS, columns=["noise_type", "snr_db"]).astype({"snr_db": "Int64"})
    out = manifest[manifest["utt_id"] == utt].merge(cells, on=["noise_type", "snr_db"])
    if len(out) != len(SMOKE_CELLS) * len(bsm.STRENGTHS):
        ev._fail(f"Smoke selection has {len(out)} rows, expected {len(SMOKE_CELLS) * len(bsm.STRENGTHS)}")
    return out


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def default_output(model: str, smoke: bool) -> Path:
    return OUTPUT_DIR / "smoke" / f"predictions_{model}_smoke.csv" if smoke else \
        OUTPUT_DIR / f"predictions_{model}.csv"


# --------------------------------------------------------------------------- resumable inference
def load_completed_ids(output: Path) -> set[str]:
    """Record IDs already in `output` (same rules as the main evaluator, for the extended header)."""
    if not output.exists() or output.stat().st_size == 0:
        return set()
    data = output.read_bytes()
    if not data.endswith(b"\n"):
        print(f"[resume] removing a partially written last line from {output}", file=sys.stderr)
        output.write_bytes(data[: data.rfind(b"\n") + 1])
        if output.stat().st_size == 0:
            return set()
    with output.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        if next(reader) != STRENGTH_PREDICTION_COLUMNS:
            ev._fail(f"{output} has an unexpected header; refusing to append to it")
        ids = [row[0] for row in reader]
    dups = pd.Series(ids, dtype=str)[pd.Series(ids, dtype=str).duplicated()].unique()
    if len(dups):
        ev._fail(f"{output} already contains duplicated result records", dups)
    return set(ids)


def check_experiment_info(output: Path, experiment: dict) -> None:
    """Refuse to resume a file produced from a different manifest or experiment selection."""
    path = ev.run_info_path(output)
    if path.exists():
        old = json.loads(path.read_text())["config"].get("experiment")
        if old != experiment:
            ev._fail(f"{output} was produced for a different experiment setup; use a new --output. "
                     f"Old: {old}, new: {experiment}")


def run_inference(manifest: pd.DataFrame, transcriber: ev.Transcriber, normalizer: ev.TextNormalizer,
                  output: Path, frozen: dict, root: Path = Path("."), warmup: int = 2, log_every: int = 50,
                  session_extra: dict | None = None) -> dict:
    """Same procedure as evaluate_asr.run_inference (warm-up, synchronised timing, one fsync'd row per
    record, resume), writing the extended columns."""
    for k in ev.EXECUTION_COLUMNS:
        if frozen.get(k) != transcriber.info.get(k):
            ev._fail(f"Frozen {k} {frozen.get(k)!r} does not match the loaded model ({transcriber.info.get(k)!r})")
    if set(manifest["split"]) != {bsm.SPLIT}:
        ev._fail("Manifest contains non-dev rows")
    check_experiment_info(output, frozen["experiment"])

    output.parent.mkdir(parents=True, exist_ok=True)
    session = {"started_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), **(session_extra or {})}
    ev.write_run_info(output, frozen, session)
    completed = load_completed_ids(output)
    pending = manifest[~manifest["record_id"].isin(completed)]
    stale = completed - set(manifest["record_id"])
    if stale:
        ev._fail(f"{output} holds {len(stale)} records that are not in the manifest", sorted(stale))
    print(f"[run] {frozen['model_key']}: {len(completed)} already done, {len(pending)} to run -> {output}")
    if pending.empty:
        return {"completed_before": len(completed), "ran": 0}

    first = ev.load_audio(ev.resolve_path(pending.iloc[0]["audio_path"], root))
    for _ in range(warmup):  # untimed, not saved
        transcriber.transcribe(first)

    new_file = not output.exists() or output.stat().st_size == 0
    total_audio = total_infer = 0.0
    with output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=STRENGTH_PREDICTION_COLUMNS)
        if new_file:
            writer.writeheader()
        for i, r in enumerate(pending.itertuples(index=False), 1):
            audio = ev.load_audio(ev.resolve_path(r.audio_path, root))
            transcriber.synchronize()
            t0 = time.perf_counter()
            hyp_raw = transcriber.transcribe(audio)
            transcriber.synchronize()
            seconds = time.perf_counter() - t0

            hyp_raw = " ".join(str(hyp_raw).splitlines()).strip()
            ref_norm, hyp_norm = normalizer(r.reference), normalizer(hyp_raw)
            audio_seconds = len(audio) / ev.SAMPLE_RATE
            writer.writerow({
                "record_id": r.record_id, "model": frozen["model_key"], "split": r.split, "utt_id": r.utt_id,
                "speaker": r.speaker, "condition": r.condition, "noise_type": r.noise_type,
                "snr_db": int(r.snr_db), "audio_path": r.audio_path,
                "reference_raw": r.reference, "hypothesis_raw": hyp_raw,
                "reference_norm": ref_norm, "hypothesis_norm": hyp_norm,
                **ev.utterance_errors(ref_norm, hyp_norm),
                "audio_seconds": f"{audio_seconds:.6f}", "inference_seconds": f"{seconds:.6f}",
                "device": frozen["device"], "dtype": frozen["dtype"], "device_name": frozen["device_name"],
                "normalizer_id": normalizer.identifier,
                "completed_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "prop_decrease": r.prop_decrease, "mixture_key": r.mixture_key, "noisy_path": r.noisy_path,
            })
            f.flush()
            os.fsync(f.fileno())
            total_audio += audio_seconds
            total_infer += seconds
            if i % log_every == 0 or i == len(pending):
                print(f"[run] {i}/{len(pending)}  session RTF {total_infer / total_audio:.4f}")
    return {"completed_before": len(completed), "ran": len(pending), "session_rtf": total_infer / total_audio}


# --------------------------------------------------------------------------- verification
def load_strength_predictions(paths: Sequence[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths]
    pred = pd.concat(frames, ignore_index=True)
    ev.require_columns(pred, STRENGTH_PREDICTION_COLUMNS, "strength predictions")
    pred["snr_db"] = ev.coerce_snr(pred["snr_db"])
    for col in ev.ERROR_COLUMNS:
        pred[col] = pd.to_numeric(pred[col]).astype(int)
    for col in ("audio_seconds", "inference_seconds"):
        pred[col] = pd.to_numeric(pred[col]).astype(float)
    ev.check_predictions(pred)  # duplicates, one normalizer, one device per model
    return pred


def verify_predictions(pred: pd.DataFrame, manifest: pd.DataFrame,
                       models: Sequence[str] = tuple(PINNED_REVISIONS)) -> pd.DataFrame:
    """Every model has exactly one prediction per manifest row, and keys/references agree everywhere."""
    bad = pred["split"] != bsm.SPLIT
    if bad.any():
        ev._fail("Predictions contain non-dev rows", pred.loc[bad, "record_id"])
    if set(pred["model"]) != set(models):
        ev._fail(f"Predictions cover models {sorted(set(pred['model']))}; expected {sorted(models)}")
    dup = pred.duplicated(["model", "prop_decrease", "mixture_key"], keep=False)
    if dup.any():
        ev._fail("Duplicated (model, strength, mixture) predictions",
                 pred.loc[dup, ["model", "prop_decrease", "mixture_key"]].drop_duplicates().itertuples(index=False))
    if (mixture_key(pred) != pred["mixture_key"]).any():
        ev._fail("mixture_key does not match split/utt_id/noise_type/snr_db in some rows")
    cols = ["record_id", "prop_decrease", "mixture_key", "audio_path", "noisy_path", "reference"]
    want = manifest[cols].rename(columns={"reference": "reference_raw"})
    for model in models:
        got = pred.loc[pred["model"] == model, [*cols[:-1], "reference_raw"]]
        merged = want.merge(got, how="outer", indicator=True)
        if not (merged["_merge"] == "both").all():
            ev._fail(f"{model}: predictions do not match the manifest row for row",
                     merged.loc[merged["_merge"] != "both", ["_merge", "record_id"]].itertuples(index=False))
    refs = pred.groupby("mixture_key")[["reference_raw", "reference_norm"]].nunique()
    if (refs > 1).any(axis=None):
        ev._fail("Reference transcripts differ across strengths or models for some mixtures",
                 refs[(refs > 1).any(axis=1)].index)
    keysets = {k: frozenset(g["mixture_key"]) for k, g in pred.groupby(["model", "prop_decrease"])}
    if len(set(keysets.values())) != 1:
        ev._fail("Mixture keys differ across models or strengths", sorted(map(str, keysets)))
    return (pred.groupby(["model", "prop_decrease"]).agg(rows=("record_id", "size"),
                                                         unique_mixtures=("mixture_key", "nunique"))
            .reset_index())


# --------------------------------------------------------------------------- CLI
def cmd_run(args) -> None:
    output = args.output or default_output(args.model, args.smoke)
    if output.resolve().is_relative_to(Path("results/asr").resolve()):
        ev._fail("Refusing to write under results/asr/; existing predictions must stay untouched")
    manifest = load_strength_manifest(args.manifest)  # rejects non-dev rows before any model work
    selection = "smoke" if args.smoke else "full"
    if args.smoke:
        manifest = select_smoke(manifest)
    ev.validate_audio_files(manifest, args.root, read_samples=False)
    if not ev.run_info_path(output).exists() and output.exists() and output.stat().st_size > 0:
        ev._fail(f"{output} has results but no run_info.json; refusing to resume")
    revision = args.revision or PINNED_REVISIONS[args.model]
    device = ev.resolve_device(args.device)

    normalizer = ev.TextNormalizer(args.spelling_mapping)
    transcriber = ev.load_transcriber(args.model, device, revision)
    frozen = ev.frozen_config(transcriber.info, normalizer.identifier, bsm.SPLIT, selection, [bsm.CONDITION])
    frozen["experiment"] = {"name": EXPERIMENT, "manifest": str(args.manifest),
                            "manifest_sha256": file_sha256(args.manifest),
                            "strengths": list(bsm.STRENGTHS), "records": len(manifest)}
    session = {"python": platform.python_version(), "argv": sys.argv, **transcriber.info, **ev._git_state()}
    print(f"[run] {len(manifest)} records: {manifest['prop_decrease'].value_counts().sort_index().to_dict()}")
    print(run_inference(manifest, transcriber, normalizer, output, frozen, args.root,
                        warmup=args.warmup, session_extra=session))


def cmd_verify(args) -> None:
    manifest = load_strength_manifest(args.manifest)
    paths = args.predictions or [default_output(m, False) for m in PINNED_REVISIONS]
    pred = load_strength_predictions(paths)
    table = verify_predictions(pred, manifest)
    print(table.to_string(index=False))
    print(f"per model: {pred.groupby('model').size().to_dict()}; total {len(pred)}")
    print("verified: one prediction per model x strength x mixture; keys and references match everywhere")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="transcribe the strength manifest with one model (resumable)")
    r.add_argument("--model", choices=list(PINNED_REVISIONS), required=True)
    r.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    r.add_argument("--smoke", action="store_true", help=f"only {len(SMOKE_CELLS)} mixtures x every strength")
    r.add_argument("--device", default="cuda", help="cuda, cuda:N, cpu or auto (default cuda)")
    r.add_argument("--revision", default=None, help="default: the pinned revision used in the main evaluation")
    r.add_argument("--spelling-mapping", type=Path, default=None)
    r.add_argument("--warmup", type=int, default=2)
    r.add_argument("--output", type=Path, default=None)
    r.add_argument("--root", type=Path, default=Path("."))
    r.set_defaults(func=cmd_run)
    v = sub.add_parser("verify", help="check counts, keys and references of the full prediction files")
    v.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    v.add_argument("--predictions", type=Path, nargs="+", default=None)
    v.set_defaults(func=cmd_verify)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except ev.ValidationError as exc:
        raise SystemExit(f"Validation failed: {exc}") from exc


if __name__ == "__main__":
    main()
