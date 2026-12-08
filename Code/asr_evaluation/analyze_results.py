"""
Final analysis of the ASR noise-robustness experiment (no inference is run here).

Reads the completed prediction files written by `evaluate_asr run`:

  results/asr/{dev,test}/predictions_{whisper-small,wav2vec2-base-960h}.csv
  results/asr/{dev,test}/predictions_{model}.run_info.json

and writes

  reports/asr/final_results.md         report (test set = main results; dev = consistency only)
  reports/asr/final_metrics.csv        corpus-level WER / CER / RTF for every grouping, both splits
  reports/asr/confidence_intervals.csv paired bootstrap 95% CIs for rates, denoising changes,
                                       model differences, RTF and speed ratio
  reports/asr/dev_test_comparison.csv  dev vs test estimates side by side
  reports/asr/figures/*.png

Run from the Code/ directory:

  python -m asr_evaluation.analyze_results

WER and CER are corpus-level: substitutions + deletions + insertions are summed over every
utterance in a group and divided by the summed reference words (characters). Confidence
intervals come from a paired bootstrap over utterance IDs: each replicate draws utterance IDs
with replacement once and applies that same draw to both models and to every condition, noise
type and SNR, so every comparison stays paired.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from asr_evaluation import evaluate_asr as ev

WHISPER, WAV2VEC2 = "whisper-small", "wav2vec2-base-960h"
MODELS = (WHISPER, WAV2VEC2)
MODEL_LABELS = {WHISPER: "Whisper-small", WAV2VEC2: "Wav2Vec2-base-960h"}
MODEL_COLORS = {WHISPER: "#257de0", WAV2VEC2: "#f47230"}  # reference categorical slots 1 and 2
CONDITIONS = ev.CONDITIONS
NOISY_CONDITIONS = ("noisy", "denoised_noisy")
CONDITION_LABELS = {"clean": "Clean", "noisy": "Noisy", "denoised_noisy": "Denoised noisy", "all": "All conditions"}
NOISE_TYPES = ev.NOISE_TYPES
NOISE_LABELS = {"speech": "Babble (competing speech)", "music": "Music", "noise": "Environmental noise",
                "all": "All noise types", "none": "-"}
SNRS = tuple(str(s) for s in ev.SNRS_DB)  # "20", "10", "0"
ALL, NONE = "all", "none"
# Every noisy/denoised grouping: overall, by noise type, by SNR, and each noise type x SNR cell.
GROUPS = [(ALL, ALL)] + [(n, ALL) for n in NOISE_TYPES] + [(ALL, s) for s in SNRS] + \
         [(n, s) for n in NOISE_TYPES for s in SNRS]
DEFAULT_SEED = 6312
DEFAULT_N_BOOT = 2000
RATIOS = {"wer": ("w_err", "w_ref"), "cer": ("c_err", "c_ref"), "rtf": ("infer", "audio")}

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------- loading & validation
def prediction_path(results_dir: Path, split: str, model: str) -> Path:
    return Path(results_dir) / split / f"predictions_{model}.csv"


def check_complete(pred: pd.DataFrame, split: str, n_utterances: int) -> None:
    """Both models must have every condition / noise type / SNR for every utterance of the split."""
    problems = []
    if set(pred["split"]) != {split}:
        problems.append(f"split column contains {sorted(set(pred['split']))}, expected only {split!r}")
    found = set(pred["model"])
    if found != set(MODELS):
        problems.append(f"models found {sorted(found)}, expected {list(MODELS)}")
    expected = ev.expected_counts(n_utterances)
    for model in MODELS:
        rows = pred[pred["model"] == model]
        if rows["utt_id"].nunique() != n_utterances:
            problems.append(f"{model}: {rows['utt_id'].nunique()} utterances, expected {n_utterances}")
        counts = rows["condition"].value_counts()
        for cond, n in expected.items():
            if counts.get(cond, 0) != n:
                problems.append(f"{model}/{cond}: {counts.get(cond, 0)} records, expected {n}")
    if problems:
        ev._fail(f"Incomplete {split} results; refusing to analyse", problems)


def validate_pairing(pred: pd.DataFrame) -> None:
    """Every model must cover exactly the same (condition, noise, SNR, utterance) records and references."""
    keyed = pred.assign(snr=_snr_labels(pred["snr_db"]))
    keys = {m: set(map(tuple, g[["condition", "noise_type", "snr", "utt_id"]].to_numpy()))
            for m, g in keyed.groupby("model")}
    models = sorted(keys)
    for other in models[1:]:
        diff = keys[models[0]] ^ keys[other]
        if diff:
            ev._fail(f"Records are not paired between {models[0]} and {other}", sorted(diff))
    per_utt = keyed.groupby(["model", "utt_id"]).size()
    expected_per_utt = 1 + 2 * ev.CELLS_PER_UTTERANCE
    bad = per_utt[per_utt != expected_per_utt]
    if len(bad):
        ev._fail(f"Utterances without exactly {expected_per_utt} records per model", bad.index)
    refs = keyed.groupby("utt_id")["reference_norm"].nunique()
    if (refs > 1).any():
        ev._fail("Normalised references differ between records of the same utterance", refs[refs > 1].index)


def load_run_info(pred_path: Path, model: str, split: str, rows: pd.DataFrame) -> dict:
    path = ev.run_info_path(pred_path)
    if not path.is_file():
        ev._fail(f"{path} is missing; the model revision and hardware of {pred_path} cannot be verified")
    info = json.loads(path.read_text())
    cfg = info.get("config", {})
    checks = {
        "model_key": (cfg.get("model_key"), model),
        "split": (cfg.get("split"), split),
        "selection": (cfg.get("selection"), "full"),
        "conditions": (sorted(cfg.get("conditions") or []), sorted(CONDITIONS)),
    }
    for col in ("normalizer_id", *ev.EXECUTION_COLUMNS):
        checks[col] = (cfg.get(col), rows[col].iloc[0])
    wrong = [f"{k}: run_info={a!r}, predictions={b!r}" for k, (a, b) in checks.items() if a != b]
    if wrong:
        ev._fail(f"{path} does not match its predictions", wrong)
    return info


def load_split(results_dir: Path, split: str, expected_utterances: int | None = None) -> tuple[pd.DataFrame, dict]:
    n_utts = ev.EXPECTED_UTTERANCES[split] if expected_utterances is None else expected_utterances
    paths = [prediction_path(results_dir, split, m) for m in MODELS]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        ev._fail(f"Missing {split} prediction files", missing)
    pred = ev.load_predictions(paths)  # rejects duplicates, mixed normalisers and mixed hardware per model
    check_complete(pred, split, n_utts)
    validate_pairing(pred)
    infos = {m: load_run_info(p, m, split, pred[pred["model"] == m]) for m, p in zip(MODELS, paths, strict=True)}
    return pred, infos


# --------------------------------------------------------------------------- per-utterance arrays
def _snr_labels(snr: pd.Series) -> pd.Series:
    return snr.astype("Int64").astype("string").fillna(NONE).astype(str)


@dataclass
class UtteranceData:
    """Per-utterance error counts and seconds for every (model, condition, noise type, SNR) cell.

    All arrays are aligned to the same sorted utterance order, which is what makes the bootstrap paired.
    """

    utts: np.ndarray
    cells: dict[tuple[str, str, str, str], dict[str, np.ndarray]]

    def keys(self, model: str, condition: str, noise_type: str = ALL, snr: str = ALL) -> list:
        found = [k for k in self.cells
                 if k[0] == model and condition in (ALL, k[1]) and noise_type in (ALL, k[2]) and snr in (ALL, k[3])]
        if not found:
            ev._fail(f"No records for model={model} condition={condition} noise={noise_type} snr={snr}")
        return found


def utterance_data(pred: pd.DataFrame) -> UtteranceData:
    df = pred.assign(
        snr=_snr_labels(pred["snr_db"]),
        w_err=pred["substitutions"] + pred["deletions"] + pred["insertions"],
        w_ref=pred["ref_words"],
        c_err=pred["char_substitutions"] + pred["char_deletions"] + pred["char_insertions"],
        c_ref=pred["ref_chars"],
        audio=pred["audio_seconds"],
        infer=pred["inference_seconds"],
    )
    utts = np.array(sorted(df["utt_id"].unique()))
    position = {u: i for i, u in enumerate(utts)}
    cells = {}
    for key, g in df.groupby(["model", "condition", "noise_type", "snr"], sort=True):
        if len(g) != len(utts) or g["utt_id"].duplicated().any():
            ev._fail(f"Cell {key} does not have exactly one record per utterance")
        idx = g["utt_id"].map(position).to_numpy()
        arrays = {}
        for q in ("w_err", "w_ref", "c_err", "c_ref", "audio", "infer"):
            a = np.zeros(len(utts))
            a[idx] = g[q].to_numpy(dtype=float)
            arrays[q] = a
        cells[key] = arrays
    return UtteranceData(utts, cells)


# --------------------------------------------------------------------------- paired bootstrap
def bootstrap_weights(n: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) matrix: how often each utterance is drawn in each replicate (rows sum to n)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(n_boot, n))
    weights = np.zeros((n_boot, n))
    np.add.at(weights, (np.repeat(np.arange(n_boot), n), draws.ravel()), 1.0)
    return weights


class PairedBootstrap:
    """Corpus-level ratios and their bootstrap replicates, all sharing one set of utterance weights."""

    def __init__(self, data: UtteranceData, n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED):
        self.data, self.n_boot, self.seed = data, n_boot, seed
        self.weights = bootstrap_weights(len(data.utts), n_boot, seed)

    def ratio(self, metric: str, model: str, condition: str, noise_type: str = ALL,
              snr: str = ALL) -> tuple[float, np.ndarray]:
        """Point estimate sum(num)/sum(den) and its replicates W@num / W@den."""
        num_q, den_q = RATIOS[metric]
        keys = self.data.keys(model, condition, noise_type, snr)
        num = sum(self.data.cells[k][num_q] for k in keys)
        den = sum(self.data.cells[k][den_q] for k in keys)
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(num.sum() / den.sum()), (self.weights @ num) / (self.weights @ den)


def percentile_ci(replicates: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    tail = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(replicates, [tail, 100 - tail])
    return float(lo), float(hi)


def _row(split, estimand, metric, model, condition, noise_type, snr, point, reps, boot, null=None):
    lo, hi = percentile_ci(reps)
    return {
        "split": split, "estimand": estimand, "metric": metric, "model": model, "condition": condition,
        "noise_type": noise_type, "snr_db": snr, "estimate": point, "ci_low": lo, "ci_high": hi,
        "null_value": null, "excludes_null": None if null is None else bool(lo > null or hi < null),
        "n_utterances": len(boot.data.utts), "n_boot": boot.n_boot, "seed": boot.seed,
    }


def compute_estimates(pred: pd.DataFrame, split: str, n_boot: int = DEFAULT_N_BOOT,
                      seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """All point estimates with paired bootstrap 95% CIs for one split."""
    boot = PairedBootstrap(utterance_data(pred), n_boot, seed)
    rows = []
    diff_label = f"{WHISPER} - {WAV2VEC2}"
    for metric in ("wer", "cer"):
        # Rates
        for model in MODELS:
            p, r = boot.ratio(metric, model, "clean")
            rows.append(_row(split, "rate", metric, model, "clean", NONE, NONE, p, r, boot))
            for cond in NOISY_CONDITIONS:
                for nt, snr in GROUPS:
                    p, r = boot.ratio(metric, model, cond, nt, snr)
                    rows.append(_row(split, "rate", metric, model, cond, nt, snr, p, r, boot))
        # Denoising change: denoised_noisy - noisy (negative = denoising helps)
        for model in MODELS:
            for nt, snr in GROUPS:
                pd_, rd = boot.ratio(metric, model, "denoised_noisy", nt, snr)
                pn, rn = boot.ratio(metric, model, "noisy", nt, snr)
                rows.append(_row(split, "denoising_change_abs", metric, model, "denoised_noisy vs noisy", nt, snr,
                                 pd_ - pn, rd - rn, boot, null=0.0))
                with np.errstate(divide="ignore", invalid="ignore"):
                    rows.append(_row(split, "denoising_change_rel", metric, model, "denoised_noisy vs noisy", nt,
                                     snr, (pd_ - pn) / pn, (rd - rn) / rn, boot, null=0.0))
        # Model difference: Whisper - Wav2Vec2 (negative = Whisper more accurate)
        for cond in CONDITIONS:
            for nt, snr in ([(NONE, NONE)] if cond == "clean" else GROUPS):
                key = (ALL, ALL) if cond == "clean" else (nt, snr)
                pw, rw = boot.ratio(metric, WHISPER, cond, *key)
                pv, rv = boot.ratio(metric, WAV2VEC2, cond, *key)
                rows.append(_row(split, "model_difference", metric, diff_label, cond, nt, snr, pw - pv, rw - rv,
                                 boot, null=0.0))
    # Speed: RTF per model and condition, and the ratio RTF_whisper / RTF_wav2vec2
    for cond in (*CONDITIONS, ALL):
        reps = {}
        for model in MODELS:
            p, r = boot.ratio("rtf", model, cond)
            reps[model] = (p, r)
            rows.append(_row(split, "rtf", "rtf", model, cond, ALL, ALL, p, r, boot))
        (pw, rw), (pv, rv) = reps[WHISPER], reps[WAV2VEC2]
        rows.append(_row(split, "rtf_ratio", "rtf", f"{WHISPER} / {WAV2VEC2}", cond, ALL, ALL, pw / pv, rw / rv,
                         boot, null=1.0))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- tables
def final_metrics(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = pd.concat([ev.summarize(preds[s]) for s in preds], ignore_index=True)
    out.insert(out.columns.get_loc("n_records"), "errors",
               out["substitutions"] + out["deletions"] + out["insertions"])
    return out


def dev_test_comparison(estimates: pd.DataFrame) -> pd.DataFrame:
    keys = ["estimand", "metric", "model", "condition", "noise_type", "snr_db"]
    keep = estimates[estimates["estimand"].isin(["rate", "denoising_change_abs", "model_difference", "rtf",
                                                 "rtf_ratio"])]
    cols = ["estimate", "ci_low", "ci_high"]
    dev = keep[keep.split == "dev"][keys + cols].rename(columns={c: f"dev_{c}" for c in cols})
    test = keep[keep.split == "test"][keys + cols].rename(columns={c: f"test_{c}" for c in cols})
    out = dev.merge(test, on=keys, how="outer", validate="one_to_one")
    out["test_minus_dev"] = out["test_estimate"] - out["dev_estimate"]
    is_diff = out["estimand"].isin(["denoising_change_abs", "model_difference"])
    out["same_direction"] = np.where(is_diff, np.sign(out["dev_estimate"]) == np.sign(out["test_estimate"]), None)
    out["intervals_overlap"] = (out["dev_ci_low"] <= out["test_ci_high"]) & (out["test_ci_low"] <= out["dev_ci_high"])
    out["test_excludes_zero"] = np.where(is_diff, (out["test_ci_low"] > 0) | (out["test_ci_high"] < 0), None)
    return out


def largest_insertions(pred: pd.DataFrame) -> pd.DataFrame:
    """The record with the most inserted words for each model (hallucination check)."""
    idx = pred.groupby("model")["insertions"].idxmax()
    return pred.loc[idx, ["model", "record_id", "condition", "noise_type", "snr_db", "ref_words", "insertions",
                          "hypothesis_raw"]].reset_index(drop=True)


# --------------------------------------------------------------------------- figures
def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "figure.dpi": 100,
        "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    return plt


def _pick(est: pd.DataFrame, **kw) -> pd.Series:
    sel = est
    for k, v in kw.items():
        sel = sel[sel[k] == v]
    if len(sel) != 1:
        ev._fail(f"Expected one estimate for {kw}, found {len(sel)}")
    return sel.iloc[0]


def _err(row, scale=100.0):
    return [[(row.estimate - row.ci_low) * scale], [(row.ci_high - row.estimate) * scale]]


def _save(fig, path: Path):
    fig.savefig(path, dpi=200, bbox_inches="tight")


def plot_overall(est: pd.DataFrame, path: Path) -> None:
    plt = _style()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    width = 0.36
    for j, model in enumerate(MODELS):
        for i, cond in enumerate(CONDITIONS):
            nt = NONE if cond == "clean" else ALL
            r = _pick(est, estimand="rate", metric="wer", model=model, condition=cond, noise_type=nt, snr_db=nt)
            x = i + (j - 0.5) * (width + 0.03)
            ax.bar(x, r.estimate * 100, width, color=MODEL_COLORS[model], label=MODEL_LABELS[model] if i == 0 else None)
            ax.errorbar(x, r.estimate * 100, yerr=_err(r), fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
            ax.text(x, r.ci_high * 100 + 0.6, f"{r.estimate * 100:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(CONDITIONS)), [CONDITION_LABELS[c] for c in CONDITIONS])
    ax.set_ylabel("Word error rate (%)")
    ax.set_title("Test set: overall WER by condition (95% paired bootstrap CI)", loc="left")
    ax.legend(loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    _save(fig, path)
    plt.close(fig)


def plot_snr_noise(est: pd.DataFrame, path: Path) -> None:
    plt = _style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    xs = np.arange(len(SNRS))
    for ax, nt in zip(axes, NOISE_TYPES, strict=True):
        for model in MODELS:
            color = MODEL_COLORS[model]
            clean = _pick(est, estimand="rate", metric="wer", model=model, condition="clean")
            ax.axhline(clean.estimate * 100, color=color, linestyle=":", linewidth=1.2)
            for cond, style, marker in (("noisy", "-", "o"), ("denoised_noisy", "--", "s")):
                rows = [_pick(est, estimand="rate", metric="wer", model=model, condition=cond, noise_type=nt,
                              snr_db=s) for s in SNRS]
                y = np.array([r.estimate for r in rows]) * 100
                yerr = np.array([[r.estimate - r.ci_low for r in rows], [r.ci_high - r.estimate for r in rows]]) * 100
                offset = (-0.06 if model == WHISPER else 0.06) + (-0.02 if cond == "noisy" else 0.02)
                ax.errorbar(xs + offset, y, yerr=yerr, color=color, linestyle=style, marker=marker, markersize=6,
                            linewidth=2, elinewidth=1, capsize=2,
                            markerfacecolor=color if cond == "noisy" else "white", markeredgewidth=1.5,
                            label=f"{MODEL_LABELS[model]} - {CONDITION_LABELS[cond].lower()}")
        ax.set_title(NOISE_LABELS[nt], loc="left")
        ax.set_xticks(xs, [f"{s} dB" for s in SNRS])
        ax.set_xlabel("SNR (lower = louder noise)")
    axes[0].set_ylabel("Word error rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D

    handles.append(Line2D([], [], color=TEXT_2, linestyle=":", linewidth=1.2))
    labels.append("Clean-speech WER (line colour = model)")
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03), fontsize=9)
    fig.suptitle("Test set: WER by noise type and SNR (95% paired bootstrap CI)", x=0.01, ha="left", y=1.09)
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def plot_denoising_change(est: pd.DataFrame, path: Path) -> None:
    plt = _style()
    panels = [*NOISE_TYPES, ALL]
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 4.2), sharey=True)
    snr_axis = [*SNRS, ALL]
    xs = np.arange(len(snr_axis))
    width = 0.36
    for ax, nt in zip(axes, panels, strict=True):
        for j, model in enumerate(MODELS):
            rows = [_pick(est, estimand="denoising_change_abs", metric="wer", model=model, noise_type=nt, snr_db=s)
                    for s in snr_axis]
            y = np.array([r.estimate for r in rows]) * 100
            yerr = np.array([[r.estimate - r.ci_low for r in rows], [r.ci_high - r.estimate for r in rows]]) * 100
            x = xs + (j - 0.5) * (width + 0.03)
            ax.bar(x, y, width, color=MODEL_COLORS[model], label=MODEL_LABELS[model])
            ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        ax.axhline(0, color=TEXT_2, linewidth=1)
        ax.set_xticks(xs, [f"{s} dB" if s != ALL else "All SNRs" for s in snr_axis])
        ax.set_title(NOISE_LABELS[nt], loc="left")
    axes[0].set_ylabel("Change in WER, denoised - noisy\n(percentage points; below 0 = denoising helps)")
    axes[-1].legend(loc="lower right")
    fig.suptitle("Test set: effect of denoising on WER (95% paired bootstrap CI)", x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def plot_rtf(est: pd.DataFrame, info: dict, path: Path) -> None:
    plt = _style()
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    rows = [_pick(est, estimand="rtf", model=m, condition=ALL) for m in MODELS]
    ratio = _pick(est, estimand="rtf_ratio", condition=ALL)
    ys = np.arange(len(MODELS))[::-1]
    for y, model, r in zip(ys, MODELS, rows, strict=True):
        ax.barh(y, r.estimate, 0.5, color=MODEL_COLORS[model])
        ax.errorbar(r.estimate, y, xerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]], fmt="none",
                    ecolor=TEXT, elinewidth=1, capsize=3)
        ax.text(r.ci_high + max(x.estimate for x in rows) * 0.02, y,
                f"RTF {r.estimate:.4f}  ({1 / r.estimate:.0f}x faster than real time)", va="center", fontsize=9)
    ax.set_yticks(ys, [MODEL_LABELS[m] for m in MODELS])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlim(0, max(r.estimate for r in rows) * 1.9)
    ax.set_xlabel("Real-time factor = inference seconds / audio seconds (lower is faster)")
    hw = info[WHISPER]["config"]
    ax.set_title(f"Test set, all conditions: Wav2Vec2 is {ratio.estimate:.1f}x faster than Whisper-small\n"
                 f"{hw['device_name']}, {hw['dtype'].replace('torch.', '')}, batch size 1", loc="left")
    _save(fig, path)
    plt.close(fig)


def plot_dev_test(est: pd.DataFrame, path: Path) -> None:
    plt = _style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
    rates = est[(est.estimand == "rate") & (est.metric == "wer")
                & (((est.noise_type != ALL) & (est.snr_db != ALL)) | (est.condition == "clean"))]
    markers = {"clean": "D", "noisy": "o", "denoised_noisy": "s"}
    for model in MODELS:
        for cond in CONDITIONS:
            sel = rates[(rates.model == model) & (rates.condition == cond)]
            piv = sel.pivot_table(index=["noise_type", "snr_db"], columns="split", values="estimate")
            hollow = cond == "denoised_noisy"
            a1.scatter(piv["dev"] * 100, piv["test"] * 100, s=34, marker=markers[cond],
                       facecolors="white" if hollow else MODEL_COLORS[model],
                       edgecolors=MODEL_COLORS[model] if hollow else "white", linewidths=1.5 if hollow else 0.8,
                       label=f"{MODEL_LABELS[model]} - {CONDITION_LABELS[cond].lower()}")
    lim = [2, 100]
    a1.plot(lim, lim, color=TEXT_2, linewidth=1, linestyle="--")
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlim(lim)
    a1.set_ylim(lim)
    ticks = [2, 5, 10, 20, 50, 100]
    a1.set_xticks(ticks, [f"{t}%" for t in ticks])
    a1.set_yticks(ticks, [f"{t}%" for t in ticks])
    a1.grid(True, which="major", axis="both")
    a1.set_xlabel("Development WER (100 utterances)")
    a1.set_ylabel("Test WER (300 utterances)")
    a1.set_title("WER per noise type x SNR cell (dashed line: dev = test)", loc="left")
    a1.legend(fontsize=8, loc="upper left")

    ch = est[(est.estimand == "denoising_change_abs") & (est.metric == "wer") & (est.noise_type != ALL)
             & (est.snr_db != ALL)]
    for model in MODELS:
        piv = ch[ch.model == model].pivot_table(index=["noise_type", "snr_db"], columns="split", values="estimate")
        a2.scatter(piv["dev"] * 100, piv["test"] * 100, s=40, facecolors=MODEL_COLORS[model], edgecolors="white",
                   linewidths=0.8, label=MODEL_LABELS[model])
    lo = min(ch.estimate.min() * 100, -1) * 1.1
    hi = max(ch.estimate.max() * 100, 1) * 1.1
    a2.plot([lo, hi], [lo, hi], color=TEXT_2, linewidth=1, linestyle="--")
    a2.axhline(0, color=GRID, linewidth=1)
    a2.axvline(0, color=GRID, linewidth=1)
    a2.set_xlim(lo, hi)
    a2.set_ylim(lo, hi)
    a2.grid(True, axis="both")
    a2.set_xlabel("Development change (percentage points)")
    a2.set_ylabel("Test change (percentage points)")
    a2.set_title("Denoising change in WER per cell (denoised - noisy)", loc="left")
    a2.legend(fontsize=8, loc="upper left")
    fig.suptitle("Development vs test consistency", x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def make_figures(estimates: pd.DataFrame, infos: dict, figures_dir: Path) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    test = estimates[estimates.split == "test"]
    out = {
        "overall_wer_by_condition.png": lambda p: plot_overall(test, p),
        "wer_by_snr_and_noise.png": lambda p: plot_snr_noise(test, p),
        "denoising_wer_change.png": lambda p: plot_denoising_change(test, p),
        "model_rtf_comparison.png": lambda p: plot_rtf(test, infos["test"], p),
        "dev_test_consistency.png": lambda p: plot_dev_test(estimates, p),
    }
    paths = []
    for name, fn in out.items():
        fn(figures_dir / name)
        paths.append(figures_dir / name)
    return paths


# --------------------------------------------------------------------------- report
def _pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def _pp(x: float, digits: int = 2) -> str:
    return f"{x * 100:+.{digits}f} pp"


def _ci_pct(r) -> str:
    return f"{_pct(r.estimate)} [{_pct(r.ci_low)}, {_pct(r.ci_high)}]"


def _ci_pp(r) -> str:
    return f"{_pp(r.estimate)} [{_pp(r.ci_low)}, {_pp(r.ci_high)}]"


def _ci_pp_cols(r) -> str:
    return f"{_pp(r.test_estimate)} [{_pp(r.test_ci_low)}, {_pp(r.test_ci_high)}]"


def _ci_rel(r) -> str:
    return f"{r.estimate * 100:+.1f}% [{r.ci_low * 100:+.1f}%, {r.ci_high * 100:+.1f}%]"


def _table(headers: Sequence[str], rows: Sequence[Sequence]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _verdict(r, better: str = "lower") -> str:
    if not r.excludes_null:
        return "95% CI includes zero"
    good = (r.estimate < 0) == (better == "lower")
    return f"{'improves' if good else 'worsens'}; 95% CI excludes zero"


def build_report(estimates: pd.DataFrame, metrics: pd.DataFrame, comparison: pd.DataFrame,
                 preds: dict[str, pd.DataFrame], infos: dict, data_summary: dict | None,
                 n_boot: int, seed: int) -> str:
    est = estimates[estimates.split == "test"]

    def rate(model, cond, nt=ALL, snr=ALL, metric="wer"):
        if cond == "clean":
            nt = snr = NONE
        return _pick(est, estimand="rate", metric=metric, model=model, condition=cond, noise_type=nt, snr_db=snr)

    def change(model, nt=ALL, snr=ALL, metric="wer", rel=False):
        return _pick(est, estimand="denoising_change_rel" if rel else "denoising_change_abs", metric=metric,
                     model=model, noise_type=nt, snr_db=snr)

    def mdiff(cond, nt=ALL, snr=ALL, metric="wer"):
        if cond == "clean":
            nt = snr = NONE
        return _pick(est, estimand="model_difference", metric=metric, condition=cond, noise_type=nt, snr_db=snr)

    rtf = {m: _pick(est, estimand="rtf", model=m, condition=ALL) for m in MODELS}
    ratio = _pick(est, estimand="rtf_ratio", condition=ALL)
    W, V = MODEL_LABELS[WHISPER], MODEL_LABELS[WAV2VEC2]
    cfg = {m: infos["test"][m]["config"] for m in MODELS}
    sess = {m: infos["test"][m]["sessions"][-1] for m in MODELS}
    n_test = preds["test"]["utt_id"].nunique()
    n_dev = preds["dev"]["utt_id"].nunique()

    # ---- headline numbers
    wn, vn = rate(WHISPER, "noisy"), rate(WAV2VEC2, "noisy")
    wc, vc = rate(WHISPER, "clean"), rate(WAV2VEC2, "clean")
    wd, vd = rate(WHISPER, "denoised_noisy"), rate(WAV2VEC2, "denoised_noisy")
    worst = {m: max(((nt, s) for nt in NOISE_TYPES for s in SNRS), key=lambda g, m=m: rate(m, "noisy", *g).estimate)
             for m in MODELS}
    hardest_noise = {m: max(NOISE_TYPES, key=lambda nt, m=m: rate(m, "noisy", nt).estimate) for m in MODELS}
    cells = [(nt, s) for nt in NOISE_TYPES for s in SNRS]
    sig = {m: [(nt, s, change(m, nt, s)) for nt, s in cells if change(m, nt, s).excludes_null] for m in MODELS}
    clean_diff = mdiff("clean")
    mild = [(nt, s) for nt in ("music", "noise") for s in ("20", "10")]
    whisper_mild_gap = max(rate(WHISPER, "noisy", *g).estimate - wc.estimate for g in mild)
    near_clean = sum(rate(WHISPER, "noisy", nt, s).estimate - wc.estimate <= 0.01
                     for nt in NOISE_TYPES for s in ("20", "10"))
    n_sig_hurt = sum(1 for _, _, r in sig[WHISPER] + sig[WAV2VEC2] if r.estimate > 0)
    n_sig_help = sum(1 for _, _, r in sig[WHISPER] + sig[WAV2VEC2] if r.estimate < 0)
    # Cell-level denoising comparisons: 18 separate CIs with no multiplicity correction, so they are
    # described as exploratory ("nominal CI excludes zero"), not as confirmed effects.
    short_name = {WHISPER: "Whisper", WAV2VEC2: "Wav2Vec2"}
    n_sig_cells = n_sig_help + n_sig_hurt
    sig_models = [m for m in MODELS if sig[m]]
    sig_where = (f", all for {short_name[sig_models[0]]}" if len(sig_models) == 1
                 else "" if not sig_models
                 else " (" + ", ".join(f"{short_name[m]}: {len(sig[m])}" for m in sig_models) + ")")
    sig_direction = ("" if n_sig_cells == 0
                     else " In every such cell denoising lowered WER." if n_sig_hurt == 0
                     else " In every such cell denoising raised WER." if n_sig_help == 0
                     else f" Denoising lowered WER in {n_sig_help} of these cells and raised it in {n_sig_hurt}.")
    exploratory_cells = (f"The nominal 95% confidence interval excluded zero in {n_sig_cells} of 18 "
                         f"model × noise × SNR cells{sig_where}. These cell-level comparisons are exploratory "
                         f"and were not corrected for multiple comparisons.{sig_direction}")
    max_overall_gain = max(-change(m).estimate for m in MODELS)
    both_babble = hardest_noise[WHISPER] == hardest_noise[WAV2VEC2] == "speech"
    ins = largest_insertions(preds["test"]).set_index("model")
    cmp_ = comparison
    dn = cmp_[(cmp_.estimand == "denoising_change_abs") & (cmp_.metric == "wer") & (cmp_.noise_type != ALL)
              & (cmp_.snr_db != ALL)]
    md = cmp_[(cmp_.estimand == "model_difference") & (cmp_.metric == "wer") & (cmp_.condition == "noisy")
              & (cmp_.noise_type != ALL) & (cmp_.snr_db != ALL)]
    n_rank_agree, n_dn_agree = int(md.same_direction.sum()), int(dn.same_direction.sum())
    disagree = pd.concat([md[~md.same_direction.astype(bool)], dn[~dn.same_direction.astype(bool)]])
    all_disagree_ns = not disagree.test_excludes_zero.astype(bool).any()
    test_sessions = {m: len(infos["test"][m]["sessions"]) for m in MODELS}

    out = []
    a = out.append
    a("# Speech recognition under background noise: Whisper-small vs Wav2Vec2\n")
    a("*Final results of the ASR evaluation for Group 3 (DATS 6312). Generated by "
      "`python -m asr_evaluation.analyze_results` from the saved predictions; do not edit by hand.*\n")

    a("## Key findings (test set)\n")
    a(f"- **Both models are accurate on clean speech.** WER is {_ci_pct(wc)} for {W} and {_ci_pct(vc)} for {V}; "
      f"for the difference ({_ci_pp(clean_diff)}) the nominal 95% confidence interval "
      f"{'includes zero' if not clean_diff.excludes_null else 'excludes zero'}.")
    a(f"- **{W} is far more robust to noise.** Averaged over all noise types and SNRs, noisy-speech WER is "
      f"{_ci_pct(wn)} for {W} versus {_ci_pct(vn)} for {V} "
      f"(difference {_ci_pp(mdiff('noisy'))}). Relative to clean speech, noise multiplies {W}'s WER by "
      f"{wn.estimate / wc.estimate:.1f} and {V}'s by {vn.estimate / vc.estimate:.1f}.")
    hardest = ("Competing speech (babble) is the hardest noise for both models" if both_babble
               else "The hardest noise type differs between the models")
    a(f"- **{hardest}.** "
      f"At 0 dB SNR babble gives WER of "
      f"{_pct(rate(WHISPER, 'noisy', 'speech', '0').estimate)} ({W}) and "
      f"{_pct(rate(WAV2VEC2, 'noisy', 'speech', '0').estimate)} ({V}). With music or environmental noise at "
      f"10 dB and above, {W} stays within {whisper_mild_gap * 100:.1f} pp of its clean WER.")
    a(f"- **Denoising {'gives at most a small benefit' if max_overall_gain < 0.02 else 'helps'}.** Over all noisy "
      f"cells it changes WER by {_ci_pp(change(WHISPER))} for {W} ({_verdict(change(WHISPER))}) and "
      f"{_ci_pp(change(WAV2VEC2))} for {V} ({_verdict(change(WAV2VEC2))}). It never brings noisy WER back to "
      f"clean WER. {exploratory_cells}")
    a(f"- **Wav2Vec2 is {ratio.estimate:.1f}x faster.** RTF is {rtf[WHISPER].estimate:.4f} for {W} and "
      f"{rtf[WAV2VEC2].estimate:.4f} for {V} on one {cfg[WHISPER]['device_name']} GPU; both run far faster "
      "than real time.")
    a(f"- **The development set agrees on direction, not on exact levels** (Section 8): the model ranking matches "
      f"in {n_rank_agree} of 9 noisy cells and the direction of the denoising effect in {n_dn_agree} of 18 cells, "
      f"and in every disagreeing cell the nominal 95% confidence interval for the test-set difference "
      f"includes zero"
      f"{'' if all_disagree_ns else ' (with exceptions listed in Section 8)'}. Absolute WERs differ because the "
      "development set uses different speakers and noise files.\n")

    a("## 1. The problem\n")
    a("Speech recognition systems are usually benchmarked on clean, read speech, but real recordings - calls, "
      "meetings, voice assistants, field interviews, captioning of live events - contain other people talking, "
      "music and environmental noise. A model that is accurate in the lab can fail badly in these conditions. "
      "This project asks three practical questions:\n")
    a("1. How much does background noise degrade two widely used pretrained recognisers, and how does that depend "
      "on the type and loudness of the noise?")
    a("2. Does a standard, model-agnostic denoising step applied before recognition recover the lost accuracy?")
    a("3. What does each model cost in speed, i.e. what is the accuracy/speed trade-off?\n")

    a("## 2. Dataset and experimental design\n")
    if data_summary:
        ls = data_summary["librispeech"]
        mus = data_summary["musan"]
        a(f"- **Speech:** LibriSpeech read English audiobook speech. {ls['test']['n_utterances']} test-clean "
          f"utterances from {ls['test']['n_speakers']} speakers ({ls['test']['total_duration_min']} min, mean "
          f"{ls['test']['mean_duration_s']} s) are the **test set**; {ls['dev']['n_utterances']} dev-clean "
          f"utterances from {ls['dev']['n_speakers']} speakers ({ls['dev']['total_duration_min']} min) are the "
          "**development set**. Utterances were sampled evenly across speakers; clips longer than 30 s were "
          f"excluded (sampling seed {data_summary['seed']}).")
        a("- **Noise:** MUSAN, three types: *babble/competing speech* (US government speeches; LibriVox speech "
          "excluded because LibriSpeech also comes from LibriVox), *music* without vocals, and *environmental "
          f"noise*. Dev and test use disjoint noise files (test pool: {mus['speech/test']['n_files']} speech, "
          f"{mus['music/test']['n_files']} music, {mus['noise/test']['n_files']} noise files).")
    else:
        a("- **Speech:** LibriSpeech dev-clean (development) and test-clean (test). **Noise:** MUSAN speech, "
          "music and noise. See `DATA_README.md`.")
    a("- **Mixing:** each utterance received one randomly chosen noise segment per noise type, added at "
      "**20, 10 and 0 dB SNR** (the same segment at all three SNRs, so only loudness changes). Achieved SNRs "
      "were independently verified to within 0.02 dB (`reports/audio_processing/`).")
    a("- **Denoising:** each noisy mixture was processed with `noisereduce` (non-stationary spectral gating, "
      "`prop_decrease=0.8`), which estimates the noise from the noisy signal itself.")
    a("- **Conditions:** every utterance is recognised as (1) the original clean recording, (2) the 9 noisy "
      "mixtures and (3) the 9 denoised mixtures, giving "
      f"{n_test} + {n_test * 9:,} + {n_test * 9:,} = {n_test * 19:,} test recordings and {n_dev * 19:,} "
      "development recordings per model. Both models transcribe exactly the same files.")
    a("- **Protocol:** the pipeline was checked on a small pilot and on the development set; all settings "
      "(model revisions, decoding, text normalisation) were then frozen and the test set was run "
      f"({', '.join(f'{MODEL_LABELS[m]}: {n} session' + ('s' if n > 1 else '') for m, n in test_sessions.items())} "
      "recorded in run_info). "
      "**The test set gives the main results; the development set is used only to check consistency.**\n")

    a("## 3. Models (inference only)\n")
    a("These are **pretrained-model inference experiments**: no model was trained or fine-tuned, and no model "
      "saw any of the noisy audio before evaluation. Both models are used exactly as published.\n")
    a(_table(["", W, V], [
        ["Checkpoint", f"`{cfg[WHISPER]['model_id']}`", f"`{cfg[WAV2VEC2]['model_id']}`"],
        ["Architecture", "Transformer **encoder-decoder** (sequence-to-sequence)",
         "Transformer **encoder** with a **CTC** output layer"],
        ["Parameters", "about 244 million", "about 95 million"],
        ["Input", "80-bin log-Mel spectrogram of a 30 s window", "Raw 16 kHz waveform (convolutional feature encoder)"],
        ["Output", "Autoregressive text tokens; punctuation and casing",
         "One character per ~20 ms frame; uppercase, no punctuation"],
        ["Training data", "~680k h of weakly supervised, multilingual web audio",
         "Self-supervised pre-training and CTC fine-tuning on 960 h of LibriSpeech"],
        ["Decoding here", "English, transcribe task, greedy (1 beam, no sampling, no temperature fallback)",
         "Greedy CTC (arg-max per frame), no external language model"],
        ["Revision used", f"`{cfg[WHISPER]['resolved_commit']}`", f"`{cfg[WAV2VEC2]['resolved_commit']}`"],
    ]))
    a("\nThe architectures matter for interpreting the results. Whisper's decoder is a language model "
      "conditioned on the audio: it can use context to fill in words that noise masks, but it can also "
      "*hallucinate* fluent text that was never said. Wav2Vec2 with CTC predicts each frame's character "
      "independently from the acoustic encoder, so it has no language model to recover masked words, "
      "but it cannot generate long invented passages either. Wav2Vec2-base-960h was also fine-tuned only "
      "on LibriSpeech, the same domain as the clean test speech, while Whisper was trained on far more "
      "varied, noisier audio.\n")

    a("## 4. Metrics\n")
    a("Before scoring, every reference and every hypothesis from both models is passed through the same "
      "Whisper `EnglishTextNormalizer` (lower-casing, punctuation removal, number and contraction "
      f"standardisation; `{cfg[WHISPER]['normalizer_id']}`).\n")
    a("- **Word error rate:** `WER = (S + D + I) / N`, where S, D and I are word substitutions, deletions and "
      "insertions from the minimum edit-distance alignment and N is the number of reference words.")
    a("- **Character error rate:** `CER = (S_c + D_c + I_c) / N_c`, the same on characters (spaces included).")
    a("- **Real-time factor:** `RTF = total inference seconds / total audio seconds`. Inference time covers "
      "feature extraction, the model and decoding, with CUDA synchronised before and after; reading the "
      "audio file is excluded. RTF < 1 is faster than real time; `1 / RTF` is the speed-up over real time.")
    a("- **Corpus level:** all metrics sum errors (or seconds) over every utterance in a group before "
      "dividing; they are *not* averages of per-utterance rates. WER can exceed 100% because insertions are "
      "unbounded.")
    a(f"- **Uncertainty:** 95% percentile intervals from a **paired bootstrap** with {n_boot:,} replicates "
      f"(seed {seed}). Each replicate resamples utterance IDs with replacement and applies the same draw to "
      "both models and to every condition, noise type and SNR, so differences between models and between "
      "noisy and denoised audio are paired comparisons on the same utterances. Intervals are nominal: "
      "cell-level comparisons are exploratory and were not corrected for multiple comparisons.")
    a("- **Denoising change** = WER(denoised) - WER(noisy), in percentage points (pp); negative means "
      "denoising helps. **Relative change** = that difference / WER(noisy). **Model difference** = "
      f"WER({W}) - WER({V}); negative means {W} is more accurate.\n")

    a("## 5. Setup\n")
    a(_table(["", W, V], [
        ["Model revision (Hugging Face commit)", f"`{cfg[WHISPER]['resolved_commit']}`",
         f"`{cfg[WAV2VEC2]['resolved_commit']}`"],
        ["Device", f"{cfg[WHISPER]['device']} ({cfg[WHISPER]['device_name']})",
         f"{cfg[WAV2VEC2]['device']} ({cfg[WAV2VEC2]['device_name']})"],
        ["Precision / batch size", f"{cfg[WHISPER]['dtype']} / 1", f"{cfg[WAV2VEC2]['dtype']} / 1"],
        ["Software", (f"Python {sess[WHISPER].get('python')}, torch {sess[WHISPER].get('torch')}, "
                     f"transformers {sess[WHISPER].get('transformers')}"),
         (f"Python {sess[WAV2VEC2].get('python')}, torch {sess[WAV2VEC2].get('torch')}, "
         f"transformers {sess[WAV2VEC2].get('transformers')}")],
        ["Code commit at test run", (f"`{sess[WHISPER].get('git_commit')}`"
                                    f"{' (working tree dirty)' if sess[WHISPER].get('git_dirty') else ''}"),
         (f"`{sess[WAV2VEC2].get('git_commit')}`"
         f"{' (working tree dirty)' if sess[WAV2VEC2].get('git_dirty') else ''}")],
        ["Test run started (UTC)", sess[WHISPER].get("started_at"), sess[WAV2VEC2].get("started_at")],
    ]))
    a("\nSettings are stored in `results/asr/{dev,test}/predictions_*.run_info.json`; the analysis checks that "
      "they match every prediction row.\n")
    dirty_models = [m for m in MODELS if sess[m].get("git_dirty")]
    if dirty_models:
        commits = sorted({str(sess[m].get("git_commit"))[:7] for m in dirty_models})
        a(f"The run_info for {' and '.join(MODEL_LABELS[m] for m in dirty_models)} recorded commit "
          f"{' / '.join(f'`{c}`' for c in commits)} and a dirty working tree (`git status --porcelain` was "
          "non-empty). That flag is also set by generated or untracked files, such as result files written "
          "during evaluation, so it does not by itself show that the tracked inference code differed from "
          f"commit {' / '.join(f'`{c}`' for c in commits)}.\n")

    a("## 6. Results on the test set\n")
    a("### 6.1 Overall\n")
    a("![Overall WER by condition](figures/overall_wer_by_condition.png)\n")
    rows = []
    for cond in CONDITIONS:
        rows.append([CONDITION_LABELS[cond], _ci_pct(rate(WHISPER, cond)), _ci_pct(rate(WAV2VEC2, cond)),
                     _ci_pp(mdiff(cond)), _pct(rate(WHISPER, cond, metric="cer").estimate),
                     _pct(rate(WAV2VEC2, cond, metric="cer").estimate)])
    a(_table(["Condition", f"{W} WER [95% CI]", f"{V} WER [95% CI]", "Difference (Whisper - Wav2Vec2)",
              f"{W} CER", f"{V} CER"], rows))
    a(f"\nNoisy and denoised rows pool all three noise types and SNRs ({n_test * 9:,} recordings per model).\n")

    a("### 6.2 By noise type and SNR\n")
    a("![WER by SNR and noise type](figures/wer_by_snr_and_noise.png)\n")
    rows = []
    for nt in NOISE_TYPES:
        for s in SNRS:
            rows.append([NOISE_LABELS[nt], f"{s} dB",
                         _pct(rate(WHISPER, "noisy", nt, s).estimate),
                         _pct(rate(WHISPER, "denoised_noisy", nt, s).estimate),
                         _pct(rate(WAV2VEC2, "noisy", nt, s).estimate),
                         _pct(rate(WAV2VEC2, "denoised_noisy", nt, s).estimate),
                         _ci_pp(mdiff("noisy", nt, s))])
    a(_table(["Noise", "SNR", f"{W} noisy", f"{W} denoised", f"{V} noisy", f"{V} denoised",
              "Noisy difference (Whisper - Wav2Vec2) [95% CI]"], rows))
    a(f"\nClean-speech reference: {W} {_pct(wc.estimate)}, {V} {_pct(vc.estimate)}. Confidence intervals for "
      "every cell, and CER for every cell, are in `confidence_intervals.csv` and `final_metrics.csv`.\n")
    a(f"- {V} degrades steeply: its worst cell is {NOISE_LABELS[worst[WAV2VEC2][0]].lower()} at "
      f"{worst[WAV2VEC2][1]} dB ({_pct(rate(WAV2VEC2, 'noisy', *worst[WAV2VEC2]).estimate)}), and it already "
      f"loses accuracy with babble at 20 dB ({_pct(rate(WAV2VEC2, 'noisy', 'speech', '20').estimate)} vs "
      f"{_pct(vc.estimate)} clean).")
    a(f"- {W} stays within one percentage point of its clean WER in {near_clean} of the 6 cells at 20 and 10 dB; "
      f"its worst cell "
      f"is {NOISE_LABELS[worst[WHISPER][0]].lower()} at {worst[WHISPER][1]} dB "
      f"({_pct(rate(WHISPER, 'noisy', *worst[WHISPER]).estimate)}).")
    if both_babble:
        a("- For both models the hardest noise type is babble: competing speech has the same spectral and temporal "
          "structure as the target speech, so the models cannot simply ignore it.")
    else:
        a(f"- The hardest noise type is {NOISE_LABELS[hardest_noise[WHISPER]].lower()} for {W} and "
          f"{NOISE_LABELS[hardest_noise[WAV2VEC2]].lower()} for {V}.")
    n_md_w = sum(mdiff("noisy", nt, s).excludes_null and mdiff("noisy", nt, s).estimate < 0 for nt, s in cells)
    n_md_v = sum(mdiff("noisy", nt, s).excludes_null and mdiff("noisy", nt, s).estimate > 0 for nt, s in cells)
    if n_md_v == 0:
        md_favour = ", favoring Whisper" if n_md_w else ""
    elif n_md_w == 0:
        md_favour = ", favoring Wav2Vec2"
    else:
        md_favour = f" ({n_md_w} favoring Whisper, {n_md_v} favoring Wav2Vec2)"
    a(f"- The nominal paired-bootstrap 95% confidence interval for the WER difference excluded zero in "
      f"{n_md_w + n_md_v} of 9 noisy cells{md_favour}. These cell-level comparisons are exploratory and were "
      "not corrected for multiple comparisons.\n")

    a("### 6.3 Effect of denoising\n")
    a("![Denoising change](figures/denoising_wer_change.png)\n")
    rows = []
    for nt in (*NOISE_TYPES, ALL):
        for s in (*SNRS, ALL):
            if nt != ALL and s == ALL:
                continue
            if nt == ALL and s != ALL:
                continue
            for m in MODELS:
                c, r = change(m, nt, s), change(m, nt, s, rel=True)
                rows.append([NOISE_LABELS[nt], "all" if s == ALL else f"{s} dB", MODEL_LABELS[m],
                             _pct(rate(m, "noisy", nt, s).estimate), _pct(rate(m, "denoised_noisy", nt, s).estimate),
                             _ci_pp(c), _ci_rel(r), _verdict(c)])
    a(_table(["Noise", "SNR", "Model", "Noisy WER", "Denoised WER", "Absolute change [95% CI]",
              "Relative change [95% CI]", "Verdict"], rows))
    a("")
    for m in MODELS:
        helps = [f"{NOISE_LABELS[nt].lower()} {s} dB ({_pp(r.estimate)})" for nt, s, r in sig[m] if r.estimate < 0]
        hurts = [f"{NOISE_LABELS[nt].lower()} {s} dB ({_pp(r.estimate)})" for nt, s, r in sig[m] if r.estimate > 0]
        a(f"- **{MODEL_LABELS[m]}:** the nominal 95% CI excludes zero with lower WER after denoising in "
          f"{len(helps)} of 9 cells{': ' + ', '.join(helps) if helps else ''}; with higher WER in {len(hurts)}"
          f"{': ' + ', '.join(hurts) if hurts else ''}; in the other cells the CI includes zero.")
    a(f"- {exploratory_cells}")
    a(f"- Denoising never closes the gap to clean speech: after denoising, overall WER is still "
      f"{_pct(wd.estimate)} for {W} (clean {_pct(wc.estimate)}) and {_pct(vd.estimate)} for {V} "
      f"(clean {_pct(vc.estimate)}). Spectral gating removes steady noise energy but also distorts speech, and "
      "it cannot separate a competing talker from the target talker.\n")

    a("### 6.4 Speed\n")
    a("![RTF comparison](figures/model_rtf_comparison.png)\n")
    rows = []
    for cond in (*CONDITIONS, ALL):
        rw = _pick(est, estimand="rtf", model=WHISPER, condition=cond)
        rv = _pick(est, estimand="rtf", model=WAV2VEC2, condition=cond)
        rr = _pick(est, estimand="rtf_ratio", condition=cond)
        rows.append([CONDITION_LABELS[cond], f"{rw.estimate:.4f}", f"{rv.estimate:.4f}",
                     f"{rr.estimate:.1f}x [{rr.ci_low:.1f}x, {rr.ci_high:.1f}x]"])
    a(_table(["Condition", f"{W} RTF", f"{V} RTF", "Speed ratio (Whisper RTF / Wav2Vec2 RTF) [95% CI]"], rows))
    a(f"\nOn this GPU, {W} transcribes about {1 / rtf[WHISPER].estimate:.0f} seconds of audio per second and {V} "
      f"about {1 / rtf[WAV2VEC2].estimate:.0f}. Whisper is slower because it generates text one token at a time "
      "with its decoder (and has about 2.5 times as many parameters), while CTC produces the whole transcript in "
      "a single encoder pass. The RTF intervals reflect which utterances were sampled, not run-to-run timing "
      "noise.\n")
    vclean = _pick(est, estimand="rtf", model=WAV2VEC2, condition="clean").estimate
    vnoisy = _pick(est, estimand="rtf", model=WAV2VEC2, condition="noisy").estimate
    if vclean > 1.2 * vnoisy:
        a(f"{V}'s RTF is higher on clean speech ({vclean:.4f}) than on noisy speech ({vnoisy:.4f}) although CTC "
          "cost depends only on audio length. Clean recordings were processed first, and they are the first time "
          f"each utterance length is seen; {V} takes variable-length input, so new input shapes most likely "
          "incur one-off GPU memory-allocation and kernel-selection costs. Whisper pads every input to 30 s and "
          "shows no such effect. The all-conditions speed ratio is therefore the more representative figure.\n")

    a("### 6.5 Hallucination check\n")
    rows = []
    for m in MODELS:
        r = ins.loc[m]
        rows.append([MODEL_LABELS[m], f"`{r.record_id}`", r.ref_words, r.insertions])
    a(_table(["Model", "Record with most inserted words", "Reference words", "Inserted words"], rows))
    wr = ins.loc[WHISPER]
    snr_key = NONE if pd.isna(wr.snr_db) else str(int(wr.snr_db))
    tp = preds["test"]
    cell_pred = tp[(tp.model == WHISPER) & (tp.condition == wr.condition) & (tp.noise_type == wr.noise_type)
                   & (_snr_labels(tp.snr_db) == snr_key)]
    rest = cell_pred[cell_pred.record_id != wr.record_id]
    rest_wer = (rest.substitutions + rest.deletions + rest.insertions).sum() / rest.ref_words.sum()
    where = "clean speech" if snr_key == NONE else \
        f"{CONDITION_LABELS[wr.condition].lower()}, {NOISE_LABELS[wr.noise_type].lower()}, {snr_key} dB"
    a(f"\n{W}'s worst record ({where}) produced {wr.insertions} inserted words for a {wr.ref_words}-word "
      f"reference{' - a decoder hallucination' if wr.insertions > 2 * wr.ref_words else ''}. That single "
      f"recording moves its cell's WER from {_pct(rest_wer)} (without it) to "
      f"{_pct(rate(WHISPER, wr.condition, wr.noise_type, snr_key).estimate)}. Results are reported with every "
      "record included; the bootstrap intervals account for such outliers.\n")

    a("## 7. Limitations\n")
    a("- **Artificially mixed noise.** Noise was added digitally to clean studio-quality audiobook recordings. "
      "Real noisy speech also has reverberation, microphone and codec effects, overlapping conversation, and "
      "speakers who raise their voices in noise (the Lombard effect). Absolute WERs in the field will differ; "
      "the relative comparisons are the more transferable result.")
    a("- **Read speech from one corpus.** LibriSpeech is read English audiobook speech; spontaneous, accented or "
      f"conversational speech is harder. {V} was fine-tuned on LibriSpeech itself, which favours it on the "
      "clean condition.")
    a(f"- **Sample size.** {n_test} test utterances from {preds['test']['speaker'].nunique()} speakers, one noise "
      "segment per utterance and noise type. The bootstrap resamples utterances, not speakers or noise files, "
      "so intervals may be somewhat too narrow if errors cluster by speaker or noise file.")
    a("- **Many cell-level comparisons.** Each model × noise × SNR cell has its own nominal 95% interval and no "
      "correction for multiple comparisons was applied, so cell-level results are exploratory; the pooled "
      "comparisons involve far fewer tests and are less affected.")
    a("- **One denoiser, one setting.** Only `noisereduce` spectral gating at `prop_decrease=0.8` was tested, "
      "and it was not tuned per model. Neural speech enhancement or source separation may behave differently.")
    a("- **One size per model family, greedy decoding.** Larger Whisper models, beam search, or a language "
      "model for Wav2Vec2 would change both accuracy and speed.")
    a("- **Text normalisation choices.** Whisper's English normaliser was used without its British-to-American "
      "spelling map, identically for both models.")
    a(f"- **Speed measured on one setup.** RTF is for one {cfg[WHISPER]['device_name']} GPU, float32, batch size 1, "
      "and includes feature extraction but not file loading; batched or CPU inference changes absolute RTF.")
    a("- **Development reuse.** The development set was used for checking the pipeline and freezing settings; "
      "it was not used to tune the models, so its results are a fair consistency check but not independent of "
      "the design decisions.\n")

    a("## 8. Development vs test consistency\n")
    a("![Dev vs test consistency](figures/dev_test_consistency.png)\n")
    rate_rows = cmp_[(cmp_.estimand == "rate") & (cmp_.metric == "wer")]
    corr = np.corrcoef(rate_rows.dev_estimate, rate_rows.test_estimate)[0, 1]
    rows = []
    for m in MODELS:
        for cond in CONDITIONS:
            nt = NONE if cond == "clean" else ALL
            r = _pick(cmp_, estimand="rate", metric="wer", model=m, condition=cond, noise_type=nt, snr_db=nt)
            rows.append([MODEL_LABELS[m], CONDITION_LABELS[cond],
                         f"{_pct(r.dev_estimate)} [{_pct(r.dev_ci_low)}, {_pct(r.dev_ci_high)}]",
                         f"{_pct(r.test_estimate)} [{_pct(r.test_ci_low)}, {_pct(r.test_ci_high)}]",
                         "yes" if r.intervals_overlap else "no"])
    a(_table(["Model", "Condition", "Dev WER [95% CI]", "Test WER [95% CI]", "Intervals overlap"], rows))
    a("\nThe development and test sets use different speakers, utterances and noise files, so their absolute WERs "
      "are not expected to match; what should agree is the ranking of the models and the direction of effects.")
    a(f"\n- WER estimates for all {len(rate_rows)} model x condition x noise x SNR groupings correlate at "
      f"r = {corr:.3f} between development ({n_dev} utterances) and test ({n_test} utterances).")
    def _cells(df):
        return ", ".join(f"{(MODEL_LABELS[r.model] + ' ') if r.model in MODEL_LABELS else ''}"
                         f"{NOISE_LABELS[r.noise_type].lower()} "
                         f"{r.snr_db} dB (dev {_pp(r.dev_estimate)}, test {_ci_pp_cols(r)})"
                         for r in df.itertuples())
    md_dis, dn_dis = md[~md.same_direction.astype(bool)], dn[~dn.same_direction.astype(bool)]
    a(f"- The model ranking under noise is the same in {n_rank_agree} of {len(md)} noisy cells"
      f"{'.' if md_dis.empty else '; it differs in ' + _cells(md_dis) + '.'}")
    a(f"- The direction of the denoising change agrees in {n_dn_agree} of {len(dn)} model x noise x SNR cells"
      f"{'.' if dn_dis.empty else '; it differs in ' + _cells(dn_dis) + '.'}")
    a("- In every disagreeing cell the nominal 95% confidence interval for the test-set difference includes "
      "zero, so none of the main conclusions rests on a cell where dev and test disagree."
      if all_disagree_ns else
      "- In some disagreeing cells the nominal 95% confidence interval for the test-set difference excludes "
      "zero; treat those cells with caution.")
    a("- All dev/test values are in `dev_test_comparison.csv`.\n")

    a("## 9. Practical recommendations\n")
    a(f"1. **Choose {W} when audio may be noisy.** Its noisy-speech WER ({_pct(wn.estimate)}) is about "
      f"{vn.estimate / wn.estimate:.1f}x lower than {V}'s ({_pct(vn.estimate)}), and with music or "
      f"environmental noise at 10 dB SNR or above it stays within {whisper_mild_gap * 100:.1f} pp of its clean WER.")
    clean_similarity = ("are statistically indistinguishable here" if not clean_diff.excludes_null
                        else "differ by only " + _pp(clean_diff.estimate))
    a(f"2. **Choose {V} for clean, controlled audio when speed or compute matter.** On clean speech the two "
      f"models {clean_similarity}, "
      f"and {V} is about {ratio.estimate:.0f}x faster.")
    a(f"3. **Do not rely on spectral-gating denoising as a fix.** {exploratory_cells} Denoising never restored "
      "clean accuracy. A noise-robust "
      "recogniser is worth more than a generic denoiser; any front-end enhancement should be evaluated with "
      "the recogniser that will actually use it.")
    a("4. **Treat competing speech as the critical case.** Babble at 0-10 dB is where both models fail most. "
      "Applications with overlapping talkers (meetings, call centres, public spaces) need close-talking "
      "microphones, speaker separation, or models trained for overlapped speech.")
    a(f"5. **Guard against hallucinations when using {W}.** Check output length against audio duration or use "
      "Whisper's compression-ratio and log-probability safeguards, especially for very noisy input.")
    a("6. **Validate on your own audio.** These results use synthetic mixtures of read speech; collect a small "
      "labelled sample of real target-domain recordings before deployment.\n")

    a("## 10. Files and reproduction\n")
    a(_table(["File", "Contents"], [
        ["`final_metrics.csv`", ("Corpus-level WER, CER, RTF and S/D/I counts for every model x split x condition x "
                                "noise type x SNR grouping (`level` says which grouping)")],
        ["`confidence_intervals.csv`", ("Paired bootstrap estimates and 95% CIs: rates, denoising changes "
                                       "(absolute and relative), model differences, RTF and speed ratio, both splits")],
        ["`dev_test_comparison.csv`", "Development and test estimates side by side, with direction agreement"],
        ["`figures/*.png`", "The five figures in this report"],
    ]))
    a("\n```bash\npython -m asr_evaluation.analyze_results            # reads results/asr/, writes reports/asr/\n"
      "python -m pytest tests/                                # offline tests\n```\n")
    a(f"The analysis only reads the saved predictions; it runs no models. Bootstrap: {n_boot:,} replicates, "
      f"seed {seed}; re-running produces identical numbers.")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- main
def run_analysis(results_dir: Path = Path("results/asr"), reports_dir: Path = Path("reports/asr"),
                 n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED,
                 data_summary_path: Path | None = Path("results/data_summary.json"),
                 expected_utterances: dict[str, int] | None = None, figures: bool = True) -> dict:
    expected_utterances = expected_utterances or {}
    preds, infos = {}, {}
    for split in ev.SPLITS:
        preds[split], infos[split] = load_split(results_dir, split, expected_utterances.get(split))
    normalizers = {p["normalizer_id"].iloc[0] for p in preds.values()}
    if len(normalizers) != 1:
        ev._fail("Dev and test were scored with different text normalizers", normalizers)
    for m in MODELS:
        dev_cfg, test_cfg = infos["dev"][m]["config"], infos["test"][m]["config"]
        for k in ("resolved_commit", "decoding", "dtype", "device_name"):
            if dev_cfg.get(k) != test_cfg.get(k):
                ev._fail(f"{m}: {k} differs between dev and test runs", [dev_cfg.get(k), test_cfg.get(k)])

    estimates = pd.concat([compute_estimates(preds[s], s, n_boot, seed) for s in ev.SPLITS], ignore_index=True)
    metrics = final_metrics(preds)
    comparison = dev_test_comparison(estimates)
    data_summary = None
    if data_summary_path is not None and Path(data_summary_path).is_file():
        data_summary = json.loads(Path(data_summary_path).read_text())

    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(reports_dir / "final_metrics.csv", index=False)
    estimates.to_csv(reports_dir / "confidence_intervals.csv", index=False)
    comparison.to_csv(reports_dir / "dev_test_comparison.csv", index=False)
    written = [reports_dir / f for f in ("final_metrics.csv", "confidence_intervals.csv", "dev_test_comparison.csv")]
    if figures:
        written += make_figures(estimates, infos, reports_dir / "figures")
    report = build_report(estimates, metrics, comparison, preds, infos, data_summary, n_boot, seed)
    (reports_dir / "final_results.md").write_text(report)
    written.append(reports_dir / "final_results.md")
    return {"written": written, "estimates": estimates, "metrics": metrics, "comparison": comparison}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=Path("results/asr"))
    p.add_argument("--reports-dir", type=Path, default=Path("reports/asr"))
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--data-summary", type=Path, default=Path("results/data_summary.json"))
    args = p.parse_args(argv)
    if args.n_boot < 100:
        raise SystemExit("--n-boot must be at least 100")
    try:
        result = run_analysis(args.results_dir, args.reports_dir, args.n_boot, args.seed, args.data_summary)
    except ev.ValidationError as exc:
        raise SystemExit(f"Validation failed: {exc}") from exc
    for path in result["written"]:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
