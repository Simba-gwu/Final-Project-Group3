"""
Analysis of the denoising-strength experiment (development data only).

Reads the full prediction files written by `python -m asr_evaluation.evaluate_strength run` (smoke runs are
never read), re-verifies them against the strength manifest, and writes:

  reports/denoising_strength/strength_metrics.csv      corpus WER / CER with 95% CIs, per model and strength
  reports/denoising_strength/strength_differences.csv  0.5 - 0.8 and 1.0 - 0.8 in pp with paired 95% CIs
  reports/denoising_strength/strength_results.md       short report with the recommendation

  python -m asr_evaluation.analyze_strength

Corpus-level rates: word (character) errors and reference words (characters) are summed over all records in
a group before dividing. Uncertainty: percentile intervals from a paired cluster bootstrap that resamples
speakers with replacement; one weight matrix is applied to every model, strength and subgroup, so each
speaker's utterances and matched conditions stay together and all differences are paired.

No model is loaded and no prediction file is modified.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from asr_evaluation import analyze_results as ar
from asr_evaluation import build_strength_manifest as bsm
from asr_evaluation import evaluate_asr as ev
from asr_evaluation import evaluate_strength as es

DEFAULT_REPORTS_DIR = Path("reports/denoising_strength")
DEFAULT_N_BOOT = 10_000
DEFAULT_SEED = ar.DEFAULT_SEED  # 6312, as in the main analysis
BASELINE = bsm.BASELINE_STRENGTH  # "0.8"
ALTERNATIVES = tuple(s for s in bsm.STRENGTHS if s != BASELINE)  # ("0.5", "1.0")
MODELS = tuple(es.PINNED_REVISIONS)
MEAN = "mean"  # equal-weight mean of the two models' corpus rates
ALL = "all"
MODEL_LABELS = {"whisper-small": "Whisper Small", "wav2vec2-base-960h": "Wav2Vec2 Base 960h",
                MEAN: "Mean of both models"}
NOISE_LABELS = {"speech": "Babble (speech)", "music": "Music", "noise": "Environmental noise", ALL: "All"}
METRICS = {"wer": ("word_errors", "ref_words"), "cer": ("char_errors", "ref_chars")}
REPRODUCE = "python -m asr_evaluation.analyze_strength"


# --------------------------------------------------------------------------- loading and verification
def load_verified(manifest_path: Path = es.DEFAULT_MANIFEST,
                  pred_dir: Path = es.OUTPUT_DIR, expected_keys: int = bsm.EXPECTED_KEYS) -> pd.DataFrame:
    """Full (non-smoke) predictions for both models, verified against the manifest and their run_info."""
    manifest = es.load_strength_manifest(manifest_path, expected_keys)
    paths = [pred_dir / f"predictions_{m}.csv" for m in MODELS]
    for p in paths:
        if "smoke" in p.parts or not p.is_file():
            ev._fail(f"Full prediction file not found (smoke runs are not used): {p}")
    manifest_sha = es.file_sha256(manifest_path)
    for model, p in zip(MODELS, paths):
        info_path = ev.run_info_path(p)
        if not info_path.is_file():
            ev._fail(f"{info_path} is missing; the configuration behind {p} is unknown")
        cfg = json.loads(info_path.read_text())["config"]
        expected = {"model_key": model, "revision_requested": es.PINNED_REVISIONS[model],
                    "resolved_commit": es.PINNED_REVISIONS[model], "split": bsm.SPLIT, "selection": "full",
                    "conditions": [bsm.CONDITION]}
        wrong = {k: (cfg.get(k), v) for k, v in expected.items() if cfg.get(k) != v}
        exp = cfg.get("experiment", {})
        if exp.get("manifest_sha256") != manifest_sha:
            wrong["manifest_sha256"] = (exp.get("manifest_sha256"), manifest_sha)
        if wrong:
            ev._fail(f"{info_path} does not match the expected run (found, expected): {wrong}")
    pred = es.load_strength_predictions(paths)
    es.verify_predictions(pred, manifest, MODELS)
    pred["word_errors"] = pred["substitutions"] + pred["deletions"] + pred["insertions"]
    pred["char_errors"] = pred["char_substitutions"] + pred["char_deletions"] + pred["char_insertions"]
    pred["snr_db"] = pred["snr_db"].astype(int).astype(str)
    return pred


# --------------------------------------------------------------------------- speaker cluster bootstrap
class SpeakerBootstrap:
    """Per-speaker error and reference sums for every (model, strength, noise, SNR) cell, and one shared
    (n_boot x n_speakers) matrix of resampling counts."""

    def __init__(self, pred: pd.DataFrame, n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_SEED):
        self.speakers = sorted(pred["speaker"].unique())
        self.n_boot, self.seed = n_boot, seed
        self.weights = ar.bootstrap_weights(len(self.speakers), n_boot, seed)
        quantities = ["word_errors", "ref_words", "char_errors", "ref_chars"]
        sums = (pred.groupby(["model", "prop_decrease", "noise_type", "snr_db", "speaker"])[quantities].sum()
                .unstack("speaker", fill_value=0))
        for q in quantities:
            if list(sums[q].columns) != self.speakers:
                ev._fail("Speaker columns are not aligned across cells")
        self.cells = {key: {q: row[q].to_numpy(dtype=float) for q in quantities} for key, row in sums.iterrows()}
        self.n_records = pred.groupby(["model", "prop_decrease", "noise_type", "snr_db"]).size().to_dict()

    def _keys(self, model, strength, noise_type, snr):
        return [k for k in self.cells if k[0] == model and k[1] == strength
                and noise_type in (ALL, k[2]) and snr in (ALL, k[3])]

    def totals(self, model, strength, noise_type=ALL, snr=ALL) -> dict[str, np.ndarray]:
        keys = self._keys(model, strength, noise_type, snr)
        if not keys:
            ev._fail(f"No predictions for {model} {strength} {noise_type} {snr}")
        return {q: sum(self.cells[k][q] for k in keys) for q in self.cells[keys[0]]}

    def records(self, model, strength, noise_type=ALL, snr=ALL) -> int:
        return sum(self.n_records[k] for k in self._keys(model, strength, noise_type, snr))

    def rate(self, metric, model, strength, noise_type=ALL, snr=ALL) -> tuple[float, np.ndarray]:
        """Corpus rate sum(errors)/sum(reference) and its replicates; model=MEAN averages the two models."""
        if model == MEAN:
            parts = [self.rate(metric, m, strength, noise_type, snr) for m in MODELS]
            return float(np.mean([p[0] for p in parts])), np.mean([p[1] for p in parts], axis=0)
        num_q, den_q = METRICS[metric]
        t = self.totals(model, strength, noise_type, snr)
        return float(t[num_q].sum() / t[den_q].sum()), (self.weights @ t[num_q]) / (self.weights @ t[den_q])


def subgroups() -> list[tuple[str, str, str]]:
    out = [("overall", ALL, ALL)]
    out += [("noise_type", nt, ALL) for nt in ev.NOISE_TYPES]
    out += [("snr", ALL, str(s)) for s in ev.SNRS_DB]
    out += [("cell", nt, str(s)) for nt in ev.NOISE_TYPES for s in ev.SNRS_DB]
    return out


def compute_tables(pred: pd.DataFrame, boot: SpeakerBootstrap) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows, diff_rows = [], []
    for level, nt, snr in subgroups():
        for model in (*MODELS, MEAN):
            rates = {(m, s): boot.rate(m, model, s, nt, snr) for m in METRICS for s in bsm.STRENGTHS}
            for s in bsm.STRENGTHS:
                for metric, (num_q, den_q) in METRICS.items():
                    est, reps = rates[(metric, s)]
                    lo, hi = ar.percentile_ci(reps)
                    row = {"level": level, "noise_type": nt, "snr_db": snr, "model": model, "prop_decrease": s,
                           "metric": metric, "estimate": est, "ci_low": lo, "ci_high": hi}
                    if model != MEAN:
                        t = boot.totals(model, s, nt, snr)
                        row.update(n_records=boot.records(model, s, nt, snr), errors=int(t[num_q].sum()),
                                   reference_units=int(t[den_q].sum()))
                    metric_rows.append(row)
            for alt in ALTERNATIVES:
                for metric in METRICS:
                    (b_est, b_reps), (a_est, a_reps) = rates[(metric, BASELINE)], rates[(metric, alt)]
                    lo, hi = ar.percentile_ci(a_reps - b_reps)
                    diff_rows.append({
                        "level": level, "noise_type": nt, "snr_db": snr, "model": model,
                        "comparison": f"{alt} - {BASELINE}", "alternative": alt, "metric": metric,
                        "baseline_estimate": b_est, "alternative_estimate": a_est,
                        "difference_pp": 100 * (a_est - b_est), "ci_low_pp": 100 * lo, "ci_high_pp": 100 * hi,
                        "ci_entirely_below_zero": bool(hi < 0), "ci_entirely_above_zero": bool(lo > 0),
                    })
    meta = {"n_boot": boot.n_boot, "seed": boot.seed, "n_speakers": len(boot.speakers),
            "resampling_unit": "speaker"}
    return pd.DataFrame(metric_rows).assign(**meta), pd.DataFrame(diff_rows).assign(**meta)


def check_point_estimates(pred: pd.DataFrame, metrics: pd.DataFrame) -> None:
    """The bootstrap's point estimates must equal the evaluator's own corpus aggregation."""
    agg = ev.aggregate(pred, ["model", "prop_decrease"]).set_index(["model", "prop_decrease"])
    overall = metrics[(metrics.level == "overall") & (metrics.model != MEAN)]
    for r in overall.itertuples():
        ref = agg.loc[(r.model, r.prop_decrease), r.metric]
        if not np.isclose(r.estimate, ref, rtol=0, atol=1e-12):
            ev._fail(f"Point estimate mismatch for {r.model} {r.prop_decrease} {r.metric}: {r.estimate} != {ref}")


# --------------------------------------------------------------------------- decision rule
def recommend(diffs: pd.DataFrame) -> dict:
    """Shared recommendation: equal-weight mean overall WER. Switch from 0.8 only to an alternative with lower
    mean WER whose paired interval for the change lies entirely below zero; if both qualify, the lower mean
    WER wins; otherwise 0.8 is retained."""
    d = diffs[(diffs.level == "overall") & (diffs.model == MEAN) & (diffs.metric == "wer")].set_index("alternative")
    qualifying = [a for a in ALTERNATIVES
                  if d.loc[a, "alternative_estimate"] < d.loc[a, "baseline_estimate"]
                  and d.loc[a, "ci_entirely_below_zero"]]
    choice = min(qualifying, key=lambda a: d.loc[a, "alternative_estimate"]) if qualifying else BASELINE
    return {"recommended": choice, "qualifying": qualifying, "changed": choice != BASELINE,
            "evidence": {a: d.loc[a].to_dict() for a in ALTERNATIVES}}


# --------------------------------------------------------------------------- report
def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def _pp(x: float) -> str:
    return f"{x:+.2f} pp"


def _ci_pct(est, lo, hi) -> str:
    return f"{_pct(est)} [{_pct(lo)}, {_pct(hi)}]"


def _ci_pp(r) -> str:
    return f"{_pp(r.difference_pp)} [{_pp(r.ci_low_pp)}, {_pp(r.ci_high_pp)}]"


def _table(headers: Sequence[str], rows: Sequence[Sequence]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def _interval_phrase(r) -> str:
    if r.ci_entirely_below_zero:
        return "interval entirely below zero"
    if r.ci_entirely_above_zero:
        return "interval entirely above zero"
    return "interval includes zero"


def build_report(pred: pd.DataFrame, metrics: pd.DataFrame, diffs: pd.DataFrame, decision: dict,
                 boot: SpeakerBootstrap) -> str:
    n_utts, n_spk, n_keys = pred["utt_id"].nunique(), pred["speaker"].nunique(), pred["mixture_key"].nunique()
    n_single = int((pred.groupby("speaker")["utt_id"].nunique() == 1).sum())

    def m(level, model, s, metric, nt=ALL, snr=ALL):
        return metrics[(metrics.level == level) & (metrics.model == model) & (metrics.prop_decrease == s)
                       & (metrics.metric == metric) & (metrics.noise_type == nt) & (metrics.snr_db == snr)].iloc[0]

    def d(level, model, alt, metric, nt=ALL, snr=ALL):
        return diffs[(diffs.level == level) & (diffs.model == model) & (diffs.alternative == alt)
                     & (diffs.metric == metric) & (diffs.noise_type == nt) & (diffs.snr_db == snr)].iloc[0]

    out: list[str] = []
    a = out.append
    rec = decision["recommended"]
    a("# Denoising strength: ASR results on the development sample\n")
    a(f"*Generated by `{REPRODUCE}` from the saved development predictions in "
      f"`{es.OUTPUT_DIR}/`; do not edit by hand.*\n")

    a("## Recommendation\n")
    ev_rows = decision["evidence"]
    if decision["changed"]:
        a(f"**Change the shared denoising strength from {BASELINE} to {rec}.** Its mean overall WER across the "
          f"two models is {_pct(ev_rows[rec]['alternative_estimate'])} versus "
          f"{_pct(ev_rows[rec]['baseline_estimate'])} at {BASELINE}, and the paired 95% interval for the change "
          f"lies entirely below zero.")
    else:
        a(f"**Retain prop_decrease = {BASELINE}.** Neither alternative met the rule for changing it: lower mean "
          "overall WER than 0.8 and a paired 95% interval for the change entirely below zero.")
    a("")
    a(_table(["Alternative", "Mean WER (alternative)", f"Mean WER ({BASELINE})", "Change [95% CI]",
              "Lower mean WER?", "Interval entirely below zero?", "Qualifies?"],
             [[alt, _pct(e["alternative_estimate"]), _pct(e["baseline_estimate"]),
               f"{_pp(e['difference_pp'])} [{_pp(e['ci_low_pp'])}, {_pp(e['ci_high_pp'])}]",
               "yes" if e["alternative_estimate"] < e["baseline_estimate"] else "no",
               "yes" if e["ci_entirely_below_zero"] else "no",
               "yes" if alt in decision["qualifying"] else "no"] for alt, e in ev_rows.items()]))
    a("")
    a(f"This recommendation is based on **{n_utts} development utterances from {n_spk} speakers** "
      f"({n_keys} noisy mixtures, each denoised at {', '.join(bsm.STRENGTHS)}). No test-split data was used in "
      "this analysis." + (" Because 0.8 is retained, the main evaluation's denoised condition, which used 0.8, "
                          "remains the matching configuration." if not decision["changed"] else
                          " The main evaluation's denoised condition used 0.8, so it would need to be rerun at "
                          f"{rec} for its results to match this recommendation.") + "\n")
    a("Decision rule, fixed before the analysis: the two models get equal weight and the primary metric is "
      "the mean of their overall corpus WERs. Change from 0.8 only if an alternative has lower mean WER and its "
      "paired 95% interval for the change is entirely below zero; if both alternatives qualify, choose the one "
      "with the lower mean WER; otherwise retain 0.8.\n")

    a("## Overall results\n")
    rows = []
    for model in (*MODELS, MEAN):
        for s in bsm.STRENGTHS:
            w, c = m("overall", model, s, "wer"), m("overall", model, s, "cer")
            rows.append([MODEL_LABELS[model], s, _ci_pct(w.estimate, w.ci_low, w.ci_high),
                         _ci_pct(c.estimate, c.ci_low, c.ci_high)])
    a(_table(["Model", "prop_decrease", "WER [95% CI]", "CER [95% CI]"], rows))
    a("")
    a(f"### Change relative to {BASELINE}\n")
    rows = []
    for model in (*MODELS, MEAN):
        for alt in ALTERNATIVES:
            rows.append([MODEL_LABELS[model], f"{alt} - {BASELINE}", _ci_pp(d("overall", model, alt, "wer")),
                         _ci_pp(d("overall", model, alt, "cer"))])
    a(_table(["Model", "Comparison", "WER change [95% CI]", "CER change [95% CI]"], rows))
    a("\nNegative values mean fewer errors than at 0.8.\n")

    a("### Per-model trade-offs\n")
    for model in MODELS:
        parts = []
        for alt in ALTERNATIVES:
            w, c = d("overall", model, alt, "wer"), d("overall", model, alt, "cer")
            parts.append(f"at {alt}, WER changes by {_pp(w.difference_pp)} ({_interval_phrase(w)}) and CER by "
                         f"{_pp(c.difference_pp)} ({_interval_phrase(c)})")
        a(f"- **{MODEL_LABELS[model]}:** " + "; ".join(parts) + ".")
    best = {model: min(bsm.STRENGTHS, key=lambda s, model=model: m("overall", model, s, "wer").estimate)
            for model in MODELS}
    if len(set(best.values())) > 1:
        a(f"- The models' lowest point-estimate WERs occur at different strengths "
          f"({', '.join(f'{MODEL_LABELS[k]}: {v}' for k, v in best.items())}), so a shared setting is a "
          "compromise between them.")
    else:
        a(f"- Both models have their lowest point-estimate WER at {next(iter(best.values()))}.")
    a("")

    a("## Subgroups (exploratory)\n")
    a("These subgroup comparisons are exploratory. Each has its own nominal 95% interval, the intervals were not "
      "corrected for multiple comparisons, and each subgroup contains only a third (noise type or SNR) or a "
      "ninth (cell) of the records. They are shown to describe where the strengths differ, not to support the "
      "recommendation. Full cell-level values are in `strength_metrics.csv` and `strength_differences.csv`.\n")
    for level, label, groups in (("noise_type", "By noise type", [(nt, ALL) for nt in ev.NOISE_TYPES]),
                                 ("snr", "By SNR", [(ALL, str(s)) for s in ev.SNRS_DB])):
        a(f"### {label}: WER\n")
        rows = []
        for nt, snr in groups:
            name = NOISE_LABELS[nt] if level == "noise_type" else f"{snr} dB"
            for model in MODELS:
                rows.append([name, MODEL_LABELS[model],
                             *(_pct(m(level, model, s, "wer", nt, snr).estimate) for s in bsm.STRENGTHS),
                             *(_ci_pp(d(level, model, alt, "wer", nt, snr)) for alt in ALTERNATIVES)])
        a(_table(["Subgroup", "Model", *(f"WER {s}" for s in bsm.STRENGTHS),
                  *(f"{alt} - {BASELINE} [95% CI]" for alt in ALTERNATIVES)], rows))
        a("")

    a("## Data and verification\n")
    a(f"- **Inputs:** `{es.OUTPUT_DIR}/predictions_whisper-small.csv` and "
      f"`predictions_wav2vec2-base-960h.csv`, built from `{es.DEFAULT_MANIFEST}`. The smoke runs in "
      f"`{es.OUTPUT_DIR}/smoke/` are not used.")
    a(f"- **Design:** {n_keys} development mixtures ({n_utts} utterances x 3 noise types x 3 SNRs of 0, 10 and "
      f"20 dB), each denoised with noisereduce spectral gating at prop_decrease {', '.join(bsm.STRENGTHS)}; "
      f"{len(pred):,} predictions in total ({len(pred) // len(MODELS):,} per model). Models: Whisper Small "
      f"(`{es.PINNED_REVISIONS['whisper-small'][:7]}`) and Wav2Vec2 Base 960h "
      f"(`{es.PINNED_REVISIONS['wav2vec2-base-960h'][:7]}`), greedy decoding, same settings for all strengths.")
    a("- **Checks before analysis:** each run_info names the pinned revision, the dev split, the full selection "
      "and the SHA-256 of the current manifest; every model has exactly one prediction per strength and "
      "mixture; mixture keys and reference transcripts are identical across strengths and models; all rows are "
      "dev; one text normalizer and one device per model. The analysis stops if any check fails.\n")

    a("## Method\n")
    a("- **Metrics:** corpus-level WER and CER. Word (character) substitutions, deletions and insertions and "
      "reference word (character) counts are summed over all records in a group before dividing; per-clip "
      "rates are never averaged. References and hypotheses use the main evaluation's text normaliser.")
    a("- **Equal model weight:** the mean-of-models rate is the average of the two models' corpus rates, "
      "computed within each bootstrap replicate.")
    a(f"- **Uncertainty:** 95% percentile intervals from a paired cluster bootstrap with {boot.n_boot:,} "
      f"replicates (seed {boot.seed}). Each replicate draws the {len(boot.speakers)} speakers with replacement "
      "and keeps all of each drawn speaker's utterances, noise conditions, strengths and both models together, "
      "using the same draw for every quantity. Differences are therefore paired, and the intervals reflect "
      "variation between speakers, not only between clips.")
    a("- **Differences** are alternative minus 0.8, in percentage points (pp).\n")

    a("## Limitations\n")
    a(f"- **Small sample.** {n_utts} utterances from {n_spk} speakers; {n_single} speakers "
      "contribute one utterance. With this few clusters, percentile intervals can be somewhat too narrow, and "
      "differences of a few tenths of a point are not resolvable.")
    a("- **Development data only.** The setting is chosen on the same development utterances that are scored "
      "here, so the selected setting's development WER is slightly optimistic, and the comparison has not "
      "been repeated on held-out data.")
    a("- **One denoiser.** Only noisereduce spectral gating was varied; other enhancement methods may behave "
      "differently. Synthetic noise mixtures of read speech limit transfer to real recordings.\n")

    a("## Reproduction\n")
    a("```bash")
    a("python -m asr_evaluation.build_strength_manifest            # Task 1: matched manifest under data/asr/")
    a("python -m asr_evaluation.evaluate_strength run --model whisper-small        # Task 2 (GPU)")
    a("python -m asr_evaluation.evaluate_strength run --model wav2vec2-base-960h")
    a(f"{REPRODUCE}                    # this report and its tables (no GPU)")
    a("```\n")
    return "\n".join(out)


# --------------------------------------------------------------------------- driver
def run_analysis(manifest: Path, pred_dir: Path, reports_dir: Path, n_boot: int, seed: int,
                 expected_keys: int = bsm.EXPECTED_KEYS) -> dict:
    pred = load_verified(manifest, pred_dir, expected_keys)
    boot = SpeakerBootstrap(pred, n_boot, seed)
    metrics, diffs = compute_tables(pred, boot)
    check_point_estimates(pred, metrics)
    decision = recommend(diffs)
    reports_dir.mkdir(parents=True, exist_ok=True)
    written = {"metrics": reports_dir / "strength_metrics.csv", "differences": reports_dir / "strength_differences.csv",
               "report": reports_dir / "strength_results.md"}
    metrics.to_csv(written["metrics"], index=False)
    diffs.to_csv(written["differences"], index=False)
    written["report"].write_text(build_report(pred, metrics, diffs, decision, boot))
    return {"decision": decision, "written": written, "metrics": metrics, "diffs": diffs}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, default=es.DEFAULT_MANIFEST)
    p.add_argument("--predictions-dir", type=Path, default=es.OUTPUT_DIR)
    p.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args(argv)
    if args.n_boot < 1000:
        raise SystemExit("--n-boot must be at least 1000")
    try:
        result = run_analysis(args.manifest, args.predictions_dir, args.reports_dir, args.n_boot, args.seed)
    except ev.ValidationError as exc:
        raise SystemExit(f"Validation failed: {exc}") from exc
    for path in result["written"].values():
        print(f"wrote {path}")
    print(f"recommended prop_decrease: {result['decision']['recommended']} "
          f"(qualifying alternatives: {result['decision']['qualifying'] or 'none'})")


if __name__ == "__main__":
    main()
