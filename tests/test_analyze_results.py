"""Offline tests for asr_evaluation.analyze_results on small synthetic result folders."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from asr_evaluation import analyze_results as ar
from asr_evaluation import evaluate_asr as ev

N_DEV, N_TEST = 4, 6
SIZES = {"dev": N_DEV, "test": N_TEST}
CELLS = [("clean", "none", None)] + [(c, nt, s) for c in ("noisy", "denoised_noisy")
                                       for nt in ev.NOISE_TYPES for s in ev.SNRS_DB]


def default_errors(model, split, cond, nt, snr, i):
    """Deterministic, varied error counts: noise and Wav2Vec2 hurt, denoising helps a little."""
    base = 1 + i % 3
    if cond != "clean":
        base += {20: 1, 10: 2, 0: 5}[snr] * (3 if model == ar.WAV2VEC2 else 1)
        base -= 1 if cond == "denoised_noisy" and snr == 0 else 0
    return {"ref_words": 20, "substitutions": base, "deletions": i % 2, "insertions": 1 if nt == "speech" else 0}


def write_results(root: Path, errors=default_errors, sizes=SIZES, infer=None) -> Path:
    infer = infer or {ar.WHISPER: 0.2, ar.WAV2VEC2: 0.01}
    for split, n in sizes.items():
        (root / split).mkdir(parents=True, exist_ok=True)
        for model in ar.MODELS:
            rows = []
            for i in range(n):
                utt = f"{split}-{i:03d}"
                for cond, nt, snr in CELLS:
                    e = errors(model, split, cond, nt, snr, i)
                    hits = e["ref_words"] - e["substitutions"] - e["deletions"]
                    rows.append({
                        "record_id": ev.make_record_id(split, cond, utt, nt, snr), "model": model, "split": split,
                        "utt_id": utt, "speaker": str(i % 2), "condition": cond, "noise_type": nt,
                        "snr_db": "" if snr is None else snr, "audio_path": f"{utt}.wav",
                        "reference_raw": f"REF {utt}", "hypothesis_raw": "hyp", "reference_norm": f"ref {utt}",
                        "hypothesis_norm": "hyp", **e, "hits": hits,
                        "ref_chars": e["ref_words"] * 5, "char_hits": hits * 5,
                        "char_substitutions": e["substitutions"] * 2, "char_deletions": e["deletions"] * 3,
                        "char_insertions": e["insertions"] * 4, "audio_seconds": 5.0 + i,
                        "inference_seconds": infer[model] * (5.0 + i), "device": "cuda:0",
                        "dtype": "torch.float32", "device_name": "Test GPU", "normalizer_id": "norm-v1",
                        "completed_at": "2026-01-01T00:00:00+00:00",
                    })
            path = ar.prediction_path(root, split, model)
            pd.DataFrame(rows)[ev.PREDICTION_COLUMNS].to_csv(path, index=False)
            config = {"model_key": model, "model_id": f"org/{model}", "revision_requested": "abc",
                      "resolved_commit": "abc", "decoding": {"x": 1}, "device": "cuda:0", "dtype": "torch.float32",
                      "device_name": "Test GPU", "normalizer_id": "norm-v1", "split": split, "selection": "full",
                      "conditions": list(ev.CONDITIONS), "sample_rate": 16000}
            session = {"started_at": "2026-01-01T00:00:00+00:00", "python": "3.13", "torch": "2", "transformers": "5",
                       "git_commit": "deadbeef", "git_dirty": False}
            ev.run_info_path(path).write_text(json.dumps({"config": config, "sessions": [session]}))
    return root


def _load(root, split="test"):
    return ar.load_split(root, split, SIZES[split])[0]


def _pick(est, **kw):
    return ar._pick(est, **kw)


# --------------------------------------------------------------------------- aggregation
def test_rates_are_corpus_level_not_mean_of_utterances(tmp_path):
    def errors(model, split, cond, nt, snr, i):
        # utterance 0: 2 of 2 words wrong; others: 0 of 18 -> corpus WER differs from mean per-utterance WER
        return {"ref_words": 2 if i == 0 else 18, "substitutions": 2 if i == 0 else 0, "deletions": 0,
                "insertions": 0}
    pred = _load(write_results(tmp_path, errors))
    est = ar.compute_estimates(pred, "test", n_boot=200, seed=1)
    clean = _pick(est, estimand="rate", metric="wer", model=ar.WHISPER, condition="clean")
    assert clean.estimate == pytest.approx(2 / (2 + 18 * (N_TEST - 1)))
    per_utt_mean = np.mean([1.0] + [0.0] * (N_TEST - 1))
    assert clean.estimate != pytest.approx(per_utt_mean)


def test_estimates_match_final_metrics(tmp_path):
    preds = {s: _load(write_results(tmp_path), s) for s in ev.SPLITS}
    metrics = ar.final_metrics(preds)
    est = ar.compute_estimates(preds["test"], "test", n_boot=200, seed=1)
    for cond, nt, snr in (("noisy", "speech", "0"), ("denoised_noisy", "music", "20")):
        m = metrics[(metrics.split == "test") & (metrics.model == ar.WAV2VEC2) & (metrics.condition == cond)
                    & (metrics.noise_type == nt) & (metrics.snr_db == snr)].iloc[0]
        e = _pick(est, estimand="rate", metric="wer", model=ar.WAV2VEC2, condition=cond, noise_type=nt, snr_db=snr)
        assert e.estimate == pytest.approx(m.wer)
        assert m.errors == m.substitutions + m.deletions + m.insertions
    overall = _pick(est, estimand="rate", metric="cer", model=ar.WHISPER, condition="noisy", noise_type="all",
                    snr_db="all")
    m = metrics[(metrics.split == "test") & (metrics.model == ar.WHISPER) & (metrics.level == "condition")
                & (metrics.condition == "noisy")].iloc[0]
    assert overall.estimate == pytest.approx(m.cer)


def test_denoising_change_model_difference_and_rtf_formulas(tmp_path):
    pred = _load(write_results(tmp_path))
    est = ar.compute_estimates(pred, "test", n_boot=200, seed=1)

    def rate(model, cond, nt="all", snr="all"):
        return _pick(est, estimand="rate", metric="wer", model=model, condition=cond, noise_type=nt,
                     snr_db=snr).estimate

    for model in ar.MODELS:
        n, d = rate(model, "noisy", "noise", "0"), rate(model, "denoised_noisy", "noise", "0")
        abs_ = _pick(est, estimand="denoising_change_abs", metric="wer", model=model, noise_type="noise", snr_db="0")
        rel = _pick(est, estimand="denoising_change_rel", metric="wer", model=model, noise_type="noise", snr_db="0")
        assert abs_.estimate == pytest.approx(d - n) and abs_.estimate < 0
        assert rel.estimate == pytest.approx((d - n) / n)
    diff = _pick(est, estimand="model_difference", metric="wer", condition="noisy", noise_type="all", snr_db="all")
    assert diff.estimate == pytest.approx(rate(ar.WHISPER, "noisy") - rate(ar.WAV2VEC2, "noisy"))
    rtf_w = _pick(est, estimand="rtf", model=ar.WHISPER, condition="all")
    ratio = _pick(est, estimand="rtf_ratio", condition="all")
    assert rtf_w.estimate == pytest.approx(0.2)
    assert ratio.estimate == pytest.approx(20.0)
    assert ratio.null_value == 1.0 and ratio.excludes_null


# --------------------------------------------------------------------------- bootstrap
def test_bootstrap_weights_are_deterministic_and_valid():
    a = ar.bootstrap_weights(7, 50, seed=3)
    assert a.shape == (50, 7)
    assert (a.sum(axis=1) == 7).all()  # each replicate draws n utterances
    assert np.array_equal(a, ar.bootstrap_weights(7, 50, seed=3))
    assert not np.array_equal(a, ar.bootstrap_weights(7, 50, seed=4))


def test_compute_estimates_is_deterministic_for_a_seed(tmp_path):
    pred = _load(write_results(tmp_path))
    a = ar.compute_estimates(pred, "test", n_boot=300, seed=11)
    b = ar.compute_estimates(pred, "test", n_boot=300, seed=11)
    pd.testing.assert_frame_equal(a, b)
    c = ar.compute_estimates(pred, "test", n_boot=300, seed=12)
    assert np.allclose(a.estimate, c.estimate)  # point estimates never depend on the seed
    assert not np.allclose(a.ci_low.fillna(0), c.ci_low.fillna(0))


def test_bootstrap_matches_a_manual_paired_resample(tmp_path):
    pred = _load(write_results(tmp_path))
    n_boot, seed = 250, 5
    est = ar.compute_estimates(pred, "test", n_boot=n_boot, seed=seed)
    data = ar.utterance_data(pred)
    w = ar.bootstrap_weights(len(data.utts), n_boot, seed)

    def reps(model, cond):
        keys = data.keys(model, cond, "speech", "10")
        err = sum(data.cells[k]["w_err"] for k in keys)
        ref = sum(data.cells[k]["w_ref"] for k in keys)
        return (w @ err) / (w @ ref)

    manual = reps(ar.WAV2VEC2, "denoised_noisy") - reps(ar.WAV2VEC2, "noisy")
    row = _pick(est, estimand="denoising_change_abs", metric="wer", model=ar.WAV2VEC2, noise_type="speech",
                snr_db="10")
    assert (row.ci_low, row.ci_high) == pytest.approx(tuple(np.percentile(manual, [2.5, 97.5])))


def test_pairing_is_preserved_across_conditions_and_models(tmp_path):
    def errors(model, split, cond, nt, snr, i):
        # Identical errors for both models and for noisy vs denoised, but varying across utterances.
        return {"ref_words": 10 + i, "substitutions": i % 4, "deletions": (i * 3) % 5, "insertions": i % 2}
    pred = _load(write_results(tmp_path, errors))
    est = ar.compute_estimates(pred, "test", n_boot=400, seed=2)
    rate = _pick(est, estimand="rate", metric="wer", model=ar.WHISPER, condition="noisy", noise_type="all",
                 snr_db="all")
    assert rate.ci_high - rate.ci_low > 0.01  # the resampling does vary the rate ...
    for kw in ({"estimand": "denoising_change_abs", "model": ar.WHISPER},
               {"estimand": "model_difference", "condition": "noisy"},
               {"estimand": "model_difference", "condition": "denoised_noisy"}):
        row = _pick(est, metric="wer", noise_type="all", snr_db="all", **kw)
        # ... but a paired difference of identical systems is exactly zero in every replicate.
        assert row.estimate == 0 and row.ci_low == 0 and row.ci_high == 0
        assert not row.excludes_null


# --------------------------------------------------------------------------- validation
def test_incomplete_results_are_rejected(tmp_path):
    root = write_results(tmp_path)
    path = ar.prediction_path(root, "test", ar.WHISPER)
    df = pd.read_csv(path, keep_default_na=False)
    df.iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ev.ValidationError, match="Incomplete test results"):
        ar.load_split(root, "test", N_TEST)


def test_missing_model_file_is_rejected(tmp_path):
    root = write_results(tmp_path)
    ar.prediction_path(root, "dev", ar.WAV2VEC2).unlink()
    with pytest.raises(ev.ValidationError, match="Missing dev prediction files"):
        ar.load_split(root, "dev", N_DEV)


def test_unpaired_records_are_rejected(tmp_path):
    pred = _load(write_results(tmp_path))
    bad = pred.copy()
    i = bad.index[(bad.model == ar.WAV2VEC2) & (bad.condition == "clean")][0]
    bad.loc[i, "utt_id"] = "test-999"
    with pytest.raises(ev.ValidationError, match="not paired"):
        ar.validate_pairing(bad)


def test_mismatched_references_are_rejected(tmp_path):
    pred = _load(write_results(tmp_path))
    bad = pred.copy()
    bad.loc[bad.index[0], "reference_norm"] = "something else"
    with pytest.raises(ev.ValidationError, match="references differ"):
        ar.validate_pairing(bad)


def test_run_info_missing_or_mismatched_is_rejected(tmp_path):
    root = write_results(tmp_path)
    info_path = ev.run_info_path(ar.prediction_path(root, "test", ar.WHISPER))
    info = json.loads(info_path.read_text())
    info["config"]["device_name"] = "Other GPU"
    info_path.write_text(json.dumps(info))
    with pytest.raises(ev.ValidationError, match="does not match its predictions"):
        ar.load_split(root, "test", N_TEST)
    info_path.unlink()
    with pytest.raises(ev.ValidationError, match="is missing"):
        ar.load_split(root, "test", N_TEST)


# --------------------------------------------------------------------------- end to end
def _digest(paths):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def test_full_analysis_writes_outputs_and_is_reproducible(tmp_path):
    results = write_results(tmp_path / "results")
    inputs = sorted(results.rglob("*"))
    inputs = [p for p in inputs if p.is_file()]
    before = _digest(inputs)

    out1 = ar.run_analysis(results, tmp_path / "r1", n_boot=200, seed=9, data_summary_path=None,
                           expected_utterances=SIZES)
    ar.run_analysis(results, tmp_path / "r2", n_boot=200, seed=9, data_summary_path=None,
                           expected_utterances=SIZES, figures=False)

    names = {p.name for p in out1["written"]}
    assert {"final_results.md", "final_metrics.csv", "confidence_intervals.csv", "dev_test_comparison.csv",
            "overall_wer_by_condition.png", "wer_by_snr_and_noise.png", "denoising_wer_change.png",
            "model_rtf_comparison.png", "dev_test_consistency.png"} <= names
    for p in out1["written"]:
        assert p.stat().st_size > 0
    for name in ("final_metrics.csv", "confidence_intervals.csv", "dev_test_comparison.csv", "final_results.md"):
        assert (tmp_path / "r1" / name).read_bytes() == (tmp_path / "r2" / name).read_bytes()

    report = (tmp_path / "r1" / "final_results.md").read_text()
    for heading in ("## 1. The problem", "## 2. Dataset and experimental design", "## 3. Models (inference only)",
                    "## 4. Metrics", "## 5. Setup", "## 7. Limitations", "## 9. Practical recommendations"):
        assert heading in report
    assert "WER = (S + D + I) / N" in report and "RTF = total inference seconds / total audio seconds" in report
    assert "no model was trained or fine-tuned" in report

    ci = pd.read_csv(tmp_path / "r1" / "confidence_intervals.csv")
    assert set(ci.split) == {"dev", "test"}
    assert (ci.ci_low <= ci.estimate + 1e-12).all() and (ci.estimate <= ci.ci_high + 1e-12).all()
    cmp_ = pd.read_csv(tmp_path / "r1" / "dev_test_comparison.csv")
    assert {"dev_estimate", "test_estimate", "same_direction", "intervals_overlap"} <= set(cmp_.columns)

    assert _digest(inputs) == before  # raw predictions and run_info files are never modified


def test_cli_rejects_too_few_bootstrap_replicates():
    with pytest.raises(SystemExit, match="at least 100"):
        ar.main(["--n-boot", "10"])
