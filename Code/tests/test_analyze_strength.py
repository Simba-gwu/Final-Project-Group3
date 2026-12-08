"""Offline tests for asr_evaluation.analyze_strength (synthetic data; no model, GPU or real predictions)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from asr_evaluation import analyze_strength as ast
from asr_evaluation import build_strength_manifest as bsm
from asr_evaluation import evaluate_asr as ev
from asr_evaluation import evaluate_strength as es
from tests.test_evaluate_strength import FakeNormalizer, FakeTranscriber
from tests.test_strength_manifest import N_KEYS, _build, make_inputs


# --------------------------------------------------------------------------- synthetic predictions
def _pred(errors: dict | None = None, speakers=("s1", "s2", "s3", "s4")) -> pd.DataFrame:
    """One record per (model, strength, noise, SNR, speaker); 10 reference words / 40 chars each.
    `errors[(model, strength)]` gives word errors per record (chars = 2x words); default 1."""
    rows = []
    for model in ast.MODELS:
        for s in bsm.STRENGTHS:
            for nt in ev.NOISE_TYPES:
                for snr in ev.SNRS_DB:
                    for i, spk in enumerate(speakers):
                        e = (errors or {}).get((model, s), 1)
                        e = e(i) if callable(e) else e
                        rows.append({"model": model, "prop_decrease": s, "noise_type": nt, "snr_db": str(snr),
                                     "speaker": spk, "utt_id": f"{spk}-u", "word_errors": e, "ref_words": 10,
                                     "char_errors": 2 * e, "ref_chars": 40})
    return pd.DataFrame(rows)


def _tables(pred, n_boot=1000, seed=1):
    boot = ast.SpeakerBootstrap(pred, n_boot, seed)
    return boot, *ast.compute_tables(pred, boot)


def _overall(diffs, model, alternative, metric="wer"):
    return diffs[(diffs.level == "overall") & (diffs.model == model) & (diffs.alternative == alternative)
                 & (diffs.metric == metric)].iloc[0]


# --------------------------------------------------------------------------- corpus aggregation
def test_corpus_rate_sums_before_dividing():
    # Speaker s1 has 0 errors on 10 words; s2 has 5 errors on 10 words, but give s2 more words via records.
    pred = _pred({("whisper-small", "0.8"): lambda i: [0, 5, 0, 5][i]})
    pred.loc[(pred.speaker == "s2") & (pred.model == "whisper-small"), "ref_words"] = 50
    _, metrics, _ = _tables(pred)
    w = metrics[(metrics.level == "overall") & (metrics.model == "whisper-small") & (metrics.prop_decrease == "0.8")
                & (metrics.metric == "wer")].iloc[0]
    g = pred[(pred.model == "whisper-small") & (pred.prop_decrease == "0.8")]
    assert w.estimate == pytest.approx(g.word_errors.sum() / g.ref_words.sum())
    assert w.estimate != pytest.approx((g.word_errors / g.ref_words).mean())


def test_mean_of_models_gives_equal_weight():
    pred = _pred({(m, s): (1 if m == "whisper-small" else 3) for m in ast.MODELS for s in bsm.STRENGTHS})
    pred.loc[pred.model == "wav2vec2-base-960h", "ref_words"] = 100  # very different corpus sizes
    _, metrics, _ = _tables(pred)
    get = lambda m: metrics[(metrics.level == "overall") & (metrics.model == m) & (metrics.prop_decrease == "0.8")
                            & (metrics.metric == "wer")].iloc[0].estimate
    assert get(ast.MEAN) == pytest.approx((get("whisper-small") + get("wav2vec2-base-960h")) / 2)


# --------------------------------------------------------------------------- speaker bootstrap
def test_weights_resample_speakers_and_are_seeded():
    pred = _pred()
    a, b = ast.SpeakerBootstrap(pred, 500, 7), ast.SpeakerBootstrap(pred, 500, 7)
    assert a.weights.shape == (500, 4) and (a.weights.sum(axis=1) == 4).all()
    assert np.array_equal(a.weights, b.weights)
    assert not np.array_equal(a.weights, ast.SpeakerBootstrap(pred, 500, 8).weights)


def test_speakers_kept_together_across_conditions():
    # Only speaker s1 makes errors, in every cell. A replicate's WER is then (count of s1) * e / total words,
    # identical for every noise/SNR subgroup: that only holds if a speaker's records move together.
    pred = _pred({k: (lambda i: 4 if i == 0 else 0) for k in [(m, s) for m in ast.MODELS for s in bsm.STRENGTHS]})
    boot = ast.SpeakerBootstrap(pred, 300, 3)
    _, music = boot.rate("wer", "whisper-small", "0.8", "music", "0")
    _, babble = boot.rate("wer", "whisper-small", "0.8", "speech", "20")
    assert np.allclose(music, babble)
    assert np.allclose(music, boot.weights[:, 0] * 4 / (4 * 10))


def test_identical_strengths_give_zero_width_paired_interval():
    _, _, diffs = _tables(_pred())
    r = _overall(diffs, ast.MEAN, "0.5")
    assert r.difference_pp == 0 and r.ci_low_pp == 0 and r.ci_high_pp == 0
    assert not r.ci_entirely_below_zero


def test_paired_difference_is_tighter_than_unpaired():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 8, size=12)
    errors = {(m, s): (lambda i, s=s: int(base[i]) + (0 if s != "1.0" else (i % 2))) for m in ast.MODELS
              for s in bsm.STRENGTHS}
    pred = _pred(errors, speakers=[f"s{i:02d}" for i in range(12)])
    _, metrics, diffs = _tables(pred)
    r = _overall(diffs, "whisper-small", "1.0")
    w = metrics[(metrics.level == "overall") & (metrics.model == "whisper-small") & (metrics.metric == "wer")]
    unpaired = (w.ci_high - w.ci_low).max() * 100
    assert r.ci_high_pp - r.ci_low_pp < unpaired / 2
    assert r.ci_entirely_above_zero


# --------------------------------------------------------------------------- decision rule
def _diffs_for(mean_wer: dict[str, float], ci: dict[str, tuple[float, float]]) -> pd.DataFrame:
    rows = [{"level": "overall", "model": ast.MEAN, "metric": "wer", "alternative": a,
             "baseline_estimate": mean_wer["0.8"], "alternative_estimate": mean_wer[a],
             "difference_pp": 100 * (mean_wer[a] - mean_wer["0.8"]), "ci_low_pp": ci[a][0], "ci_high_pp": ci[a][1],
             "ci_entirely_below_zero": ci[a][1] < 0, "ci_entirely_above_zero": ci[a][0] > 0}
            for a in ast.ALTERNATIVES]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("wer, ci, expected", [
    ({"0.5": .17, "0.8": .17, "1.0": .21}, {"0.5": (-.5, .5), "1.0": (3, 5)}, "0.8"),     # neither qualifies
    ({"0.5": .15, "0.8": .17, "1.0": .21}, {"0.5": (-3, -1), "1.0": (3, 5)}, "0.5"),      # 0.5 qualifies
    ({"0.5": .18, "0.8": .17, "1.0": .14}, {"0.5": (0, 2), "1.0": (-4, -2)}, "1.0"),      # 1.0 qualifies
    ({"0.5": .15, "0.8": .17, "1.0": .14}, {"0.5": (-3, -1), "1.0": (-4, -2)}, "1.0"),    # both: lower mean wins
    ({"0.5": .14, "0.8": .17, "1.0": .15}, {"0.5": (-4, -2), "1.0": (-3, -1)}, "0.5"),    # both: lower mean wins
    ({"0.5": .16, "0.8": .17, "1.0": .21}, {"0.5": (-2, .1), "1.0": (3, 5)}, "0.8"),      # lower, CI touches zero
])
def test_recommendation_rule(wer, ci, expected):
    assert ast.recommend(_diffs_for(wer, ci))["recommended"] == expected


# --------------------------------------------------------------------------- end to end on fixture files
@pytest.fixture
def experiment(tmp_path):
    inputs = make_inputs(tmp_path)
    manifest_path = tmp_path / "strength_manifest.csv"
    _build(inputs).to_csv(manifest_path, index=False)
    manifest = es.load_strength_manifest(manifest_path, expected_keys=N_KEYS)
    pred_dir = tmp_path / "pred"
    for model in ast.MODELS:
        info = {"model_key": model, "model_id": ev.MODELS[model]["model_id"],
                "revision_requested": es.PINNED_REVISIONS[model], "resolved_commit": es.PINNED_REVISIONS[model],
                "decoding": {}, "device": "cpu", "dtype": "torch.float32", "device_name": "cpu"}
        frozen = ev.frozen_config(info, FakeNormalizer.identifier, "dev", "full", [bsm.CONDITION])
        frozen["experiment"] = {"name": es.EXPERIMENT, "manifest_sha256": es.file_sha256(manifest_path)}
        es.run_inference(manifest, FakeTranscriber(info), FakeNormalizer(), pred_dir / f"predictions_{model}.csv",
                         frozen, root=inputs["root"], warmup=0, log_every=10_000)
    return manifest_path, pred_dir, tmp_path


def test_end_to_end_writes_tables_and_report(experiment):
    manifest_path, pred_dir, tmp = experiment
    before = {p: p.read_bytes() for p in pred_dir.iterdir()}
    res = ast.run_analysis(manifest_path, pred_dir, tmp / "reports", 1000, 6312, expected_keys=N_KEYS)
    assert res["decision"]["recommended"] == "0.8"  # identical fake output at every strength
    text = res["written"]["report"].read_text()
    assert "2 development utterances from 2 speakers" in text and ast.REPRODUCE in text
    assert "exploratory" in text and "Retain prop_decrease = 0.8" in text
    assert {p: p.read_bytes() for p in pred_dir.iterdir()} == before  # predictions untouched
    metrics = pd.read_csv(res["written"]["metrics"])
    assert set(metrics.level) == {"overall", "noise_type", "snr", "cell"}


def test_rejects_run_info_with_wrong_revision(experiment):
    manifest_path, pred_dir, _ = experiment
    info_path = ev.run_info_path(pred_dir / "predictions_whisper-small.csv")
    info = json.loads(info_path.read_text())
    info["config"]["revision_requested"] = "main"
    info_path.write_text(json.dumps(info))
    with pytest.raises(ev.ValidationError, match="revision_requested"):
        ast.load_verified(manifest_path, pred_dir, N_KEYS)


def test_rejects_changed_manifest(experiment):
    manifest_path, pred_dir, _ = experiment
    manifest_path.write_text(manifest_path.read_text() + "\n")
    with pytest.raises(ev.ValidationError, match="manifest_sha256"):
        ast.load_verified(manifest_path, pred_dir, N_KEYS)


def test_rejects_smoke_selection(experiment):
    manifest_path, pred_dir, _ = experiment
    info_path = ev.run_info_path(pred_dir / "predictions_wav2vec2-base-960h.csv")
    info = json.loads(info_path.read_text())
    info["config"]["selection"] = "smoke"
    info_path.write_text(json.dumps(info))
    with pytest.raises(ev.ValidationError, match="selection"):
        ast.load_verified(manifest_path, pred_dir, N_KEYS)


def test_rejects_missing_prediction_row(experiment):
    manifest_path, pred_dir, _ = experiment
    p = pred_dir / "predictions_whisper-small.csv"
    lines = p.read_text().splitlines(keepends=True)
    p.write_text("".join(lines[:-1]))
    with pytest.raises(ev.ValidationError, match="do not match the manifest"):
        ast.load_verified(manifest_path, pred_dir, N_KEYS)
