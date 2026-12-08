"""Offline tests for asr_evaluation.evaluate_strength. A fake transcriber replaces the models; no model,
CUDA device or download is used."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from asr_evaluation import build_strength_manifest as bsm
from asr_evaluation import evaluate_asr as ev
from asr_evaluation import evaluate_strength as es
from tests.test_strength_manifest import N_KEYS, _build, make_inputs

INFO = {"model_key": "whisper-small", "model_id": "openai/whisper-small", "revision_requested": "abc",
        "resolved_commit": "abc", "decoding": {}, "device": "cpu", "dtype": "torch.float32", "device_name": "cpu"}


class FakeTranscriber:
    def __init__(self, info=INFO, text="TEXT"):
        self.info, self.text, self.calls = dict(info), text, 0

    def transcribe(self, audio):
        self.calls += 1
        return self.text

    def synchronize(self):
        pass


class FakeNormalizer:
    identifier = "fake-normalizer"

    def __call__(self, text):
        return " ".join(str(text).lower().split())


@pytest.fixture
def inputs(tmp_path):
    return make_inputs(tmp_path)


@pytest.fixture
def manifest_csv(inputs):
    path = inputs["root"] / "strength_manifest.csv"
    _build(inputs).to_csv(path, index=False)
    return path


def _load(path):
    return es.load_strength_manifest(path, expected_keys=N_KEYS)


def _frozen(info=INFO, records=3 * N_KEYS):
    f = ev.frozen_config(info, FakeNormalizer.identifier, "dev", "full", [bsm.CONDITION])
    f["experiment"] = {"name": es.EXPERIMENT, "manifest_sha256": "x", "records": records}
    return f


def _run(manifest, out, root, transcriber=None, frozen=None):
    return es.run_inference(manifest, transcriber or FakeTranscriber(), FakeNormalizer(), out,
                            frozen or _frozen(), root=root, warmup=1, log_every=1000)


# --------------------------------------------------------------------------- dev-only guard
def test_non_dev_manifest_rejected_before_model_load(manifest_csv, inputs, monkeypatch):
    m = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False)
    m.loc[0, "split"] = "test"
    m.to_csv(manifest_csv, index=False)

    def boom(*a, **k):
        raise AssertionError("model or device touched before the manifest was rejected")
    monkeypatch.setattr(ev, "load_transcriber", boom)
    monkeypatch.setattr(ev, "resolve_device", boom)
    monkeypatch.setattr(ev, "TextNormalizer", boom)
    with pytest.raises(SystemExit, match="non-dev rows"):
        es.main(["run", "--model", "whisper-small", "--manifest", str(manifest_csv), "--root", str(inputs["root"])])


def test_manifest_with_other_condition_rejected(manifest_csv):
    m = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False)
    m.loc[0, "condition"] = "noisy"
    m.to_csv(manifest_csv, index=False)
    with pytest.raises(ev.ValidationError, match="conditions"):
        _load(manifest_csv)


def test_manifest_missing_strength_row_rejected(manifest_csv):
    m = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False)
    m.iloc[1:].to_csv(manifest_csv, index=False)
    with pytest.raises(ev.ValidationError, match="Rows per strength"):
        _load(manifest_csv)


def test_refuses_output_under_results_asr(manifest_csv, inputs, monkeypatch):
    monkeypatch.setattr(ev, "load_transcriber", lambda *a, **k: pytest.fail("model loaded"))
    with pytest.raises(SystemExit, match="results/asr"):
        es.main(["run", "--model", "whisper-small", "--manifest", str(manifest_csv), "--smoke",
                 "--root", str(inputs["root"]), "--output", "results/asr/dev/predictions_x.csv"])


# --------------------------------------------------------------------------- selection
def test_smoke_selection_is_matched_across_strengths(manifest_csv):
    s = es.select_smoke(_load(manifest_csv))
    assert len(s) == len(es.SMOKE_CELLS) * 3
    assert s.groupby("prop_decrease")["mixture_key"].apply(frozenset).nunique() == 1
    assert s["utt_id"].nunique() == 1


# --------------------------------------------------------------------------- run + verify
def test_run_writes_strength_and_mixture_key_and_verifies(manifest_csv, inputs, tmp_path):
    m = _load(manifest_csv)
    outs = []
    for model in es.PINNED_REVISIONS:
        info = {**INFO, "model_key": model, "model_id": ev.MODELS[model]["model_id"]}
        out = tmp_path / f"pred_{model}.csv"
        res = _run(m, out, inputs["root"], FakeTranscriber(info), _frozen(info))
        assert res["ran"] == 3 * N_KEYS
        outs.append(out)
    pred = es.load_strength_predictions(outs)
    assert list(pd.read_csv(outs[0], nrows=0).columns) == es.STRENGTH_PREDICTION_COLUMNS
    assert set(pred["prop_decrease"]) == set(bsm.STRENGTHS)
    assert (pred["mixture_key"] == es.mixture_key(pred)).all()
    table = es.verify_predictions(pred, m)
    assert len(table) == 6 and (table["rows"] == N_KEYS).all() and (table["unique_mixtures"] == N_KEYS).all()
    assert len(pred) == 2 * 3 * N_KEYS
    # Scored with the evaluator's own metric: reference "TEXT <utt>" vs hypothesis "TEXT" = 1 deletion.
    assert (pred["deletions"] == 1).all() and (pred["ref_words"] == 2).all()


def test_resume_skips_completed_rows(manifest_csv, inputs, tmp_path):
    m = _load(manifest_csv)
    out = tmp_path / "pred.csv"
    _run(m.iloc[:5], out, inputs["root"])
    t = FakeTranscriber()
    res = _run(m, out, inputs["root"], t)
    assert res == {"completed_before": 5, "ran": len(m) - 5, "session_rtf": pytest.approx(res["session_rtf"])}
    assert len(pd.read_csv(out)) == len(m)
    assert len(json.loads(ev.run_info_path(out).read_text())["sessions"]) == 2


def test_resume_with_different_experiment_rejected(manifest_csv, inputs, tmp_path):
    m = _load(manifest_csv)
    out = tmp_path / "pred.csv"
    _run(m.iloc[:2], out, inputs["root"])
    f = _frozen()
    f["experiment"]["manifest_sha256"] = "different"
    with pytest.raises(ev.ValidationError, match="different experiment setup"):
        _run(m, out, inputs["root"], frozen=f)


def test_resume_with_different_revision_rejected(manifest_csv, inputs, tmp_path):
    m = _load(manifest_csv)
    out = tmp_path / "pred.csv"
    _run(m.iloc[:2], out, inputs["root"])
    info = {**INFO, "revision_requested": "other"}
    with pytest.raises(ev.ValidationError, match="different configuration"):
        _run(m, out, inputs["root"], FakeTranscriber(info), _frozen(info))


def _two_model_predictions(manifest_csv, inputs, tmp_path):
    m = _load(manifest_csv)
    outs = []
    for model in es.PINNED_REVISIONS:
        info = {**INFO, "model_key": model}
        out = tmp_path / f"p_{model}.csv"
        _run(m, out, inputs["root"], FakeTranscriber(info), _frozen(info))
        outs.append(out)
    return m, es.load_strength_predictions(outs)


def test_verify_rejects_missing_prediction(manifest_csv, inputs, tmp_path):
    m, pred = _two_model_predictions(manifest_csv, inputs, tmp_path)
    with pytest.raises(ev.ValidationError, match="do not match the manifest"):
        es.verify_predictions(pred.iloc[1:], m)


def test_verify_rejects_reference_mismatch(manifest_csv, inputs, tmp_path):
    m, pred = _two_model_predictions(manifest_csv, inputs, tmp_path)
    pred.loc[pred.index[-1], "reference_raw"] = "OTHER"
    with pytest.raises(ev.ValidationError):
        es.verify_predictions(pred, m)


def test_verify_rejects_test_rows(manifest_csv, inputs, tmp_path):
    m, pred = _two_model_predictions(manifest_csv, inputs, tmp_path)
    pred.loc[0, "split"] = "test"
    with pytest.raises(ev.ValidationError, match="non-dev"):
        es.verify_predictions(pred, m)


def test_load_rejects_duplicate_prediction(manifest_csv, inputs, tmp_path):
    m = _load(manifest_csv)
    out = tmp_path / "pred.csv"
    _run(m, out, inputs["root"])
    lines = out.read_text().splitlines(keepends=True)
    out.write_text("".join(lines + [lines[1]]))
    with pytest.raises(ev.ValidationError, match="duplicated"):
        es.load_completed_ids(out)
