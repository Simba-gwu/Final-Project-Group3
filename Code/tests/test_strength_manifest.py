"""Offline tests for asr_evaluation.build_strength_manifest. Uses tiny synthetic WAVs; loads no model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from asr_evaluation import build_strength_manifest as bsm
from asr_evaluation import evaluate_asr as ev

UTTS = ["100-1-0001", "200-2-0002"]
NOISES = ["speech", "music", "noise"]
SNRS = [0, 10, 20]
N_KEYS = len(UTTS) * len(NOISES) * len(SNRS)  # 18


def _wav(path: Path, sr: int = ev.SAMPLE_RATE, channels: int = 1, n: int = 1600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = (0.1 * np.sin(np.arange(n) / 8)).astype(np.float32)
    sf.write(str(path), np.stack([x] * channels, axis=1) if channels > 1 else x, sr)


def _keys():
    return [(u, nt, s) for u in UTTS for nt in NOISES for s in SNRS]


def _mix(split, u, nt, s):
    return f"data/prepared/mixtures/{split}/{nt}/snr{s}/{u}.wav"


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, Path]:
    return make_inputs(tmp_path)


def make_inputs(tmp_path: Path) -> dict[str, Path]:
    """A consistent miniature of the real inputs: sample, 0.5/1.0 metadata, 0.8 baseline, mixtures."""
    sample = pd.DataFrame([{"split": "dev", "utt_id": u, "speaker": u.split("-")[0], "noise_type": nt,
                            "snr_db": s, "path": _mix("dev", u, nt, s), "transcript": f"TEXT {u}"}
                           for u, nt, s in _keys()])
    exp = pd.DataFrame([{"prop_decrease": p, "split": "dev", "utt_id": u, "noise_type": nt, "snr_db": s,
                         "input": _mix("dev", u, nt, s),
                         "output": f"data/strength/prop_{p}/noisy/dev/{nt}/snr{s}/{u}.wav"}
                        for p in ("0.5", "1.0") for u, nt, s in _keys()])
    # Baseline holds clean rows and test rows as well, exactly like the real shared metadata.
    base_rows = [{"split": "dev", "utt_id": u, "audio_type": "noisy", "noise_type": nt, "snr_db": f"{s}.0",
                  "input": _mix("dev", u, nt, s), "output": f"data/denoised/noisy/dev/{nt}/snr{s}/{u}.wav"}
                 for u, nt, s in _keys()]
    base_rows += [{"split": "dev", "utt_id": u, "audio_type": "clean", "noise_type": "", "snr_db": "",
                   "input": f"raw/{u}.flac", "output": f"data/denoised/clean/dev/{u}.wav"} for u in UTTS]
    base_rows += [{"split": "test", "utt_id": "900-9-0009", "audio_type": "noisy", "noise_type": "music",
                   "snr_db": "0.0", "input": _mix("test", "900-9-0009", "music", 0),
                   "output": "data/denoised/noisy/test/music/snr0/900-9-0009.wav"}]
    base = pd.DataFrame(base_rows)
    mix = sample[["split", "utt_id", "speaker", "noise_type", "snr_db", "path", "transcript"]]

    paths = {name: tmp_path / f"{name}.csv" for name in ("sample", "exp", "base", "mix")}
    for name, df in zip(paths, (sample, exp, base, mix)):
        df.to_csv(paths[name], index=False)
    for out in [*exp["output"], *base.loc[base["audio_type"] == "noisy", "output"]]:
        _wav(tmp_path / out)
    paths["root"] = tmp_path
    return paths


def _build(p: dict[str, Path]) -> pd.DataFrame:
    return bsm.build_strength_manifest(p["sample"], p["exp"], p["base"], p["mix"], expected_keys=N_KEYS)


def _edit(path: Path, fn) -> None:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    fn(df).to_csv(path, index=False)


# --------------------------------------------------------------------------- happy path
def test_builds_one_row_per_key_and_strength(inputs):
    m = _build(inputs)
    assert len(m) == 3 * N_KEYS
    assert m["prop_decrease"].value_counts().to_dict() == {"0.5": N_KEYS, "0.8": N_KEYS, "1.0": N_KEYS}
    assert (m["split"] == "dev").all()
    assert m.groupby(bsm.KEYS)["prop_decrease"].nunique().eq(3).all()
    assert m.groupby(bsm.KEYS)["reference"].nunique().eq(1).all()
    assert m["record_id"].is_unique and m["audio_path"].is_unique
    assert ev.validate_audio_files(m, root=inputs["root"])["files_checked"] == 3 * N_KEYS


def test_baseline_snr_written_as_float_still_matches(inputs):
    m = _build(inputs)
    assert set(m.loc[m["prop_decrease"] == "0.8", "snr_db"]) == set(SNRS)
    assert not m["record_id"].str.contains(r"snr\d+\.\d").any()


# --------------------------------------------------------------------------- missing pairs
@pytest.mark.parametrize("strength", ["0.5", "1.0"])
def test_missing_new_strength_pair_rejected(inputs, strength):
    _edit(inputs["exp"], lambda d: d[~((d.prop_decrease == strength) & (d.utt_id == UTTS[0])
                                       & (d.noise_type == "music") & (d.snr_db == "10"))])
    with pytest.raises(ev.ValidationError, match=rf"(?s)Strength {strength}.*no row.*{UTTS[0]}/music/snr10"):
        _build(inputs)


def test_missing_baseline_pair_rejected(inputs):
    _edit(inputs["base"], lambda d: d[~((d.audio_type == "noisy") & (d.utt_id == UTTS[1])
                                        & (d.noise_type == "speech") & (d.snr_db == "0.0"))])
    with pytest.raises(ev.ValidationError, match=rf"(?s)Strength 0.8.*no row.*{UTTS[1]}/speech/snr0"):
        _build(inputs)


def test_extra_strength_row_outside_sample_rejected(inputs):
    def add(d):
        row = d.iloc[[0]].copy()
        row["utt_id"] = "999-9-9999"
        return pd.concat([d, row])
    _edit(inputs["exp"], add)
    with pytest.raises(ev.ValidationError, match="not in the development sample"):
        _build(inputs)


def test_missing_audio_file_rejected(inputs):
    m = _build(inputs)
    (inputs["root"] / m.loc[m["prop_decrease"] == "1.0", "audio_path"].iloc[0]).unlink()
    with pytest.raises(ev.ValidationError, match="missing file"):
        ev.validate_audio_files(m, root=inputs["root"])


@pytest.mark.parametrize("kwargs, message", [({"sr": 8000}, "sample rate"), ({"channels": 2}, "channels"),
                                             ({"n": 0}, "empty audio")])
def test_invalid_audio_rejected(inputs, kwargs, message):
    m = _build(inputs)
    _wav(inputs["root"] / m["audio_path"].iloc[0], **kwargs)
    with pytest.raises(ev.ValidationError, match=message):
        ev.validate_audio_files(m, root=inputs["root"])


# --------------------------------------------------------------------------- duplicates
def test_duplicate_sample_key_rejected(inputs):
    _edit(inputs["sample"], lambda d: pd.concat([d, d.iloc[[3]]]))
    with pytest.raises(ev.ValidationError, match="duplicate"):
        _build(inputs)


def test_duplicate_strength_key_rejected(inputs):
    _edit(inputs["exp"], lambda d: pd.concat([d, d[d.prop_decrease == "1.0"].iloc[[0]]]))
    with pytest.raises(ev.ValidationError, match="duplicate prop_decrease"):
        _build(inputs)


def test_duplicate_baseline_key_rejected(inputs):
    _edit(inputs["base"], lambda d: pd.concat([d, d[d.audio_type == "noisy"].iloc[[0]]]))
    with pytest.raises(ev.ValidationError, match="duplicate"):
        _build(inputs)


# --------------------------------------------------------------------------- test-split rejection
def test_test_split_in_sample_rejected(inputs):
    def to_test(d):
        d.loc[d.index[0], "split"] = "test"
        return d
    _edit(inputs["sample"], to_test)
    with pytest.raises(ev.ValidationError, match="non-dev rows"):
        _build(inputs)


def test_test_split_in_strength_metadata_rejected(inputs):
    def add_test(d):
        row = d.iloc[[0]].copy()
        row["split"] = "test"
        return pd.concat([d, row])
    _edit(inputs["exp"], add_test)
    with pytest.raises(ev.ValidationError, match="non-dev rows"):
        _build(inputs)


def test_built_manifest_with_test_row_rejected(inputs):
    m = _build(inputs)
    m.loc[0, "split"] = "test"
    with pytest.raises(ev.ValidationError, match="non-dev rows"):
        bsm.validate_strength_manifest(m, expected_keys=N_KEYS)


# --------------------------------------------------------------------------- consistency
def test_input_mixture_mismatch_rejected(inputs):
    def wrong(d):
        d.loc[d.index[0], "input"] = "data/prepared/mixtures/dev/other.wav"
        return d
    _edit(inputs["exp"], wrong)
    with pytest.raises(ev.ValidationError, match="input mixture differs"):
        _build(inputs)


def test_transcript_mismatch_with_mixtures_rejected(inputs):
    def wrong(d):
        d.loc[d.index[0], "transcript"] = "SOMETHING ELSE"
        return d
    _edit(inputs["mix"], wrong)
    with pytest.raises(ev.ValidationError, match="transcript or mixture path differs"):
        _build(inputs)


def test_wrong_key_count_rejected(inputs):
    with pytest.raises(ev.ValidationError, match=f"expected {N_KEYS + 1}"):
        bsm.build_strength_manifest(inputs["sample"], inputs["exp"], inputs["base"], inputs["mix"],
                                    expected_keys=N_KEYS + 1)
