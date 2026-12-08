"""Dashboard checks using committed predictions and temporary audio fixtures."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("split", ["test", "dev"])
def test_dashboard_views_and_controls(split, tmp_path, monkeypatch):
    """All three tabs render with the available controls and absent local audio."""
    monkeypatch.setenv("ASR_AUDIO_ROOT", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.selectbox(key="dataset").set_value(split).run()
    assert not app.exception
    assert not app.error
    assert [tab.label for tab in app.tabs] == [
        "Results", "Listen & compare", "Methods & downloads"
    ]
    has_control = (ROOT / f"results/asr/{split}/predictions_whisper-small_denoised_clean.csv").is_file()
    expected_charts = 5 if has_control else 4
    expected_metrics = 16 if has_control else 12
    assert len(app.get("plotly_chart")) == expected_charts
    summary = app.dataframe[0].value
    assert len(summary) == 6
    assert {"wer", "cer", "rtf"}.issubset(summary.columns)
    assert set(summary.Condition) == {"Clean", "Noisy", "Denoised noisy"}
    assert len(app.metric) == expected_metrics
    assert len(app.get("download_button")) == 9
    assert not app.dataframe[-1].value.empty
    assert set(app.dataframe[-1].value.split) == {split}
    assert len(app.info) == 4

    app.radio(key="metric").set_value("cer").run()
    app.selectbox(key="background").set_value("music").run()
    app.select_slider[0].set_value(20).run()
    assert not app.exception
    assert not app.error
    assert len(app.get("plotly_chart")) == expected_charts
    assert len(app.metric) == expected_metrics


def test_audio_players_load_matching_files(tmp_path, monkeypatch):
    """Four temporary development fixtures exercise every audio condition."""
    predictions = pd.read_csv(
        ROOT / "results/asr/dev/predictions_whisper-small.csv", keep_default_na=False,
    )
    utterance = sorted(predictions.utt_id.unique())[0]
    selected = predictions[
        (predictions.utt_id == utterance)
        & ((predictions.condition == "clean")
           | ((predictions.noise_type == "speech") & (predictions.snr_db == "0")))
    ]
    controls = pd.read_csv(
        ROOT / "results/asr/dev/predictions_whisper-small_denoised_clean.csv",
        keep_default_na=False,
    )
    selected = pd.concat([selected, controls[controls.utt_id == utterance]], ignore_index=True)
    assert len(selected) == 4
    for relative_path in selected.audio_path:
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.zeros(1600, dtype=np.float32), 16000)

    monkeypatch.setenv("ASR_AUDIO_ROOT", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.selectbox(key="dataset").set_value("dev").run()
    assert not app.exception
    assert not app.error
    assert len(app.get("audio")) == 4
    assert not app.info


@pytest.mark.parametrize("metric", ["wer", "cer"])
def test_additional_comparisons_match_saved_results(metric, tmp_path, monkeypatch):
    """Report values retain their units and development-only strength scope."""
    monkeypatch.setenv("ASR_AUDIO_ROOT", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.radio(key="metric").set_value(metric).run()
    control = pd.read_csv(ROOT / "reports/asr/denoised_clean_control.csv")
    strength = pd.read_csv(ROOT / "reports/denoising_strength/strength_differences.csv")
    expected_strength = strength[
        (strength.level == "overall") & (strength.metric == metric)
    ].difference_pp.to_numpy()
    for split in ["test", "dev"]:
        app.selectbox(key="dataset").set_value(split).run()
        assert not app.exception
        assert not app.error
        expected_control = control[
            (control.split == split) & (control.metric == metric)
            & (control.estimand == "change_abs")
        ]
        strength_table_index = 1
        if expected_control.empty:
            assert any("evaluation is pending" in item.value for item in app.info)
            assert len(app.metric) == 12
        else:
            actual_control = app.dataframe[1].value
            np.testing.assert_allclose(actual_control["Change (pp)"], 100 * expected_control.estimate)
            np.testing.assert_allclose(actual_control["95% CI lower (pp)"], 100 * expected_control.ci_low)
            np.testing.assert_allclose(actual_control["95% CI upper (pp)"], 100 * expected_control.ci_high)
            assert set(actual_control.Utterances) == {100 if split == "dev" else 300}
            assert any(item.value == "Denoised clean" for item in app.subheader)
            strength_table_index = 2
        np.testing.assert_allclose(app.dataframe[strength_table_index].value["Change (pp)"], expected_strength)
        assert "Development sample only" in " ".join(item.value for item in app.caption)
