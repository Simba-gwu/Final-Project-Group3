"""Explore the team's saved ASR experiment. Run with streamlit run app.py."""
from pathlib import Path
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from asr_evaluation import analyze_results as analysis
from asr_evaluation import evaluate_asr as evaluation
from asr_evaluation import denoised_clean_control as control

ROOT = Path(__file__).resolve().parent
MODEL_LABELS = analysis.MODEL_LABELS
CONDITION_LABELS = {**analysis.CONDITION_LABELS, "denoised_clean": "Denoised clean"}

st.set_page_config(page_title="Speech under noise", page_icon="🎧", layout="wide")


@st.cache_data
def load_results(split):
    predictions, _ = analysis.load_split(ROOT / "results/asr", split)
    return predictions, evaluation.summarize(predictions)



@st.cache_data
def load_control_results(split):
    paths = [control.control_path(ROOT / "results/asr", split, model) for model in analysis.MODELS]
    if not any(path.exists() for path in paths):
        return pd.DataFrame(), pd.DataFrame()
    pairs = [control.load_pair(ROOT / "results/asr", split, model) for model in analysis.MODELS]
    predictions = pd.concat(pairs, ignore_index=True)
    predictions = predictions[predictions.condition == "denoised_clean"]
    estimates = pd.read_csv(ROOT / "reports/asr/denoised_clean_control.csv")
    return predictions, estimates[estimates.split == split]


@st.cache_data
def load_strength_results():
    folder = ROOT / "reports/denoising_strength"
    metrics = pd.read_csv(folder / "strength_metrics.csv", dtype={"prop_decrease": str})
    differences = pd.read_csv(folder / "strength_differences.csv")
    return metrics, differences


st.title("Speech under noise")
st.write("Compare Whisper Small and Wav2Vec2 on the same LibriSpeech recordings with MUSAN background noise.")
split = st.sidebar.selectbox("Dataset", ["test", "dev"], key="dataset", format_func=lambda s: {"test": "Test · 300 utterances", "dev": "Development · 100 utterances"}[s])
audio_root = Path(st.sidebar.text_input("Audio project folder", value=os.environ.get("ASR_AUDIO_ROOT", str(ROOT)))).expanduser()
st.sidebar.caption("Choose the folder containing data/raw, data/prepared and data/denoised for audio playback.")
try:
    predictions, summary = load_results(split)
    control_predictions, control_estimates = load_control_results(split)
    strength_metrics, strength_differences = load_strength_results()
except (ValueError, FileNotFoundError, KeyError) as error:
    st.error(f"Cannot load validated results: {error}")
    st.stop()

st.caption(f"{predictions['utt_id'].nunique()} utterances · {len(predictions):,} saved predictions · 3 noise types · 20, 10 and 0 dB SNR")
overview, explorer, methods = st.tabs(["Results", "Listen & compare", "Methods & downloads"])

with overview:
    metric = st.radio("Metric", ["wer", "cer"], key="metric", horizontal=True, format_func=str.upper)
    overall = summary[(summary.level == "condition") | ((summary.condition == "clean") & (summary.level == "cell"))].copy()
    overall["Model"] = overall.model.map(MODEL_LABELS)
    overall["Condition"] = overall.condition.map(CONDITION_LABELS)
    overall["Error rate (%)"] = overall[metric] * 100
    st.plotly_chart(px.bar(overall, x="Condition", y="Error rate (%)", color="Model", barmode="group", category_orders={"Condition": ["Clean", "Noisy", "Denoised noisy"]}), width="stretch")
    st.caption("Lower error rates are better. Rates sum all edits and divide by the total reference length in each group.")
    noise = st.selectbox("Noise type", list(evaluation.NOISE_TYPES), format_func=lambda n: analysis.NOISE_LABELS[n])
    cells = summary[(summary.level == "cell") & (summary.noise_type == noise)].copy()
    cells["SNR (dB)"] = pd.to_numeric(cells.snr_db)
    cells["Model"] = cells.model.map(MODEL_LABELS)
    cells["Condition"] = cells.condition.map(CONDITION_LABELS)
    cells["Error rate (%)"] = cells[metric] * 100
    st.plotly_chart(px.line(cells, x="SNR (dB)", y="Error rate (%)", color="Model", line_dash="Condition", markers=True), width="stretch")
    st.caption("Lower SNR means louder background noise relative to speech. Each point uses the same utterances.")
    paired = cells.pivot(index=["Model", "SNR (dB)"], columns="condition", values=metric).reset_index()
    paired["Change (percentage points)"] = 100 * (paired.denoised_noisy - paired.noisy)
    st.plotly_chart(px.bar(paired, x="SNR (dB)", y="Change (percentage points)", color="Model", barmode="group", title="Effect of denoising"), width="stretch")
    st.caption("Negative change means denoising reduced errors. These charts show point estimates. Paired 95% confidence intervals are available below.")
    st.dataframe(overall[["Model", "Condition", "n_records", "wer", "cer", "rtf"]], hide_index=True, column_config={"wer": st.column_config.NumberColumn("WER", format="percent"), "cer": st.column_config.NumberColumn("CER", format="percent"), "rtf": st.column_config.NumberColumn("RTF", format="%.4f")})
    st.caption("RTF is inference seconds per audio second, measured on Simba’s NVIDIA A10G GPU. Values below 1 indicate faster than real time.")


    st.subheader("Does denoising affect clean speech?")
    st.caption("Available matched clean and denoised-clean recordings at strength 0.8. This comparison follows the selected dataset in the sidebar.")
    if control_estimates.empty:
        st.info("Denoised-clean evaluation is pending for this dataset. Select Development to view the committed control results.")
    else:
        control_rates = control_estimates[
            (control_estimates.estimand == "rate") & (control_estimates.metric == metric)
        ].copy()
        control_rates["Model"] = control_rates.model.map(MODEL_LABELS)
        control_rates["Condition"] = control_rates.condition.map(CONDITION_LABELS)
        control_rates["Error rate (%)"] = 100 * control_rates.estimate
        control_rates["Upper error"] = 100 * (control_rates.ci_high - control_rates.estimate)
        control_rates["Lower error"] = 100 * (control_rates.estimate - control_rates.ci_low)
        st.plotly_chart(px.bar(
            control_rates, x="Condition", y="Error rate (%)", color="Model", barmode="group",
            error_y="Upper error", error_y_minus="Lower error",
        ), width="stretch")
        control_changes = control_estimates[
            (control_estimates.estimand == "change_abs") & (control_estimates.metric == metric)
        ][["model", "n_utterances", "estimate", "ci_low", "ci_high"]].copy()
        control_changes["model"] = control_changes.model.map(MODEL_LABELS)
        control_changes[["estimate", "ci_low", "ci_high"]] *= 100
        st.dataframe(control_changes.rename(columns={
            "model": "Model", "n_utterances": "Utterances", "estimate": "Change (pp)",
            "ci_low": "95% CI lower (pp)", "ci_high": "95% CI upper (pp)",
        }), hide_index=True)
        st.caption("Positive change means more errors after denoising. Intervals are paired 95% bootstrap intervals over utterances. An interval including zero gives an uncertain direction of change.")

    st.subheader("Denoising strength comparison")
    st.caption("Development sample only · 30 utterances from 23 speakers · strengths 0.5, 0.8 and 1.0. These results always use development data, including when Test is selected in the sidebar.")
    strengths = strength_metrics[
        (strength_metrics.level == "overall") & (strength_metrics.metric == metric)
    ].copy()
    strength_labels = {**MODEL_LABELS, "mean": "Mean of both models"}
    strengths["Model"] = strengths.model.map(strength_labels)
    strengths["Strength"] = strengths.prop_decrease
    strengths["Error rate (%)"] = 100 * strengths.estimate
    strengths["Upper error"] = 100 * (strengths.ci_high - strengths.estimate)
    strengths["Lower error"] = 100 * (strengths.estimate - strengths.ci_low)
    st.plotly_chart(px.bar(
        strengths, x="Strength", y="Error rate (%)", color="Model", barmode="group",
        category_orders={"Strength": ["0.5", "0.8", "1.0"]},
        error_y="Upper error", error_y_minus="Lower error",
    ).update_xaxes(type="category"), width="stretch")
    st.caption("The saved development analysis retains 0.8. Neither alternative met its selection rule of lower mean WER across both models with a paired 95% interval entirely below zero. Selection uses WER even when CER is displayed.")
    strength_changes = strength_differences[
        (strength_differences.level == "overall") & (strength_differences.metric == metric)
    ][["model", "comparison", "difference_pp", "ci_low_pp", "ci_high_pp"]].copy()
    strength_changes["model"] = strength_changes.model.map(strength_labels)
    st.dataframe(strength_changes.rename(columns={
        "model": "Model", "comparison": "Comparison", "difference_pp": "Change (pp)",
        "ci_low_pp": "95% CI lower (pp)", "ci_high_pp": "95% CI upper (pp)",
    }), hide_index=True)
    st.caption("Negative change means fewer errors relative to 0.8. Strength intervals use 10,000 paired bootstrap replicates over speakers. This sample and procedure differ from the main experiment.")

with explorer:
    utterance = st.selectbox("Utterance", sorted(predictions.utt_id.unique()), key="utterance")
    example_noise = st.selectbox("Background", list(evaluation.NOISE_TYPES), key="background", format_func=lambda n: analysis.NOISE_LABELS[n])
    snr = st.select_slider("SNR (dB)", options=[0, 10, 20], value=0)
    all_predictions = pd.concat([predictions, control_predictions], ignore_index=True)
    clip = all_predictions[all_predictions.utt_id == utterance]
    st.write("**Correct transcript**")
    st.write(clip.iloc[0].reference_raw)
    st.caption("Model outputs below are the saved experiment predictions for this exact recording.")
    conditions = list(evaluation.CONDITIONS)
    if not control_predictions.empty:
        conditions.append("denoised_clean")
    for condition in conditions:
        st.subheader(CONDITION_LABELS[condition])
        rows = clip[clip.condition == condition]
        if condition not in ("clean", "denoised_clean"):
            rows = rows[(rows.noise_type == example_noise) & (rows.snr_db == snr)]
        audio_path = audio_root / rows.iloc[0].audio_path
        if audio_path.is_file():
            st.audio(str(audio_path), format="audio/flac" if audio_path.suffix == ".flac" else "audio/wav")
        else:
            st.info("Audio file is missing from the selected folder. Attach the team’s audio dataset to enable playback.")
            st.caption(rows.iloc[0].audio_path)
        for column, model in zip(st.columns(2), analysis.MODELS):
            row = rows[rows.model == model].iloc[0]
            word_errors = row.substitutions + row.deletions + row.insertions
            char_errors = row.char_substitutions + row.char_deletions + row.char_insertions
            with column:
                st.write(f"**{MODEL_LABELS[model]}**")
                st.write(row.hypothesis_raw or "(empty transcript)")
                st.metric("WER", f"{100 * word_errors / row.ref_words:.2f}%")
                st.metric("CER", f"{100 * char_errors / row.ref_chars:.2f}%")
                st.caption(f"Word edits · {row.substitutions} substitutions · {row.deletions} deletions · {row.insertions} insertions")
                with st.expander("Scored text"):
                    st.write("Reference", row.reference_norm)
                    st.write("Prediction", row.hypothesis_norm)
    st.download_button("Download this utterance’s predictions", clip.to_csv(index=False), file_name=f"{split}_{utterance}.csv", mime="text/csv")

with methods:
    st.write("Each model transcribed 100 development and 300 test utterances. The main experiment uses one clean version, nine noisy versions and nine denoised noisy versions per utterance. A separate control evaluates the denoised version of each clean recording. Test results provide the final comparison.")
    st.write("WER = (word substitutions + deletions + insertions) / reference words. CER uses character edits, including spaces. Both models use the same saved English text normalization. Insertions can make an error rate exceed 100%.")
    st.write("Audio cleanup uses spectral gating. Model predictions and timings were generated by the team’s ASR pipeline. The demo displays those saved results.")
    st.write("Uncertainty uses a paired bootstrap over utterances with 2,000 replicates. Cell comparisons are exploratory. The experiment uses digitally mixed read English speech, one denoiser and one GPU setup.")
    for name, path in [("Current summary", ROOT / f"results/asr/{split}/summary.csv"), ("All final metrics", ROOT / "reports/asr/final_metrics.csv"), ("95% confidence intervals", ROOT / "reports/asr/confidence_intervals.csv"), ("Final analysis", ROOT / "reports/asr/final_results.md"),
                       ("Denoised-clean control", ROOT / "reports/asr/denoised_clean_control.csv"),
                       ("Denoised-clean report", ROOT / "reports/asr/denoised_clean_control.md"),
                       ("Strength metrics", ROOT / "reports/denoising_strength/strength_metrics.csv"),
                       ("Strength comparison report", ROOT / "reports/denoising_strength/strength_results.md")]:
        st.download_button(f"Download {name.lower()}", path.read_bytes(), file_name=path.name)
    intervals = pd.read_csv(ROOT / "reports/asr/confidence_intervals.csv", keep_default_na=False)
    st.dataframe(intervals[intervals.split == split], hide_index=True)
