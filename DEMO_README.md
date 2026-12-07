# Evaluation and Streamlit demo

From the repository root, using Python 3.11 or newer, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m streamlit run app.py
```

The app validates the committed predictions using the existing analysis code. It offers test and development results, corpus WER/CER charts, denoising changes, timing summaries, paired transcript examples and CSV/report downloads. Each model uses the same recordings and normalized references.

For audio playback, copy the team's existing `data/` directory into the repository, or enter its parent folder in the app's Audio project folder field. Paths must match the `audio_path` column of the predictions. `ASR_AUDIO_ROOT` can also set the initial parent folder. The tables and transcripts work while audio files are absent.

For a presentation, open Results on the test split, compare overall WER, then select competing speech and inspect the SNR curve. Open Listen & compare and choose `1995-1826-0023`, competing speech and 0 dB to inspect the Whisper insertion outlier. Compare its clean, noisy and denoised outputs. Use another utterance for a typical example. Retain all recordings in aggregate scores.

Simba's ASR pipeline supplies the predictions, scoring and final report. This integration adds the interactive dashboard and reuses that validation and aggregation. The report documents confidence intervals and experimental limitations. Model inference is reproduced with the commands in `asr_evaluation/README.md`.

## Integration checks

The dashboard integration is part of the repository's `main` branch. No separate feature branch is needed to run the demo.

The latest full-suite verification of the merged `main` branch (commit `9397fe1`, December 6, 2026) completed successfully: **142 tests passed** with `python -m pytest -q`. The dashboard-specific smoke tests use Streamlit's `AppTest` to cover the initial view, all three tabs, WER/CER controls, dev/test switches, noise/SNR selections, transcript examples, download controls, and missing-audio messages. A separate test creates temporary synthetic audio fixtures and verifies that the clean, noisy, denoised-noisy and denoised-clean players resolve their files; those fixtures are removed by pytest. Listening quality and browser media playback still require a manual check in the target browser.

An earlier integration audit independently rescored the 15,200 prediction rows from the main ASR evaluation with jiwer and matched their stored word and character edit counts. Re-running the analysis with the configured 2,000-bootstrap procedure reproduced the main report outputs. This audit validated the saved predictions and dashboard integration; it did not rerun the original model inference. Audio datasets and generated WAV files remain local and are not committed to Git.

## Reproduce the dashboard smoke test

From the repository root with the Python environment activated, run

```bash
python -m pip install -r requirements-demo.txt pytest
python -m pytest tests/test_streamlit_smoke.py -q
```

Expected result is `5 passed`. These checks use Streamlit's `AppTest` to execute `app.py` with the committed predictions. They cover all three tabs, test and development results, charts, metrics, transcript controls, download controls, and the missing-audio messages. A separate check creates four temporary synthetic audio fixtures and verifies that all four condition players load. Two additional checks compare the displayed WER/CER changes and confidence intervals with the saved reports across both dataset selections. The fixtures are automatically removed by pytest. The smoke test requires no dataset downloads or model inference. Listening quality and browser media playback are checked manually.

## Additional experiment results

The Results tab includes two additional comparisons from the merged experiment results. The denoised-clean control follows the sidebar dataset selection and currently compares the same 100 development utterances before and after denoising at strength 0.8. Held-out test control predictions are pending in the current repository. Selecting Test displays a pending status. When both models’ test control predictions and the corresponding report rows are committed, the same view can load them through the existing validation. Its chart and table show the selected WER or CER and paired 95% utterance-bootstrap intervals. Positive changes indicate increased error.

The strength comparison always uses the matched development sample of 30 utterances from 23 speakers, with strengths 0.5, 0.8 and 1.0. This scope is labeled even when the sidebar selects Test. The saved analysis retains 0.8 using mean WER across the two models and a paired confidence-interval decision rule. Its intervals use 10,000 speaker-bootstrap replicates. Changing the dashboard metric to CER displays character-error results while the setting decision continues to use WER.

Listen & compare includes denoised-clean audio and its saved model predictions for datasets with committed control results. Development currently has four conditions; Test has the original three. The main experiment caption counts the original predictions. Additional control predictions are loaded separately and checked against the main clean runs with the existing control validation. Methods & downloads provides both additional experiment reports and result tables.

For final verification, start the app, check Results with WER and CER on both dataset selections, and inspect both new comparisons. In Listen & compare, select Development and play all four audio versions for a selected utterance, then switch noise type and SNR. Check the report downloads in Methods & downloads. The automated smoke tests verify rendering and report values. Actual browser audio playback requires the locally generated audio files.

Audio perturbation explainability is still a separate experiment. This update displays the available denoised-clean and strength results.
