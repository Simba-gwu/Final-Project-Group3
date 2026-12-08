Evaluation Interface and Streamlit Dashboard for Noise-Robust Automatic Speech Recognition

Srujitha Devineni

DATS 6312 - Natural Language Processing

December 8, 2026

Individual contribution: Dashboard development, results integration, validation and demo documentation

## 1. Introduction

Automatic speech recognition (ASR) converts spoken language into text. Background conversations, music and environmental sounds can make this task difficult. Our group project compares Whisper Small and Wav2Vec2 Base 960h on the same recordings to study how noise affects transcription and whether denoising reduces recognition errors.

The group uses clean speech from LibriSpeech and separate background recordings from MUSAN. The prepared experiment contains 100 development and 300 held-out test utterances. Each utterance has noisy mixtures for three noise categories at 20, 10 and 0 dB signal-to-noise ratio (SNR), together with corresponding denoised mixtures. The shared denoising setting is 0.8, retained using development data [1, 3, 4].

My individual responsibility was to build the Streamlit dashboard that makes these results understandable and easy to explore. I integrated saved model predictions, WER/CER charts, transcript comparisons, audio players and downloadable reports. I also developed dashboard smoke tests, responded to review comments and updated demonstration documentation as the additional experiments became available [2, 5, 6].

This report describes my interface and integration work and the evidence used to check it. The group inference, scoring and statistical-analysis modules provide the underlying results. I reused those modules rather than developing a separate model-training or evaluation engine. The dashboard presents saved experiment predictions; it does not run live transcription.


---

## 2. Description of Individual Work

The dashboard connects the numerical evaluation with examples that users can inspect and hear. It is designed for a reader who wants to compare two speech-recognition systems without opening CSV files or running model inference. Users select the Development or Test dataset in the sidebar and explore three tabs.

### Results

The Results tab compares clean, noisy and denoised-noisy recordings using word error rate (WER), character error rate (CER) and inference timing. Users can inspect a noise category, compare results across SNR levels and view the change after denoising. Lower WER/CER means fewer transcription edits. Negative denoising changes mean that the processed recording produced fewer errors than its noisy counterpart.

### Listen & compare

The listening view selects one utterance, noise category and SNR. It displays the reference transcript and both models' predictions for the same recording. Clean, noisy, denoised-noisy and denoised-clean players allow comparison across four conditions when the matching control results are available. Per-example WER/CER and substitution, deletion and insertion counts explain how the prediction differs from the reference. A scored-text expander displays the normalized text used for evaluation.

### Methods & downloads

The third tab explains the scoring rules, saved-prediction workflow and experimental limitations. It provides downloads for summaries, final metrics, confidence intervals, the main analysis, the clean-control report and the development-strength results. A separate control exports the selected utterance's predictions.

### Additional experiment integration

I extended the original dashboard to include the denoised-clean control and strengths 0.5, 0.8 and 1.0. The clean control follows the selected dataset: 100 development or 300 test utterances per model. The strength experiment remains explicitly development-only even when Test is selected. These labels prevent development selection results from being mistaken for held-out test evidence.

Luca supplied the test-control predictions and report rows. My existing loader could display them when they became available; I verified the Test view and corrected the README paragraphs that still described these results as pending. The snapshot also includes Luca's updates to two smoke-test expectations [3, 5].


---

## 3. Detailed Implementation

The contribution uses Streamlit for layout and controls, pandas for filtering result tables and Plotly for interactive charts. Its main files are app.py, requirements-demo.txt, DEMO_README.md and tests/test_streamlit_smoke.py. The individual folder preserves the integrated versions with their source commit and checksums [2, 5, 6].

### 3.1. Loading and validating saved results

load_results() calls the team's result loader and summary function. load_control_results() uses the shared control module to load matched clean/control runs, retains the denoised-clean predictions and selects report rows for the requested split. load_strength_results() reads the saved development metrics and paired differences. Streamlit caches the loaded data. Missing files or invalid results produce an error message instead of an apparently complete chart.

The dashboard reuses asr_evaluation/analyze_results.py, evaluate_asr.py and denoised_clean_control.py. These are shared group dependencies. Their validation and aggregation remain attributed to the group; my contribution connects their outputs to the interface.

### 3.2. Metrics, charts and uncertainty

Corpus WER = (substitutions + deletions + insertions) / total reference words. CER uses character edits and total reference characters. The dashboard uses the shared aggregate counts rather than taking an unweighted average of per-utterance percentages. Chart values are multiplied by 100 for percentages; absolute changes and their confidence bounds are displayed in percentage points (pp).

Plotly grouped bars compare models and conditions, while line charts show SNR trends. The strength axis is categorical, with labels 0.5, 0.8 and 1.0. This avoids displaying intermediate settings that were not tested. The app presents saved paired confidence intervals and states that the strength-selection decision uses WER even when the CER view is selected.

### 3.3. Audio paths and reproducible checks

The Audio project folder field and ASR_AUDIO_ROOT setting locate local files using the prediction table's audio_path values. The interface selects the same utterance and condition for both models. If audio is absent, it shows a missing-file message and path while keeping the tables and transcripts available.

The smoke tests use Streamlit AppTest with pytest [7, 10]. They exercise both dataset selections, WER/CER controls, charts, downloads, transcript filters and saved report values. A temporary synthetic-audio test verifies that all four condition players resolve files. It checks player creation and path handling; actual browser listening requires a separate manual check.


---

## 4. Results

The contribution delivered an integrated three-tab dashboard with the main evaluation, development strength comparison and development/test denoised-clean control. Table 1 separates automated checks from manual playback evidence. The reported full-suite and audio-audit outputs were supplied during my local project work; they are not new GPU inference runs.

Table 1. Recorded validation evidence for the dashboard and its dependencies. The 144-test count belongs to the full group suite.

| Validation check | Observed result |
| --- | --- |
| Full group regression suite | 144 passed in 12.45 seconds |
| Smoke tests with test-control data (local) | 5 passed in 5.22 seconds |
| Individual launcher smoke run (fresh environment) | 5 passed in 13.81 seconds |
| Earlier referenced-audio audit | 7,700 unique files; 0 problems |
| Manual browser check | Test control chart, transcripts and selected audio playback worked |

The audio audit checked that files were readable, nonempty, mono and sampled at 16 kHz. It preceded the added test-control prediction paths and should not be interpreted as an updated audit of every later file. Synthetic test audio does not establish real listening quality. Figures 1 and 2 show the separately checked local Test view.

### 4.1. Held-out ASR evaluation (group-level context)

The following results are from the shared evaluation, not a separate experiment performed by the dashboard. Both models use 300 matched test utterances. Noisy and denoised-noisy conditions each pool 2,700 mixtures per model [1].

Table 2. Main test WER. Change is denoised-noisy minus noisy; changes use unrounded estimates.

| Model | Clean WER | Noisy WER | Denoised WER | Change (pp) [95% CI] |
| --- | --- | --- | --- | --- |
| Whisper Small | 3.36% | 7.52% | 7.45% | -0.08 [-1.25, +0.66] |
| Wav2Vec2 Base 960h | 3.54% | 23.74% | 22.26% | -1.48 [-1.81, -1.17] |

Whisper has the lower pooled noisy WER. Its denoising-change interval includes zero, leaving the direction uncertain. Wav2Vec2 shows a pooled WER reduction, but both models remain less accurate than on clean speech. These qualifications are retained in the dashboard and downloadable report.


---

### 4.2. Development-set denoising-strength comparison

The strength comparison uses 30 development utterances from 23 speakers and 270 noisy mixtures per setting. The shared analysis gives the two models equal weight and retains 0.8 unless an alternative has a lower mean WER and a paired 95% interval for its change entirely below zero. The test set is not used to select this setting [4].

Table 3. Development-only comparison under the shared equal-model-weight decision rule.

| Strength | Mean WER | Change vs. 0.8 (pp) [95% CI] | Decision |
| --- | --- | --- | --- |
| 0.5 | 17.22% | +0.03 [-0.47, +0.48] | Not selected |
| 0.8 | 17.19% | Reference | Retained |
| 1.0 | 21.59% | +4.40 [+3.03, +5.64] | Not selected |

Strength 0.5 benefits Whisper but worsens Wav2Vec2; strength 1.0 increases WER for both. The dashboard shows model-specific and mean results, confidence intervals and the saved decision. It does not claim that 0.8 is optimal for every model or noise condition. These strength intervals use 10,000 paired bootstrap replicates over speakers.

### 4.3. Denoised-clean control on the held-out test set

The control checks whether applying the denoiser to speech that is already clean changes recognition. It uses the retained strength of 0.8 and compares the same 300 test utterances before and after processing for each model. The saved control uses 2,000 paired bootstrap replicates over utterances [3].

Table 4. Held-out test control. Positive change means more errors after denoising.

| Model | Clean WER | Denoised clean WER | Change (pp) [95% CI] |
| --- | --- | --- | --- |
| Whisper Small | 3.36% | 3.42% | +0.06 [-0.20, +0.32] |
| Wav2Vec2 Base 960h | 3.54% | 3.85% | +0.30 [+0.03, +0.61] |

Whisper's WER interval includes zero. Wav2Vec2 shows a small WER increase with an interval above zero. The test CER changes are -0.05 pp for Whisper and +0.04 pp for Wav2Vec2, with both CER intervals including zero. The control is displayed separately from the main noisy comparison, and the Development selection continues to show its own 100-utterance results [3].

The chart/table checks compare displayed WER/CER changes and confidence bounds with the saved reports for both splits. This verifies the integration of report values; it does not establish a new statistical analysis or rerun the original models.


---

### 4.4. Dashboard examples and manual playback

Figure 1. Local Results view with Test selected: the matched clean/control chart and 300-utterance WER comparison. This screenshot documents the available held-out control, rather than a pending-status message.

![Figure 1. Local Results view with Test selected: the matched clean/control chart and 300-utterance WER comparison. This screenshot documents the available held-out control, rather than a pending-status message.](../Evidence/screenshots/test_control_results.webp)

Figure 2. Local Listen & compare view: denoised-clean audio and both models' saved transcripts. I verified that the selected audio played. Zero WER on this example does not imply zero corpus error.

![Figure 2. Local Listen & compare view: denoised-clean audio and both models' saved transcripts. I verified that the selected audio played. Zero WER on this example does not imply zero corpus error.](../Evidence/screenshots/test_control_audio.webp)


---

## 5. Summary and Conclusions

I built and integrated a Streamlit dashboard that makes the team's ASR experiment accessible through charts, transcripts, audio examples and report downloads. My work includes the three-tab interface, development/test controls, WER/CER displays, additional experiment integration, reproducible smoke tests and demo documentation. The saved five-case dashboard checks passed with the held-out control data; the supplied full group suite reported 144 passing tests.

This contribution connects corpus-level results with individual examples. A user can first see the overall difference between models, then inspect a particular noise/SNR condition and listen to a matching recording. The distinction between development selection and held-out evaluation remains visible throughout. The group results show that denoising effects depend on the model and condition; small changes require uncertainty estimates rather than an assumption that processing always helps.

I addressed review requests through four contribution commits. The original team history remains the evidence of the work; copying snapshots into an individual folder does not recreate or replace that history.

Table 5. Contribution history. Luca's dedd17c supplies the test-control results and updates two existing smoke-test expectations.

| Commit | Contribution |
| --- | --- |
| 1d9c987 | Initial dashboard and demonstration files |
| b2ab52f | Review fixes and initial smoke tests |
| 5a8f15f | Additional reports, expanded checks and strength-axis correction |
| af797e2 | Documentation of available held-out control results |

The experiment uses digitally mixed read English speech, one denoiser and a limited sample. Audio playback needs local files, and the interface depends on valid saved results. Short-segment perturbation sensitivity maps were not implemented; transcript/listening examples do not substitute for that proposed experiment. Future work could add those maps, stronger test coverage for real media playback and evaluation on real-world recordings.

### Reproduce the integrated dashboard

From the team repository root, with its Python environment activated:

```bash
python -m pip install -r requirements-demo.txt pytest
```

```bash
python -m streamlit run app.py
```

```bash
python -m pytest tests/test_streamlit_smoke.py -q
```

The named individual folder also contains an optional launcher and instructions for running its preserved code snapshot with a complete team checkout. No datasets or model checkpoints are duplicated in that folder.


---

## 6. Code Originality and AI-Assisted Development

The dashboard was developed with AI-assisted drafting, integration of shared evaluation modules, local testing and team review.

### Development approach

ChatGPT assisted with drafting Streamlit code, debugging, constructing smoke tests, revising documentation and preparing presentation material. I used the drafts in the project workflow, ran the application locally, executed the reported test commands, checked selected audio playback, supplied screenshots and submitted changes for review. I updated the work in response to the team's feedback.

The dashboard uses Streamlit, Plotly and pandas library APIs [7-9]. The shared asr_evaluation modules, model predictions, bootstrap analyses, denoising outputs and datasets retain their group or original-project attribution. My individual contribution is the interface, results integration, dashboard validation and demonstration documentation. It does not include training the pretrained recognition models or independently producing all of the team's inference results.

### Internet code originality calculation

I did not directly copy code from external tutorials, Stack Overflow answers or unrelated GitHub projects. This is my declaration about the development workflow; the shared team code is attributed separately.

The internet-code formula used in the individual-report format is:

Internet-code percentage = [(Lc - Lm) / (Lc + Lo)] x 100

Lc denotes lines copied from external internet sources, Lm denotes copied lines subsequently modified, and Lo denotes independently added lines under the course definition. Based on my confirmation, Lc = 0 and Lm = 0 for direct external copying. With a positive Lo, the calculation is:

[(0 - 0) / (0 + Lo)] x 100 = 0%

The reported direct internet-copying percentage is therefore 0%, based on the author declaration. No exact Lo count or automated plagiarism score is asserted. This statement covers direct copying from identified external code sources; it does not claim that the implementation was written without AI assistance. AI-generated lines are disclosed below rather than represented as unaided independent work. Shared group modules and predictions retain their separate attribution.

### AI assistance disclosure

ChatGPT-generated material was used in the code and supporting documents. I reviewed and integrated the drafts, ran the implementation and tests, checked local playback and submitted the work for team review. AI assistance is disclosed separately from direct internet copying.


---

## 7. References

[1] Group 3. Speech recognition under background noise: final ASR results. https://github.com/Simba-gwu/Final-Project-Group3/blob/af797e2a7967cc0b2ede50c38f749659d7e9836c/reports/asr/final_results.md

[2] Srujitha Devineni contribution. Integrated Streamlit dashboard snapshot. https://github.com/Simba-gwu/Final-Project-Group3/blob/af797e2a7967cc0b2ede50c38f749659d7e9836c/app.py

[3] Luca Guerra. Denoised-clean control, including held-out test results at strength 0.8. https://github.com/Simba-gwu/Final-Project-Group3/blob/af797e2a7967cc0b2ede50c38f749659d7e9836c/reports/asr/denoised_clean_control.md

[4] Group 3. Denoising strength: ASR results on the development sample. https://github.com/Simba-gwu/Final-Project-Group3/blob/af797e2a7967cc0b2ede50c38f749659d7e9836c/reports/denoising_strength/strength_results.md

[5] Integrated dashboard smoke tests, including Luca's test-control expectations. https://github.com/Simba-gwu/Final-Project-Group3/blob/af797e2a7967cc0b2ede50c38f749659d7e9836c/tests/test_streamlit_smoke.py

[6] Project demonstration and reproduction instructions. https://github.com/Simba-gwu/Final-Project-Group3/blob/af797e2a7967cc0b2ede50c38f749659d7e9836c/DEMO_README.md

[7] Streamlit documentation. App testing and AppTest. https://docs.streamlit.io/develop/api-reference/app-testing

[8] Plotly documentation. Bar charts in Python. https://plotly.com/python/bar-charts/

[9] pandas documentation. https://pandas.pydata.org/docs/

[10] pytest documentation. https://docs.pytest.org/en/stable/

[11] OpenSLR. LibriSpeech ASR corpus. https://www.openslr.org/12

[12] OpenSLR. MUSAN: Music, Speech and Noise corpus. https://www.openslr.org/17
