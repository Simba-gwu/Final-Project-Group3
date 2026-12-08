# Speech Recognition Under Background Noise

**The Impact of Audio Denoising on Transcription Accuracy**<br>
DATS 6312 – Natural Language Processing · Group 3

> This is the detailed documentation for the project code. **Run every command in this file from the `Code/` directory** (`cd Code` from the repository root): scripts, manifests and saved predictions use paths relative to it, such as `data/...`, `results/...` and `reports/...`. The submission index is the [repository README](../README.md).

## Overview

This project studies how background noise affects automatic speech recognition (ASR), and whether a conventional audio-denoising step can improve transcription accuracy. We compare two pretrained speech-recognition models on the same LibriSpeech recordings under clean, noisy, and denoised-noisy conditions.

The project uses **inference only**: neither model is trained or fine-tuned as part of this experiment.

### Research questions

1. How much do different types and levels of background noise affect Whisper Small and Wav2Vec2 Base 960h?
2. Does applying signal-processing-based denoising before recognition recover accuracy lost to noise?
3. How do the models compare in transcription accuracy and inference speed?

## Team

- **Vaishali Jayaram** — audio processing, denoising, SNR validation, and configurable denoising-strength experiment.
- **Srujitha Devineni** — interactive Streamlit dashboard for exploring results and audio examples.
- **Simbarashe Mpofu** — ASR inference, evaluation, and statistical analysis.
- **Luca Guerra** — denoised-clean control experiment, matched-run validation, paired-bootstrap analysis, tests, and documentation.

## Data and experiment design

### Datasets

- **LibriSpeech** provides English read-speech recordings paired with reference transcripts.
- **MUSAN** provides background speech, music, and environmental-noise recordings.

| Split | LibriSpeech subset | Utterances | Speakers | Speech duration |
|---|---|---:|---:|---:|
| Development | dev-clean | 100 | 40 | 12.69 min |
| Test | test-clean | 300 | 40 | 40.54 min |

Clips longer than 30 seconds were excluded. The sampling seed is **6312**. Development and test use disjoint MUSAN noise files.

### Noise conditions

Each speech utterance is mixed with three MUSAN noise categories:

- **Competing speech (babble)**
- **Music** (tracks marked as having no vocals)
- **Environmental noise**

Each mixture is created at **20, 10, and 0 dB signal-to-noise ratio (SNR)**. The same noise segment is reused across the three SNR levels for a given utterance and noise category, so the noise loudness is what changes.

All audio is represented as mono, 16 kHz audio. The achieved SNRs were independently validated; the mean absolute SNR error was 0.00014 dB and the maximum absolute error was 0.01573 dB.

### Recognition conditions

For each utterance, both models are evaluated on:

1. **Clean** — original LibriSpeech audio.
2. **Noisy** — audio mixed with MUSAN background noise.
3. **Denoised noisy** — the noisy mixture after audio denoising.

This gives 1 clean, 9 noisy, and 9 denoised-noisy recordings per utterance. Per model, the experiment contains **1,900 development records** and **5,700 test records**.

A separate **denoised-clean control** checks whether applying the denoiser to already-clean speech changes recognition. This control is kept outside the main three-condition summaries. Results cover 100 development and 300 held-out test utterances per model at the selected denoising strength of 0.8. See the [denoised-clean control report](reports/asr/denoised_clean_control.md).

## Models

| Model | Checkpoint | Architecture and decoding |
|---|---|---|
| Whisper Small | `openai/whisper-small` | Transformer encoder-decoder; English transcription with greedy decoding |
| Wav2Vec2 Base 960h | `facebook/wav2vec2-base-960h` | Transformer encoder with a CTC output layer; greedy CTC decoding |

The models use pinned Hugging Face revisions and the same audio recordings and text-normalization approach. The evaluation uses float32 precision and batch size 1 on an NVIDIA A10G GPU.

## Audio processing and denoising

The team uses the `noisereduce` Python package with **non-stationary spectral gating**. This method estimates noise from the input audio and attenuates time-frequency components estimated to be noise.

The final shared setting is **`prop_decrease=0.8`**. Original clean and noisy files are preserved; denoised outputs are saved separately.

The denoising-strength experiment compared 0.5, 0.8, and 1.0 on a matched **development-only** sample of 30 utterances from 23 speakers (270 noisy mixtures per strength). The equal-weight mean WER across both models was:

| Denoising strength | Mean WER across both models |
|---:|---:|
| 0.5 | 17.22% |
| **0.8** | **17.19%** |
| 1.0 | 21.59% |

Neither alternative met the pre-specified rule for replacing 0.8: it had to achieve a lower mean WER and a paired 95% confidence interval for the change entirely below zero. Therefore, **0.8 was retained**. No test-set data was used to select the strength.

## Evaluation metrics

- **Word Error Rate (WER):**<br>
  `WER = (S + D + I) / N`, where substitutions (S), deletions (D), and insertions (I) are divided by the number of words in the reference transcript (N).
- **Character Error Rate (CER):** the same edit-distance calculation at character level.
- **Real-Time Factor (RTF):** inference time divided by audio duration. An RTF below 1 means inference is faster than real time.

WER and CER are calculated at corpus level by summing the edit counts and reference lengths across a group before dividing. The analysis reports paired-bootstrap 95% confidence intervals using 2,000 replicates and seed 6312.

## Main results

The following are the **held-out test-set** results. Noisy and denoised-noisy results pool all noise categories and SNR levels.

| Condition | Whisper Small WER | Wav2Vec2 Base 960h WER |
|---|---:|---:|
| Clean | 3.36% | 3.54% |
| Noisy | 7.52% | 23.74% |
| Denoised noisy | 7.45% | 22.26% |

### Key findings

- **Whisper Small is more robust to noise in this experiment.** Its overall noisy WER is 7.52%, compared with 23.74% for Wav2Vec2.
- **Competing speech is the hardest noise category.** At 0 dB SNR, WER reaches 29.49% for Whisper Small and 85.25% for Wav2Vec2.
- **Denoising has different effects across models.** Across all noisy conditions, the WER change (denoised minus noisy) is -0.08 percentage points for Whisper Small (95% CI includes zero) and -1.48 percentage points for Wav2Vec2 (95% CI excludes zero).
- **Wav2Vec2 is faster on the tested hardware.** Measured RTF is 0.0017 for Wav2Vec2 and 0.0376 for Whisper Small on one NVIDIA A10G GPU (about 22 times faster by this measurement).
- Denoising does not restore either model to its clean-audio WER.

![Overall test-set WER by condition](reports/asr/figures/overall_wer_by_condition.png)

![Test-set WER by noise type and SNR](reports/asr/figures/wer_by_snr_and_noise.png)

See the [complete ASR results report](reports/asr/final_results.md) for confidence intervals, CER, detailed condition-level tables, hallucination analysis, limitations, and further figures. The [denoising-strength report](reports/denoising_strength/strength_results.md) contains the development-set comparison.

## Interactive dashboard

The Streamlit app provides three areas:

- **Results** — compare WER/CER, models, noise categories, and SNR levels.
- **Listen & compare** — inspect clean, noisy, and denoised examples, compare model transcripts, and listen to audio.
- **Methods & downloads** — review metric definitions and download result tables and reports.

The dashboard reads saved predictions; it does not rerun model inference. Audio playback requires the local project `data/` directory, placed at `Code/data/`. Charts and transcript comparisons work without the audio files.

### Run the dashboard

From the repository root:

```bash
cd Code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m streamlit run app.py
```

By default the dashboard looks for audio under `Code/data/`. If the `data/` folder is elsewhere, set `ASR_AUDIO_ROOT` to the directory that contains it, or enter that directory in the dashboard's audio-folder field.

See [DEMO_README.md](DEMO_README.md) for details and the reproducible dashboard smoke test.

## Reproducing the pipeline

The audio datasets and generated audio files are not committed to GitHub; they must be downloaded and generated locally.

For the full ASR/audio pipeline, use a Python environment with the dependencies in `requirements-asr.txt`, install the appropriate PyTorch build for the machine, and follow the project setup script:

```bash
cd Code
python3 -m venv asr-env
source asr-env/bin/activate
python -m pip install --upgrade pip
# Install the appropriate PyTorch build for your machine first.
python -m pip install -r requirements-asr.txt
./setup_pipeline.sh
```

The setup script prepares the LibriSpeech and MUSAN data under `Code/data/` and generates the audio-processing outputs. See the detailed instructions before downloading the datasets:

- [Data preparation guide](DATA_README.md)
- [Audio processing guide](audio_processing/README.md)
- [ASR evaluation guide](asr_evaluation/README.md)

### Tests

After installing the ASR dependencies (including the appropriate PyTorch build) and the dashboard dependencies, from the `Code/` directory:

```bash
python -m pip install -r requirements-asr.txt
python -m pip install -r requirements-demo.txt
python -m pytest -q
```

To run only the Streamlit dashboard smoke tests (from `Code/`):

```bash
python -m pip install -r requirements-demo.txt pytest
python -m pytest tests/test_streamlit_smoke.py -q
```

## Code structure

```text
Code/
├── README.md                      # This file
├── app.py                         # Streamlit results dashboard
├── prepare_data.py                # LibriSpeech and MUSAN preparation
├── audio_processing/              # Audio validation, denoising, SNR checks
├── asr_evaluation/                # ASR inference, analysis, and reports
├── manifests/                     # Development sample manifest
├── results/
│   ├── asr/                       # Saved model predictions and run metadata
│   └── denoising_strength/        # Development strength-experiment predictions
├── reports/
│   ├── asr/                       # Main results, confidence intervals, figures
│   ├── audio_processing/          # SNR validation and audio visualizations
│   └── denoising_strength/        # Development strength comparison
├── tests/                         # Automated tests
├── setup_pipeline.sh              # Data preparation and denoising pipeline
├── requirements*.txt              # Pipeline, ASR and dashboard dependencies
├── DATA_README.md                 # Dataset instructions
├── DEMO_README.md                 # Dashboard instructions
└── data/                          # Local audio (not committed; created by setup_pipeline.sh)
```

## Limitations

- The speech data consists of read English audiobook recordings; spontaneous speech, accents, reverberation, microphones, and real-world overlapping speakers may behave differently.
- Noise is digitally mixed with clean speech. These controlled mixtures do not capture every property of real noisy recordings.
- The strength comparison uses a relatively small development sample (30 utterances from 23 speakers); it supports the shared setting decision but is not a separate large-scale test.
- Only one conventional denoising method was evaluated. Neural speech enhancement and other approaches may produce different results.
- Runtime measurements are hardware-dependent and were collected on one NVIDIA A10G GPU.

## References

- [LibriSpeech dataset](https://www.openslr.org/12)
- [MUSAN corpus](https://www.openslr.org/17)
- [Whisper Small model](https://huggingface.co/openai/whisper-small)
- [Wav2Vec2 Base 960h model](https://huggingface.co/facebook/wav2vec2-base-960h)
- [noisereduce Python package](https://github.com/timsainb/noisereduce)
- [Streamlit documentation](https://docs.streamlit.io/)
