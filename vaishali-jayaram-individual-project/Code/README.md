# Individual Contribution: Audio Processing and Denoising

This folder contains the code for Vaishali Jayaram's individual contribution to the DATS 6312 speech-recognition project. It covers audio validation, non-stationary spectral noise reduction, batch processing, independent SNR validation, and waveform/spectrogram visualization.

## Files

- `denoise.py` — validates a mono 16 kHz waveform and denoises one file with `noisereduce`. The function accepts a configurable `prop_decrease` argument; the retained default is `0.8`.
- `process_dataset.py` — batch-processes each unique clean recording and all noisy mixtures, then writes a metadata CSV.
- `validate_snr.py` — independently reconstructs the noise component and checks the achieved SNR against the requested target.
- `visualize_audio.py` — creates waveform and spectrogram comparisons for speech, music, and environmental noise at 0 dB SNR.
- `requirements.txt` — Python dependencies for the audio-processing contribution.

The copies in this individual folder document the contribution. The integrated, runnable package is in the group project's [`Code/audio_processing/`](../../Code/audio_processing/) directory.

## Method and selected setting

- Sample rate: 16,000 Hz
- Channels: mono
- Denoising: `noisereduce` non-stationary spectral gating (`stationary=False`)
- Strength parameter: `prop_decrease`
- Retained default: `0.8`
- Output: PCM 16-bit WAV

The values `0.5`, `0.8`, and `1.0` were compared using matched development-set ASR predictions. The predefined equal-weight rule retained `0.8`; the held-out test set was not used to select the strength. Results are documented in [`Code/reports/denoising_strength/strength_results.md`](../../Code/reports/denoising_strength/strength_results.md).

## Run order

Run these commands from the group project's `Code/` directory (`cd Code` from the repository root) after setting up the environment and preparing the datasets:

```bash
python -m audio_processing.process_dataset
python -m audio_processing.validate_snr
python -m audio_processing.visualize_audio
```

The setup instructions and dataset preparation steps are in [`Code/README.md`](../../Code/README.md) and [`Code/setup_pipeline.sh`](../../Code/setup_pipeline.sh).

## Results

- Clean recordings processed: 400
- Noisy mixtures processed: 3,600
- Total denoised WAV files: 4,000
- Missing outputs: 0
- Invalid audio files: 0
- Incorrect sample rates: 0
- Non-mono outputs: 0
- Noisy mixtures independently SNR-validated: 3,600
- Mean absolute SNR error: 0.00014 dB
- Maximum absolute SNR error: 0.01573 dB

SNR validation verifies noisy-mixture construction. It does not, by itself, show whether denoising improves transcription accuracy; that question is evaluated separately by the group's ASR analysis.

## Reproducibility notes

Raw LibriSpeech/MUSAN data and generated WAV files are kept locally and are not committed to GitHub because of their size. The integrated project scripts create denoised audio and metadata under `Code/data/denoised/` and reports/figures under [`Code/reports/audio_processing/`](../../Code/reports/audio_processing/).
