# Denoising Strength Experiment — Vaishali

## 1. Objective

Compare three spectral-gating denoising strengths:

- 0.5
- 0.8 (existing baseline)
- 1.0

The objective is to prepare matched audio inputs for ASR evaluation and investigate whether denoising strength affects speech-recognition robustness.

## 2. Methodology

- Audio sample rate: 16 kHz
- Audio format: mono WAV
- Denoising library: noisereduce
- Denoising mode: non-stationary
- Configurable parameter: prop_decrease
- Development sample: 30 utterances
- Speakers represented: 23
- Noise types: 3
- SNR levels: 0, 10, and 20 dB
- Total matched noisy mixtures: 270

The development sample manifest is maintained in the repository at:

`manifests/dev_sample_30.csv`

It contains 270 records and is an exact copy of the original development sample manifest.

## 3. Implementation

Updated `audio_processing/denoise.py` so `denoise_file()` accepts a configurable `prop_decrease` parameter.

The default remains `PROP_DECREASE = 0.8`, preserving compatibility with existing calls.

Created the reproducible generation script:

`audio_processing/run_strength_experiment.py`

The script generates denoised audio at strengths 0.5 and 1.0 using the same 270 development mixtures.

## 4. Generated outputs

Output directory:

`data/denoising_strength_experiment_dev/`

Metadata:

`data/denoising_strength_experiment_dev/experiment_metadata.csv`

| Strength | Files generated |
|---|---:|
| 0.5 | 270 |
| 1.0 | 270 |
| Total | 540 |

The existing 0.8 baseline outputs are stored separately under:

`data/denoised/noisy/`

Generated WAV files and experiment metadata are kept in the local data directory and are not committed to GitHub.

## 5. Reproducibility and validation

The generation script validates the manifest before processing:

- Required columns and values are present.
- Exactly 270 development records are available.
- Exactly 30 unique utterances are represented.
- All three noise types and all three SNR levels are included for each utterance.
- No duplicate utterance/noise/SNR records exist.
- All referenced input files exist.

Each generated audio file is checked for:

- Correct 16 kHz sample rate.
- Mono audio.
- Non-empty audio.
- Finite numerical values.
- Successful file creation.

The script also checks that exactly 270 WAV files and 270 metadata records exist for each strength and that no duplicate output metadata records exist.

Validation results:

- Manifest records: 270
- Strength 0.5 WAV files: 270
- Strength 1.0 WAV files: 270
- Metadata records: 540
- Missing output files: 0
- Invalid audio files: 0
- Incorrect sample rates: 0
- Non-mono or empty audio files: 0
- Non-finite audio values: 0
- Duplicate output metadata records: 0

Result: VALIDATION PASSED.

## 6. Test-set separation

A separate 30-utterance test-split pilot was generated earlier. It was not used to choose the denoising strength. The comparison of strengths 0.5, 0.8, and 1.0 was performed on development data only; the held-out test set was not used for this selection.

After the development comparison retained the shared setting of `prop_decrease=0.8`, the primary ASR evaluation used that frozen setting for its held-out test results. Those primary results are documented in [reports/asr/final_results.md](asr/final_results.md).

## 7. Completed ASR strength comparison

The matched ASR comparison has now been completed using the saved development predictions for both Whisper Small and Wav2Vec2 Base 960h. The analysis is documented in [reports/denoising_strength/strength_results.md](denoising_strength/strength_results.md).

The comparison covered 30 development utterances from 23 speakers, across three noise types and three SNR levels (270 matched noisy mixtures per strength). The two models were evaluated at each of the three strengths, and the analysis used a paired speaker-cluster bootstrap with 10,000 replicates (seed 6312).

| Denoising strength | Mean WER across both models | Change relative to 0.8 [95% CI] | Meets the pre-specified selection rule? |
|---:|---:|---:|---|
| 0.5 | 17.22% | +0.03 pp [-0.47 pp, +0.48 pp] | No |
| **0.8** | **17.19%** | Reference | **Retained** |
| 1.0 | 21.59% | +4.40 pp [+3.03 pp, +5.64 pp] | No |

The decision rule required an alternative to have both a lower equal-weight mean WER across the two models and a paired 95% confidence interval for the change entirely below zero. Neither alternative met both requirements, so the shared setting remains **`prop_decrease=0.8`**. Strength 0.5 reduced Whisper Small's WER but increased Wav2Vec2's WER; strength 1.0 increased WER for both models. The comparison is development-only and should not be described as a separate held-out test of the candidate strengths.

The earlier handoff asking for the ASR strength comparison is superseded by these completed results. The main held-out test results using the retained 0.8 setting are reported separately in [reports/asr/final_results.md](asr/final_results.md).
