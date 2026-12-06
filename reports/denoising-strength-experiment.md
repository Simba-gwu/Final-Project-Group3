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

A separate 30-utterance test-split pilot was generated earlier. It is retained as a pilot only and must not be used to select the denoising strength.

The development sample should be used to compare strengths and finalize the setting. The test split must remain reserved for final evaluation after the setting is frozen.

## 7. ASR evaluation handoff

ASR evaluation has not yet been completed for this strength comparison. No claim is made that 0.5, 0.8, or 1.0 is the best setting.

Simbarashe should evaluate all three strengths on the same matched development sample and report WER, CER, and appropriate statistical comparisons.

The existing ASR evaluator was not modified as part of this contribution.
