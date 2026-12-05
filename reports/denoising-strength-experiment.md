# Denoising Strength Experiment — Vaishali

## Objective
Compare three spectral-gating denoising strengths:
- 0.5
- 0.8 (existing baseline)
- 1.0

The purpose is to prepare matched audio inputs for ASR evaluation and determine whether denoising strength affects speech-recognition robustness.

## Method
- Audio sample rate: 16 kHz
- Audio format: mono WAV
- Denoising library: noisereduce
- Denoising mode: non-stationary
- Parameter: prop_decrease
- Development sample: 30 utterances
- Speakers represented: 23
- Noise types: 3
- SNR levels: 0, 10, and 20 dB
- Total matched noisy mixtures: 270

The development sample manifest is:
`data/denoising_strength_pilot/dev_sample_30.csv`

## Implementation
Updated `audio_processing/denoise.py` so `denoise_file()` accepts a configurable `prop_decrease` parameter. Its default remains the existing value of 0.8.

Created the reproducible generation script:
`audio_processing/run_strength_experiment.py`

The script generates strengths 0.5 and 1.0 using the same 270 development mixtures.

## Generated outputs
Output directory:
`data/denoising_strength_experiment_dev/`

Metadata:
`data/denoising_strength_experiment_dev/experiment_metadata.csv`

| Strength | Files generated |
|---|---:|
| 0.5 | 270 |
| 1.0 | 270 |
| Total | 540 |

The existing 0.8 baseline is stored separately under:
`data/denoised/noisy/`

## Validation
- Metadata rows: 540
- Strength 0.5 files: 270
- Strength 1.0 files: 270
- Missing files: 0
- Invalid audio files: 0
- Incorrect sample rates: 0
- Non-mono or empty audio files: 0

Result: VALIDATION PASSED.

## Important evaluation note
A separate 30-utterance test-split pilot was generated earlier. It is retained as a pilot only and must not be used to select the denoising strength.

The development sample should be used to compare strengths and finalize the setting. The test split should remain reserved for final evaluation after the setting is frozen.

## ASR evaluation handoff
ASR evaluation has not yet been performed for this strength comparison. No claim is made that 0.5, 0.8, or 1.0 is the best setting.

Simbarashe should evaluate all three strengths on the same matched development sample and report WER, CER, and the relevant statistical comparisons.

The existing ASR evaluator was not modified as part of this contribution.
