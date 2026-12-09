# Luca Guerra – code for my part of the Group 3 project

My contribution was **data preparation** (LibriSpeech + MUSAN) and the **denoised-clean control**.
All of this code also lives in the group repository under `Code/`, where it runs together with
my teammates' modules.

| File | What it is | Where it lives in the group repo |
|---|---|---|
| `prepare_data.py` | Downloads LibriSpeech dev-clean/test-clean and MUSAN; samples 100 dev / 300 test utterances across speakers; filters and splits MUSAN; mixes every utterance with speech, music and noise at 20/10/0 dB; writes `mixtures.csv` and `summary.json` | `Code/prepare_data.py` |
| `denoised_clean_control.py` | Checks that each denoised-clean run used the same settings as the main run, then reports WER/CER for clean vs denoised clean with paired-bootstrap 95% CIs | `Code/asr_evaluation/denoised_clean_control.py` |
| `test_denoised_clean_control.py` | Offline tests for the control script (synthetic predictions with known answers) | `Code/tests/` |
| `evaluate_asr_denoised_clean.diff` | My changes to the group's `evaluate_asr.py`, which add the optional `denoised_clean` condition (the rest of that file is Simbarashe's) | `Code/asr_evaluation/evaluate_asr.py` |
| `test_asr_evaluation_denoised_clean.diff` | The tests I added for the new condition | `Code/tests/test_asr_evaluation.py` |
| `report_figures.py` | Makes the figures in my individual report from the group's saved results | – |

I also changed two expectations in `Code/tests/test_streamlit_smoke.py` so the dashboard tests accept
denoised-clean results for the test split (`has_control` now checks whether the control file exists, and the
expected utterance count is 100 for dev and 300 for test).

## How to run (from the group repo's `Code/` folder)

```bash
python prepare_data.py download --root data/raw
python prepare_data.py build --librispeech data/raw/LibriSpeech --musan data/raw/musan --out data/prepared

# denoised-clean control (after setup_pipeline.sh has produced data/denoised/)
python -m asr_evaluation.evaluate_asr run --model whisper-small --split dev --conditions denoised_clean --revision 973afd24965f72e36ca33b3055d56a652f456b4d
python -m asr_evaluation.evaluate_asr run --model wav2vec2-base-960h --split dev --conditions denoised_clean --revision 22aad52d435eb6dbaf354bdad9b0da84ce7d6156
#   (repeat with --split test --confirm-test-run once all settings are frozen)
python -m asr_evaluation.denoised_clean_control

python report_figures.py . figures   # figures for the individual report
```
