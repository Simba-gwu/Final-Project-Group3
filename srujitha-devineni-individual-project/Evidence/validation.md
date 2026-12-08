# Validation evidence

## Local outputs supplied during the project

| Check | Observed result | What it establishes |
|---|---|---|
| Original dashboard smoke run | 3 passed in 2.99 seconds | Initial dashboard checks executed locally |
| Expanded smoke run | 5 passed in 5.02 seconds | Added control and strength integration checks executed |
| Latest smoke run on Luca's test-control branch | 5 passed in 5.22 seconds | Current checks pass with held-out control data |
| Full group suite with test-control files | 144 passed in 12.45 seconds | Group regression checks passed in the supplied local environment |
| Earlier audio-file audit | 7,700 unique paths checked, 0 problems | Referenced files were readable, nonempty, mono and 16 kHz at that audit |
| Latest manual Test view | 300-utterance control chart and transcripts displayed; playback confirmed | The displayed test-control results and a selected real audio example worked locally |

These are local validation results supplied in the project session, not GitHub Actions results. The 7,700-file audit predates the added test-control predictions and is not a new audit of every path after that update. The 144-test count belongs to the entire group suite.

## Smoke-test coverage in this submission

Five collected cases come from three test functions: test/development view coverage (two cases), temporary audio-player fixtures (one case), and WER/CER report comparisons (two cases). The synthetic-player fixture test uses the development split. Report-comparison tests cover both development and test, including 100/300 utterance counts.

Synthetic fixtures test path resolution and player creation. Actual browser playback and audio quality require manual listening. The supplied screenshots show the held-out Test clean-control chart and a denoised-clean sample with both model transcripts.

## Screenshots

- `screenshots/test_control_results.webp`: 300 test utterances and paired WER changes.
- `screenshots/test_control_audio.webp`: denoised-clean playback and saved transcripts for a test example.

The screenshots show one moment in the local UI. A zero WER on one example does not imply a zero error rate across the test corpus.

## Fresh package verification

On December 8, 2026, the individual launcher was run in a newly created Python environment with the declared dashboard dependencies and pytest, using team snapshot `af797e2`. Output: `5 passed in 13.81s`. This confirms the packaged launcher can stage and execute the five existing dashboard checks. It is separate from the earlier supplied 144-test group-suite output.
