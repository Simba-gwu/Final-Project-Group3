# Srujitha Devineni - Individual Project

Individual contribution: **Evaluation Interface and Streamlit Dashboard for Noise-Robust Automatic Speech Recognition**, DATS 6312, Fall 2026.

This folder follows the group repository's `vaishali-jayaram-individual-project` organization. Add it beside that folder in the **existing group repository**; a new personal GitHub repository is not required to match this structure.

## Contents

- `Code/`: integrated dashboard snapshot, demonstration guide, requirements, smoke tests and optional launcher.
- `Individual-Final-Project-Report/`: nine-page PDF report and editable Markdown source.
- `Evidence/`: original contribution history, source checksums, recorded validation and local dashboard screenshots.

[Read the individual report](Individual-Final-Project-Report/srujitha-devineni-final-project.pdf).

## Contribution and attribution

I built and integrated the Streamlit interface, charts, transcript comparisons, audio playback, downloads, dashboard tests and demo documentation, with AI assistance and team review. The application reuses the team's model predictions, validation and statistical-analysis modules. Luca supplies the denoised-clean control; Vaishali contributes audio processing and strength-experiment outputs; Simba supplies the main model evaluation and analysis. Luca also updated two integrated smoke-test expectations for the test-control data.

The four source snapshots in `Code/` match team commit `af797e2a7967cc0b2ede50c38f749659d7e9836c`; `Evidence/source_manifest.json` records checksums. The snapshot does not recreate the original Git history or claim authorship of shared inference and analysis modules.

## Run the integrated application

From the **group repository root**, with a complete checkout containing both models' dev/test control predictions and strength reports:

```bash
source .venv/bin/activate
python -m pip install -r Code/requirements-demo.txt pytest
python -m streamlit run Code/app.py
python -m pytest Code/tests/test_streamlit_smoke.py -q
```

Expected dashboard result with the matching complete snapshot: **5 passed**. The recorded full group-suite output was **144 passed**; that count is not a claim that I wrote 144 tests. See `Evidence/validation.md` for the separate dates/runs and limits.

## Run this folder's preserved snapshot

From the group repository root:

```bash
python srujitha-devineni-individual-project/Code/run_contribution.py --group-root Code
python srujitha-devineni-individual-project/Code/run_contribution.py --group-root Code --test
```

The optional launcher stages this folder's app/tests with temporary copies of four shared modules and the required results/reports from the given checkout. It does not modify that checkout or download data. The earlier fresh-environment run of this unchanged launcher and code passed all five smoke cases.

To run after downloading only this folder, first install `Code/requirements-demo.txt` and pytest, then pass the path to a complete separate team checkout as `--group-root`. Running `Code/app.py` alone cannot resolve the required team files.

Real playback requires local audio under the selected Audio project folder (or `ASR_AUDIO_ROOT`). Charts and transcripts need no raw audio or GPU. No audio datasets, model checkpoints or virtual environments are included here.

## Report and development disclosure

The report follows the seven main sections of the supplied individual-report example and describes my own contribution, results integration, tests and lessons. It includes AI-assistance disclosure and source attribution. It records the author-confirmed 0% direct external internet-copying declaration separately from AI-assisted development; this is not an automated originality score or a claim of unaided authorship.

No new software license is asserted over the team's code. The report and screenshots distinguish individual contribution from shared experimental results.
