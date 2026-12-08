# Dashboard code snapshot

`app.py`, `requirements-demo.txt`, `DEMO_README.md` and `tests/test_streamlit_smoke.py` are unchanged integrated contribution snapshots from team commit `af797e2`. Their checksums are recorded in `../Evidence/source_manifest.json`.

The application requires the group's shared `asr_evaluation` modules, saved predictions and reports. These remain attributed to the team rather than copied into this individual folder.

From the group repository root, run the snapshot with:

```bash
python srujitha-devineni-individual-project/Code/run_contribution.py --group-root Code
python srujitha-devineni-individual-project/Code/run_contribution.py --group-root Code --test
```

The launcher stages the dependencies temporarily and runs this folder's unchanged app/tests. It defaults audio playback to the given group checkout. See the parent README for dependencies and reproduction details. `DEMO_README.md` is the original integrated guide, whose commands run from the team repository root.
