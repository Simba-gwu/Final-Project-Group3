# Speech Recognition Under Background Noise: The Impact of Audio Denoising on Transcription Accuracy

**DATS 6312 – Natural Language Processing · Group 3 · Final Project**

## Team and contributions

| Member | Contribution |
|---|---|
| Vaishali Jayaram | Audio processing, denoising, SNR validation, and the configurable denoising-strength experiment |
| Srujitha Devineni | Interactive Streamlit dashboard for exploring results and audio examples |
| Simbarashe Mpofu | ASR inference, evaluation, and statistical analysis |
| Luca Guerra | Denoised-clean control experiment, matched-run validation, paired-bootstrap analysis, tests, and documentation |

## Project summary

We measured how background noise affects two pretrained speech-recognition models, Whisper Small and Wav2Vec2 Base 960h, and whether a conventional denoising step (`noisereduce` spectral gating) recovers the lost accuracy. LibriSpeech utterances were mixed with MUSAN babble, music and environmental noise at 20, 10 and 0 dB SNR, and each model transcribed the clean, noisy and denoised-noisy audio. Results are reported as corpus-level word and character error rates with paired-bootstrap 95% confidence intervals; the models are used for inference only.

On the held-out test set, Whisper Small was far more robust to noise (7.52% noisy WER versus 23.74% for Wav2Vec2), competing speech was the hardest noise type, and denoising did not restore either model to its clean-audio accuracy. A development-only experiment retained a denoising strength of 0.8. Full results, methods and limitations are in [Code/README.md](Code/README.md) and [Code/reports/asr/final_results.md](Code/reports/asr/final_results.md).

## Submission contents

| Folder | Contents |
|---|---|
| [Code/](Code/) | All project code, tests, manifests, saved predictions, result tables, figures and the detailed [code README](Code/README.md) |
| [Group-Proposal/](Group-Proposal/) | Project proposal: `Group-3-Proposal.pdf` (to be added) |
| [Final-Group-Project-Report/](Final-Group-Project-Report/) | Final group report: [`Group-3-Final-Report.pdf`](Final-Group-Project-Report/Group-3-Final-Report.pdf) and the editable [`Group-3-Final-Report.docx`](Final-Group-Project-Report/Group-3-Final-Report.docx) |
| [Final-Group-Presentation/](Final-Group-Presentation/) | Final presentation slides: `Group-3-Final-Presentation.pdf` (to be added) |

## Running the code

All code runs from the `Code/` directory; scripts, manifests and saved predictions use paths relative to it.

```bash
cd Code
python -m pip install -r requirements-demo.txt
python -m streamlit run app.py        # interactive results dashboard (no model inference)
python -m pytest -q                   # automated tests (also needs requirements-asr.txt)
```

The audio datasets and generated audio are not committed. To rebuild them (LibriSpeech and MUSAN downloads, about 12 GB) and to rerun the ASR evaluation, follow [Code/README.md](Code/README.md), [Code/DATA_README.md](Code/DATA_README.md) and [Code/asr_evaluation/README.md](Code/asr_evaluation/README.md). Generated audio is written to `Code/data/`.

## Repository structure

```text
.
├── README.md                          # This submission index
├── Code/
│   ├── README.md                      # Detailed project documentation
│   ├── app.py                         # Streamlit results dashboard
│   ├── prepare_data.py                # LibriSpeech and MUSAN preparation
│   ├── setup_pipeline.sh              # Data preparation and denoising pipeline
│   ├── audio_processing/              # Audio validation, denoising, SNR checks
│   ├── asr_evaluation/                # ASR inference, analysis and reports
│   ├── manifests/                     # Development sample manifest
│   ├── results/                       # Saved model predictions and run metadata
│   ├── reports/                       # Result tables, reports and figures
│   ├── tests/                         # Automated tests
│   └── requirements*.txt, DATA_README.md, DEMO_README.md
├── Group-Proposal/                    # Group-3-Proposal.pdf (to be added)
├── Final-Group-Project-Report/        # Group-3-Final-Report.pdf and .docx
├── Final-Group-Presentation/          # Group-3-Final-Presentation.pdf (to be added)
└── vaishali-jayaram-individual-project/  # Individual project materials (Vaishali Jayaram)
```
