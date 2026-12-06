# Denoised-clean control

Does the denoiser (noisereduce spectral gating, same settings as the denoised-noisy condition) hurt recognition when there is no noise? Each model transcribed the denoised version of every clean recording; the table compares it with the original clean recording on the same utterances.

95% intervals: paired bootstrap over utterances, 2,000 replicates, seed 6312. Change = denoised clean - clean, in percentage points (pp); positive means denoising hurt.

## Dev set (consistency check only)

| Model | Metric | Clean | Denoised clean | Change [95% CI] | Utterances worse / better / same |
|---|---|---|---|---|---|
| Whisper-small | WER | 3.23% | 3.42% | +0.19 pp [-0.20 pp, +0.62 pp] | 5 / 2 / 93 |
| Whisper-small | CER | 0.88% | 1.03% | +0.14 pp [+0.01 pp, +0.30 pp] |  |
| Wav2Vec2-base-960h | WER | 2.61% | 2.99% | +0.38 pp [-0.04 pp, +0.82 pp] | 9 / 4 / 87 |
| Wav2Vec2-base-960h | CER | 0.73% | 0.79% | +0.06 pp [-0.06 pp, +0.19 pp] |  |
