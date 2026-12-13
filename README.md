# SpeechLens

**Attention in Speech: Comparative Analysis, Interpretability and Robustness of Transformer-Based Automatic Speech Recognition**

Lina Babayan · French University in Armenia (UFAR) · M2, Data Processing 2 · 2026–2027

SpeechLens investigates compact speech recognizers trained from scratch under a shared experimental protocol. A bidirectional LSTM encoder with an attention-based decoder is compared against a Transformer encoder-decoder. Both architectures use character-level autoregressive generation and the same 80-band log-Mel representation of English speech.

## Experimental results

The models received a training budget of 50 epochs each. Checkpoints were selected by validation cross-entropy (LSTM epoch 28, Transformer epoch 49). The following results are from the held-out test partition of 400 recordings.

| Metric | LSTM | Transformer |
| --- | ---: | ---: |
| Character error rate | 85.08% | **58.37%** |
| Word error rate | 121.41% | **95.15%** |
| EOS generation rate | 87.75% | **99.75%** |
| Batched decoding time per utterance | **26.79 ms** | 66.20 ms |
| Trainable parameters | 1,408,544 | 3,190,112 |
| Total training time | 20.39 min | **13.71 min** |

The Transformer reached lower transcription error rates after extended training, while the LSTM remained smaller and faster at decoding. These results concern compact models trained on limited data; neither model is a production-quality recognizer. WER may exceed 100% due to insertion errors. Batched inference times measure throughput rather than single-input interactive latency.

![Learning curves](figures/10_training_learning_curves.png)

## Dataset and methodology

- LibriSpeech official `train-clean-100`, `dev-clean`, and `test-clean` partitions; speaker-disjoint subset of 5,000 / 400 / 400 recordings (9.431 hours total).
- Mono, 16 kHz; complete utterances between 1 and 10 seconds; normalized transcripts up to 150 characters; seed 42.
- 80 log-Mel bands, 25 ms windows, 10 ms hop, 512-point FFT; per-utterance per-Mel mean/variance normalization.
- Shared fourfold acoustic subsampling and 32-token character vocabulary; hidden dimension 192.
- AdamW, masked token cross-entropy, mixed-precision GPU training, greedy autoregressive decoding.

## Additional experiments

Noise robustness was investigated using 80 fixed validation utterances under clean audio and additive Gaussian noise at 20, 10, 5, 0 and −5 dB. Attention visualizations and token confidence/entropy analysis examine learned acoustic-to-text relationships. The positional-encoding ablation was optional and was not completed; no ablation result is claimed.

![Noise robustness](figures/13_noise_robustness.png)

![Transformer cross-attention](figures/14_transformer_cross_attention_heads.png)

## Repository structure

```text
SpeechLens_GitHub/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── SpeechLens_02_Preprocessing.py
│   └── SpeechLens_03_Models_and_Training.py
├── notebooks/
│   ├── SpeechLens_Final.ipynb       # executed record, plots and metrics
│   └── SpeechLens_Reproduce.ipynb   # cleaned rerun workflow
├── configs/                         # dataset and tokenizer configurations
├── results/                         # scientific results and provenance
├── results_epoch15/                 # initial validation metrics
├── results_epoch50/                 # extended validation metrics
├── figures/                         # 19 figures from actual execution
├── checkpoints/                     # compact trained weights after import
├── docs/M2_DP2_LinaBabayan.pdf
└── tools/import_colab_export.py
```

## Restore original trained weights and complete exported results

The recorded notebook does not contain the binary checkpoint weights or full prediction CSVs. If they are not yet present in the repository, merge the original Colab archive `SpeechLens_Final_Experiments.zip` (about 33.47 MB). From the repository root, run:

```bash
python tools/import_colab_export.py /path/to/SpeechLens_Final_Experiments.zip
```

This copies only compact `best.pt` files, configurations, results, manifests and figures. It replaces notebook-derived tables with the original exported files when available. It does not copy the raw audio archive, cached features, optimizer states, or the incomplete optional ablation. The resulting best checkpoints support inference/evaluation, not exact optimizer-state resumption. See [results provenance](results/PROVENANCE.md).

## Reproduce in Google Colab

1. Enable a GPU runtime (the recorded experiments used an NVIDIA Tesla T4).
2. Clone this repository or extract the repository ZIP to `/content/SpeechLens_GitHub`. If cloned under another name, change `REPO` in the first code cell of the reproduction notebook.
3. Open `notebooks/SpeechLens_Reproduce.ipynb` in Colab. Run the cells in order. It copies the source scripts into `/content`, downloads the official corpus archives, recreates the subset and caches its acoustic features. It then trains both models to 15 and 50 total epochs, selects checkpoints using validation loss and evaluates the held-out test set. The working directory is `/content/SpeechLens`.
4. Run the additional analysis cells and the final Gradio cell for the interactive demonstration. The recorded notebook verifies the interface launch, but does not record a completed browser inference request. The demo uses a temporary public link, so do not submit sensitive recordings.

The original scripts use Colab-specific absolute paths. Running the reproduction notebook is the supported workflow; this repository is not a standalone deployable web application. Dependencies are listed in `requirements.txt` (not a frozen environment). Reproduction may yield different numerical results depending on library versions and GPU nondeterminism. Keep small checkpoint backups before ending a runtime.

## Report

[Final academic report (PDF)](docs/M2_DP2_LinaBabayan.pdf)

## Data source and references

- V. Panayotov, G. Chen, D. Povey and S. Khudanpur, “LibriSpeech: An ASR corpus based on public domain audio books,” ICASSP 2015. [OpenSLR SLR12](https://www.openslr.org/12/). LibriSpeech is distributed under CC BY 4.0; raw audio is not redistributed in this repository. Any imported manifests contain transcripts derived from LibriSpeech.
- A. Vaswani et al., “Attention Is All You Need,” NeurIPS 2017.
- S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory,” Neural Computation, 1997.
