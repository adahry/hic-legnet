# Siamese LegNet for Hi-C Chromatin Loop Prediction

A parameterized PyTorch deep learning pipeline for predicting multi-condition Hi-C chromatin interaction intensities (`NT`, `minusATP`, `minusRad`, `minusATPRAD`) directly from paired anchor DNA sequences.

The project is specifically designed to disentangle **local sequence syntax** (e.g., CTCF/cohesin motif grammar) from **macroscopic genomic distance decay** using architectural ablations and distance-controlled dataset subsets.

---

## Project Structure

```text
HiC_LegNet_preprocessing_<window>/        # Preprocessed FASTA sequences & train/val/test mapping CSVs
hic_mesc_project/
├── model.py                              # Siamese LegNet architectures, attention pooling & dilated blocks
├── train.py                              # Parameterized CLI training & evaluation pipeline
├── data_loader.py                        # Loading and prepriocessing data
├── eval_scripts                          # Evaluation scripts for tests
```

---

## Model Architectures (`model.py`)

All models use a weight-sharing **Siamese 1D CNN encoder** (`LegNetEncoder`) built from inverted residual blocks with Squeeze-and-Excitation (`SqueezeExcite`) and configurable pooling (`AttentionPooling1d` vs. `AdaptiveAvgPool1d`):

* **`PairedLegNet` (`--model base`)**: Pure sequence-only baseline predicting interaction strengths solely from left and right anchor DNA sequences.
* **`PairedLegNetWithGC` (`--model gc`)**: Appends explicit left/right anchor GC content to the symmetric sequence fusion vector.
* **`PairedLegNetWithContext` (`--model context`)**: Integrates sequence embeddings, GC content, and $\log_{10}(\text{genomic distance})$.

---

## Quickstart Usage

### 1. Train a Model (`train.py`)
Every run automatically logs its hyperparameters (`run_config.json`), epoch-by-epoch metrics (`training_history.csv`), best weights (`best_paired_legnet.pt`), and held-out test metrics (`test_metrics_summary.csv`).

* **Sequence-Only Baseline (`200bp`, `100kb–200kb` subset, Average Pooling):**
  ```bash
  python train.py --window 200bp --subset 100kb_200kb --model base --pool avg --dropout 0.3
  ```

* **Regularized Attention Model with Huber Loss:**
  ```bash
  python train.py \
    --window 200bp \
    --subset 100kb_200kb \
    --model base \
    --pool attn \
    --channels 32 64 128 \
    --lr 3e-4 \
    --weight_decay 5e-2 \
    --dropout 0.4 \
    --loss huber
  ```

* **Full-Context Model (Sequence + GC + Genomic Distance):**
  ```bash
  python train.py --window 200bp --subset full --model context --pool attn --dilated
  ```

---

## Evaluation Metrics
* **Loss Space**: Models optimize MSE or Huber (`SmoothL1Loss`) on Z-score standardized target values.
* **Reporting Space**: Validation and test predictions are inverse-transformed back to raw Hi-C intensity scale before computing overall and per-condition **Pearson $R$** and **MSE**.