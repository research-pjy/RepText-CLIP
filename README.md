# RepText-CLIP

Ultra-light general OCR vision encoder (~5.4M parameters at deploy) trained with **custom character-level Text-CLIP pre-training**, **hard-negative spelling perturbations**, **position-aware contrastive pooling**, **CTC sequence supervision**, and **structural re-parameterization** (`RepStripConvBlock`).

Designed to run on **Google Colab Pro (A100 primary, L4 24 GB fallback)** or a lab **L40S**.

## Architecture Overview

| Stage | Modules Active | Role |
|---|---|---|
| **Training** | `RepOCRBackbone` (multi-branch `3x3`/`1x1`/`1x3`/`3x1`/identity + BN) + `TinyCharTextEncoder` (~1.7M) + `PositionAwareCLIPHead` + `head_ctc` | Joint hard-negative InfoNCE + `float32` CTC on `32x128` strips (`T = 32`) |
| **Deploy (`.switch_to_deploy()`)** | Fused `RepOCRBackbone` (single `3x3` `nn.Conv2d` per block) + `head_ctc` | ~5.46M params (~10.9 MB in FP16/BF16); Text-CLIP modules completely deleted |

Key design details:
- **Order-sensitive CLIP pooling:** `PositionAwareCLIPHead` adds 1D positional embeddings + attentive query before contrastive projection so spelling hard negatives like `"Bankai"` vs `"Banaki"` stay separable — at **zero deployment cost**.
- **Duplicate-safe InfoNCE & `float32` CTC:** Prevents false negatives in large contrastive batches and avoids `bf16`/`fp16` `CTCLoss` NaNs.
- **GPU-accelerated augmentations:** `GPUAugmentor` runs affine, blur, contrast/brightness, invert, and noise on GPU batches so Colab CPUs only rasterize text.
- **Colab disconnect safety:** Atomic checkpointing (`last.pt.tmp` → `os.replace`) directly to Google Drive, with seamless A100 ↔ L4 resume overrides.

## Google Colab Quickstart

### 1. Setup Environment & Fonts
```bash
!apt-get -qq update && apt-get -qq install -y fonts-dejavu fonts-liberation fonts-freefont-ttf
!git clone https://github.com/<YOUR_USER>/RepText-CLIP.git
%cd RepText-CLIP
!pip install -q -r requirements.txt
```

### 2. Verify Architecture, Gradients & Algebraic Fusion
```bash
!python scripts/verify_and_bench.py --config configs/a100.yaml
```
This checks tensor shapes, backward gradients on every trainable parameter, exact fusion equivalence (`max_diff < 1e-4` with TF32 disabled during the check), removal of Text-CLIP modules, FP16 footprint, and inference latency (`B=1` and `B=32`).

### 3. Train (Joint Text-CLIP + CTC)

**On A100 (40/80 GB):**
```bash
!python train.py \
  --config configs/a100.yaml \
  --save_dir /content/drive/MyDrive/Projects/RepText-CLIP/runs/joint_exp1
```

**On L4 (24 GB, matched effective batch size 1024 via `grad_accum_steps=4`):**
```bash
!python train.py \
  --config configs/l4.yaml \
  --save_dir /content/drive/MyDrive/Projects/RepText-CLIP/runs/joint_exp1
```

**Resume after disconnect (even when switching A100 ↔ L4):**
```bash
!python train.py \
  --config configs/l4.yaml \
  --save_dir /content/drive/MyDrive/Projects/RepText-CLIP/runs/joint_exp1 \
  --resume /content/drive/MyDrive/Projects/RepText-CLIP/runs/joint_exp1/last.pt
```

### 4. Ablations & Two-Stage Training

**Pure-CTC Baseline Ablation (`lambda_clip = 0.0`):**
```bash
!python train.py --config configs/baseline_ctc_a100.yaml --save_dir /content/drive/MyDrive/Projects/RepText-CLIP/runs/ctc_baseline
```

**Two-Stage Training (Stage 1 CLIP → Stage 2 CTC):**
```bash
# Stage 1: Text-CLIP pre-training only
!python train.py --config configs/stage1_clip_a100.yaml --save_dir /content/drive/MyDrive/Projects/RepText-CLIP/runs/stage1_clip

# Stage 2: CTC fine-tuning initialized from Stage 1 weights
!python train.py \
  --config configs/a100.yaml \
  --lambda_clip 0.0 \
  --lambda_ctc 1.0 \
  --init_from /content/drive/MyDrive/Projects/RepText-CLIP/runs/stage1_clip/best.pt \
  --save_dir /content/drive/MyDrive/Projects/RepText-CLIP/runs/stage2_ctc
```

### 5. Head-to-Head Evaluation, Stress Tests & Deploy Export

```bash
!pip install -q datasets
!python scripts/eval_and_export.py \
  --checkpoints \
    joint=/content/drive/MyDrive/Projects/RepText-CLIP/runs/joint_exp1/best.pt \
    ctc_baseline=/content/drive/MyDrive/Projects/RepText-CLIP/runs/ctc_baseline/best.pt \
  --real_benchmarks \
  --export_dir /content/drive/MyDrive/Projects/RepText-CLIP/deploy \
  --save_json /content/drive/MyDrive/Projects/RepText-CLIP/eval_results.json
```

This verifies strict IEEE `float32` re-parameterization parity (`max_diff < 1e-4`), exports fused `deploy_<name>_fp16.pt` (~10.4 MB), evaluates every checkpoint on identical degradation and confusable-spelling stress suites, optionally runs zero-shot real STR benchmarks (**IIIT5K, SVT, IC13, IC15, CUTE80**), and prints disagreement examples + JSON output.

### 6. Monitor with TensorBoard
```bash
%load_ext tensorboard
%tensorboard --logdir /content/drive/MyDrive/Projects/RepText-CLIP/runs
```

Or open [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) directly in Google Colab.

## Configs Included
- `configs/annealed_a100.yaml` — **Recommended:** equal-budget 50-epoch cosine-annealed CLIP → CTC (`lambda_clip: 0.25 → 0.0` over first 80% of epochs, A100)
- `configs/annealed_l4.yaml` — **Recommended:** same annealed recipe for L4 24 GB (`batch_size=256`, `grad_accum=4`)
- `configs/a100.yaml` — Constant joint CLIP+CTC (`bf16`, `batch_size=1024`, `grad_accum=1`)
- `configs/l4.yaml` — Constant joint CLIP+CTC (`bf16`, `batch_size=256`, `grad_accum=4`)
- `configs/l40s.yaml` — Constant joint CLIP+CTC (`bf16`, `batch_size=1024`, `grad_accum=1`)
- `configs/baseline_ctc_a100.yaml` — Pure-CTC ablation (A100)
- `configs/baseline_ctc_l4.yaml` — Pure-CTC ablation (L4)
- `configs/stage1_clip_a100.yaml` — Stage-1 CLIP-only pre-training (A100)
