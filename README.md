# DINO-CC: Bridging Self-Critical Generation and Multimodal Selection for Remote Sensing Change Captioning

This repository provides the official training, inference, and verification code for **DINO-CC** — a mask-free, VLM-free three-stage closed-loop framework (**Verify → Reward → Adapt**) that bridges the *generation–selection gap* in remote sensing image change captioning (RSICC) across **LEVIR-CC**, **WHU-CDC**, and **Dubai-CC**. Compact optimizer-stripped checkpoints (`9` `.pt` weights) are hosted on Hugging Face at [`logonod/DINO-CC`](https://huggingface.co/logonod/DINO-CC).

## Framework Overview (`Verify → Reward → Adapt`)

DINO-CC couples online self-critical sequence training (SCST) and multimodal test-time reranking through a single lightweight **Bi-Temporal Semantic Verifier** ($s_\phi$, `2,975,842` / `2.98M` trainable parameters with a learned difference gate) operating on frozen `DINOv3-ViT-L/16-SAT493M` spatial patch grids (`16×16×1024`) and a frozen OpenAI `CLIP ViT-B/32` token-level text encoder:

1. **Stage 1 — Verify (Training and Auditing the Verifier)**: Trains $s_\phi$ from scratch on target-dataset captions only using five joint objectives ($\mathcal{L}_{\mathrm{ver}} = \mathcal{L}_{\mathrm{state}} + 0.5\,\mathcal{L}_{\mathrm{dir}} + 0.5\,\mathcal{L}_{\mathrm{cross}} + \mathcal{L}_{\mathrm{list}} + 0.4\,\mathcal{L}_{\mathrm{degen}}$): state flip, single-event direction flip, false-negative-masked cross-image InfoNCE, Beam-15 listwise KL distillation over CIDEr-D + BLEU-4 ($w_b = 0.5$), and synthetic textual degradation resistance. Prior to RL, four validation reliability probes audit repetition resistance ($\ge 90\%$ overall / $\ge 85\%$ on changed pairs), prefix-truncation resistance ($\ge 90\%$), and change-state AUROC ($\ge 0.90$).
2. **Stage 2 — Reward (Bounded Online Visual Reward in SCST)**: Freezes $s_\phi$, standardizes raw logits strictly with training-set statistics ($\mu_{\mathrm{train}}, \sigma_{\mathrm{train}}$) into a bounded visual reward $r_{\mathrm{safe}} = \tanh((s_\phi - \mu_{\mathrm{train}}) / \sigma_{\mathrm{train}}) \in [-1, 1]$, and optimizes the RSCaMa caption decoder via cosine-annealed SCST (`5e-5 → 5e-6`, $M = 5$) under the uniform hybrid reward $R(c) = R_{\mathrm{CIDEr\text{-}D}}(c) + 0.45\,R_{\mathrm{BLEU\text{-}4}}(c) + \beta\,r_{\mathrm{safe}}$ with $\beta = 0.15$ across all datasets.
3. **Stage 3 — Adapt (Validation-Gated Verifier Adaptation and Reranking)**: Fine-tunes $s_\phi \to s_{\phi'}$ for $0$ to $5$ epochs on the post-RL generator's training Beam-15 pool (top-14 beam candidates plus native greedy in slot 15 without deduplication), adopting adapted weights ($e \in \{1,\dots,5\}$) **only when they strictly improve validation reranking $J = \mathrm{CIDEr\text{-}D} + 2\,\mathrm{BLEU\text{-}4}$ over the unadapted Stage 1 checkpoint ($e = 0$)**. At inference, $K = 15$ candidates are reranked via $\log p_{\theta'}(c_k) + \alpha\,s_{\phi'}(I_A, I_B, c_k) - \gamma\,|c_k|$.

---

## Main Results (Strict Validation-Locked & Validation-Gated Protocol)

All Stage 2 generator epochs, Stage 3 validation-gated epochs ($e \in \{0, \dots, 5\}$), and fusion weights $(\alpha, \gamma)$ are selected **strictly on the official validation split** prior to one-shot test evaluation, with caption-only supervision (no pixel change masks), zero cross-dataset data or weight sharing, uniform $\beta = 0.15$, and `0.00%` adjacent-word repetition across all three benchmarks.

| Dataset | Method | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | $S_m^*$ | FN / FP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LEVIR-CC** *(1,929)* | RSCaMa (CE, baseline) | 85.94 | 78.05 | 71.19 | 65.55 | 40.46 | 75.85 | 138.95 | 80.20 | 137 / 12 |
| *(ep11; $e{=}1$; $\alpha{=}5, \gamma{=}0.1$)* | **Ours (DINO-CC)** | **88.89** | **81.12** | **73.77** | **67.47** | **41.91** | **77.53** | **148.29** | **83.80** | **64 / 32** |
| **WHU-CDC** *(744)* | RSCaMa (CE, baseline) | 87.68 | 83.37 | 79.86 | 77.23 | 49.13 | 82.91 | 160.42 | 92.42 | 56 / 4 |
| *(ep10; $e{=}0$; $\alpha{=}3, \gamma{=}0$)* | **Ours (DINO-CC)** | **89.06** | **84.67** | **80.77** | **77.85** | **49.81** | **83.75** | **163.29** | **93.67** | **40 / 8** |
| **Dubai-CC** *(150)* | RSCaMa (CE, baseline) | 72.69 | 60.66 | 50.64 | 42.38 | 31.73 | 60.37 | 102.65 | 59.28 | 1 / 9 |
| *(e14; $e{=}3$; $\alpha{=}3, \gamma{=}0$)* | **Ours (DINO-CC)** | **74.51** | **63.71** | **54.32** | **45.63** | **33.61** | **65.69** | **124.69** | **67.41** | **8 / 4** |

- **WHU-CDC Validation-Gated Deployment (`e = 0`)**: On WHU-CDC, Stage 3 validation gating finds $\Delta J_{\mathrm{val}} = -0.06$ for adapted checkpoints and therefore retains the unadapted Stage 1 verifier (`e = 0`, `α = 3.0, γ = 0.0`). For uniform CLI compatibility, `weights/whu/stage3_adapted.pt` stores this selected `e = 0` deployment weight (`adapted: false`, `source_stage1_epoch: 9`).
- **Full Paper Tables (Tables I–IX + Dubai-CC Stage 2 Diagnostic)** — including SOTA comparisons, progressive ablations, $\beta \in \{0.00, 0.15, 0.30\}$ sensitivity, Dubai-CC low-resource Stage 2 diagnostic verification (`126.94` CIDEr-D), Beam-15 Oracle ceilings, visual perturbations, equal-budget CE continuation controls, Stage 1 five-term objective ablation (`A0–A5`), and raw-image latency — are archived in [`results/PAPER_TABLES.md`](results/PAPER_TABLES.md).
- **Supervision & Deployment Boundary**: While the trainable verifier adds only `2.98M` parameters (`0.25%` of total resident weights, `0.65 ms/pair` at $B=16$ including final caption selection), end-to-end raw-image deployment includes frozen `DINOv3-SAT ViT-L/16` (`303.16M`), frozen `CLIP ViT-B/32` text tower (`63.43M`), and `RSCaMa` (`835.50M`, total `1,205.06M`), running at `68.71 ms/pair` ($B=16$, exact 15-candidate encoding) within `5.10 GiB` allocated / `5.66 GiB` reserved VRAM on a single 16 GB consumer GPU.

---

## Quick Verification of Released Weights & Paper Results

Pretrained checkpoints (`weights/*/*.pt`, 9 files, ~235 MB total) are hosted on Hugging Face at **[`logonod/DINO-CC`](https://huggingface.co/logonod/DINO-CC)** rather than tracked in this Git repository, while `weights/SHA256SUMS.json`, train calibrations, and archived Test replay data are bundled here.

Use Python 3.10–3.12 (tested on 3.10) and Java 11/17 on `PATH`. The following commands download the checkpoints from Hugging Face, verify SHA-256 checksums, strict-load all 9 PyTorch checkpoints, and replay **2,823 Test image pairs** (`1,929 LEVIR + 744 WHU + 150 Dubai`) from archived candidates and scores. Replay does not regenerate captions or require a GPU.

```bash
python -m pip install -r requirements.txt
python verify_archive.py --download --full
```

Or download via Hugging Face CLI directly:

```bash
huggingface-cli download logonod/DINO-CC --include "weights/**/*.pt" --local-dir .
python verify_archive.py --full
```

To replay the 2,823 Test captions without downloading `.pt` weights, pass `--skip-weights`. To also export the replayed captions and metric JSONs to `outputs/paper/`:

```bash
python infer.py replay all --full --output outputs/paper
```

Omit `--full` to verify BLEU-1..4 and CIDEr-D without Java. For full evaluation, use Git LFS to fetch the bundled METEOR dictionary and score matrices (`git lfs pull` if needed).

---

## Environment & External Assets

For training or inference from images, install a CUDA-enabled PyTorch build and OpenAI CLIP. The vendored Mamba implementation uses Transformers 4.39.3 internals.

```bash
python -m pip install -r requirements.txt
python -m pip install git+https://github.com/openai/CLIP.git
```

External assets are **not** redistributed in this repository and should be obtained from their official sources:
1. **Frozen DINOv3-SAT backbone (`DINO`)**: `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` (Meta AI DINOv3 satellite pretrained ViT-L/16).
2. **RSCaMa visual CE checkpoints (`VISUAL`)**: Official LEVIR-CC `RSCaMa.pth` from [RSCaMa](https://github.com/Chen-Yang-Liu/RSCaMa), and caption-only CE checkpoints for WHU-CDC and Dubai-CC.
3. **Benchmark images (`IMAGES`)**: [LEVIR-CC](https://github.com/Chen-Yang-Liu/RSICC), [WHU-CDC](https://doi.org/10.1109/TGRS.2024.3485740), and [Dubai-CC](https://doi.org/10.1109/TGRS.2022.3195692) (Protocol 1 without geometric augmentation). Ensure image paths in `data/<dataset>/{train,val,test}.json` resolve under `$IMAGES`.

---

## Reproducible Training (Strict Validation-Only Selection)

> **Validation-only selection.** Stages 1 and 3 maximize $J = \mathrm{CIDEr\text{-}D} + 2\,\mathrm{BLEU\text{-}4}$ subject to the validation Beam-15 Top-1 BLEU-4 floor. Stage 3 retains epoch 0 on a tie. Stage 2 selects by validation greedy CIDEr-D with a repetition guard. All training and selection use only the training and validation splits.

Set `D` to `levir`, `whu`, or `dubai`, and set `$IMAGES`, `$VISUAL` (CE checkpoint), and `$DINO` (`dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`):

### 0. Extract Frozen DINOv3-SAT Features & Initial CE Beam-15 Pools

For Dubai-CC, provide the original 50×50 RGB tiles. The RSCaMa branch expands them to 256×256 with bilinear interpolation before the CLIP transform. Rebuild older Dubai visual caches and candidate pools with this step.

```bash
RUN=runs/$D

for SPLIT in train val test; do
  python infer.py extract-dino $D --split $SPLIT --images "$IMAGES" --dino "$DINO" \
    --output "$RUN/cache/dino_${SPLIT}.npy"
done

for SPLIT in train val; do
  python infer.py beam $D --split $SPLIT --images "$IMAGES" --visual "$VISUAL" \
    --generator "$VISUAL" --beam-only --save-features "$RUN/cache/vis_${SPLIT}.pt" \
    --output "$RUN/cache/ce_${SPLIT}_beams.json"
done
```

### 1. Stage 1 — Verify: Train 2.98M Bi-Temporal Semantic Verifier (Val-Selected)

```bash
python train.py verifier $D \
  --train-dino "$RUN/cache/dino_train.npy" \
  --val-dino "$RUN/cache/dino_val.npy" \
  --train-pool "$RUN/cache/ce_train_beams.json" \
  --val-pool "$RUN/cache/ce_val_beams.json" \
  --visual-ce "$VISUAL" \
  --output "$RUN/stage1"
```

Trains for 10 epochs (AdamW, `lr=3e-4`, weight decay `0.01`, 1-epoch linear warmup + cosine decay to `0`, batch size `32` on LEVIR-CC/WHU-CDC and `16` on Dubai-CC) and outputs `stage1_verifier.pt` (val-selected) and `reward_calibration.json` (fitted strictly on `train`).

### 2. Stage 2 — Reward: Bounded Online Visual-Reward SCST (Val-Selected)

Step 0 saves the RSCaMa `[N, 768, 49]` tensors and ordered sample names for both splits. SCST checks that order and freezes CIDEr-D document frequencies over the entire training split. If no epoch passes the 1% repetition guard, training exits with an error and exports no new generator.

```bash
python train.py scst $D \
  --ce "$VISUAL" \
  --train-feats "$RUN/cache/vis_train.pt" \
  --val-feats "$RUN/cache/vis_val.pt" \
  --train-dino "$RUN/cache/dino_train.npy" \
  --verifier "$RUN/stage1/stage1_verifier.pt" \
  --calib "$RUN/stage1/reward_calibration.json" \
  --visual-ce "$VISUAL" \
  --beta 0.15 \
  --output "$RUN/stage2"
```

Runs 12 epochs on LEVIR-CC/WHU-CDC and 20 epochs on Dubai-CC (Adam, cosine `5e-5 → 5e-6`, batch size `10`, $M = 5$, $w_{\mathrm{B4}} = 0.45$, $\beta = 0.15$) and saves `generator.pt` selected strictly by validation greedy CIDEr-D.

### 3. Stage 3 — Adapt: Validation-Gated Adaptation (`e = 0..5`, Val-Selected)

Use the default post-RL pool here. Beam search runs at width 15, then slot 15 is replaced with the native greedy caption and its summed log probability through EOS. Duplicates are retained. Regenerate any post-RL pools created by older versions that stored greedy separately. The Stage 1 CE command above uses `--beam-only` to keep all 15 beams.

```bash
for SPLIT in train val test; do
  python infer.py beam $D --split $SPLIT --images "$IMAGES" --visual "$VISUAL" \
    --generator "$RUN/stage2/generator.pt" \
    --output "$RUN/cache/scst_${SPLIT}_beams.json"
done

python train.py adapt $D \
  --init "$RUN/stage1/stage1_verifier.pt" \
  --train-dino "$RUN/cache/dino_train.npy" \
  --val-dino "$RUN/cache/dino_val.npy" \
  --train-pool "$RUN/cache/scst_train_beams.json" \
  --val-pool "$RUN/cache/scst_val_beams.json" \
  --visual-ce "$VISUAL" \
  --output "$RUN/stage3"
```

Evaluates the unadapted Stage 1 initializer ($e = 0$) alongside up to 5 fine-tuning epochs (`lr=1e-4 → 0` on LEVIR-CC/WHU-CDC; `5e-5 → 0` on Dubai-CC), adopts $e > 0$ only if it strictly improves validation $J$ over $e = 0$, and writes `stage3_adapted.pt` and `val_selection_receipt.json` containing the validation-locked `(alpha, gamma)`.

### 4. Final One-Shot Test Inference & Evaluation

```bash
python infer.py rerank $D --split test \
  --dino "$RUN/cache/dino_test.npy" \
  --beams "$RUN/cache/scst_test_beams.json" \
  --verifier "$RUN/stage3/stage3_adapted.pt" \
  --visual-ce "$VISUAL" \
  --full \
  --output "$RUN/test_results.json"
```

Reranking reads the validation-selected weights directly from the verifier checkpoint. For an older custom checkpoint without these fields, supply `--alpha` and `--gamma` from the same run's `val_selection_receipt.json`. To evaluate the released checkpoints directly, omit `--verifier` and pass `--generator weights/$D/generator.pt` to `infer.py beam`.

Run the CPU regression tests with `python -m unittest discover -s tests -v`. No external weights or images are needed.

---

## Repository Structure

```text
dino_change_cap_paper/
├── train.py                  # Strict Val-only training CLI (Verify / Reward / Adapt)
├── infer.py                  # Inference, DINOv3 extraction, Beam-15 decoding, reranking, and paper replay CLI
├── verify_archive.py         # SHA-256 + strict 9-checkpoint loader + 2,823-pair strict val-locked replay verifier
├── configs/{levir,whu,dubai}.json
├── data/{levir,whu,dubai}/   # Split manifests, vocabs, and archived Test replay Beam-15 pools & verifier scores
├── weights/{levir,whu,dubai}/# Reward calibrations + SHA256SUMS.json (.pt checkpoints downloaded from HF)
├── src/                      # Standalone DINO-CC implementation (verifier, captioner, DINOv3, CLIP, eval, trainers)
├── results/                  # PAPER_TABLES.md (Tables I–IX + Dubai diagnostic) and verified Test metric JSONs
├── vendor/                   # Minimal vendored RSCaMa, CIDEr-D, and COCO/RSCC metrics
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

---

## License & Third-Party Components

Original code is released under the MIT License (`LICENSE`). Vendored upstream components in `vendor/` retain their original licenses and attributions; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`vendor/NOTICE.md`](vendor/NOTICE.md). Released `.pt` checkpoints are hosted on Hugging Face ([`logonod/DINO-CC`](https://huggingface.co/logonod/DINO-CC)); score matrices and vendored data archives (`*.npy`, `*.gz`) are configured for Git LFS in `.gitattributes`.
