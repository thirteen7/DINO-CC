# Paper Tables Summary (DINO-CC)

> **Paper**: *DINO-CC: Bridging Self-Critical Generation and Multimodal Selection for Remote Sensing Change Captioning*
> **Framework**: Closed-loop **Verify → Reward → Adapt** with validation-gated Stage 3 selection ($e \in \{0, \dots, 5\}$).
> **Protocol**: Strict validation-only selection prior to one-shot test evaluation, caption-only supervision (no pixel change masks), zero cross-dataset data or weight sharing, uniform $\beta = 0.15$, exact 15-candidate encoding, and `0.00%` adjacent-word repetition across all three test splits.

---

## Tables I–III: Main Validation-Locked Results Across Three Benchmarks

| Dataset | Method | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | $S_m^*$ | Changed CIDEr | Unchanged CIDEr | FN / FP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LEVIR-CC** *(1,929)* | RSCaMa (CE, baseline) | 85.94 | 78.05 | 71.19 | 65.55 | 40.46 | 75.85 | 138.95 | 80.20 | 77.35 | 200.50 | 137 / 12 |
| *(ep11; $e{=}1$; $\alpha{=}5, \gamma{=}0.1$)* | **Ours (DINO-CC)** | **88.89** | **81.12** | **73.77** | **67.47** | **41.91** | **77.53** | **148.29** | **83.80** | **100.01** | 196.53 | **64 / 32** |
| | *Gain ($\Delta$ vs. CE)* | *+2.95* | *+3.07* | *+2.58* | *+1.92* | *+1.45* | *+1.68* | *+9.34* | *+3.60* | *+22.66* | *-3.97* | *FN -73* |
| **WHU-CDC** *(744)* | RSCaMa (CE, baseline) | 87.68 | 83.37 | 79.86 | 77.23 | 49.13 | 82.91 | 160.42 | 92.42 | 73.72 | 200.70 | 56 / 4 |
| *(ep10; $e{=}0$; $\alpha{=}3, \gamma{=}0$)* | **Ours (DINO-CC)** | **89.06** | **84.67** | **80.77** | **77.85** | **49.81** | **83.75** | **163.29** | **93.67** | **86.16** | 199.12 | **40 / 8** |
| | *Gain ($\Delta$ vs. CE)* | *+1.38* | *+1.30* | *+0.91* | *+0.62* | *+0.68* | *+0.84* | *+2.87* | *+1.25* | *+12.44* | *-1.58* | *FN -16* |
| **Dubai-CC** *(150)* | RSCaMa (CE, baseline) | 72.69 | 60.66 | 50.64 | 42.38 | 31.73 | 60.37 | 102.65 | 59.28 | 87.46 | 145.75 | 1 / 9 |
| *(e14; $e{=}3$; $\alpha{=}3, \gamma{=}0$)* | **Ours (DINO-CC)** | **74.51** | **63.71** | **54.32** | **45.63** | **33.61** | **65.69** | **124.69** | **67.41** | **99.94** | **187.95** | **8 / 4** |
| | *Gain ($\Delta$ vs. CE)* | *+1.82* | *+3.05* | *+3.68* | *+3.25* | *+1.88* | *+5.32* | *+22.04* | *+8.13* | *+12.48* | *+42.20* | *FP -5* |

### Selected SOTA Benchmarks Referenced in Paper Tables I–III

- **LEVIR-CC**: D3SN (2026) `144.19 C / 82.10 S_m*`; RSCC-Diff MLLM (2026) `144.53 C / 65.12 B4 / 82.10 S_m*`; MGRL-RSCC text-only RL (2026) `139.75 C / 80.18 S_m*`; **Ours (DINO-CC)** `148.29 C / 67.47 B4 / 83.80 S_m*`.
- **WHU-CDC**: D3SN caption-only (2026) `162.07 C / 92.40 S_m*`; MTH-Net pixel-mask joint (2025) `162.83 C / 93.29 S_m*`; MGRL-RSCC text-only RL (2026) `156.88 C / 90.42 S_m*`; **Ours (DINO-CC, caption-only)** `163.29 C / 77.85 B4 / 93.67 S_m*`.
- **Dubai-CC**: DS-BiCA-Net (2026) `120.12 C / 66.72 S_m*`; SGD-RSCCN (2025) `118.42 C / 50.27 B4 / 67.16 S_m*`; **Ours (DINO-CC)** `124.69 C / 45.63 B4 / 67.41 S_m*`.

---

## Table IV: Progressive Component Ablation (CIDEr-D / BLEU-4 / $S_m^*$)

| Configuration | LEVIR-CC | WHU-CDC | Dubai-CC |
| :--- | :---: | :---: | :---: |
| ① Base CE (Greedy) | 138.95 / 65.55 / 80.20 | 160.42 / 77.23 / 92.42 | 102.65 / 42.38 / 59.28 |
| ② Base CE (Beam-15 Top-1, $\log p$ only) | 139.50 / 67.84 / 81.00 | 159.42 / 78.27 / 92.33 | 111.62 / 47.68 / 64.01 |
| ③ CE + 2.98M Verifier Reranking (No RL) | 143.45 / **68.71** / 82.66 | 161.37 / **78.59** / 93.12 | 115.82 / **48.00** / 65.25 |
| ④ Text-Only SCST ($\beta=0$, Greedy) | 144.38 / 65.93 / 81.95 | 161.75 / 76.89 / 92.80 | 121.00 / 44.32 / 66.24 |
| ⑤ + Online DINO Reward ($\beta=0.15$, Greedy) | 145.96 / 66.70 / 82.67 | 162.13 / 77.87 / 93.29 | 117.38 / 42.99 / 64.56 |
| ⑥ + 2.98M Unadapted Reranking ($\beta=0.15$) | 148.14 / 67.66 / **83.80** | **163.29** / 77.85 / **93.67** | 117.19 / 43.69 / 64.52 |
| ⑦ **+ 2.98M Val-Gated Adapted Reranking (0–5 ep., Ours)** | **148.29** / 67.47 / **83.80** | **163.29** / 77.85 / **93.67** | **124.69** / 45.63 / **67.41** |

---

## Table V: Sensitivity to Online Visual Reward Weight $\beta$ and Closed-Loop Net Gain

Each $\beta$ arm follows the identical Stage 3 validation-gated adaptation protocol ($0$ to $5$ epochs on its own training Beam-15 pool).

| Dataset | $\beta$ Setting | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | $S_m^*$ | FN / FP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LEVIR-CC** | $\beta = 0.00$ (No DINO Reward) | 66.58 | 41.32 | 76.96 | 145.76 | 82.66 | **63** / 32 |
| | **$\beta = 0.15$ (Ours)** | 67.47 | **41.91** | **77.53** | **148.29** | **83.80** | 64 / 32 |
| | *Closed-Loop Net Gain ($\beta{=}0.15 - \beta{=}0.00$)* | **+0.89** | **+0.59** | **+0.57** | **+2.53** | **+1.14** | +1 / 0 |
| | $\beta = 0.30$ | **68.67** | 41.79 | 77.48 | 147.20 | 83.78 | 69 / **24** |
| **WHU-CDC** | $\beta = 0.00$ (No DINO Reward) | 77.10 | 49.50 | 83.72 | 162.73 | 93.26 | 41 / 8 |
| | **$\beta = 0.15$ (Ours)** | 77.85 | 49.81 | 83.75 | **163.29** | 93.67 | **40** / 8 |
| | *Closed-Loop Net Gain ($\beta{=}0.15 - \beta{=}0.00$)* | **+0.75** | **+0.31** | **+0.03** | **+0.56** | **+0.41** | **-1** / 0 |
| | $\beta = 0.30$ | **78.54** | **49.87** | **83.86** | 162.74 | **93.75** | 43 / **5** |
| **Dubai-CC** | $\beta = 0.00$ (No DINO Reward) | **46.77** | **33.97** | **66.24** | **124.88** | **67.97** | **7** / 6 |
| | **$\beta = 0.15$ (Ours)** | 45.63 | 33.61 | 65.69 | 124.69 | 67.41 | 8 / **4** |
| | *Closed-Loop Net Gain ($\beta{=}0.15 - \beta{=}0.00$)* | -1.14 | -0.36 | -0.55 | -0.19 | -0.56 | +1 / **-2** |
| | $\beta = 0.30$ | 45.62 | 33.08 | 65.04 | 122.50 | 66.56 | 10 / 6 |

### Controlled Diagnostic Verification of the Low-Resource Stage 2 Bottleneck on Dubai-CC (150 Test Pairs)

All $\beta = 0.15$ runs share the RSCaMa (CE) initialization, rollout RNG ledger, and validation-only selection on the 50-pair validation split (benchmark tables above retain the uniform 10-epoch Stage 1 budget and unclipped SCST).

| Dubai-CC Variant | Pre-RL Probes Passed | Greedy (C / B-4) | Beam-15 Top-1 (C / B-4) | Val-Gated Stage 3 (C / B-4) |
| :--- | :---: | :---: | :---: | :---: |
| Text-Only SCST ($\beta = 0.00$) | 2/4 | 121.00 / **44.32** | 125.45 / 46.48 | 124.88 / **46.77** |
| Default $\beta = 0.15$ (10-ep. Stage 1) | 2/4 | 117.38 / 42.99 | 117.60 / 43.81 | 124.69 / 45.63 |
| + Probe-Complete Stage 1 Only | 4/4 | 117.25 / 43.25 | 119.03 / 45.80 | 120.80 / 45.91 |
| + Short-Sample Clipping Only | 2/4 | 121.68 / 43.00 | 121.54 / 44.17 | 121.93 / 43.92 |
| **+ Probe-Complete & Clipping** | **4/4** | **123.33** / 43.82 | **127.96** / **47.02** | **126.94** / 46.47 |

---

## Table VI: Beam-15 Candidate-Pool Upper Bound (Oracle) Analysis

| Dataset | Generator | Greedy / Top-1 (C) | Beam-15 CIDEr Oracle (C / B-4 / $S_m^*$) | + 2.98M Val-Gated (C / B-4 / $S_m^*$) | Oracle $\Delta$C |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LEVIR-CC** | $\beta = 0.00$ | 144.38 / 144.21 | 172.09 / 76.88 / 94.83 | 145.76 / 66.58 / 82.66 | — |
| | **$\beta = 0.15$ (Ours)** | **145.96** / **146.24** | **173.43 / 77.36 / 95.38** | **148.29 / 67.47 / 83.80** | **+1.34** |
| **WHU-CDC** | $\beta = 0.00$ | 161.75 / 161.63 | 176.68 / 81.75 / 99.60 | 162.73 / 77.10 / 93.26 | — |
| | **$\beta = 0.15$ (Ours)** | **162.13** / **162.40** | **179.90 / 81.87 / 100.68** | **163.29 / 77.85 / 93.67** | **+3.22** |
| **Dubai-CC** | $\beta = 0.00$ | **121.00** / **125.45** | 185.41 / 64.62 / 93.71 | **124.88 / 46.77 / 67.97** | — |
| | **$\beta = 0.15$ (Ours)** | 117.38 / 117.60 | **188.10 / 65.94 / 94.44** | 124.69 / 45.63 / 67.41 | **+2.69** |

---

## Table VII: Controlled Diagnostic Audits (Visual Grounding & Adaptation Control)

### (a) Visual Perturbations on a Fixed Candidate Pool

Candidate pool, sequence $\log p$, verifier weights, and validation fusion weights held fixed (LEVIR-CC: `e1; α=5.0, γ=0.10`; Dubai-CC: `e3; α=3.0, γ=0.00`). Shuffled reports mean ± std over 3 derangement seeds.

| Dataset | Visual Input / Control | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | $S_m^*$ | FN / FP | $\Delta$CIDEr | $\Delta S_m^*$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LEVIR-CC** | **Real Image (Deployed)** | 67.47 | **41.91** | **77.53** | **148.29** | **83.80** | **64** / 32 | +0.00 | +0.00 |
| | Shuffled Image (3 seeds) | 61.67 ± 0.17 | 38.59 ± 0.15 | 72.80 ± 0.15 | 127.71 ± 1.20 | 75.19 ± 0.41 | 68.3 / 187.0 | -20.58 ± 1.20 | -8.61 ± 0.41 |
| | Zero Features (No Visual) | 67.09 | 40.76 | 76.08 | 143.47 | 81.85 | 114 / **18** | -4.82 | -1.95 |
| | Mean Features (Constant) | 67.14 | 40.71 | 76.00 | 143.21 | 81.77 | 114 / **18** | -5.08 | -2.04 |
| | Temporal Swap ($t_2, t_1$) | **67.55** | 40.87 | 76.22 | 142.96 | 81.90 | 101 / 22 | -5.34 | -1.91 |
| | Beam-15 Top-1 ($\alpha{=}0, \gamma{=}0$) | 66.95 | 41.46 | 76.80 | 146.24 | 82.86 | 91 / 36 | -2.05 | -0.94 |
| | Length Penalty Only ($\alpha{=}0, \gamma{=}0.10$) | 67.13 | 41.36 | 76.71 | 145.75 | 82.74 | 91 / 37 | -2.54 | -1.07 |
| **Dubai-CC** | **Real Image (Deployed)** | **45.63** | **33.61** | **65.69** | **124.69** | **67.41** | 8 / 4 | +0.00 | +0.00 |
| | Shuffled Image (3 seeds) | 45.51 ± 0.83 | 33.56 ± 0.16 | 65.21 ± 0.50 | 123.75 ± 1.98 | 67.00 ± 0.80 | **6.3** / 5.0 | -0.95 ± 1.98 | -0.40 ± 0.80 |
| | Zero Features (No Visual) | 43.62 | 33.39 | 63.98 | 117.36 | 64.59 | 9 / 6 | -7.34 | -2.82 |
| | Mean Features (Constant) | 45.17 | 31.68 | 63.64 | 121.89 | 65.60 | 15 / **2** | -2.81 | -1.81 |
| | Temporal Swap ($t_2, t_1$) | 44.50 | 31.57 | 62.98 | 118.59 | 64.41 | 13 / 4 | -6.10 | -3.00 |
| | Beam-15 Top-1 / Length Only | 43.81 | 33.56 | 64.17 | 117.60 | 64.79 | 9 / 6 | -7.09 | -2.62 |

### (b) Stage 3 Adaptation Control Under an Equal Training Budget

Identical Stage 1 initialization; $\Delta$CIDEr / $\Delta S_m^*$ measured against CE continuation at the same epoch and fusion weights.

| Dataset | Training Pool (Epoch; $\alpha, \gamma$) | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | $S_m^*$ | FN / FP | $\Delta$CIDEr | $\Delta S_m^*$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LEVIR-CC** | Unadapted (`e0; 2, 0.15`) | **67.66** | 41.89 | 77.52 | 148.14 | 83.80 | 69 / 29 | — | — |
| | CE pool (own val; `e1; 3, 0.05`) | 67.24 | **41.98** | **77.64** | **148.65** | **83.88** | 66 / **27** | — | — |
| | CE pool (same fusion; `e1; 5, 0.10`) | 66.82 | 41.84 | 77.47 | 148.21 | 83.59 | **61** / 30 | — | — |
| | **RL pool (val; `e1; 5, 0.10`)** | 67.47 | 41.91 | 77.53 | 148.29 | 83.80 | 64 / 32 | **+0.08** | **+0.21** |
| **Dubai-CC** | Unadapted (`e0; 0.5, 0.00`) | 43.69 | 33.21 | 63.98 | 117.19 | 64.52 | 10 / 6 | — | — |
| | CE pool (own val; `e3; 3, 0.05`) | 45.04 | **33.92** | 64.92 | 121.04 | 66.23 | **5** / 6 | — | — |
| | CE pool (same fusion; `e3; 3, 0.00`) | 44.34 | 33.90 | 64.76 | 121.05 | 66.01 | **5** / 6 | — | — |
| | **RL pool (val; `e3; 3, 0.00`)** | **45.63** | 33.61 | **65.69** | **124.69** | **67.41** | 8 / **4** | **+3.65** | **+1.40** |

---

## Table VIII: Stage 1 Verifier Objective Ablation on LEVIR-CC (Seed 42, 10 Epochs)

Validation selection on the CE Beam-15 pool; diagnostic probes report validation pairwise resistance to Repetition (Rep), Repetition on Changed Pairs (ChgRep), Prefix Truncation (Trunc), unseen OOD Whole-Sentence Duplication (OOD), and test directional win rates on Addition (`2,046`) and Removal (`61`).

| Variant | Lock ($e; \alpha, \gamma$) | BLEU-4 | CIDEr-D | $S_m^*$ | FN / FP | Rep (%) | ChgRep (%) | Trunc (%) | OOD (%) | Add / Rem (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full 5-Term (`A0`)** | `10; 2.0, 0.10` | 68.71 | 143.45 | 82.66 | 97 / 16 | 97.62 | 95.40 | 96.70 | 99.85 | 99.51 / 80.33 |
| w/o $\mathcal{L}_{\mathrm{state}}$ (`A1`) | `10; 2.0, 0.05` | 68.48 | 144.09 | 82.81 | 100 / 15 | 98.07 | 96.15 | 97.15 | **99.92** | 99.32 / **85.25** |
| w/o $\mathcal{L}_{\mathrm{dir}}$ (`A2`) | `8; 2.0, 0.00` | 68.05 | 143.96 | 82.63 | **92** / 16 | 97.35 | 94.90 | 95.87 | 99.62 | 82.45 / 75.41 |
| w/o $\mathcal{L}_{\mathrm{cross}}$ (`A3`) | `8; 1.0, 0.00` | 69.15 | 144.01 | 83.00 | 120 / 11 | **99.20** | **98.40** | **98.05** | **99.92** | 99.12 / **85.25** |
| w/o $\mathcal{L}_{\mathrm{list}}$ (`A4`) | `6; 0.5, 0.15` | 68.11 | 140.08 | 81.28 | 134 / **9** | 96.55 | 93.10 | 96.25 | 99.17 | **99.56** / 83.61 |
| w/o $\mathcal{L}_{\mathrm{degen}}$ (`A5`) | `10; 1.0, 0.00` | **69.29** | **144.38** | **83.19** | 112 / 13 | 73.67 | 50.47 | 92.87 | 75.92 | 99.07 / 81.97 |

---

## Table IX: End-to-End Deployment Cost & Latency Breakdown from Raw Images

Measured directly on 200 raw LEVIR-CC test pairs (after 16-pair warmup, zero feature caching) on a single NVIDIA RTX 4060 Ti 16 GB GPU.

| Stage / Component | Training / Inference Status | Parameters (M) | $B=1$ (Full) | $B=16$ (Full) | $B=16$ (Dedup) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| DINOv3-SAT ViT-L/16 | Frozen (train & infer) | 303.16 | 34.12 (17.4%) | 29.10 (42.4%) | 26.27 (44.5%) |
| RSCaMa Generator *(87.85M Vis + 733.90M CaMa + 13.75M Dec)* | Decoder tuned in Stage 2 | 835.50 | 146.79 (74.9%) | 29.64 (43.1%) | 26.66 (45.2%) |
| CLIP ViT-B/32 Text Tower | Frozen (train & infer) | 63.43 | 7.10 (3.6%) | 9.32 (13.6%) | 5.43 (9.2%) |
| **DINO-CC Verifier Head (Ours)** | **Trainable (Stages 1 & 3)** | **2.98** | **7.98 (4.1%)** | **0.65 (0.9%)** | **0.61 (1.0%)** |
| **Total End-to-End System** | **Full raw image pipeline** | **1,205.06** | **196.00 ms/pair** | **68.71 ms/pair** | **58.98 ms/pair** |
| Extrapolated Full LEVIR-CC Test *(1,929 pairs)* | Scaled from 200-pair rate | — | 378.1 s | 132.5 s | 113.8 s |
| Peak GPU Memory *(Allocated / Reserved)* | PyTorch CUDA memory | — | 4.50 / 4.57 GiB | 5.10 / 5.66 GiB | 5.10 / 5.66 GiB |
