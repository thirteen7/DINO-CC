# Third-Party Notices

This repository redistributes minimal third-party components in `vendor/` solely to ensure
exact numerical reproducibility of the RSCaMa caption generator and official RSCC caption metrics:

1. **RSCaMa (`vendor/rscama/`)**: Apache License 2.0. Upstream: https://github.com/Chen-Yang-Liu/RSCaMa
2. **CIDEr-D Reward Scorer (`vendor/cider_reward/`)**: BSD/MIT-compatible COCO caption evaluation implementation; license retained in `vendor/cider_reward/LICENSE`.
3. **Caption Evaluation Metrics (`vendor/metrics/`)**: BLEU, CIDEr, ROUGE-L, and METEOR 1.5 binary/paraphrase data; license retained in `vendor/metrics/LICENSE`.

External models and datasets are NOT redistributed in this repository and remain subject to their
original licenses:
- **DINOv3-ViT-L/16-SAT493M** (Meta AI DINOv3 license)
- **OpenAI CLIP ViT-B/32** (MIT license)
- **LEVIR-CC**, **Dubai-CC**, and **WHU-CDC** benchmark image datasets
