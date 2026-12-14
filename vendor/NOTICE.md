# Vendored Third-Party Components

- `rscama/`: [RSCaMa](https://github.com/Chen-Yang-Liu/RSCaMa), Apache-2.0; see `rscama/NOTICE.md` and `rscama/APACHE-2.0.txt`.
- `cider_reward/`: CIDEr-D reward scorer for self-critical sequence training; see `cider_reward/LICENSE`.
- `metrics/`: COCO/RSCC evaluation metrics (BLEU, CIDEr, ROUGE-L, METEOR 1.5); see `metrics/LICENSE`.

Local changes include training-corpus document-frequency fitting in `cider_reward/` and explicit dictionary paths and subprocess cleanup in the Python METEOR wrapper. The METEOR JAR and dictionary are unchanged.
