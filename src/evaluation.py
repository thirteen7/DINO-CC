"""Official RSCC evaluation (BLEU-1..4, METEOR 1.5, ROUGE-L, CIDEr-D, S_m*, FN/FP, health)."""

import contextlib
import io
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from vendor.metrics.bleu.bleu import Bleu
from vendor.metrics.cider.cider import Cider
from vendor.metrics.rouge.rouge import Rouge
from .datasets import is_changed_example, is_unchanged_caption, load_vocab


def rerank_select(candidates: list, logps: np.ndarray, verifier_scores: np.ndarray,
                  alpha: float, gamma: float) -> np.ndarray:
    """Select best candidate per image via logp + alpha * verifier_score - gamma * word_count."""
    lengths = np.array([[len(text.split()) for text in row] for row in candidates], dtype=np.float64)
    fused = logps.astype(np.float64) + float(alpha) * verifier_scores.astype(np.float64) - float(gamma) * lengths
    return fused.argmax(axis=1)


def adjacent_repetition_rate(captions: list) -> float:
    rep, total = 0, 0
    for text in captions:
        words = text.strip().split()
        if len(words) > 1:
            total += len(words) - 1
            rep += sum(words[i] == words[i - 1] for i in range(1, len(words)))
    return float(rep / total) if total > 0 else 0.0


def _ensure_java_on_path():
    if shutil.which('java') is not None:
        return
    java_home = os.environ.get('JAVA_HOME')
    if java_home:
        candidate = Path(java_home) / 'bin'
        if candidate.is_dir():
            os.environ['PATH'] = str(candidate) + os.pathsep + os.environ.get('PATH', '')


def compute_metrics(dataset: str, references: list, captions: list, templates: set, full: bool = False) -> dict:
    """Compute official RSCC corpus metrics, changed/unchanged CIDEr, FN/FP, and text health."""
    vocab = load_vocab(dataset) if dataset == 'levir' else None

    def encode(text: str) -> str:
        return ' '.join(str(vocab.get(word, 1)) for word in text.split()) if vocab is not None else text

    refs = [[encode(' '.join(tokens)) for tokens in row['references']] for row in references]
    hyps = [[encode(text)] for text in captions]
    with contextlib.redirect_stdout(io.StringIO()):
        bleu, _ = Bleu(4).compute_score(refs, hyps)
        cider, per_image_cider = Cider().compute_score(refs, hyps)

    per_image_cider = np.asarray(per_image_cider, dtype=np.float64) * 100.0
    values = {f'BLEU{i}': float(v * 100.0) for i, v in enumerate(bleu, 1)}
    values['CIDEr'] = float(cider * 100.0)

    # Group CIDEr & FN/FP (exclude mixed-reference ambiguous pairs if present, e.g. Dubai-CC)
    unanimous_changed = np.array([
        all(not is_unchanged_caption(dataset, ' '.join(t), templates) for t in row['references'])
        for row in references
    ], dtype=bool)
    unanimous_unchanged = np.array([
        all(is_unchanged_caption(dataset, ' '.join(t), templates) for t in row['references'])
        for row in references
    ], dtype=bool)
    pred_changed = np.array([not is_unchanged_caption(dataset, cap, templates) for cap in captions], dtype=bool)
    if unanimous_changed.any():
        values['changed_CIDEr'] = float(per_image_cider[unanimous_changed].mean())
    if unanimous_unchanged.any():
        values['unchanged_CIDEr'] = float(per_image_cider[unanimous_unchanged].mean())
    values['FN'] = int((unanimous_changed & ~pred_changed).sum())
    values['FP'] = int((unanimous_unchanged & pred_changed).sum())
    ambig = ~(unanimous_changed | unanimous_unchanged)
    if ambig.any():
        values['ambiguous_count'] = int(ambig.sum())
        values['ambiguous_CIDEr'] = float(per_image_cider[ambig].mean())
    values['mean_length'] = float(np.mean([len(c.split()) for c in captions]))
    values['adjacent_repetition_rate'] = adjacent_repetition_rate(captions)

    if full:
        _ensure_java_on_path()
        if shutil.which('java') is None:
            raise RuntimeError('METEOR 1.5 requires Java on PATH.')
        from vendor.metrics.meteor import meteor

        source = Path(meteor.__file__).parent
        directory = Path(os.environ.get('METEOR_TEMP', tempfile.gettempdir())) / 'dino-cc-meteor-1.5'
        if not str(directory).isascii():
            raise RuntimeError('Set METEOR_TEMP to a writable ASCII-only directory.')
        for rel in ('meteor-1.5.jar', 'data/paraphrase-en.gz'):
            target = directory / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or target.stat().st_size != (source / rel).stat().st_size:
                shutil.copyfile(source / rel, target)
        original = meteor.__file__
        try:
            meteor.__file__ = str(directory / 'meteor.py')
            values['METEOR'] = float(meteor.Meteor().compute_score(refs, hyps)[0] * 100.0)
        finally:
            meteor.__file__ = original
        values['ROUGE_L'] = float(Rouge().compute_score(refs, hyps)[0] * 100.0)
        values['S_m_star'] = sum(values[k] for k in ('BLEU4', 'METEOR', 'ROUGE_L', 'CIDEr')) / 4.0

    return values
