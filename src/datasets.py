"""Dataset manifests, no-change detection, direction flips, and RL degeneration negatives."""

import json
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ('levir', 'dubai', 'whu')

ADD_TO_REMOVE = [
    (r'\bhave been built\b', 'have been removed'),
    (r'\bhas been built\b', 'has been removed'),
    (r'\bwere built\b', 'were removed'),
    (r'\bwas built\b', 'was removed'),
    (r'\bare built\b', 'are removed'),
    (r'\bis built\b', 'is removed'),
    (r'\bhave been constructed\b', 'have been demolished'),
    (r'\bhas been constructed\b', 'has been demolished'),
    (r'\bwere constructed\b', 'were demolished'),
    (r'\bwas constructed\b', 'was demolished'),
    (r'\bhave appeared\b', 'have disappeared'),
    (r'\bhas appeared\b', 'has disappeared'),
    (r'\bappeared\b', 'disappeared'),
    (r'\bappear\b', 'disappear'),
    (r'\bappears\b', 'disappears'),
    (r'\badded\b', 'removed'),
    (r'\bnew\b', 'removed'),
]

REMOVE_TO_ADD = [
    (r'\bhave been removed\b', 'have been built'),
    (r'\bhas been removed\b', 'has been built'),
    (r'\bwere removed\b', 'were built'),
    (r'\bwas removed\b', 'was built'),
    (r'\bare removed\b', 'are built'),
    (r'\bis removed\b', 'is built'),
    (r'\bhave been demolished\b', 'have been constructed'),
    (r'\bhas been demolished\b', 'has been constructed'),
    (r'\bwere demolished\b', 'were constructed'),
    (r'\bwas demolished\b', 'was constructed'),
    (r'\bhave disappeared\b', 'have appeared'),
    (r'\bhas disappeared\b', 'has appeared'),
    (r'\bdisappeared\b', 'appeared'),
    (r'\bdisappear\b', 'appear'),
    (r'\bdisappears\b', 'appears'),
    (r'\bremoved\b', 'built'),
]

COMPOUND_RE = re.compile(r'\b(and|while|replaced|instead|becomes|became|converted|turned)\b')
STUFF_NOUNS = ('buildings', 'houses', 'roads', 'trees', 'houses', 'structures')


def read_json(path):
    with Path(path).open(encoding='utf-8') as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def load_config(dataset: str) -> dict:
    return read_json(ROOT / 'configs' / f'{dataset}.json')


def load_split(dataset: str, split: str) -> list:
    return read_json(ROOT / 'data' / dataset / f'{split}.json')


def load_vocab(dataset: str) -> dict:
    return read_json(ROOT / 'data' / dataset / 'vocab.json')


def validate_pool(pool: dict, rows: list, dataset: str, split: str, *, post_rl: bool = False) -> None:
    """Check the ordered image manifest before associating captions with visual features."""
    if pool.get('dataset', dataset) != dataset or pool.get('split', split) != split:
        raise ValueError(f'Candidate pool does not belong to {dataset}/{split}')
    if pool.get('names') != [row['name'] for row in rows]:
        raise ValueError(f'Candidate names or order differ from {dataset}/{split}')
    candidates = pool['candidates']
    if len(candidates) != len(rows) or any(
        not isinstance(group, list) or len(group) != 15 or not all(isinstance(c, str) for c in group)
        for group in candidates
    ):
        raise ValueError('Expected 15 captions per image pair')
    if post_rl and (pool.get('beam_only') or
                    ('greedy' in pool and pool['greedy'] != [group[-1] for group in candidates])):
        raise ValueError('Regenerate the post-RL pool with native greedy in slot 15 (omit --beam-only)')
    scores = np.asarray(pool['logps'], dtype=np.float64)
    if scores.shape != (len(rows), 15) or not np.isfinite(scores).all():
        raise ValueError('Expected 15 finite log-probabilities per image pair')


def is_unchanged_caption(dataset: str, text: str, templates: set) -> bool:
    if dataset != 'dubai':
        return text.strip() in templates
    normalized = ' '.join(re.findall(r'[a-z0-9]+', text.lower()))
    return normalized in templates


def is_changed_example(dataset: str, row: dict, templates: set) -> bool:
    refs = [' '.join(tokens) for tokens in row['references']]
    unchanged_votes = sum(is_unchanged_caption(dataset, ref, templates) for ref in refs)
    return unchanged_votes < len(refs) / 2.0


def flip_direction(caption: str):
    """Single-event direction flip (add <-> remove). Returns None if compound or ambiguous."""
    text = caption.strip().lower()
    if COMPOUND_RE.search(text):
        return None
    for pattern, repl in ADD_TO_REMOVE:
        if re.search(pattern, text):
            flipped = re.sub(pattern, repl, text, count=1)
            return flipped if flipped != text else None
    for pattern, repl in REMOVE_TO_ADD:
        if re.search(pattern, text):
            flipped = re.sub(pattern, repl, text, count=1)
            return flipped if flipped != text else None
    return None


def synthesize_degeneration(caption: str, rng: random.Random) -> str:
    """Synthesize diverse RL degeneration negatives (repeat, n-gram loop, noun stuffing, truncation)."""
    words = caption.strip().split()
    if not words:
        return 'buildings buildings buildings buildings'
    mode = rng.choice(('tail_repeat', 'word_repeat', 'bigram_loop', 'noun_stuff', 'truncate'))
    if mode == 'tail_repeat':
        k = rng.randint(3, 6)
        return ' '.join(words + [words[-1]] * k)
    if mode == 'word_repeat':
        target = rng.choice(words)
        k = rng.randint(3, 5)
        return ' '.join(words + [target] * k)
    if mode == 'bigram_loop':
        span = words[-2:] if len(words) >= 2 else words
        return ' '.join(words + span * rng.randint(2, 3))
    if mode == 'noun_stuff':
        noun = rng.choice(STUFF_NOUNS)
        return ' '.join(words + [noun] * rng.randint(3, 5))
    # truncate / hollow
    cut = max(1, min(3, len(words) - 1))
    return ' '.join(words[:cut])
