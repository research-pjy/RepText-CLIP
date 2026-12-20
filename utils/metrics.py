"""OCR evaluation metrics: exact-match word accuracy and CER."""

from __future__ import annotations

import re

_ALNUM_RE = re.compile(r"[^a-z0-9]")


def normalize_alnum36(text: str) -> str:
    """Lowercase alphanumeric normalization used in standard STR benchmarks."""
    return _ALNUM_RE.sub("", text.lower())


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    # Keep shorter string as columns for O(min(m, n)) memory.
    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost # substitution
            )
        prev = curr
    return prev[-1]


def compute_ocr_metrics(preds: list[str], targets: list[str]) -> dict[str, float]:
    """Compute exact-match word accuracy, case-insensitive accuracy, and CER."""
    if len(preds) != len(targets):
        raise ValueError(f"Mismatched lengths: {len(preds)} preds vs {len(targets)} targets.")
    if not targets:
        return {"word_acc": 0.0, "word_acc_ci": 0.0, "alnum36_acc": 0.0, "cer": 1.0}

    exact_matches = 0
    ci_matches = 0
    alnum_matches = 0
    total_edits = 0
    total_chars = 0

    for pred, target in zip(preds, targets):
        if pred == target:
            exact_matches += 1
        if pred.lower() == target.lower():
            ci_matches += 1
        if normalize_alnum36(pred) == normalize_alnum36(target):
            alnum_matches += 1
        total_edits += levenshtein_distance(pred, target)
        total_chars += max(1, len(target))

    n = float(len(targets))
    return {
        "word_acc": exact_matches / n,
        "word_acc_ci": ci_matches / n,
        "alnum36_acc": alnum_matches / n,
        "cer": total_edits / float(max(1, total_chars)),
    }
