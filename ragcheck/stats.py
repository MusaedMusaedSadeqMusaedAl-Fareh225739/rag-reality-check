"""Small, dependency-free statistics used for honest comparisons."""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = A right & B wrong, c = A wrong & B right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2 * tail / 2**n)


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("label sequences must be non-empty and equally long")
    n = len(a)
    labels = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((list(a).count(lab) / n) * (list(b).count(lab) / n) for lab in labels)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def bootstrap_ci(values: Sequence, stat: Callable[[Sequence], float], n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 13) -> tuple[float, float]:
    rng = random.Random(seed)
    vals = list(values)
    if not vals:
        return (0.0, 0.0)
    stats = sorted(stat([vals[rng.randrange(len(vals))] for _ in vals]) for _ in range(n_boot))
    lo = stats[int(alpha / 2 * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def paired_bootstrap_ci(a: Sequence[float], b: Sequence[float], n_boot: int = 2000,
                        alpha: float = 0.05, seed: int = 13) -> tuple[float, float]:
    """CI for mean(b) - mean(a) over paired items."""
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    return bootstrap_ci(diffs, lambda d: sum(d) / len(d), n_boot, alpha, seed)
