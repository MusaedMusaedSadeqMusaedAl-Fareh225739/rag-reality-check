"""Pre-registered A/B comparison of two retrieval set-ups on the same questions.

Write the decision rule down (prereg YAML), commit it, THEN run. The report records the
file's SHA-256, so anyone can check the rule wasn't changed after seeing the results.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from .metrics import ItemResult
from .stats import mcnemar_exact, paired_bootstrap_ci

DEFAULT_PREREG = {
    "name": "candidate vs baseline",
    "baseline": "bm25",
    "candidate": "hybrid",
    "variant": "real_user",
    "metric": "hit@5",
    "alpha": 0.05,
    "min_improvement": 0.03,
}


def load_prereg(path: str | Path) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    rule = {**DEFAULT_PREREG, **(yaml.safe_load(raw) or {})}
    return rule, hashlib.sha256(raw).hexdigest()


def _values(results: list[ItemResult], metric: str) -> dict[str, float]:
    if metric == "mrr":
        return {r.source_id: r.rr for r in results}
    if metric.startswith("hit@"):
        k = int(metric.split("@")[1])
        return {r.source_id: float(r.hit(k)) for r in results}
    raise ValueError(f"unsupported metric {metric!r} (use hit@K or mrr)")


def compare(baseline: list[ItemResult], candidate: list[ItemResult], rule: dict,
            prereg_sha: str | None = None) -> dict:
    metric = rule["metric"]
    a, b = _values(baseline, metric), _values(candidate, metric)
    ids = sorted(set(a) & set(b))
    va, vb = [a[i] for i in ids], [b[i] for i in ids]
    n = len(ids)
    mean_a, mean_b = (sum(va) / n, sum(vb) / n) if n else (0.0, 0.0)
    delta = mean_b - mean_a
    ci = list(paired_bootstrap_ci(va, vb)) if n else [0.0, 0.0]
    if metric.startswith("hit@"):
        only_a = sum(x == 1 and y == 0 for x, y in zip(va, vb, strict=True))
        only_b = sum(x == 0 and y == 1 for x, y in zip(va, vb, strict=True))
        p = mcnemar_exact(only_a, only_b)
        test = "exact McNemar"
        extra = {"only_baseline_correct": only_a, "only_candidate_correct": only_b}
    else:
        # bootstrap CI excluding zero <=> significant at alpha (approximately)
        p = 0.0 if (ci[0] > 0 or ci[1] < 0) else 1.0
        test = "paired bootstrap (p shown as 0/1: CI excludes 0 or not)"
        extra = {}
    go = bool(n and p < rule["alpha"] and delta >= rule["min_improvement"])
    reasons = []
    if p >= rule["alpha"]:
        reasons.append(f"not significant (p={p:.3f} >= alpha={rule['alpha']})")
    if delta < rule["min_improvement"]:
        reasons.append(f"gain {delta:+.3f} below required {rule['min_improvement']:+.3f}")
    return {
        "name": rule["name"], "baseline": rule["baseline"], "candidate": rule["candidate"],
        "variant": rule["variant"], "metric": metric, "n": n,
        "baseline_score": mean_a, "candidate_score": mean_b, "delta": delta, "delta_ci": ci,
        "test": test, "p_value": p, "alpha": rule["alpha"], "min_improvement": rule["min_improvement"],
        "decision": "GO" if go else "NO-GO", "reasons": reasons, "prereg_sha256": prereg_sha, **extra,
    }
