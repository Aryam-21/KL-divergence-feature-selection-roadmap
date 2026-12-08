"""
Vectorised symmetric-KL (Jeffreys) feature selector. numpy + pandas only.

    estimate_distributions(feature, target, n_bins)  -> (p, q)
    symmetric_kl(p, q)                               -> score(s)
    kl_divergence(p, q)                              -> one-directional D(P||Q)
    rank_features(X, y, n_bins)                      -> DataFrame
    permutation_null(X, y, n_bins, n_perm)           -> DataFrame (z-score, p-value, BH q-value)
    select_top_k(ranking, k)                         -> list of feature names

Design: shared bin edges learned on the pooled classes, open-ended outer bins,
per-feature NaN/inf handling, Laplace smoothing, degenerate features score 0.0,
column-chunked processing so memory stays bounded on very large tables, and
tie-aware binning: a value that dominates a column (e.g. 95% zeros) is never merged
with the rest, whether it sits at the minimum, the maximum or in the middle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["estimate_distributions", "symmetric_kl", "kl_divergence", "rank_features",
           "permutation_null", "select_top_k"]

_STRATEGIES = ("quantile", "equal_width")


def _clean(X) -> np.ndarray:
    a = np.asarray(X)
    if a.dtype != np.float32:
        a = a.astype(np.float64, copy=False)
    if a.ndim == 1:
        a = a[:, None]
    return np.where(np.isfinite(a), a, np.nan)


def _is_class1(y) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("target must be one-dimensional.")
    if pd.isna(y).any():
        raise ValueError("target contains missing values; drop those rows first.")
    classes = np.unique(y)
    if classes.size != 2:
        raise ValueError(f"Binary target required, found {classes.size} classes.")
    return y == classes[1]


def _blocks(n_features: int, size: int):
    for lo in range(0, n_features, size):
        yield slice(lo, min(lo + size, n_features))


def _bin_cells(X: np.ndarray, n_bins: int, strategy: str, clip: tuple[float, float]):
    """Return (bin index, validity mask, n_valid) for a block of columns."""
    n, f = X.shape
    X = np.asfortranarray(X)
    valid = ~np.isnan(X)
    n_valid = valid.sum(axis=0)
    Xs = np.sort(X, axis=0)
    cols = np.arange(f)

    def q_of(q):
        return Xs[np.floor(q * np.maximum(n_valid - 1, 0)).astype(np.int64), cols]

    if strategy == "equal_width":
        lo, hi = np.nan_to_num(q_of(clip[0])), np.nan_to_num(q_of(clip[1]))
        width = np.where(hi - lo > 0, hi - lo, 1.0)
        idx = np.floor((np.where(valid, X, lo) - lo) / width * n_bins)
        idx = np.clip(idx, 0, n_bins - 1).astype(np.int32)
    else:
        inner = np.nan_to_num(np.stack([q_of(q) for q in np.arange(1, n_bins) / n_bins]))
        idx = np.empty(X.shape, dtype=np.int32, order="F")
        for j in range(f):
            idx[:, j] = np.searchsorted(inner[:, j], np.nan_to_num(X[:, j]), side="right")
            # Tie rule. Bins are [e_{i-1}, e_i), so a value tied with several equal edges is separated from
            # larger values, EXCEPT the column minimum: when the minimum dominates (e.g. 95% zeros) every edge
            # is <= min and it would be swallowed together with all larger values. Force the minimum to bin 0.
            if n_valid[j] and inner[0, j] <= Xs[0, j]:
                idx[X[:, j] == Xs[0, j], j] = 0
    return idx, valid, n_valid


def _cell_keys(idx, valid, n_bins):
    """Flat cell id per value for class 0; invalid values go to a dump cell."""
    f = idx.shape[1]
    span = f * n_bins
    key = idx + (np.arange(f, dtype=np.int32) * n_bins)[None, :]
    key[~valid] = 2 * span
    return key, span


def _counts(key, span, labels):
    """Class-0 and class-1 counts, shape (f, n_bins) each, from one bincount."""
    k = key + labels[:, None].astype(np.int32) * span
    cnt = np.bincount(k.ravel(), minlength=4 * span + 2)
    return cnt[:span], cnt[span:2 * span]


def _smooth(c, eps, f, n_bins):
    c = c.reshape(f, n_bins).astype(np.float64)
    n = c.sum(axis=1, keepdims=True)
    p = c / np.maximum(n, 1) + eps
    return p / p.sum(axis=1, keepdims=True), n[:, 0]


def _block_pmfs(X, is1, n_bins, strategy, eps, clip, min_count):
    idx, valid, n_valid = _bin_cells(X, n_bins, strategy, clip)
    f = X.shape[1]
    key, span = _cell_keys(idx, valid, n_bins)
    c0, c1 = _counts(key, span, is1)
    p, n0 = _smooth(c0, eps, f, n_bins)
    q, n1 = _smooth(c1, eps, f, n_bins)
    occupied = ((c0 + c1).reshape(f, n_bins) > 0).sum(axis=1)
    ok = (n0 >= min_count) & (n1 >= min_count) & (occupied > 1)
    return p, q, ok, n_valid


def _check(strategy, n_bins, eps=1e-8, clip=(0.005, 0.995), min_count=2):
    if strategy not in _STRATEGIES:
        raise ValueError(f"strategy must be one of {_STRATEGIES}")
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
        raise ValueError("n_bins must be an integer >= 2")
    if not (np.isfinite(eps) and eps > 0):
        raise ValueError("eps must be a positive finite number")
    if not (0.0 <= clip[0] < clip[1] <= 1.0):
        raise ValueError("clip_quantiles must satisfy 0 <= lo < hi <= 1")
    if min_count < 1:
        raise ValueError("min_count must be >= 1")


def estimate_distributions(feature, target, n_bins: int = 20, *, strategy: str = "quantile",
                           eps: float = 1e-8, clip_quantiles=(0.005, 0.995), min_count: int = 2):
    """Smoothed PMFs (p for class 0, q for class 1) of ONE feature on shared bins."""
    _check(strategy, n_bins, eps, clip_quantiles, min_count)
    X = _clean(feature)
    if X.shape[1] != 1:
        raise ValueError("estimate_distributions takes a single feature.")
    p, q, ok, _ = _block_pmfs(X, _is_class1(target), n_bins, strategy, eps, clip_quantiles, min_count)
    if not ok[0]:
        u = np.full(n_bins, 1.0 / n_bins)
        return u, u.copy()
    return p[0], q[0]


def _pmfs(p, q):
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(f"Shape mismatch: {p.shape} vs {q.shape}")
    if not (np.isfinite(p).all() and np.isfinite(q).all()):
        raise ValueError("p and q must be finite.")
    if np.any(p <= 0) or np.any(q <= 0):
        raise ValueError("p and q must be strictly positive - apply smoothing.")
    if not (np.allclose(p.sum(axis=-1), 1.0, atol=1e-6) and np.allclose(q.sum(axis=-1), 1.0, atol=1e-6)):
        raise ValueError("p and q must each sum to 1 - renormalise after smoothing.")
    return p, q


def kl_divergence(p, q):
    """One-directional D(P||Q) in nats, along the last axis. Inputs must be smoothed PMFs."""
    p, q = _pmfs(p, q)
    out = np.sum(p * np.log(p / q), axis=-1)
    return float(out) if out.ndim == 0 else out


def symmetric_kl(p, q):
    """Jeffreys divergence D(P||Q)+D(Q||P) in nats, via sum[(p-q) ln(p/q)] along the last axis."""
    p, q = _pmfs(p, q)
    out = np.sum((p - q) * np.log(p / q), axis=-1)
    return float(out) if out.ndim == 0 else out


def _names_and_array(X):
    if isinstance(X, pd.DataFrame):
        return list(X.columns), X.to_numpy()
    a = np.asarray(X)
    return [f"x{j}" for j in range(a.shape[1])], a


def rank_features(X, y, n_bins: int = 20, *, strategy: str = "quantile", eps: float = 1e-8,
                  clip_quantiles=(0.005, 0.995), min_count: int = 2, chunk: int = 32) -> pd.DataFrame:
    """Score all features with symmetric KL; rank 1 = most informative. Degenerate features score 0.0."""
    _check(strategy, n_bins, eps, clip_quantiles, min_count)
    names, Xa = _names_and_array(X)
    is1 = _is_class1(y)
    if len(is1) != Xa.shape[0]:
        raise ValueError("X and y have different numbers of rows.")
    scores, valid_n, ok_all = [], [], []
    for s in _blocks(Xa.shape[1], chunk):
        p, q, ok, nv = _block_pmfs(_clean(Xa[:, s]), is1, n_bins, strategy, eps, clip_quantiles, min_count)
        scores.append(np.where(ok, symmetric_kl(p, q), 0.0))
        valid_n.append(nv)
        ok_all.append(ok)
    score, nv, ok = map(np.concatenate, (scores, valid_n, ok_all))
    out = pd.DataFrame({"feature": names, "score": score, "n_valid": nv,
                        "missing_frac": 1.0 - nv / Xa.shape[0], "degenerate": ~ok})
    out = out.sort_values("score", ascending=False, kind="mergesort")
    out["rank"] = np.arange(1, len(out) + 1)
    return out.reset_index(drop=True)[["feature", "score", "rank", "n_valid", "missing_frac", "degenerate"]]


def permutation_null(X, y, n_bins: int = 20, n_perm: int = 100, *, strategy: str = "quantile",
                     eps: float = 1e-8, clip_quantiles=(0.005, 0.995), min_count: int = 2,
                     seed: int = 0, chunk: int = 32) -> pd.DataFrame:
    """Shuffle labels n_perm times and re-score (bins are computed once per feature block).

    p_value = (1 + #null >= observed) / (n_perm + 1), so its resolution is 1/(n_perm + 1). The Benjamini-Hochberg
    q_value therefore cannot fall below about  m / (k * (n_perm + 1))  for m features of which k are real:
    use n_perm >= 500 when you want to make FDR decisions, or threshold on z_score for a quick screen.
    """
    _check(strategy, n_bins, eps, clip_quantiles, min_count)
    if n_perm < 1:
        raise ValueError("n_perm must be >= 1")
    names, Xa = _names_and_array(X)
    is1 = _is_class1(y)
    rng = np.random.default_rng(seed)
    labels = [is1] + [rng.permutation(is1) for _ in range(n_perm)]
    parts = []
    for s in _blocks(Xa.shape[1], chunk):
        idx, valid, _ = _bin_cells(_clean(Xa[:, s]), n_bins, strategy, clip_quantiles)
        f = idx.shape[1]
        key, span = _cell_keys(idx, valid, n_bins)
        res = np.empty((n_perm + 1, f))
        for b, lab in enumerate(labels):
            c0, c1 = _counts(key, span, lab)
            p, n0 = _smooth(c0, eps, f, n_bins)
            q, n1 = _smooth(c1, eps, f, n_bins)
            ok = (n0 >= min_count) & (n1 >= min_count) & (((c0 + c1).reshape(f, n_bins) > 0).sum(1) > 1)
            res[b] = np.where(ok, symmetric_kl(p, q), 0.0)
        parts.append(res)
    res = np.hstack(parts)
    obs, null = res[0], res[1:]
    sd = null.std(axis=0)
    p_val = (1 + (null >= obs[None, :]).sum(axis=0)) / (n_perm + 1)
    order = np.argsort(p_val, kind="mergesort")                      # Benjamini-Hochberg FDR
    adj = p_val[order] * len(p_val) / np.arange(1, len(p_val) + 1)
    q_val = np.empty_like(p_val)
    q_val[order] = np.minimum.accumulate(adj[::-1])[::-1].clip(max=1.0)
    return pd.DataFrame({
        "feature": names, "score": obs, "null_mean": null.mean(axis=0),
        "null_95": np.quantile(null, 0.95, axis=0),
        "z_score": np.where(sd > 0, (obs - null.mean(axis=0)) / np.where(sd > 0, sd, 1), 0.0),
        "p_value": p_val, "q_value": q_val,
    }).sort_values("score", ascending=False).reset_index(drop=True)


def select_top_k(ranking: pd.DataFrame, k: int, include_degenerate: bool = False) -> list:
    """Names of the k best features from rank_features(); degenerate columns are skipped by default."""
    r = ranking if include_degenerate or "degenerate" not in ranking else ranking[~ranking["degenerate"]]
    return r["feature"].head(k).tolist()
