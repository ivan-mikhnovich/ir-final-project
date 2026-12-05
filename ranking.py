"""Score sparse BM25F channels and select ranking parameters on labeled query groups."""

import numpy as np
from numba import njit


EXACT = (0.9, 0.5, 0.75, 2.0)
STEM = (1.8, 0.5, 0.75, 8.0)
_DISCOUNTS = 1.0 / np.log2(np.arange(2, 12))


@njit(cache=True, nogil=True)
def _normalized_scores(indptr, title_tf, body_tf, idf, title_ratio, body_ratio, idf_sum, parameters):
    out = np.empty(len(indptr) - 1, dtype=np.float64)
    k1, b_title, b_body, title_weight = parameters
    for row in range(len(out)):
        title_norm = 1.0 - b_title + b_title * title_ratio[row]
        body_norm = 1.0 - b_body + b_body * body_ratio[row]
        total = 0.0
        for j in range(indptr[row], indptr[row + 1]):
            # A zero-length field can have a zero divisor when its b is one.
            frequency = 0.0
            if title_tf[j] > 0:
                frequency = (title_tf[j] / title_norm) * title_weight
            if body_tf[j] > 0:
                frequency += body_tf[j] / body_norm
            total += (frequency * (k1 + 1.0) / (frequency + k1)) * idf[j]
        if idf_sum[row] > 0.0:
            total /= (k1 + 1.0) * idf_sum[row]
        out[row] = total
    return out


def score(channel, parameters):
    """Score each candidate relative to its query's BM25F upper bound."""
    return _normalized_scores(channel.indptr, channel.title_tf, channel.body_tf, channel.idf,
                              channel.title_ratio, channel.body_ratio, channel.idf_sum, parameters)


@njit(cache=True)
def _dcg(gains, scores, start, stop, top):
    size = 0
    for row in range(start, stop):
        value = scores[row]
        if size == 10 and value <= scores[top[9]]:
            continue
        pos = min(size, 9)
        # Strict comparison leaves earlier rows ahead on score ties.
        while pos > 0 and value > scores[top[pos - 1]]:
            top[pos] = top[pos - 1]
            pos -= 1
        top[pos] = row
        size = min(size + 1, 10)
    total = 0.0
    for rank in range(size):
        total += gains[top[rank]] * _DISCOUNTS[rank]
    return total


@njit(cache=True, nogil=True)
def _normalize_gains(gains, ptr):
    top = np.empty(10, dtype=np.int64)
    for group in range(len(ptr) - 1):
        start, stop = ptr[group], ptr[group + 1]
        ideal = _dcg(gains, gains, start, stop, top)
        for row in range(start, stop):
            gains[row] = gains[row] / ideal if ideal != 0.0 else 0.0


@njit(cache=True, nogil=True)
def _ndcg_into(gains, scores, ptr, out):
    top = np.empty(10, dtype=np.int64)
    for group in range(len(out)):
        out[group] = _dcg(gains, scores, ptr[group], ptr[group + 1], top)


@njit(cache=True, nogil=True)
def _blend_into(exact, stem, weight, out):
    for row in range(len(out)):
        out[row] = (1.0 - weight) * exact[row] + weight * stem[row]


def fit_mix(exact_scores, stem_scores, labels, tune_ptr):
    """Select a stem weight on the tune groups, preferring the frozen midpoint on ties."""
    ptr = tune_ptr
    if len(ptr) < 2:
        raise ValueError('Mixture tuning requires a query group.')
    gains = np.exp2(labels, dtype=np.float64) - 1.0
    _normalize_gains(gains, ptr)
    scores = np.empty_like(gains)
    metrics = np.empty(len(ptr) - 1, dtype=np.float64)
    best_weight, best_metric = 0.5, -np.inf
    for step in sorted(range(21), key=lambda i: abs(i - 10)):
        weight = step / 20.0
        _blend_into(exact_scores, stem_scores, weight, scores)
        _ndcg_into(gains, scores, ptr, metrics)
        value = float(metrics.mean())
        if value > best_metric:
            best_weight, best_metric = weight, value
    return best_weight, best_metric
