"""Query-cross-fitted target statistics for the CPU ranker's categorical and token keys."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
from numba import njit


_FOLDS = 5
_SEED = 1623
_CATEGORIES = ('host', 'site', 'tld', 'host_intent', 'site_intent', 'section',
               'site_section', 'intent', 'url_ext')
_STAT_NAMES = ('best', 'worst', 'mean_resid', 'mean_relevant', 'max_relevant',
               'log_count', 'known', 'abs_resid')
_CATEGORY_COLUMNS = (2, 3, 5)
_ALL_COLUMNS = tuple(range(len(_STAT_NAMES)))
_Keys = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class _Family(NamedTuple):
    name: str
    left: np.ndarray
    right: np.ndarray
    bits: int
    shrink: float
    minimum: int
    columns: tuple[int, ...]


def _families(keys, rows):
    cat, titles, leads, qwords = keys
    if any(a.ndim != 2 or a.shape[0] != rows or not np.issubdtype(a.dtype, np.integer)
           for a in keys):
        raise ValueError('Expected one row of integer keys per candidate in each matrix')
    if cat.shape[1] != len(_CATEGORIES):
        raise ValueError(f'Expected {len(_CATEGORIES)} categorical keys per candidate')
    # Pair single keys with the constant 1; they use the same hash as key pairs.
    one = np.broadcast_to(np.int32(1), (rows, 1))
    families = [_Family(tag, cat[:, j:j + 1], one, 17, 12., 2, _CATEGORY_COLUMNS)
                for j, tag in enumerate(_CATEGORIES)]
    families.extend((
        _Family('title_te', titles, one, 19, 24., 3, _ALL_COLUMNS),
        _Family('lead_te', leads, one, 19, 32., 3, _ALL_COLUMNS),
        _Family('query_title_te', qwords, titles, 21, 18., 4, _ALL_COLUMNS),
        _Family('query_lead_te', qwords, leads, 21, 28., 5, _ALL_COLUMNS),
        _Family('query_host_te', qwords, cat[:, :1], 19, 14., 3, _ALL_COLUMNS),
    ))
    return families


def _group_targets(qids, labels):
    boundaries = np.r_[0, np.flatnonzero(qids[1:] != qids[:-1]) + 1, len(qids)]
    group_folds = np.random.default_rng(_SEED).permutation(len(boundaries) - 1) % _FOLDS
    folds = np.empty(len(qids), dtype=np.int8)
    gains = np.exp2(labels.astype(np.float64)) - 1.
    centered = np.empty(len(qids), dtype=np.float32)
    weights = np.empty(len(qids), dtype=np.float32)
    discount = 1. / np.log2(np.arange(2, 12))
    for fold, start, stop in zip(group_folds, boundaries[:-1], boundaries[1:], strict=True):
        group = gains[start:stop]
        folds[start:stop] = fold
        centered[start:stop] = group - group.mean()
        k = min(10, len(group))
        ideal = np.sort(group)[::-1][:k] @ discount[:k]
        weights[start:stop] = 1. / max(1., ideal)
    weights /= weights.mean()
    return folds, centered, (labels >= 2).astype(np.float32), gains, weights


@njit(cache=True)
def _bucket(x, y, mask):
    # Multiplication, XOR and shift operate on signed 64-bit integers before masking.
    return (((np.int64(x) * 2654435761) ^ (np.int64(y) * 2246822519)) >> 8) & mask


@njit(cache=True)
def _fit_bank(left, right, folds, centered, relevant, bits):
    mask = (1 << bits) - 1
    bank = np.zeros((_FOLDS + 1, mask + 1, 3), dtype=np.float32)
    for row in range(len(left)):
        fold = folds[row]
        for i in range(left.shape[1]):
            x = left[row, i]
            if x == 0:
                break
            for j in range(right.shape[1]):
                y = right[row, j]
                if y == 0:
                    break
                bucket = _bucket(x, y, mask)
                bank[fold, bucket, 0] += 1
                bank[fold, bucket, 1] += centered[row]
                bank[fold, bucket, 2] += relevant[row]

    # Sum only the other folds, in order: subtracting from a rounded total leaks labels.
    for bucket in range(mask + 1):
        for col in range(3):
            a = bank[0, bucket, col]
            b = bank[1, bucket, col]
            c = bank[2, bucket, col]
            d = bank[3, bucket, col]
            e = bank[4, bucket, col]
            bank[0, bucket, col] = b + c + d + e
            bank[1, bucket, col] = a + c + d + e
            bank[2, bucket, col] = a + b + d + e
            bank[3, bucket, col] = a + b + c + e
            bank[4, bucket, col] = a + b + c + d
            bank[_FOLDS, bucket, col] = a + b + c + d + e
    return bank


@njit(cache=True)
def _summarize(left, right, folds, bank, shrink, minimum, columns, out):
    mask = bank.shape[1] - 1
    for row in range(len(left)):
        fold = folds[row]
        total = known = 0
        best = worst = sum_resid = sum_rel = max_rel = sum_log = sum_abs = 0.
        for i in range(left.shape[1]):
            x = left[row, i]
            if x == 0:
                break
            for j in range(right.shape[1]):
                y = right[row, j]
                if y == 0:
                    break
                total += 1
                bucket = _bucket(x, y, mask)
                count = bank[fold, bucket, 0]
                if count < minimum:
                    continue
                known += 1
                val = bank[fold, bucket, 1] / (count + shrink)
                rel = (bank[fold, bucket, 2] + .4 * shrink) / (count + shrink)
                best = max(best, val)
                worst = min(worst, val)
                sum_resid += val
                sum_rel += rel
                max_rel = max(max_rel, rel)
                sum_log += np.log1p(count)
                sum_abs += abs(val)
        denom = max(1, known)
        stats = (best, worst, sum_resid / denom, sum_rel / denom if known else .4,
                 max_rel if known else .4, sum_log / denom, known / max(1, total),
                 sum_abs / denom)
        for j, col in enumerate(columns):
            out[row, j] = stats[col]


def _save_bank(path, bank, minimum):
    full = bank[_FOLDS]
    ix = np.flatnonzero(full[:, 0] >= minimum).astype(np.int32)
    np.savez(path, ix=ix, values=full[ix])


def _load_bank(path, bits):
    size = 1 << bits
    with np.load(path, allow_pickle=False) as archive:
        ix, values = archive['ix'], archive['values']
    if (ix.ndim != 1 or ix.dtype != np.int32 or values.shape != (len(ix), 3)
            or values.dtype != np.float32 or np.any(ix < 0) or np.any(ix >= size)):
        raise ValueError(f'{path}: invalid sparse prior table')
    bank = np.zeros((1, size, 3), dtype=np.float32)
    bank[0, ix] = values
    return bank


def _features(keys, directory, folds, targets=None):
    families = _families(keys, len(folds))
    names = [f'{family.name}_{_STAT_NAMES[col]}' for family in families for col in family.columns]
    features = np.empty((len(folds), len(names)), dtype=np.float32)
    start = 0
    for family in families:
        path = directory / (family.name + '.npz')
        if targets is None:
            bank = _load_bank(path, family.bits)
        else:
            centered, relevant = targets
            bank = _fit_bank(family.left, family.right, folds, centered, relevant, family.bits)
            _save_bank(path, bank, family.minimum)
        stop = start + len(family.columns)
        _summarize(family.left, family.right, folds, bank, family.shrink, family.minimum,
                   family.columns, features[:, start:stop])
        del bank
        start = stop
    return names, features


def fit_priors(keys: _Keys, qids, labels, directory: Path) -> tuple[list[str], np.ndarray,
                                                                   np.ndarray, np.ndarray]:
    """Encode fit rows out of fold and write full-fit sparse priors into directory.

    keys contains four aligned integer matrices: nine categorical columns, title tokens,
    lead tokens and query tokens. Zero terminates a token list. Supply only fit candidates,
    in training order, with each query's candidates contiguous. All rows of a query get
    statistics from the same four other folds. The returned tuple contains feature names,
    67 float32 columns in input order, float64 exponential gains and float32 sample weights
    (inverse ideal DCG@10, normalized to mean one).
    """
    qids, labels = np.asarray(qids), np.asarray(labels)
    if qids.ndim != 1 or not len(qids) or labels.shape != qids.shape:
        raise ValueError('Expected a query ID and grade for every fit candidate')
    folds, centered, relevant, gains, weights = _group_targets(qids, labels)
    directory.mkdir(parents=True, exist_ok=True)
    names, features = _features(keys, directory, folds, (centered, relevant))
    return names, features, gains, weights


def apply_priors(keys: _Keys, directory: Path) -> tuple[list[str], np.ndarray]:
    """Encode candidates using the full-fit tables in directory; no grades are needed.

    Accepts the same four key matrices as fit_priors. Returns the same feature names
    and 67 float32 columns in the supplied row order.
    """
    slots = np.zeros(len(keys[0]), dtype=np.int8)
    return _features(keys, directory, slots)
