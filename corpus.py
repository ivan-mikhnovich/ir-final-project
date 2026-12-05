"""Prepare corpus-wide BM25F statistics and sparse candidate features in two passes."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache, partial
from math import log1p
from multiprocessing import get_context
from multiprocessing.sharedctypes import RawArray
from pathlib import Path
import re
from string import ascii_lowercase
from unicodedata import normalize

import numpy as np
import Stemmer


@dataclass
class Channel:
    """Store one row per input pair and one flat entry per matched query term."""

    indptr: np.ndarray
    title_tf: np.ndarray
    body_tf: np.ndarray
    idf: np.ndarray
    title_ratio: np.ndarray
    body_ratio: np.ndarray
    idf_sum: np.ndarray


_WORD = re.compile(r'\w+')
_RUSSIAN = re.compile('[а-я]+')
_RUSSIAN_ALPHABET = ''.join(chr(i) for i in range(ord('а'), ord('я') + 1)) + 'ё'
_CHANNELS = ('exact', 'stem')
_snowball = Stemmer.Stemmer('russian')
_snowball.maxCacheSize = 0


@lru_cache(maxsize=100_000)
def _stem(word):
    word = word.replace('ё', 'е')
    return _snowball.stemWord(word) if _RUSSIAN.fullmatch(word) else word


def _tokens(text):
    """Share tokenization when NFC and accent removal leave word boundaries intact."""
    text = text.lower()
    raw = _WORD.findall(text)
    normalized = normalize('NFC', text).replace('\u0301', '').replace('\u0300', '')
    return raw, raw if normalized == text else _WORD.findall(normalized)


def _edits(word):
    """Yield every possible HW2 correction, without consulting a dictionary."""
    if not 4 <= len(word) <= 30:
        return
    if all(c in _RUSSIAN_ALPHABET for c in word):
        alphabet = _RUSSIAN_ALPHABET
    elif all(c in ascii_lowercase for c in word):
        alphabet = ascii_lowercase
    else:
        return
    for i in range(len(word) + 1):
        left, right = word[:i], word[i:]
        if right:
            yield left + right[1:]
            if len(right) > 1 and right[0] != right[1]:
                yield left + right[1] + right[0] + right[2:]
            for c in alphabet:
                if c != right[0]:
                    yield left + c + right[1:]
        for c in alphabet:
            yield left + c + right


def _correct(word, df):
    count = df[word]
    if count > 10:
        return word
    minimum = max(3, 5 * max(1, count))
    best, best_count = word, minimum - 1
    for candidate in _edits(word):
        freq = df[candidate]
        if freq >= minimum and (freq > best_count or (freq == best_count and candidate < best)):
            best, best_count = candidate, freq
    return best


def _shards(path, workers):
    """Split the file at line boundaries and cap the input size per worker result."""
    path = Path(path)
    size = path.stat().st_size
    step = min(128 << 20, max(1, (size + 4 * workers - 1) // (4 * workers)))
    boundaries = [0]
    with path.open('rb') as stream:
        for offset in range(step, size, step):
            if offset <= boundaries[-1]:
                continue
            stream.seek(offset - 1)
            stream.readline()
            boundaries.append(stream.tell())
    if boundaries[-1] < size:
        boundaries.append(size)
    return [(path, start, end) for start, end in zip(boundaries, boundaries[1:])]


def _lines(shard):
    path, start, end = shard
    with path.open('rb') as stream:
        stream.seek(start)
        for line in stream:
            yield line
            start += len(line)
            if start >= end:
                break


def _fields(line):
    fields = line.split(b'\t', 3)
    title = fields[2].decode() if len(fields) > 2 else ''
    body = fields[3].decode() if len(fields) > 3 else ''
    return _tokens(title), _tokens(body)


def _lengths(raw, normalized, raw2):
    if raw2:
        return len(raw), len(normalized), sum(len(word) > 1 for word in raw)
    return len(raw), len(normalized)


def _statistics(shard, raw_targets, stem_targets, raw2):
    raw_df, stem_df = Counter(), Counter()
    lengths = np.zeros((2 + raw2, 2), dtype=np.int64)
    count = 0
    for line in _lines(shard):
        (title, norm_title), (body, norm_body) = _fields(line)
        count += 1
        lengths[:, 0] += _lengths(title, norm_title, raw2)
        lengths[:, 1] += _lengths(body, norm_body, raw2)
        words = set(title)
        words.update(body)
        raw_df.update(raw_targets.intersection(words))
        if norm_title is not title or norm_body is not body:
            words = set(norm_title)
            words.update(norm_body)
        stem_df.update(stem_targets.intersection(map(_stem, words)))
    return count, lengths, raw_df, stem_df


def _install_scan(function, args):
    global _scan
    _scan = partial(function, **args)


def _scan_shard(shard):
    return _scan(shard)


def _parallel(shards, workers, function, **args):
    """Inherit read-only dictionaries via Linux fork and send only offsets to workers."""
    if workers == 1 or len(shards) <= 1:
        for shard in shards:
            yield function(shard, **args)
    else:
        with get_context('fork').Pool(min(workers, len(shards)), _install_scan, (function, args)) as pool:
            yield from pool.imap_unordered(_scan_shard, shards)


def _shared(typecode, dtype, size):
    return np.frombuffer(RawArray(typecode, int(size)), dtype=dtype)


@dataclass
class _Writer:
    """Reserve at most one slot per in-vocabulary query term for independent row writes."""

    terms: dict
    data: Channel
    matched: np.ndarray
    means: tuple

    @classmethod
    def allocate(cls, terms, pair_qids, means):
        n = len(pair_qids)
        ptr = np.empty(n + 1, dtype=np.int64)
        ptr[0] = 0
        ptr[1:] = np.fromiter((len(terms[q]) for q in pair_qids), dtype=np.int64, count=n)
        np.cumsum(ptr, out=ptr)
        slots = ptr[-1]
        totals = {q: sum(idf for _, idf in entries) for q, entries in terms.items()}
        data = Channel(ptr, _shared('i', np.int32, slots), _shared('i', np.int32, slots),
                       _shared('d', np.float64, slots), _shared('d', np.float64, n),
                       _shared('d', np.float64, n), np.fromiter((totals[q] for q in pair_qids),
                                                              dtype=np.float64, count=n))
        matched = _shared('i', np.int32, n)
        matched.fill(-1)
        return cls(terms, data, matched, means)

    def put(self, row, qid, title, body, title_length, body_length):
        d = self.data
        start = int(d.indptr[row])
        pos = start
        for word, idf in self.terms[qid]:
            t, b = title.get(word, 0), body.get(word, 0)
            if t or b:
                d.title_tf[pos], d.body_tf[pos], d.idf[pos] = t, b, idf
                pos += 1
        self.matched[row] = pos - start
        tmean, bmean = self.means
        d.title_ratio[row] = title_length / tmean if tmean else 0.0
        d.body_ratio[row] = body_length / bmean if bmean else 0.0

    def finish(self):
        d = self.data
        ptr = np.empty(len(self.matched) + 1, dtype=np.int64)
        ptr[0] = 0
        np.cumsum(self.matched, dtype=np.int64, out=ptr[1:])
        keep = d.idf != 0
        return Channel(ptr, d.title_tf[keep], d.body_tf[keep], d.idf[keep],
                       d.title_ratio, d.body_ratio, d.idf_sum)


def _counts(raw, normalized, wanted):
    exact = Counter(raw)
    stems = Counter()
    if wanted:
        forms = exact if normalized is raw else Counter(normalized)
        for word, freq in forms.items():
            stem = _stem(word)
            if stem in wanted:
                stems[stem] += freq
    return exact, stems


def _candidates(shard, rows_by_doc, pair_qids, writers):
    exact, stem = writers[:2]
    raw2 = writers[2] if len(writers) > 2 else None
    for line in _lines(shard):
        tab = line.find(b'\t')
        doc_id = line[:tab] if tab >= 0 else line.rstrip(b'\r\n')
        rows = rows_by_doc.get(doc_id)
        if rows is None:
            continue
        wanted = {w for row in rows for w, _ in stem.terms[pair_qids[row]]}
        (title, norm_title), (body, norm_body) = _fields(line)
        tl = _lengths(title, norm_title, raw2 is not None)
        bl = _lengths(body, norm_body, raw2 is not None)
        tc, ts = _counts(title, norm_title, wanted)
        bc, bs = _counts(body, norm_body, wanted)
        for row in rows:
            qid = pair_qids[row]
            exact.put(row, qid, tc, bc, tl[0], bl[0])
            stem.put(row, qid, ts, bs, tl[1], bl[1])
            if raw2 is not None:
                raw2.put(row, qid, tc, bc, tl[2], bl[2])


def prepare(corpus_path, queries, pair_qids, doc_ids, workers, *, raw2=False):
    """Return exact and stem channels; optionally add uncorrected multi-letter words."""
    if workers < 1:
        raise ValueError('workers must be positive')
    if len(pair_qids) != len(doc_ids):
        raise ValueError('pair_qids and doc_ids have different lengths')
    shards = _shards(corpus_path, workers)
    raw_queries, stem_queries = {}, {}
    for q in np.unique(pair_qids):
        raw, normalized = _tokens(queries[q])
        raw_queries[q], stem_queries[q] = set(raw), set(map(_stem, normalized))
    originals = set().union(*raw_queries.values())
    raw_targets = originals.copy()
    for word in originals:
        raw_targets.update(_edits(word))
    stem_targets = set().union(*stem_queries.values())

    count = 0
    lengths = np.zeros((2 + raw2, 2), dtype=np.int64)
    raw_df, stem_df = Counter(), Counter()
    for n, sums, raw_part, stem_part in _parallel(shards, workers, _statistics,
                                                  raw_targets=raw_targets, stem_targets=stem_targets,
                                                  raw2=raw2):
        count += n
        lengths += sums
        raw_df.update(raw_part)
        stem_df.update(stem_part)
    del raw_targets

    corrections = {w: _correct(w, raw_df) for w in originals}
    corrected_queries = {q: {corrections[w] for w in words} for q, words in raw_queries.items()}
    writers = []
    channels = [(corrected_queries, raw_df), (stem_queries, stem_df)]
    names = _CHANNELS
    if raw2:
        channels.append(({q: {w for w in words if len(w) > 1} for q, words in raw_queries.items()}, raw_df))
        names += ('raw2',)
    for i, (analyzed, df) in enumerate(channels):
        idfs = {w: log1p((count - df[w] + 0.5) / (df[w] + 0.5))
                for w in set().union(*analyzed.values()) if df[w]}
        terms = {q: [(w, idfs[w]) for w in sorted(words) if w in idfs] for q, words in analyzed.items()}
        means = tuple(lengths[i] / count) if count else (0.0, 0.0)
        writers.append(_Writer.allocate(terms, pair_qids, means))

    rows_by_doc = defaultdict(list)
    for i, doc in enumerate(doc_ids):
        rows_by_doc[doc.encode()].append(i)
    for _ in _parallel(shards, workers, _candidates, rows_by_doc=rows_by_doc,
                       pair_qids=pair_qids, writers=writers):
        pass
    missing = np.flatnonzero(writers[0].matched < 0)
    if missing.size:
        raise ValueError(f'Candidate document not found in corpus: {doc_ids[missing[0]]}')
    return {name: writer.finish() for name, writer in zip(names, writers, strict=True)}
