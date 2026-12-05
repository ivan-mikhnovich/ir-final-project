"""Label-independent lexical features for the CPU cascade, in model input order."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numba import njit

from corpus import _lines, _parallel, _shards, _shared, _stem, _tokens, prepare
from ranking import EXACT, STEM, score


_LEXICAL = ('magnum_words', 'magnum_stems')
_WEIGHTED = ('title_bm25', 'body_bm25', 'title_idf_coverage', 'body_idf_coverage', 'union_idf_coverage')
_FIELD = ('matched_terms', 'term_coverage', 'match_density', 'phrase', 'bigram_coverage', 'full_span_compactness')
_PASSAGE = ('best48_coverage', 'best48_saturation', 'lead48_coverage')
_STRUCTURE = ('query_tokens', 'title_tokens', 'body_tokens', 'url_bytes', 'url_path_depth', 'url_has_query')
_RELATIVE = ('raw2_title_bm25', 'raw2_body_bm25', 'stem_title_bm25',
             'stem_body_bm25', 'stem_body_best48_saturation')


@njit(cache=True)
def _weighted(indptr, title_tf, body_tf, idf, title_ratio, body_ratio, idf_sum, out):
    for i in range(len(out)):
        title_norm = 0.5 + 0.5 * title_ratio[i]
        body_norm = 0.25 + 0.75 * body_ratio[i]
        title_offset = 1.2 * title_norm
        body_offset = 1.2 * body_norm
        scale = 2.2
        ts = bs = tc = bc = union = 0.0
        for j in range(indptr[i], indptr[i + 1]):
            t, b, w = title_tf[j], body_tf[j], idf[j]
            if t:
                ts += w * scale * t / (t + title_offset)
                tc += w
            if b:
                bs += w * scale * b / (b + body_offset)
                bc += w
            union += w
        if idf_sum[i]:
            for k, value in enumerate((ts, bs, tc, bc, union)):
                out[i, k] = value / (scale * idf_sum[i])
        else:
            out[i, :] = 0.0


@dataclass
class _Query:
    """Keep the ordered sequence (including repeats) and its distinct term codes."""

    words: dict
    sequence: np.ndarray
    distinct: np.ndarray

    @classmethod
    def encode(cls, tokens, vocabulary):
        words = {w: vocabulary.setdefault(w, len(vocabulary)) for w in tokens}
        seq = np.asarray([words[w] for w in tokens], dtype=np.int32)
        return cls(words, seq, np.unique(seq))


def _hits(tokens, wanted):
    """Keep positions only for terms wanted by a candidate query of this document."""
    hits = [(i, code) for i, w in enumerate(tokens) if (code := wanted.get(w)) is not None]
    return np.asarray(hits, dtype=np.int32).reshape(-1, 2)


@njit(cache=True)
def _position_field(events, seq, distinct, field_length, body, out):
    """Compute ordered matches and local concentration on the sparse hit stream."""
    out[:] = 0.0
    if len(events) == 0 or len(seq) == 0:
        return
    n = len(distinct)
    last = np.full(n, -1, dtype=np.int32)
    bigrams = np.zeros(len(seq) - 1, dtype=np.uint8)
    # Other queries of this document may have contributed unrelated events.
    slots = np.searchsorted(distinct, events[:, 1])
    seen = hits = 0
    min_span = field_length + 1
    phrase = False
    left = window_seen = best_seen = lead_seen = 0
    counts = np.zeros(n, dtype=np.int32)
    saturation = best_saturation = 0.0
    for i in range(len(events)):
        pos, term = events[i]
        slot = slots[i]
        if slot == n or distinct[slot] != term:
            continue
        hits += 1
        if last[slot] == -1:
            seen += 1
        last[slot] = pos
        if seen == n:
            min_span = min(min_span, pos - last.min() + 1)
        # Equal boundary distance implies consecutive positions throughout the slice.
        end = i + len(seq) - 1
        if (not phrase and term == seq[0] and end < len(events)
                and events[end, 0] - pos == len(seq) - 1):
            phrase = True
            for j in range(1, len(seq)):
                if events[i + j, 1] != seq[j]:
                    phrase = False
                    break
        if i > 0 and events[i - 1, 0] == pos - 1:
            previous = events[i - 1, 1]
            for j in range(len(bigrams)):
                if previous == seq[j] and term == seq[j + 1]:
                    bigrams[j] = 1
        if body:
            # Adding or removing a hit changes tf/(tf+1) by a single reciprocal product.
            while pos - events[left, 0] >= 48:
                old = slots[left]
                if old < n and distinct[old] == events[left, 1]:
                    f = counts[old]
                    saturation -= 1.0 / (float(f) * (f + 1))
                    counts[old] -= 1
                    window_seen -= int(f == 1)
                left += 1
            f = counts[slot]
            saturation += 1.0 / (float(f + 1) * (f + 2))
            counts[slot] += 1
            window_seen += int(f == 0)
            best_saturation = max(best_saturation, saturation)
            best_seen = max(best_seen, window_seen)
            if pos < 48:
                lead_seen = window_seen
    out[0] = seen
    out[1] = seen / n
    out[2] = hits / field_length if field_length else 0.0
    out[3] = int(phrase)
    out[4] = bigrams.sum() / len(bigrams) if len(bigrams) else 0.0
    out[5] = n / min_span if seen == n else 0.0
    if body:
        out[6] = best_seen / n
        out[7] = best_saturation / n
        out[8] = lead_seen / n


def _url_shape(url):
    """Count bytes and nonempty path segments; never retain a host or path string."""
    before_fragment = url.partition(b'#')[0]
    address, query, _ = before_fragment.partition(b'?')
    _, scheme, rest = address.partition(b'://')
    if scheme or address.startswith(b'//'):
        path = (rest if scheme else address[2:]).partition(b'/')[2]
    else:
        path = address
    return len(url), sum(bool(part) for part in path.split(b'/')), bool(query)


def _positional(shard, rows_by_doc, pair_qids, plans, out):
    field_width = len(_FIELD)
    channel_width = 2 * field_width + len(_PASSAGE)
    for line in _lines(shard):
        tab = line.find(b'\t')
        doc = line[:tab] if tab >= 0 else line.rstrip(b'\r\n')
        rows = rows_by_doc.get(doc)
        if rows is None:
            continue
        fields = line.rstrip(b'\r\n').split(b'\t', 3)
        url = _url_shape(fields[1] if len(fields) > 1 else b'')
        title, norm_title = _tokens(fields[2].decode() if len(fields) > 2 else '')
        body, norm_body = _tokens(fields[3].decode() if len(fields) > 3 else '')
        for channel in range(2):
            queries = [plans[pair_qids[row]][channel] for row in rows]
            if len(queries) == 1:
                wanted = queries[0].words
            else:
                wanted = {}
                for q in queries:
                    wanted.update(q.words)
            if channel == 0:
                te, be = _hits(title, wanted), _hits(body, wanted)
                tl, bl = len(title), len(body)
            else:
                te, be = _hits(map(_stem, norm_title), wanted), _hits(map(_stem, norm_body), wanted)
                tl, bl = len(norm_title), len(norm_body)
            start = channel * channel_width
            for row, q in zip(rows, queries):
                _position_field(te, q.sequence, q.distinct, tl, False, out[row, start:start + field_width])
                _position_field(be, q.sequence, q.distinct, bl, True,
                                out[row, start + field_width:start + channel_width])
                if channel == 0:
                    out[row, 2 * channel_width:] = (len(q.sequence), tl, bl, *url)


@njit(cache=True)
def _midranks(X, source, dest, ptr):
    """Use midrank percentiles in [0, 1]; tied or singleton groups center at 0.5."""
    for group in range(len(ptr) - 1):
        start, stop = ptr[group], ptr[group + 1]
        scores = X[start:stop, source]
        ix = np.argsort(scores)
        left = 0
        while left < len(ix):
            right = left + 1
            while right < len(ix) and scores[ix[right]] == scores[ix[left]]:
                right += 1
            pct = (left + right - 1) / (2 * (len(ix) - 1)) if len(ix) > 1 else 0.5
            for i in range(left, right):
                X[start + ix[i], dest] = pct
            left = right


def lexical_features(corpus_path, queries, qids, doc_ids, workers):
    """Return names and aligned float32 features for rows grouped by query.

    Field term counts/coverage use distinct terms; density uses all occurrences per
    analyzed field token. Phrase means an exact contiguous sequence including repeats.
    Bigram coverage counts matched adjacent query slots; compactness is distinct terms
    divided by the tightest full-cover span, or zero if coverage is incomplete.
    The best sliding 48-token body window measures both coverage and the sum of
    tf/(tf+1) per unique query term, normalized by the number of unique query terms.
    Lead coverage uses the first 48 body tokens. Query percentiles use float32 scores.
    """
    pair_qids = np.asarray(qids, dtype=np.int64)
    channels = prepare(corpus_path, queries, pair_qids, doc_ids, workers, raw2=True)
    names = list(_LEXICAL)
    names.extend(f'{ch}_{feature}' for ch in ('raw2', 'stem') for feature in _WEIGHTED)
    pos_start = len(names)
    for ch in ('surface', 'stem'):
        names.extend(f'{ch}_{field}_{feature}' for field in ('title', 'body') for feature in _FIELD)
        names.extend(f'{ch}_body_{feature}' for feature in _PASSAGE)
    names.extend(_STRUCTURE)
    pos_end = len(names)
    names.extend(f'{feature}_qpct' for feature in _RELATIVE)
    X = _shared('f', np.float32, len(doc_ids) * len(names)).reshape(len(doc_ids), len(names))
    X[:, 0] = score(channels['exact'], EXACT)
    X[:, 1] = score(channels['stem'], STEM)
    for i, name in enumerate(('raw2', 'stem')):
        channel = channels[name]
        col = len(_LEXICAL) + i * len(_WEIGHTED)
        _weighted(channel.indptr, channel.title_tf, channel.body_tf, channel.idf, channel.title_ratio,
                  channel.body_ratio, channel.idf_sum, X[:, col:col + len(_WEIGHTED)])
    del channels, channel

    plans = {}
    raw_vocab, stem_vocab = {}, {}
    for qid in np.unique(pair_qids):
        raw, normalized = _tokens(queries[qid])
        plans[qid] = (_Query.encode(raw, raw_vocab), _Query.encode(list(map(_stem, normalized)), stem_vocab))
    del raw_vocab, stem_vocab
    rows_by_doc = defaultdict(list)
    for row, doc in enumerate(doc_ids):
        rows_by_doc[doc.encode()].append(row)
    for _ in _parallel(_shards(corpus_path, workers), workers, _positional, rows_by_doc=rows_by_doc,
                       pair_qids=pair_qids, plans=plans, out=X[:, pos_start:pos_end]):
        pass
    ptr = np.r_[0, np.flatnonzero(pair_qids[1:] != pair_qids[:-1]) + 1, len(pair_qids)]
    for i, feature in enumerate(_RELATIVE):
        _midranks(X, names.index(feature), pos_end + i, ptr)
    return names, X
