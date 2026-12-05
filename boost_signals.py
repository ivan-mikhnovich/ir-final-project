"""Extract title, body and URL signals and query-local pseudo-relevance feedback."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import re
from urllib.parse import unquote
from zlib import crc32

import numpy as np
from numba import njit
from rapidfuzz import fuzz

from corpus import _lines, _parallel, _shards, _shared, _stem


_RAW_NAMES = (
    'host_depth', 'host_len', 'path_tokens', 'title_len', 'title_unique_frac',
    'title_cap_frac', 'title_digit_frac', 'title_spans', 'title_punct_frac',
    'body_sample_cap_frac', 'body_sample_digit_frac', 'body_sample_punct_frac',
    'body_sample_unique_frac', 'title_compact', 'title_sort', 'title_partial',
    'title_token_set', 'title_stem_ratio', 'title_stem_partial', 'url_partial',
    'url_translit_partial', 'host_translit_partial', 'url_query_cov', 'title_jaccard',
    'lead_cov', 'mid_cov', 'tail_cov', 'body_cov', 'lead_partial', 'tail_partial',
    'query_len_chars', 'query_intent', 'url_numeric_frac', 'url_percent_encoded',
    'host_query_exact', 'title_starts_query', 'title_matches_host', 'query_pos_in_title',
    'query_content_word_max_ratio', 'query_content_word_mean_ratio',
)
_TITLE_KEYS, _LEAD_KEYS, _QUERY_KEYS = 18, 24, 6
_WORD = re.compile(r'[^\W_]+')
_STOP = set((
    'на в и из не для с о а как что у к от по за без из для или это ли со во он она мы вы '
    'какой где кто когда почему зачем сколько какие какая какой каких которого при скачать '
    'бесплатно онлайн купить цена официальный сайт ru com the of to for in is on and a'
).split())
_INTENTS = tuple(set(map(_stem, terms.split())) for terms in (
    'скачать слушать mp3 песня фильм смотреть сериал музыка видео трек текст песни',
    'купить цена заказать магазин оптом продажа доставка',
    'рецепт приготовить салат торт суп блюдо',
    'симптом лечение лечить болезнь врач таблетки лекарство препарат инструкция',
    'отзыв отзывы сравнение обзор лучший лучшие',
    'скачать драйвер прошивка windows андроид android',
    'фото картинки рисунок фотообои',
    'адрес телефон расписание сайт официальный',
    'своими руками сделать самостоятельно',
    'игра играть прохождение майнкрафт',
    'решение ответ ответы задача учебник егэ огэ',
    'закон кодекс статья договор правила приказ',
    'что почему кто как сколько когда какой можно чем',
))
_TRANSLIT = str.maketrans(dict(zip(
    'абвгдеёжзийклмнопрстуфхцчшщъыьэюя',
    'a b v g d e e zh z i y k l m n o p r s t u f kh ts ch sh sch _ y _ e yu ya'.split(),
    strict=True,
)))


def _words(text):
    # Unlike the BM25 tokenizer, these features split on underscores.
    return _WORD.findall(text.lower().replace('ё', 'е'))


@lru_cache(maxsize=150_000)
def _code(word):
    return (crc32(word.encode()) & 0x7fffffff) or 1


def _content_keys(stems, limit):
    """Keep the first distinct nonzero hashes, in field order."""
    keys = {}
    for stem in stems:
        if len(stem) >= 3 and stem not in _STOP and stem.isalpha():
            keys[_code(stem)] = None
            if len(keys) == limit:
                break
    return list(keys)


@dataclass(slots=True)
class _Query:
    text: str
    stemmed: str
    terms: set
    translit: str
    intent: int
    keys: list

    @classmethod
    def parse(cls, text):
        words = _words(text)
        text = ' '.join(words)
        stems = list(map(_stem, words))
        terms = set(stems)
        intent = next((i for i, tag in enumerate(_INTENTS, 1) if terms & tag), 0)
        return cls(text, ' '.join(stems), terms, text.translate(_TRANSLIT), intent,
                   _content_keys(stems, _QUERY_KEYS))


@dataclass(slots=True)
class _URL:
    text: str
    stems: set
    host: str
    host_label: str
    depth: int
    site: str
    tld: str
    section: str
    extension: str
    digit_fraction: float
    percent_encoded: bool

    @classmethod
    def parse(cls, raw):
        url = raw.decode().lower()
        head = url.split('://')[-1].split('?', 1)[0].split('#', 1)[0]
        host, _, path = head.partition('/')
        host = host.removeprefix('www.')
        labels = host.split('.')
        section = path.split('/', 1)[0]
        extension = path.rsplit('.', 1)[-1]
        words = _words(unquote(head))
        return cls(' '.join(words), set(map(_stem, words)), host, labels[0], len(labels),
                   '.'.join(labels[-2:]), labels[-1],
                   section if section.isalpha() and len(section) < 25 else '',
                   extension if extension.isalpha() and len(extension) <= 6 else '',
                   sum(c.isdigit() for c in url) / max(1, len(url)), '%' in url)

    def category_keys(self, intent):
        return [_code(key) for key in (
            self.host, self.site, self.tld, f'{self.host}:{intent}', f'{self.site}:{intent}',
            self.section, f'{self.site}:{self.section}', str(intent), self.extension,
        )]


def _punctuation_count(text):
    return sum(not c.isalnum() and not c.isspace() for c in text)


def _document_rows(rows, plans, qids, url_bytes, title_bytes, body, features, keys):
    categories, titles, leads, qwords = keys
    url = _URL.parse(url_bytes)
    title = title_bytes.decode()
    title_words = _words(title)
    title_stems = list(map(_stem, title_words))
    title_terms = set(title_stems)
    title_text = ' '.join(title_words)
    title_stemmed = ' '.join(title_stems)
    title_keys = _content_keys(title_stems, _TITLE_KEYS)

    # Slice bytes before decoding; ignore code points cut by a sample boundary.
    middle = len(body) // 2
    lead = body[:1600].decode('utf8', 'ignore')
    mid = body[max(0, middle - 800):middle + 800].decode('utf8', 'ignore')
    tail = body[-1600:].decode('utf8', 'ignore')
    sample = lead + mid + tail
    lead_stems, mid_stems, tail_stems = (list(map(_stem, _words(part))) for part in (lead, mid, tail))
    lead_keys = _content_keys(lead_stems, _LEAD_KEYS)
    lead_terms, mid_terms, tail_terms = set(lead_stems), set(mid_stems), set(tail_stems)
    body_terms = lead_terms | mid_terms | tail_terms
    sample_tokens = len(lead_stems) + len(mid_stems) + len(tail_stems)
    lead_text, tail_text = lead[:250].lower(), tail[-250:].lower()

    title_size, sample_size = max(1, len(title)), max(1, len(sample))
    document_features = (
        url.depth, len(url.host), len(url.stems), title_size,
        len(title_terms) / max(1, len(title_words)),
        sum(c.isupper() for c in title) / title_size,
        sum(c.isdigit() for c in title) / title_size,
        1 + sum(title.count(mark) for mark in '|—–:'), _punctuation_count(title) / title_size,
        sum(c.isupper() for c in sample) / sample_size,
        sum(c.isdigit() for c in sample) / sample_size, _punctuation_count(sample) / sample_size,
        len(body_terms) / max(1, sample_tokens),
    )
    for row in rows:
        q = plans[qids[row]]
        denominator = max(1, len(q.terms))
        ratios = [max((fuzz.ratio(word, term) for term in title_terms), default=0)
                  for word in q.terms if word not in _STOP]
        position = title_stemmed.find(q.stemmed)
        features[row] = (
            *document_features, fuzz.ratio(q.text, title_text),
            fuzz.token_sort_ratio(q.text, title_text), fuzz.partial_ratio(q.text, title_text),
            fuzz.token_set_ratio(q.text, title_text), fuzz.ratio(q.stemmed, title_stemmed),
            fuzz.partial_ratio(q.stemmed, title_stemmed), fuzz.partial_ratio(q.text, url.text),
            fuzz.partial_ratio(q.translit, url.text), fuzz.partial_ratio(q.translit, url.host),
            len(q.terms & url.stems) / denominator,
            len(q.terms & title_terms) / max(1, len(q.terms | title_terms)),
            len(q.terms & lead_terms) / denominator, len(q.terms & mid_terms) / denominator,
            len(q.terms & tail_terms) / denominator, len(q.terms & body_terms) / denominator,
            fuzz.partial_ratio(q.text, lead_text), fuzz.partial_ratio(q.text, tail_text),
            len(q.text), q.intent, url.digit_fraction, url.percent_encoded,
            q.translit.replace(' ', '') in url.host, title_text.startswith(q.text),
            url.host_label in title_text, position / max(1, len(title_stemmed)) if position >= 0 else 2,
            max(ratios, default=0), sum(ratios) / max(1, len(ratios)),
        )
        categories[row] = url.category_keys(q.intent)
        titles[row, :len(title_keys)] = title_keys
        leads[row, :len(lead_keys)] = lead_keys
        qwords[row, :len(q.keys)] = q.keys


def _scan(shard, rows_by_doc, qids, plans, features, keys):
    for line in _lines(shard):
        tab = line.find(b'\t')
        doc = line[:tab] if tab >= 0 else line.rstrip(b'\r\n')
        rows = rows_by_doc.get(doc)
        if rows is not None:
            fields = line.rstrip(b'\r\n').split(b'\t', 3)
            fields.extend([b''] * (4 - len(fields)))
            _document_rows(rows, plans, qids, fields[1], fields[2], fields[3], features, keys)


def raw_features(corpus_path, queries, qids, doc_ids, workers):
    """Return numeric columns and aligned categorical, title, lead and query hash matrices."""
    if workers < 1:
        raise ValueError('workers must be positive')
    n = len(qids)
    if n != len(doc_ids):
        raise ValueError('qids and doc_ids have different lengths')
    plans = {qid: _Query.parse(queries[qid]) for qid in set(qids)}
    rows_by_doc = defaultdict(list)
    for row, doc in enumerate(doc_ids):
        rows_by_doc[doc.encode()].append(row)

    features = _shared('f', np.float32, n * len(_RAW_NAMES)).reshape(n, len(_RAW_NAMES))
    features.fill(np.nan)
    keys = tuple(_shared('i', np.int32, n * width).reshape(n, width)
                 for width in (9, _TITLE_KEYS, _LEAD_KEYS, _QUERY_KEYS))
    for _ in _parallel(_shards(corpus_path, workers), workers, _scan, rows_by_doc=rows_by_doc,
                       qids=qids, plans=plans, features=features, keys=keys):
        pass
    for start in range(0, n, 8192):
        block = slice(start, start + 8192)
        missing = ~np.isfinite(features[block]).all(axis=1) | (keys[0][block] == 0).any(axis=1)
        if missing.any():
            raise ValueError(f'Missing or incomplete corpus document: {doc_ids[start + missing.argmax()]}')
    return list(_RAW_NAMES), features, keys


@njit
def _title_contains(title, token):
    for key in title:
        if key == 0:
            break
        if key == token:
            return True
    return False


@njit
def _feedback(bounds, scores, titles, leads):
    mask = (1 << 17) - 1
    all_counts = np.zeros(mask + 1, np.int32)
    top_counts = np.zeros(mask + 1, np.int32)
    result = np.zeros((len(titles), 8), np.float32)
    for group in range(len(bounds) - 1):
        start, stop = bounds[group], bounds[group + 1]
        size = stop - start
        # Include every candidate tied with the fifth score, not just five rows.
        threshold = np.sort(scores[start:stop])[max(0, size - 5)]
        top_size = 0
        for row in range(start, stop):
            top = int(scores[row] >= threshold)
            top_size += top
            for token in titles[row]:
                if token == 0:
                    break
                bucket = token & mask
                all_counts[bucket] += 1
                top_counts[bucket] += top

        for row in range(start, stop):
            top = int(scores[row] >= threshold)
            for bank in range(2):
                tokens = titles[row] if bank == 0 else leads[row]
                total = peak = top_total = top_peak = 0.0
                count = 0
                for token in tokens:
                    if token == 0:
                        break
                    # Count by bucket, but exclude self by the full title token key.
                    own = int(bank == 0 or _title_contains(titles[row], token))
                    bucket = token & mask
                    freq = (all_counts[bucket] - own) / max(1, size - 1)
                    top_freq = (top_counts[bucket] - top * own) / max(1, top_size - top)
                    total += freq
                    peak = max(peak, freq)
                    top_total += top_freq
                    top_peak = max(top_peak, top_freq)
                    count += 1
                offset = 4 * bank
                result[row, offset] = total / max(1, count)
                result[row, offset + 1] = peak
                result[row, offset + 2] = top_total / max(1, count)
                result[row, offset + 3] = top_peak

        # Only buckets touched by the current query need clearing.
        for row in range(start, stop):
            for token in titles[row]:
                if token == 0:
                    break
                bucket = token & mask
                all_counts[bucket] = 0
                top_counts[bucket] = 0
    return result


def feedback_features(qids, stem_scores, keys):
    """Measure leave-one-out title-token frequencies among candidates for the same query."""
    qids = np.asarray(qids)
    _, titles, leads, _ = keys
    names = [f'feedback_{bank}_{stat}' for bank in ('title', 'lead')
             for stat in ('avg', 'max', 'top_avg', 'top_max')]
    if not len(qids):
        return names, np.empty((0, len(names)), dtype=np.float32)
    bounds = np.r_[0, 1 + np.flatnonzero(qids[1:] != qids[:-1]), len(qids)]
    return names, _feedback(bounds, stem_scores, titles, leads)
