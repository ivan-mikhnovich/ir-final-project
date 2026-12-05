"""Read VK MARCO candidates and publish complete models and score files."""

import csv
import hashlib
import json
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def read_queries(path):
    """Read a two-column query file without interpreting its text."""
    with path.open(encoding='utf-8') as file:
        rows = (line.rstrip('\r\n').split('\t', 1) for line in file)
        queries = {int(qid): text for qid, text in rows}
    if not queries:
        raise ValueError(f'{path}: empty query file')
    return queries


def read_test(data_dir):
    """Keep candidate pairs in their original objects.csv order."""
    queries = read_queries(data_dir / 'vkmarco-doceval-queries.tsv')
    object_ids, query_ids, doc_ids = [], [], []
    with (data_dir / 'objects.csv').open(encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file):
            qid = int(row['QueryId'])
            if qid not in queries:
                raise ValueError(f'objects.csv: unknown QueryId {qid}')
            object_ids.append(int(row['ObjectId']))
            query_ids.append(qid)
            doc_ids.append(row['DocumentId'])
    if not object_ids or len(set(object_ids)) != len(object_ids):
        raise ValueError('objects.csv must contain nonempty, unique ObjectId values')
    _check_template(data_dir / 'sample_submission.csv', object_ids)
    return queries, np.asarray(object_ids, dtype=np.int64), query_ids, doc_ids


def train_rows(data_dir):
    """Group candidate rows by query, with tune queries before holdout queries."""
    judgments = defaultdict(list)
    with (data_dir / 'vkmarco-doctrain-qrels.tsv').open(encoding='utf-8') as file:
        for line in file:
            qid, _, doc_id, grade = line.split()
            judgments[int(qid)].append((doc_id, int(grade)))
    shuffled = np.random.default_rng(42).permutation(sorted(judgments))
    cut = int(0.8 * len(shuffled))
    if not cut:
        raise ValueError('Not enough labeled queries for the 80/20 training split')
    group_ids = np.concatenate((np.sort(shuffled[:cut]), np.sort(shuffled[cut:])))
    group_ptr = [0]
    pair_qids, doc_ids, labels = [], [], []
    for qid in group_ids:
        # Train qrels have no ObjectId; establish DocumentId order for score ties.
        for doc_id, grade in sorted(judgments[qid]):
            pair_qids.append(qid)
            doc_ids.append(doc_id)
            labels.append(grade)
        group_ptr.append(len(labels))
    return (group_ids, np.asarray(group_ptr, dtype=np.int64), cut, pair_qids, doc_ids,
            np.asarray(labels, dtype=np.int8))


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@contextmanager
def _atomic_text(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w+', encoding='utf-8', newline='', dir=path.parent,
                            prefix=f'.{path.name}.', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    with _atomic_text(path) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def _check_template(template, object_ids):
    if template is None or not template.exists():
        return
    with template.open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ['ObjectId', 'Score']:
            raise ValueError(f'{template}: expected ObjectId,Score')
        for row, identifier in zip(reader, object_ids, strict=True):
            if int(row[0]) != identifier:
                raise ValueError(f'{template}: expected ObjectId {identifier}, got {row[0]}')


def write_submission(path, object_ids, scores, *, template=None):
    """Publish one finite, round-tripped score per object, in input order."""
    scores = np.asarray(scores, dtype=np.float64)
    if not len(object_ids) or scores.shape != object_ids.shape or not np.isfinite(scores).all():
        raise ValueError('Expected one finite score per ObjectId')
    header = ['ObjectId', 'Score']
    _check_template(template, object_ids)
    with _atomic_text(path) as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(zip(object_ids, scores, strict=True))
        stream.seek(0)
        reader = csv.reader(stream)
        if next(reader, None) != header:
            raise ValueError('Submission header did not round-trip')
        for (saved_id, saved_score), identifier, score in zip(reader, object_ids, scores, strict=True):
            if int(saved_id) != identifier or float(saved_score) != score:
                raise ValueError(f'Submission did not round-trip at ObjectId={identifier}')
