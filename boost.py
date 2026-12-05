"""Train and score the CPU-only VK MARCO ranker without neural models or cached features."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from catboost import CatBoostRegressor, Pool

from boost_lexical import lexical_features
from boost_priors import apply_priors, fit_priors
from boost_signals import feedback_features, raw_features
from data_io import file_hash, read_queries, read_test, train_rows, write_json, write_submission


_TREE = 'gain_rmse.cbm'
_FORMAT = 'vkmarco-catboost-gain-v1'


def _fit_queries(groups, cut):
    """Reconstruct the submitted split; both calibration reserves stay out of every fit."""
    shuffled = np.random.default_rng(43).permutation(groups[:cut])
    pool = np.sort(shuffled[:int(0.8 * cut)])
    if len(pool) <= 128 + 512:
        raise ValueError('Too few training queries for the 128- and 512-query reserves')
    calibration = np.random.default_rng(2026).choice(pool, 128, replace=False)
    remaining = np.setdiff1d(pool, calibration, assume_unique=True)
    extra = np.random.default_rng(2603).choice(remaining, 512, replace=False)
    return np.setdiff1d(remaining, extra, assume_unique=True)


def _text_blocks(corpus, queries, qids, docs, workers):
    lex_names, lexical = lexical_features(corpus, queries, qids, docs, workers)
    raw_names, raw, keys = raw_features(corpus, queries, qids, docs, workers)
    peer_names, peer = feedback_features(qids, lexical[:, lex_names.index('magnum_stems')], keys)
    return lex_names + raw_names + peer_names, (lexical, raw, peer), keys


def _matrix(blocks, prior):
    """Give CatBoost a single column-contiguous float32 matrix without an intermediate transpose."""
    width = sum(block.shape[1] for block in blocks) + prior.shape[1]
    result = np.empty((len(prior), width), dtype=np.float32, order='F')
    np.concatenate((*blocks, prior), axis=1, out=result)
    return result


def _hashes(directory):
    paths = (directory / _TREE, *sorted((directory / 'priors').glob('*.npz')))
    return {str(path.relative_to(directory)): file_hash(path) for path in paths}


def _load(model_dir):
    manifest = json.loads((model_dir / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('format') != _FORMAT or manifest.get('sha256') != _hashes(model_dir):
        raise ValueError(f'{model_dir}: incompatible CPU ranker or incorrect model file checksum')
    return CatBoostRegressor().load_model(str(model_dir / _TREE))


def train(data_dir, model_dir, workers):
    """Learn the tree and its out-of-fold relevance statistics using only training files."""
    if model_dir.exists() and (not model_dir.is_dir() or any(model_dir.iterdir())):
        raise ValueError(f'Choose a new or empty model directory: {model_dir}')
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    groups, _, cut, all_qids, all_docs, all_labels = train_rows(data_dir)
    queries = read_queries(data_dir / 'vkmarco-doctrain-queries.tsv')
    missing = set(groups).difference(queries)
    if missing:
        raise ValueError(f'Unknown training QueryId {min(missing)}')
    selected = _fit_queries(groups, cut)
    all_qids = np.asarray(all_qids, dtype=np.int64)
    rows = np.flatnonzero(np.isin(all_qids, selected))
    qids, labels = all_qids[rows], all_labels[rows]
    docs = [all_docs[i] for i in rows]
    del all_qids, all_labels, all_docs
    names, blocks, keys = _text_blocks(data_dir / 'vkmarco-docs.tsv', queries, qids, docs, workers)
    with TemporaryDirectory(prefix='.boost-', dir=model_dir.parent) as temporary:
        stage = Path(temporary) / 'model'
        priors = stage / 'priors'
        priors.mkdir(parents=True)
        prior_names, prior, gains, weights = fit_priors(keys, qids, labels, priors)
        matrix = _matrix(blocks, prior)
        del blocks, keys, prior
        model = CatBoostRegressor(iterations=420, depth=8, learning_rate=0.07, loss_function='RMSE',
                                  border_count=64, random_seed=1623, thread_count=workers,
                                  task_type='CPU', allow_writing_files=False, verbose=False)
        model.fit(Pool(matrix, gains, weight=weights, feature_names=names + prior_names,
                       thread_count=workers))
        model.save_model(str(stage / _TREE))
        write_json(stage / 'manifest.json', {'format': _FORMAT, 'fit_queries': len(selected),
                                             'fit_rows': len(rows), 'sha256': _hashes(stage)})
        os.replace(stage, model_dir)
    print(f'{model_dir}: fitted {model.tree_count_} trees on {len(selected):,} queries, {len(rows):,} pairs.')


def predict(data_dir, model_dir, submission_file, workers):
    """Score complete query groups, then restore the original objects.csv order."""
    if submission_file.resolve().is_relative_to(model_dir.resolve()):
        raise ValueError('Use a submission path outside the model directory')
    model = _load(model_dir)
    queries, objects, query_ids, docs = read_test(data_dir)
    qids = np.asarray(query_ids, dtype=np.int64)
    order = None
    if (qids[1:] < qids[:-1]).any():
        order = np.argsort(qids, kind='stable')
        qids, docs = qids[order], [docs[i] for i in order]
    names, blocks, keys = _text_blocks(data_dir / 'vkmarco-docs.tsv', queries, qids, docs, workers)
    prior_names, prior = apply_priors(keys, model_dir / 'priors')
    if names + prior_names != model.feature_names_:
        raise ValueError('Feature names or order differ from the saved CatBoost model')
    matrix = _matrix(blocks, prior)
    del blocks, keys, prior
    scores = model.predict(matrix, thread_count=workers)
    if order is not None:
        restored = np.empty_like(scores)
        restored[order] = scores
        scores = restored
    write_submission(submission_file, objects, scores, template=data_dir / 'sample_submission.csv')
    print(f'{submission_file}: {len(scores):,} CPU scores.')
