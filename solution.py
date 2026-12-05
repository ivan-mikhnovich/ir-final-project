#!/usr/bin/env python3
"""Train a VK MARCO ranker or score test candidates in objects.csv order."""

import argparse
import json
from pathlib import Path

import numpy as np

import data_io


def _magnum_scores(data_dir, queries, qids, docs, workers):
    from corpus import prepare
    from ranking import EXACT, STEM, score

    channels = prepare(data_dir / 'vkmarco-docs.tsv', queries,
                       np.asarray(qids, dtype=np.int64), docs, workers)
    return score(channels['exact'], EXACT), score(channels['stem'], STEM)


def train_magnum(data_dir, model_file, workers):
    """Select the exact/stem mixture on the original 80% split of queries."""
    from ranking import fit_mix

    queries = data_io.read_queries(data_dir / 'vkmarco-doctrain-queries.tsv')
    groups, ptr, cut, qids, docs, labels = data_io.train_rows(data_dir)
    unknown = set(groups).difference(queries)
    if unknown:
        raise ValueError(f'Training judgments name unknown QueryId {min(unknown)}')
    stop = ptr[cut]
    exact, stem = _magnum_scores(data_dir, queries, qids[:stop], docs[:stop], workers)
    weight, metric = fit_mix(exact, stem, labels[:stop], ptr[:cut + 1])
    data_io.write_json(model_file, {'tuned_stem_weight': weight})
    print(f'{model_file}: stem weight {weight:g}, tune nDCG@10 {metric:.6f} on {cut:,} queries.')


def predict_magnum(data_dir, model_file, submission_file, workers):
    """Mix normalized BM25F scores for corrected words and Russian stems."""
    with model_file.open(encoding='utf-8') as stream:
        model = json.load(stream)
    weight = model.get('tuned_stem_weight') if isinstance(model, dict) else None
    if type(weight) not in (int, float) or not 0 <= weight <= 1:
        raise ValueError(f'{model_file}: expected numeric tuned_stem_weight between 0 and 1')
    queries, objects, qids, docs = data_io.read_test(data_dir)
    exact, stem = _magnum_scores(data_dir, queries, qids, docs, workers)
    scores = (1.0 - weight) * exact + weight * stem
    data_io.write_submission(submission_file, objects, scores,
                             template=data_dir / 'sample_submission.csv')
    print(f'{submission_file}: {len(scores):,} candidates.')


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--method', choices=('magnum', 'boost', 'qwen'), required=True)
    parser.add_argument('--model_file', type=Path, required=True,
                        help='Magnum JSON file, CatBoost weights directory or Qwen adapter directory.')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train', action='store_true', help='Train and save the model.')
    mode.add_argument('--submission_file', type=Path, help='Score test objects and write this CSV.')
    parser.add_argument('--workers', type=_positive, default=8, help='CPU workers for Magnum or boost (default: 8).')
    parser.add_argument('--device', default='cuda:0', help='Qwen CUDA device (default: cuda:0).')
    parser.add_argument('--train_steps', type=_positive,
                        help='Qwen training updates (default: 1000, the submitted checkpoint).')
    parser.add_argument('data_dir', type=Path, help='Directory with unpacked competition files.')
    args = parser.parse_args()
    if args.train_steps is not None and not (args.train and args.method == 'qwen'):
        parser.error('--train_steps is only valid with --method=qwen --train')
    if not args.data_dir.is_dir():
        parser.error(f'not a data directory: {args.data_dir}')
    model = args.model_file
    if not args.train or model.exists():
        valid = model.is_file() if args.method == 'magnum' else model.is_dir()
        if not valid:
            parser.error(f'invalid {args.method} --model_file: {model}')
    if args.submission_file is not None and (
            args.submission_file.is_dir() or args.submission_file.resolve() == model.resolve()):
        parser.error('--submission_file must name an output file distinct from --model_file')
    if args.method == 'magnum':
        if args.train:
            train_magnum(args.data_dir, model, args.workers)
        else:
            predict_magnum(args.data_dir, model, args.submission_file, args.workers)
    elif args.method == 'boost':
        from boost import predict, train
        if args.train:
            train(args.data_dir, model, args.workers)
        else:
            predict(args.data_dir, model, args.submission_file, args.workers)
    elif args.train:
        from qwen_pairwise import train
        train(args.data_dir, model, device=args.device, train_steps=args.train_steps or 1000)
    else:
        from qwen_inference import predict
        predict(args.data_dir, model, args.submission_file, device=args.device)


if __name__ == '__main__':
    main()
