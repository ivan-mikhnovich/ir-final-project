"""Score test candidates with the unmerged Qwen3 reranker LoRA."""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from data_io import file_hash, read_test, write_submission
from qwen_pairwise import MAX_LENGTH, MODEL_NAME, MODEL_REVISION, base_snapshot, prepare_tokens

TOKEN_BUDGET = 8192
MAX_BATCH = 8


def load_ranker(model_path, adapter_path, target_device):
    """Load the pinned BF16 base weights and install the unmerged adapter."""
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation='sdpa',
        local_files_only=True,
    ).to(target_device)
    model.config.use_cache = False
    model = PeftModel.from_pretrained(
        model, adapter_path, is_trainable=False, local_files_only=True,
        torch_device=str(target_device), strict_adapter_check='error',
    )
    return model.requires_grad_(False).eval()


@torch.inference_mode()
def score_rows(model, ids, rows, lengths, yes_id, no_id, target_device) -> np.ndarray:
    """Score one batch; lengths[i] counts the real tokens in ids[rows[i]]."""
    rows = np.asarray(rows)
    lengths = np.asarray(lengths)
    if rows.ndim != 1 or lengths.shape != rows.shape:
        raise ValueError('Expected one length per requested row')
    if not len(rows):
        return np.empty(0, dtype=np.float32)
    if (rows.dtype.kind not in 'iu' or np.any(rows < 0) or np.any(rows >= ids.shape[0])):
        raise ValueError('Requested rows are not valid cache indices')
    if lengths.dtype.kind not in 'iu' or lengths.min() < 1 or lengths.max() > ids.shape[1]:
        raise ValueError('Prompt length outside the token cache width')

    # Real tokens start at position zero; no causal prefix can see its right padding.
    packed = np.empty((len(rows), int(lengths.max())), dtype=np.int32)
    for dst, row, length in zip(packed, rows, lengths, strict=True):
        n = int(length)
        dst[:n] = ids[row, -n:]
        dst[n:] = 0
    input_ids = torch.from_numpy(packed).to(target_device)

    # Plain LoRA is already installed in the decoder projections. Qwen3's LM
    # forward is exactly decoder + lm_head. Gather before the head: tensor-valued
    # logits_to_keep would project *all* distinct end positions for *every* row.
    lm = model.get_base_model()
    with torch.autocast(target_device.type, dtype=torch.bfloat16):
        hidden = lm.base_model(input_ids=input_ids, use_cache=False).last_hidden_state
        last = torch.as_tensor(lengths, dtype=torch.long, device=target_device) - 1
        final_hidden = hidden[torch.arange(len(rows), device=target_device), last]
        logits = lm.get_output_embeddings()(final_hidden)
    scores = (logits[:, yes_id].float() - logits[:, no_id].float()).cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError('Non-finite Qwen yes-minus-no score')
    return scores


def _checkpoint(model_dir):
    if not model_dir.is_dir():
        raise ValueError(f'Qwen requires an adapter directory: {model_dir}')
    manifest = model_dir / 'checkpoint.json'
    frozen = json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(frozen, dict):
        raise ValueError(f'{manifest}: expected a JSON object')
    for key, expected in (('model_name', MODEL_NAME), ('model_revision', MODEL_REVISION),
                          ('max_length', MAX_LENGTH), ('true_token_id', 9693), ('false_token_id', 2152)):
        if frozen.get(key) != expected:
            raise ValueError(f'{manifest}: expected {key}={expected!r}')
    for filename, field in (('adapter_config.json', 'adapter_config_sha256'),
                            ('adapter_model.safetensors', 'adapter_model_sha256')):
        if file_hash(model_dir / filename) != frozen.get(field):
            raise ValueError(f'{model_dir / filename}: SHA-256 differs from {manifest}')
    config = json.loads((model_dir / 'adapter_config.json').read_text(encoding='utf-8'))
    if config.get('peft_type') != 'LORA' or config.get('task_type') != 'CAUSAL_LM':
        raise ValueError(f'{model_dir}: expected a causal language model LoRA')
    return frozen


def batch_plan(lengths):
    """Score long inputs first; never truncate one to pack a batch."""
    order = np.argsort(-lengths, kind='stable')
    batches = []
    start = 0
    while start < len(order):
        count = min(MAX_BATCH, TOKEN_BUDGET // int(lengths[order[start]]))
        if count < 1:
            raise ValueError('Cached prompt exceeds the inference token budget')
        batches.append(order[start:start + count])
        start += count
    return batches


def pin(db, key, value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False)
    entry = db.execute('SELECT value FROM metadata WHERE key=?', (key,)).fetchone()
    if entry is None:
        if db.execute('SELECT 1 FROM batches LIMIT 1').fetchone() is not None:
            raise ValueError(f'Saved batches have no {key}; use a new submission path')
        db.execute('INSERT INTO metadata VALUES (?, ?)', (key, encoded))
    elif entry[0] != encoded:
        raise ValueError(f'{key} differs from the saved run; use a new submission path')


@contextmanager
def score_database(output, protocol):
    """Keep completed batches durable and refuse to resume a different scoring run."""
    output.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(output / 'progress.sqlite3', timeout=60)
    try:
        db.execute('PRAGMA synchronous=FULL')
        db.executescript('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL); '
                         'CREATE TABLE IF NOT EXISTS batches (batch INTEGER PRIMARY KEY, scores BLOB NOT NULL);')
        with db:
            pin(db, 'protocol', protocol)
        yield db
    finally:
        db.close()


def read_scores(db, batches, size):
    """Restore and validate committed batches before computing any missing scores."""
    scores = np.full(size, np.nan)
    saved = set()
    for number, blob in db.execute('SELECT batch, scores FROM batches'):
        if not 0 <= number < len(batches):
            raise ValueError(f'Unexpected saved batch number: {number}')
        positions = batches[number]
        values = np.frombuffer(blob, dtype='<f4')
        if len(values) != len(positions) or not np.isfinite(values).all():
            raise ValueError(f'Invalid saved scores in batch {number}')
        scores[positions] = values
        saved.add(number)
    return scores, saved


def _score_missing(db, model_dir, device, ids, lengths, batches, yes, no):
    scores, saved = read_scores(db, batches, len(lengths))
    done = sum(len(batches[n]) for n in saved)
    print(f'Qwen: {done}/{len(scores)} candidate scores already on disk.', flush=True)
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(device)
        with db:
            pin(db, 'hardware', {'gpu': gpu.name, 'uuid': str(gpu.uuid),
                                 'compute_capability': [gpu.major, gpu.minor]})
    elif len(saved) < len(batches):
        raise RuntimeError('Qwen prediction requires CUDA to score the remaining batches')
    if len(saved) == len(batches):
        return scores

    model = load_ranker(base_snapshot(), model_dir, device)
    with tqdm(total=len(scores), initial=done, desc='Qwen', unit='doc', mininterval=30) as progress:
        for number, positions in enumerate(batches):
            if number in saved:
                continue
            values = score_rows(model, ids, positions, lengths[positions], yes, no, device)
            if values.shape != (len(positions),):
                raise ValueError(f'Wrong score count for batch {number}')
            with db:
                db.execute('INSERT INTO batches (batch, scores) VALUES (?, ?)',
                           (number, np.asarray(values, dtype='<f4').tobytes()))
            scores[positions] = values
            progress.update(len(positions))
    return scores


def predict(data_dir, model_dir, submission_file, *, device):
    """Prepare a CSV; interruption can lose at most the current in-flight batch."""
    state = Path(str(submission_file) + '.state')
    if any(path.resolve().is_relative_to(model_dir.resolve()) for path in (submission_file, state)):
        raise ValueError('Use a submission path outside the adapter directory')
    if submission_file.is_dir():
        raise ValueError(f'Expected an output file, got a directory: {submission_file}')
    frozen = _checkpoint(model_dir)
    target = torch.device(device)
    if target.type != 'cuda':
        raise ValueError('The Qwen reranker requires a CUDA device')
    if not (state / 'progress.sqlite3').exists() and not torch.cuda.is_available():
        raise RuntimeError('Qwen prediction requires CUDA to score new batches')

    queries, objects, pair_qids, doc_ids = read_test(data_dir)
    ids, mask, lengths, tokens = prepare_tokens(data_dir, queries, pair_qids, doc_ids, stage='test')
    if any(tokens[key] != frozen[key] for key in ('true_token_id', 'false_token_id')):
        raise ValueError('Token cache and adapter disagree on the yes/no token IDs')
    n = len(objects)
    if (not n or ids.shape != (n, MAX_LENGTH) or mask.shape != ids.shape or lengths.shape != (n,)
            or np.any(lengths <= 0) or np.any(lengths > MAX_LENGTH)):
        raise ValueError('Test objects, tokens and prompt lengths do not align')
    batches = batch_plan(lengths)
    protocol = {
        'version': 2, 'scoring': 'unmerged-lora/bf16-sdpa/right-pad-no-mask/yes-minus-no',
        'checkpoint': frozen, 'token_fingerprint': tokens['fingerprint'],
        'object_order_sha256': hashlib.sha256(np.asarray(objects, dtype='<i8')).hexdigest(),
        'lengths_sha256': hashlib.sha256(np.asarray(lengths, dtype='<i4')).hexdigest(),
        'batch_order': 'stable-longest-first', 'max_batch': MAX_BATCH, 'token_budget': TOKEN_BUDGET,
        'torch': str(torch.__version__), 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'packages': {name: version(name) for name in ('transformers', 'peft', 'accelerate', 'safetensors', 'numpy')},
    }
    print(f'Test: {n} candidates, {int(lengths.sum())} tokens, {len(batches)} batches.', flush=True)
    with score_database(state, protocol) as db:
        scores = _score_missing(db, model_dir, target, ids, lengths, batches,
                                frozen['true_token_id'], frozen['false_token_id'])
    write_submission(submission_file, objects, scores, template=data_dir / 'sample_submission.csv')
    print(f'{submission_file}: {n} scores, sha256={file_hash(submission_file)}', flush=True)
