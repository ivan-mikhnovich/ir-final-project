"""Prepare pinned Qwen tokens and train the submitted pairwise LoRA recipe."""

from contextlib import contextmanager
import fcntl
import hashlib
from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from shutil import disk_usage
import signal

from huggingface_hub import constants as hub_constants, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
import numpy as np
from peft import (LoraConfig, get_peft_model, get_peft_model_state_dict,
                  set_peft_model_state_dict)
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_io import file_hash, read_queries, train_rows, write_json


MODEL_NAME = 'Qwen/Qwen3-Reranker-0.6B'
MODEL_REVISION = 'e61197ed45024b0ed8a2d74b80b4d909f1255473'
_TOKENIZER_FILES = ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'merges.txt',
                    'vocab.json', 'chat_template.jinja')
_SNAPSHOT_FILES = (*_TOKENIZER_FILES, 'generation_config.json', 'model.safetensors')
_CACHE_FILES = ('input_ids.npy', 'attention.npy', 'lengths.npy')
_ADAPTER_FILES = ('adapter_model.safetensors', 'adapter_config.json')
TASK = 'Given a web search query, retrieve relevant passages that answer the query'
MAX_LENGTH = 8192
SPLIT_SEED = 43
PAIR_SEED = 2026
MAX_PAIRS_PER_QUERY = 1
BATCH_SIZE = 8
DATALOADER_WORKERS = 2

PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements '
          'based on the Query and the Instruct provided. Note that the answer can only '
          'be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
_PROMPT = '<Instruct>: {task}\n<Query>: {query}\n<Document>: {document}'
_LORA = {'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05, 'bias': 'none',
         'task_type': 'CAUSAL_LM', 'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj',
                                                      'gate_proj', 'up_proj', 'down_proj']}
_ADAMW = {'lr': 1e-5, 'weight_decay': 0.01, 'betas': (0.9, 0.999), 'eps': 1e-8}


def base_snapshot() -> Path:
    """Prefer an already complete pinned snapshot; never substitute another revision."""
    try:
        path = Path(snapshot_download(MODEL_NAME, revision=MODEL_REVISION, local_files_only=True))
        if all((path / name).is_file() for name in _SNAPSHOT_FILES):
            return path
    except LocalEntryNotFoundError:
        pass
    if hub_constants.HF_HUB_OFFLINE:
        raise FileNotFoundError(f'HF_HUB_OFFLINE: missing complete {MODEL_NAME}@{MODEL_REVISION}')
    return Path(snapshot_download(MODEL_NAME, revision=MODEL_REVISION, allow_patterns=_SNAPSHOT_FILES))


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


@contextmanager
def _locked_directory(path, *, wait):
    """Serialize writers without publishing a stale PID file on a crash."""
    path.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as error:
            raise RuntimeError(f'Training directory is already in use: {path}') from error
        yield fd
    finally:
        os.close(fd)


class PairRows(Dataset):
    """Read tokenized positive and negative rows for pairwise training."""

    def __init__(self, ids, attention, lengths, good, bad, weights):
        self.ids = ids
        self.attention = attention
        widths = np.maximum(lengths[good], lengths[bad])
        order = np.argsort(widths, kind='stable')
        self.widths = widths[order]
        self.good = good[order]
        self.bad = bad[order]
        self.weights = weights[order]

    def __len__(self):
        return len(self.good)

    def __getitem__(self, index):
        good = int(self.good[index])
        bad = int(self.bad[index])
        return (self.ids[good], self.ids[bad], self.attention[good], self.attention[bad],
                self.widths[index], self.weights[index])


def collate_pairs(batch):
    """Keep the real suffix, left-padded to one width, positives before negatives."""
    width = max(row[4] for row in batch)

    def stack(columns):
        rows = [row[column][-width:] for column in columns for row in batch]
        return torch.from_numpy(np.stack(rows, dtype=np.int64))

    return stack((0, 1)), stack((2, 3)), torch.tensor([row[5] for row in batch], dtype=torch.float32)


def _prompt_tokens(tokenizer):
    prefix = tokenizer.encode(PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    true_id = tokenizer.convert_tokens_to_ids('yes')
    false_id = tokenizer.convert_tokens_to_ids('no')
    if true_id == tokenizer.unk_token_id or false_id == tokenizer.unk_token_id:
        raise ValueError('Qwen tokenizer has no standalone yes/no tokens')
    return prefix, suffix, int(true_id), int(false_id)


def _tokenize(cache, tokenizer, prefix, suffix, protocol, data_dir, queries, qids, docs):
    """Build only the requested rows; lengths are also the row-completeness bitmap."""
    nrows = len(docs)
    shape = (nrows, MAX_LENGTH)
    ids = np.lib.format.open_memmap(cache / 'input_ids.npy', mode='w+', dtype=np.int32, shape=shape)
    attention = np.lib.format.open_memmap(cache / 'attention.npy', mode='w+', dtype=np.uint8,
                                         shape=shape)
    lengths = np.lib.format.open_memmap(cache / 'lengths.npy', mode='w+', dtype=np.int32,
                                        shape=(nrows,))
    lengths[:] = 0
    rows_by_doc = {}
    for row, doc in enumerate(docs):
        rows_by_doc.setdefault(doc.encode(), []).append(row)
    query_batch, document_batch, row_batch = [], [], []

    def flush():
        if not row_batch:
            return
        texts = [_PROMPT.format(task=TASK, query=query, document=document)
                 for query, document in zip(query_batch, document_batch, strict=True)]
        encoded = tokenizer(
            texts,
            add_special_tokens=False,
            truncation=True,
            max_length=protocol['content_length'],
            padding=False,
            return_attention_mask=False,
        )
        for index, row in enumerate(row_batch):
            sequence = prefix + encoded['input_ids'][index] + suffix
            pad = MAX_LENGTH - len(sequence)
            if pad < 0:
                raise ValueError('Prompt construction exceeded the configured length')
            ids[row, :pad] = tokenizer.pad_token_id
            ids[row, pad:] = sequence
            attention[row, :pad] = 0
            attention[row, pad:] = 1
            lengths[row] = len(sequence)
        query_batch.clear()
        document_batch.clear()
        row_batch.clear()

    with (data_dir / 'vkmarco-docs.tsv').open(encoding='utf-8') as corpus:
        for line in corpus:
            fields = line.rstrip('\r\n').split('\t', 3)
            rows = rows_by_doc.get(fields[0].encode())
            if rows is None:
                continue
            title = fields[2] if len(fields) > 2 else ''
            body = fields[3] if len(fields) > 3 else ''
            document = f'{title} {body}'
            for row in rows:
                row_batch.append(row)
                query_batch.append(queries[qids[row]])
                document_batch.append(document)
                if len(row_batch) >= 64:
                    flush()
    flush()
    missing = np.flatnonzero(lengths == 0)
    if len(missing):
        row = missing[0]
        raise ValueError(f'Candidate document not found at row {row}: {docs[row]}')
    ids.flush()
    attention.flush()
    lengths.flush()


def prepare_tokens(data_dir, queries, pair_qids, doc_ids, *, stage):
    """Return read-only token memmaps, int32 lengths and their input-bound protocol."""
    sources = {'train': ('vkmarco-doctrain-queries.tsv', 'vkmarco-doctrain-qrels.tsv'),
               'test': ('vkmarco-doceval-queries.tsv', 'objects.csv')}
    if stage not in sources or len(pair_qids) != len(doc_ids) or not len(doc_ids):
        raise ValueError('Expected matching nonempty query/document rows and stage train or test')
    ordered = hashlib.sha256()
    for qid, doc in zip(pair_qids, doc_ids, strict=True):
        if qid not in queries:
            raise ValueError(f'Unknown QueryId: {qid}')
        encoded = doc.encode()
        ordered.update(int(qid).to_bytes(8, 'little', signed=True))
        ordered.update(len(encoded).to_bytes(8, 'little'))
        ordered.update(encoded)
    snapshot = base_snapshot()
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side='left', use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    prefix, suffix, true_id, false_id = _prompt_tokens(tokenizer)
    if (len(prefix), len(suffix), true_id, false_id) != (39, 9, 9693, 2152):
        raise ValueError('Pinned tokenizer disagrees with the submitted Qwen prompt')
    protocol = {
        'version': 1, 'stage': stage, 'model_name': MODEL_NAME, 'model_revision': MODEL_REVISION,
        'task': TASK, 'prompt': _PROMPT, 'prefix': PREFIX, 'suffix': SUFFIX, 'max_length': MAX_LENGTH,
        'content_length': MAX_LENGTH - len(prefix) - len(suffix), 'pad_token_id': tokenizer.pad_token_id,
        'true_token_id': true_id, 'false_token_id': false_id,
        'tokenizer_sha256': {name: file_hash(snapshot / name) for name in _TOKENIZER_FILES},
        'versions': {name: version(name) for name in ('transformers', 'tokenizers')},
        'rows': len(doc_ids), 'ordered_pairs_sha256': ordered.hexdigest(),
        'sources_sha256': {name: file_hash(data_dir / name)
                           for name in ('vkmarco-docs.tsv', *sources[stage])},
    }
    protocol['fingerprint'] = _digest(protocol)
    cache = data_dir / '.cache' / 'qwen' / f'{stage}-{protocol["fingerprint"]}'
    with _locked_directory(cache, wait=True) as directory_fd:
        # Only this fingerprint's directory is staging until its manifest commits.
        # A failed build can truncate its own three arrays, never another cache.
        manifest = cache / 'manifest.json'
        if manifest.exists():
            record = json.loads(manifest.read_text(encoding='utf-8'))
            if record.get('protocol') != protocol:
                raise ValueError(f'Corrupt committed token protocol: {manifest}')
            for name in _CACHE_FILES:
                path = cache / name
                if not path.is_file() or file_hash(path) != record.get('files_sha256', {}).get(name):
                    raise ValueError(f'Corrupt committed token cache: {path}')
        else:
            # Refuse a too-large sparse memmap before dirtying pages (which can SIGBUS).
            required = len(doc_ids) * (5 * MAX_LENGTH + 4) + 3 * 128
            reclaimable = sum((cache / name).stat().st_blocks * 512 for name in _CACHE_FILES
                              if (cache / name).is_file())
            available = disk_usage(cache).free + reclaimable
            if required > available:
                raise OSError(f'{cache}: token files need {required} bytes, {available} available')
            _tokenize(cache, tokenizer, prefix, suffix, protocol, data_dir, queries, pair_qids, doc_ids)
            write_json(manifest, {'protocol': protocol,
                                  'files_sha256': {name: file_hash(cache / name) for name in _CACHE_FILES}})
            os.fsync(directory_fd)
        ids, mask, lengths = (np.load(cache / name, mmap_mode='r', allow_pickle=False)
                              for name in _CACHE_FILES)
        if (ids.shape != (len(doc_ids), MAX_LENGTH) or mask.shape != ids.shape
                or lengths.shape != (len(doc_ids),) or (ids.dtype, mask.dtype, lengths.dtype)
                != (np.int32, np.uint8, np.int32) or np.any((lengths <= 0) | (lengths > MAX_LENGTH))):
            raise ValueError(f'Invalid committed token arrays: {cache}')
        return ids, mask, lengths, protocol


def make_pairs(labels, groups, ptr, selected):
    """Sample same-query pairs and weight their exponential gain differences."""
    rng = np.random.default_rng(PAIR_SEED)
    selected = {int(value) for value in selected}
    good, bad, weights = [], [], []
    for index, qid in enumerate(groups):
        if int(qid) not in selected:
            continue
        start, end = int(ptr[index]), int(ptr[index + 1])
        values = np.asarray(labels[start:end], dtype=np.int8)
        left, right = np.where(values[:, None] > values[None, :])
        if len(left) > MAX_PAIRS_PER_QUERY:
            keep = rng.choice(len(left), MAX_PAIRS_PER_QUERY, replace=False)
            left, right = left[keep], right[keep]
        good.extend((start + left).tolist())
        bad.extend((start + right).tolist())
        weights.extend((np.exp2(values[left]) - np.exp2(values[right])).tolist())
    if not good:
        raise ValueError('No same-query ordered pairs were found')
    weights = np.asarray(weights, dtype=np.float32)
    weights /= weights.mean()
    return np.asarray(good), np.asarray(bad), weights


def _training_device(value):
    device = torch.device(value)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError(f'Qwen training requires a CUDA device; requested {value}')
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    return device


def _load_model(device):
    torch.manual_seed(PAIR_SEED)
    torch.cuda.manual_seed_all(PAIR_SEED)
    model = AutoModelForCausalLM.from_pretrained(
        base_snapshot(), torch_dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True,
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(**_LORA))
    # Export portable coordinates rather than this machine's absolute Hub cache path.
    model.peft_config['default'].base_model_name_or_path = MODEL_NAME
    model.peft_config['default'].revision = MODEL_REVISION
    model.print_trainable_parameters()
    return model


def score_batch(model, input_ids, attention, true_id, false_id, target_device):
    """Return the official Qwen yes-minus-no score for a padded batch."""
    logits = model(
        input_ids=input_ids.to(target_device, non_blocking=True),
        attention_mask=attention.to(target_device, non_blocking=True),
        logits_to_keep=1,
    ).logits[:, -1, :]
    return logits[:, true_id].float() - logits[:, false_id].float()


def _training_rows(data_dir, train_steps):
    groups, ptr, cut, qids, docs, labels = train_rows(data_dir)
    queries = read_queries(data_dir / 'vkmarco-doctrain-queries.tsv')
    for qid in groups:
        if qid not in queries:
            raise ValueError(f'Unknown training QueryId: {qid}')
    tune = groups[:cut]
    shuffled = np.random.default_rng(SPLIT_SEED).permutation(tune)
    fit = shuffled[:int(0.8 * len(shuffled))]
    # make_pairs traverses the original group order; fit is a membership filter.
    good, bad, weights = make_pairs(labels, tune, ptr[:cut + 1], fit)
    horizon = (len(good) + BATCH_SIZE - 1) // BATCH_SIZE
    if not 1 <= train_steps <= horizon:
        raise ValueError(f'--train_steps must be in [1, {horizon}] for this dataset')
    original = np.union1d(good, bad)
    ids, mask, lengths, tokens = prepare_tokens(
        data_dir, queries, [qids[i] for i in original], [docs[i] for i in original], stage='train',
    )
    rows = PairRows(ids, mask, lengths, np.searchsorted(original, good),
                    np.searchsorted(original, bad), weights)
    ordered = np.column_stack((original[rows.good], original[rows.bad])).astype('<i8', copy=False)
    data = {
        'fit_queries': len(fit), 'fit_pairs': len(rows), 'tune_queries': cut,
        'pair_order_sha256': hashlib.sha256(ordered).hexdigest(),
        'pair_weights_sha256': hashlib.sha256(rows.weights.astype('<f4', copy=False)).hexdigest(),
        'token_fingerprint': tokens['fingerprint'], 'max_length': MAX_LENGTH,
        'true_token_id': tokens['true_token_id'], 'false_token_id': tokens['false_token_id'],
    }
    return rows, data, horizon


def _training_protocol(device, train_steps, data, horizon):
    gpu = torch.cuda.get_device_properties(device)
    return {
        'version': 1, 'model_name': MODEL_NAME, 'model_revision': MODEL_REVISION,
        'train_steps': train_steps, 'scheduler_total_iters': horizon, **data,
        'seed': PAIR_SEED, 'outer_seed': 42, 'inner_seed': SPLIT_SEED,
        'batch_size': BATCH_SIZE, 'workers': DATALOADER_WORKERS, 'accumulation': 1,
        'lora': _LORA, 'optimizer': _ADAMW, 'scheduler': 'LinearLR(1.0,0.1)',
        'clip_grad_norm': 1.0, 'bf16': True, 'attention': 'sdpa', 'gradient_checkpointing': True,
        'tf32': True, 'cudnn_benchmark': True,
        'gpu': {'name': gpu.name, 'uuid': str(gpu.uuid), 'capability': (gpu.major, gpu.minor)},
        'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'python': platform.python_version(),
        'versions': {name: version(name) for name in ('torch', 'transformers', 'peft', 'accelerate',
                                                      'safetensors', 'numpy', 'tokenizers')},
    }


def _read_state(directory):
    path = directory / 'training.pt'
    if not path.exists():
        if any(entry.name != 'training.pt.tmp' for entry in directory.iterdir()):
            raise ValueError(f'{directory}: no resumable training.pt; choose a new training directory')
        return None
    state = torch.load(path, map_location='cpu', weights_only=True)
    required = {'protocol', 'next_update', 'adapter', 'optimizer', 'scheduler',
                'cpu_rng', 'cuda_rng', 'loader_rng'}
    if not isinstance(state, dict) or not required <= state.keys():
        raise ValueError(f'{path}: not an RNG-complete training checkpoint; choose a new directory')
    return state


def _validate_state(state, protocol):
    saved = state['protocol']
    for key in sorted(saved.keys() | protocol.keys()):
        if key not in saved or key not in protocol or saved[key] != protocol[key]:
            raise ValueError(f'Incompatible training.pt field {key}: {saved.get(key)!r} != '
                             f'{protocol.get(key)!r}; choose a new directory')
    update = state['next_update']
    if (type(update) is not int or not 0 <= update <= protocol['train_steps']
            or state['scheduler']['last_epoch'] != update
            or state['scheduler']['total_iters'] != protocol['scheduler_total_iters']):
        raise ValueError('Corrupt training.pt: next_update and scheduler do not agree')


def _save_state(directory, directory_fd, model, optimizer, scheduler, generator, device, update, protocol):
    state = {'protocol': protocol, 'next_update': update,
             'adapter': get_peft_model_state_dict(model, save_embedding_layers=False),
             'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
             'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(device),
             'loader_rng': generator.get_state()}
    temp = directory / 'training.pt.tmp'
    with temp.open('wb') as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, directory / 'training.pt')
    os.fsync(directory_fd)
    print(f'Committed training.pt at update {update}.', flush=True)


@contextmanager
def _pause_signals():
    requested = []

    def request(signum, frame):
        if not requested:
            requested.append(signum)

    previous = {sig: signal.signal(sig, request) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield requested
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _init_worker(directory_fd, worker_id):
    # A surviving worker must not keep its dead parent's training directory locked.
    os.close(directory_fd)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _optimize(directory, directory_fd, model, device, rows, protocol, state):
    start = state['next_update'] if state is not None else 0
    target = protocol['train_steps']
    generator = torch.Generator().manual_seed(PAIR_SEED)
    loader = DataLoader(rows, batch_size=BATCH_SIZE, sampler=range(start * BATCH_SIZE, len(rows)),
                        num_workers=DATALOADER_WORKERS, pin_memory=True, persistent_workers=True,
                        generator=generator, collate_fn=collate_pairs, multiprocessing_context='fork',
                        worker_init_fn=partial(_init_worker, directory_fd))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), **_ADAMW)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.1,
                                                   total_iters=protocol['scheduler_total_iters'])
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if state is not None:
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
    with _pause_signals() as pause:
        batches = iter(loader)
        if state is None:
            _save_state(directory, directory_fd, model, optimizer, scheduler, generator, device, 0, protocol)
        else:
            # iter(loader) draws the worker base seed even without shuffling. Start it first;
            # deterministic row reads need no worker RNG. Restore dropout immediately before replay.
            generator.set_state(state['loader_rng'])
            torch.set_rng_state(state['cpu_rng'])
            torch.cuda.set_rng_state(state['cuda_rng'], device)
        for update in tqdm(range(start + 1, target + 1), initial=start, total=target, unit='update'):
            ids, mask, weights = next(batches)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                scores = score_batch(model, ids, mask, protocol['true_token_id'],
                                     protocol['false_token_id'], device)
                count = len(weights)
                good, bad = scores[:count], scores[count:]
                loss = (torch.nn.functional.softplus(-(good - bad)) *
                        weights.to(device, non_blocking=True)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if update % 10 == 0 or update == target or pause:
                _save_state(directory, directory_fd, model, optimizer, scheduler, generator,
                            device, update, protocol)
                if pause:
                    print(f'Paused at update {update}; repeat the same command to continue.', flush=True)
                    raise SystemExit(128 + pause[0])


def _export_manifest(directory, protocol):
    manifest = {key: protocol[key] for key in ('model_name', 'model_revision', 'max_length',
                                                'true_token_id', 'false_token_id')}
    return {**manifest, 'epoch': 1, 'updates': protocol['train_steps'],
            'training_state_sha256': file_hash(directory / 'training.pt'),
            'adapter_model_sha256': file_hash(directory / _ADAPTER_FILES[0]),
            'adapter_config_sha256': file_hash(directory / _ADAPTER_FILES[1])}


def _export(directory, directory_fd, model, protocol):
    staging = directory / '.export.tmp'
    staging.mkdir(exist_ok=True)
    # PEFT also emits a model card. Do not read an interrupted card or publish it.
    card = staging / 'README.md'
    card.unlink(missing_ok=True)
    model.save_pretrained(staging, safe_serialization=True, save_embedding_layers=False)
    for name in _ADAPTER_FILES:
        path = staging / name
        with path.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(path, directory / name)
    card.unlink(missing_ok=True)
    staging.rmdir()
    os.fsync(directory_fd)
    write_json(directory / 'checkpoint.json', _export_manifest(directory, protocol))
    os.fsync(directory_fd)


def train(data_dir, model_dir, *, device, train_steps):
    """Train one ordered partial epoch, or continue this directory's exact recipe."""
    if type(train_steps) is not int or train_steps <= 0:
        raise ValueError('--train_steps must be a positive integer')
    if train_steps != 1000:
        print(f'Budget {train_steps} differs from 1000; this is not the submitted checkpoint.', flush=True)
    if train_steps > 1000:
        print('The original batch-8 run ran out of GPU memory at update 1064.', flush=True)
    if model_dir.exists() and not model_dir.is_dir():
        raise ValueError(f'Qwen --model_file must be a directory: {model_dir}')
    with _locked_directory(model_dir, wait=False) as directory_fd:
        state = _read_state(model_dir)
        if state is not None and state['protocol'].get('train_steps') != train_steps:
            raise ValueError(f'Incompatible training.pt field train_steps: expected '
                             f'{state["protocol"].get("train_steps")}, got {train_steps}')
        device = _training_device(device)
        rows, data, horizon = _training_rows(data_dir, train_steps)
        protocol = _training_protocol(device, train_steps, data, horizon)
        if state is not None:
            _validate_state(state, protocol)
            manifest = model_dir / 'checkpoint.json'
            if manifest.exists():
                if (state['next_update'] != train_steps
                        or json.loads(manifest.read_text(encoding='utf-8')) != _export_manifest(model_dir, protocol)):
                    raise ValueError(f'Committed export does not match training.pt or adapter files: {manifest}')
                print(f'Completed adapter verified at update {train_steps}: {model_dir}', flush=True)
                return
        model = _load_model(device)
        if state is not None:
            if state['adapter'].keys() != get_peft_model_state_dict(model, save_embedding_layers=False).keys():
                raise ValueError('Corrupt training.pt: adapter tensors do not match the pinned LoRA model')
            set_peft_model_state_dict(model, state['adapter'])
        if state is None or state['next_update'] < train_steps:
            _optimize(model_dir, directory_fd, model, device, rows, protocol, state)
        _export(model_dir, directory_fd, model, protocol)
        print(f'Exported adapter after update {train_steps}: {model_dir}', flush=True)
