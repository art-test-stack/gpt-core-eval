"""
Data pipeline: bundle access, stock-order rendering/tokenization/cropping,
and the fingerprinted prepared-record cache. (core_eval.data)
"""

import csv, hashlib, json, os, random, urllib.request, uuid, zipfile
from dataclasses import dataclass

# karpathy's CORE eval bundle (pinned; see results/README.md for provenance).
EVAL_BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"
EVAL_BUNDLE_SHA256 = "90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200"

# Pinned stock scorer seeds (revision pins are recorded under benchmarks/):
# shuffle with 1337, then cap; few-shot pool with 1234 + example index,
# excluding the example itself.
SHUFFLE_SEED = 1337
FEWSHOT_SEED_OFFSET = 1234

# Bump when the prepared-record layout or rendering/cropping logic changes, so
# stale fingerprinted caches are never silently reused.
PREPARE_VERSION = "2"

import torch
import yaml
from jinja2 import Template


def render_prompts_mc(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a multiple choice question"""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    prompts = [template.render(choice=choice, **context) for choice in item['choices']]
    return prompts


def render_prompts_schema(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a schema question"""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{{ item.continuation }}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    prompts = [template.render(context=context_option, **context)
               for context_option in item['context_options']]
    return prompts


def render_prompts_lm(item, continuation_delimiter, fewshot_examples=None):
    """
    Render complete prompt for a language modeling task.
    Notice that we manually trim the context in the template,
    which in some datasets seems to have trailing whitespace (which we don't want).
    """
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    # Return two prompts: without and with the continuation
    prompt_without = template.render(include_continuation=False, **context)
    prompt_with = template.render(include_continuation=True, **context)
    # Due to the way the data seems to be stored, I think I need to strip in the case of LM here.
    # Otherwise we may get trailing whitespaces in prompt_without (which get absorbed into the next
    # token in prompt_with), meaning we don't get a nice and clean prefix in the token space
    # to detect the final continuation. Tokenizers...
    prompt_without = prompt_without.strip()
    return [prompt_without, prompt_with]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_bundle(data_dir, url=EVAL_BUNDLE_URL, expected_sha256=EVAL_BUNDLE_SHA256):
    """Download and extract the eval bundle under data_dir if missing."""
    data_dir = os.fspath(data_dir)
    bundle_dir = os.path.join(data_dir, "eval_bundle")
    if os.path.isdir(bundle_dir) and os.path.exists(os.path.join(bundle_dir, "core.yaml")):
        return bundle_dir
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "eval_bundle.zip")
    if not os.path.exists(zip_path):
        urllib.request.urlretrieve(url, zip_path)
    if expected_sha256 is not None:
        actual = sha256_file(zip_path)
        if actual != expected_sha256:
            raise ValueError(f"eval bundle sha256 mismatch: {actual} != {expected_sha256}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)
    return bundle_dir


def load_tasks(bundle_dir):
    """Return the icl_tasks list from core.yaml, in file order."""
    with open(os.path.join(bundle_dir, "core.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config["icl_tasks"]


def load_random_baselines(bundle_dir):
    """Return {task label: float(random baseline)} from eval_meta_data.csv."""
    baselines = {}
    with open(os.path.join(bundle_dir, "eval_meta_data.csv"), "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            baselines[row["Eval Task"]] = float(row["Random baseline"])
    return baselines


def task_meta_of(task):
    """The per-task meta dict used by the reference evaluator."""
    return {
        "task_type": task["icl_task_type"],
        "dataset_uri": task["dataset_uri"],
        "num_fewshot": task["num_fewshot"][0],
        "continuation_delimiter": task.get("continuation_delimiter", " "),
        "label": task["label"],
    }


def load_task_data(bundle_dir, task_meta, cap=-1):
    """Load one task's jsonl, apply the stock seeded shuffle, then the cap.

    Returns (data, full_length). data is the capped list; full_length is the
    uncapped length (useful for reporting).
    """
    path = os.path.join(bundle_dir, "eval_data", task_meta["dataset_uri"])
    with open(path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]
    full_length = len(data)
    rng = random.Random(SHUFFLE_SEED)
    rng.shuffle(data)
    if cap is not None and cap > 0:
        data = data[:cap]
    return data, full_length


def data_file_sha256(bundle_dir, task_meta):
    return sha256_file(os.path.join(bundle_dir, "eval_data", task_meta["dataset_uri"]))


def bundle_sha256(bundle_dir):
    """Cheap stable fingerprint of the bundle: core.yaml + meta csv."""
    h = hashlib.sha256()
    for name in ("core.yaml", "eval_meta_data.csv"):
        h.update(open(os.path.join(bundle_dir, name), "rb").read())
    return h.hexdigest()


_HASH_SIDECAR = "bundle-hashes.json"


class BundleHashes:
    """Memoized per-task eval_data sha256 hashes, persisted next to the cache
    so warm evaluator runs never re-read raw JSONL before the cache lookup."""

    def __init__(self, store_path=None):
        self.store_path = store_path
        self.hashes = {}
        if store_path and os.path.exists(store_path):
            try:
                with open(store_path, "r", encoding="utf-8") as f:
                    self.hashes = json.load(f)
            except (OSError, ValueError):
                self.hashes = {}

    def data_hash(self, bundle_dir, task_meta):
        uri = task_meta["dataset_uri"]
        key = f"{bundle_sha256(bundle_dir)}:{uri}"
        if key not in self.hashes:
            self.hashes[key] = data_file_sha256(bundle_dir, task_meta)
            self.persist()
        return self.hashes[key]

    def persist(self):
        if not self.store_path:
            return
        tmp = self.store_path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.hashes, f)
        os.replace(tmp, self.store_path)


def derive_tokenizer_fingerprint(tokenizer):
    """Reliable fingerprint of a tokenizer, including special tokens, or None
    when the tokenizer exposes nothing hashable.

    Covers HFTokenizerAdapter and raw HF tokenizers (name_or_path + full vocab
    + special-token ids and strings) and any tokenizer with get_vocab() +
    get_bos_token_id(). Used so a prepared cache is never keyed on "unknown".
    """
    h = hashlib.sha256()
    inner = getattr(tokenizer, "tokenizer", tokenizer)  # unwrap adapters
    name = getattr(inner, "name_or_path", None) or getattr(tokenizer, "name_or_path", None)
    vocab = None
    for obj in (tokenizer, inner):
        gv = getattr(obj, "get_vocab", None)
        if callable(gv):
            try:
                vocab = gv()
                break
            except Exception:
                continue
    if not vocab:
        return None
    h.update(json.dumps({"name": str(name),
                         "vocab": sorted((str(k), int(v)) for k, v in vocab.items())},
                        sort_keys=True).encode())
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id",
                 "mask_token_id", "sep_token_id"):
        for obj in (tokenizer, inner):
            v = getattr(obj, attr, None)
            if v is not None:
                h.update(f"{attr}={v};".encode())
                break
    for attr in ("bos_token", "eos_token", "pad_token", "unk_token", "mask_token"):
        for obj in (tokenizer, inner):
            v = getattr(obj, attr, None)
            if v is not None:
                h.update(f"{attr}={v!r};".encode())
                break
    gbos = getattr(tokenizer, "get_bos_token_id", None)
    if callable(gbos):
        try:
            h.update(f"get_bos_token_id={gbos()};".encode())
        except Exception:
            pass
    return f"tok-{h.hexdigest()[:16]}"


# -----------------------------------------------------------------------------

def find_common_length(token_sequences, direction="left"):
    """Length of the common prefix ('left') or suffix ('right') across sequences."""
    min_len = min(len(seq) for seq in token_sequences)
    indices = {"left": range(min_len), "right": range(-1, -min_len - 1, -1)}[direction]
    for i, idx in enumerate(indices):
        token = token_sequences[0][idx]
        if not all(seq[idx] == token for seq in token_sequences):
            return i
    return min_len


@dataclass
class PreparedExample:
    task_type: str            # multiple_choice | schema | language_modeling
    tokens: list              # list of token-id lists, one per option/row
    starts: list              # scored span start per row (in cropped coordinates)
    ends: list                # scored span end per row (exclusive)
    gold: int
    idx: int = -1             # index within the (capped, shuffled) task data
    info: dict = None         # optional per-example records (cropping etc.)

    @property
    def num_options(self):
        return len(self.tokens)

    def row_lengths(self):
        return [len(t) for t in self.tokens]


def stack_sequences(tokens, pad_token_id):
    """Stack a list of token sequences, right-pad to the longest with pad_token_id."""
    bsz, seq_len = len(tokens), max(len(x) for x in tokens)
    input_ids = torch.full((bsz, seq_len), pad_token_id, dtype=torch.long)
    for i, x in enumerate(tokens):
        input_ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)
    return input_ids


def _tokenize(tokenizer, prompts, bos_id):
    """Normalize tokenizer call conventions.

    Pinned convention: tokenizer(prompts, prepend=bos_id) -> list[list[int]].
    Dict-style tokenizers: tokenizer(prompts, prepend=bos_id)["input_ids"].
    HFTokenizerAdapter already prepends BOS itself and returns list[list[int]].
    """
    out = tokenizer(prompts, prepend=bos_id)
    if isinstance(out, dict):
        out = out["input_ids"]
    return [list(map(int, row)) for row in out]


def batch_sequences_mc(tokenizer, prompts):
    tokens = _tokenize(tokenizer, prompts, tokenizer.get_bos_token_id())
    answer_start_idx = find_common_length(tokens, direction="left")
    start_indices = [answer_start_idx] * len(prompts)
    end_indices = [len(x) for x in tokens]
    return tokens, start_indices, end_indices


def batch_sequences_schema(tokenizer, prompts):
    tokens = _tokenize(tokenizer, prompts, tokenizer.get_bos_token_id())
    suffix_length = find_common_length(tokens, direction="right")
    end_indices = [len(x) for x in tokens]
    start_indices = [ei - suffix_length for ei in end_indices]
    return tokens, start_indices, end_indices


def batch_sequences_lm(tokenizer, prompts):
    tokens = _tokenize(tokenizer, prompts, tokenizer.get_bos_token_id())
    tokens_without, tokens_with = tokens
    start_idx, end_idx = len(tokens_without), len(tokens_with)
    assert start_idx < end_idx, "prompt without is supposed to be a prefix of prompt with"
    assert tokens_without == tokens_with[:start_idx], "prompt without is supposed to be a prefix of prompt with"
    return [tokens_with], [start_idx], [end_idx]


def crop_to_max_seq_len(tokens, start_idxs, end_idxs, max_seq_len, clamp=False):
    """Stock cropping: keep the last max_seq_len tokens, shift span indices down.

    Stock asserts the span survives cropping (true at the reference 2048 context
    for this bundle). With clamp=True (local short-context tests), span indices
    are clamped into the cropped row instead: s' = max(1, s - crop) so the first
    predictor s'-1 stays >= 0, and e' is kept > s' and <= len(row).
    """
    if max_seq_len is None:
        return tokens, start_idxs, end_idxs
    new_tokens, new_start_idxs, new_end_idxs = [], [], []
    for t, s, e in zip(tokens, start_idxs, end_idxs):
        if len(t) > max_seq_len:
            num_to_crop = len(t) - max_seq_len
            cropped = t[-max_seq_len:]
            new_tokens.append(cropped)
            if clamp:
                s2 = max(1, s - num_to_crop)
                e2 = min(len(cropped), max(e - num_to_crop, s2 + 1))
                new_start_idxs.append(s2)
                new_end_idxs.append(e2)
            else:
                new_start_idxs.append(s - num_to_crop)
                new_end_idxs.append(e - num_to_crop)
                assert s - num_to_crop >= 0, "this should never happen right?"
                assert e - num_to_crop >= 0, "this should never happen right?"
        else:
            new_tokens.append(t)
            new_start_idxs.append(s)
            new_end_idxs.append(e)
    return new_tokens, new_start_idxs, new_end_idxs


def sample_fewshot(idx, data, num_fewshot):
    """Stock few-shot sampling: rng seeded 1234 + idx, pool excludes idx."""
    if num_fewshot <= 0:
        return []
    rng = random.Random(FEWSHOT_SEED_OFFSET + idx)
    available_indices = [i for i in range(len(data)) if i != idx]
    fewshot_indices = rng.sample(available_indices, num_fewshot)
    return [data[i] for i in fewshot_indices]


def crop_info_for(tokens, starts, ends, max_seq_len, clamp):
    """Per-example cropping record: rows cropped, spans shifted by cropping, and
    spans additionally clamped (only possible with clamp=True)."""
    info = {"rows_cropped": 0, "spans_shifted": 0, "spans_clamped": 0}
    if max_seq_len is None:
        return info
    for t, s, e in zip(tokens, starts, ends):
        if len(t) > max_seq_len:
            info["rows_cropped"] += 1
            info["spans_shifted"] += 1
            crop = len(t) - max_seq_len
            if clamp:
                s2 = max(1, s - crop)
                e2 = min(len(t) - crop, max(e - crop, s2 + 1))
                if s2 != s - crop or e2 != e - crop:
                    info["spans_clamped"] += 1
    return info


def prepare_example(idx, tokenizer, data, task_meta, max_seq_len=None, clamp_crop=False,
                    track_crop=False):
    """Render, tokenize and crop one example; returns a PreparedExample.

    With track_crop=True the example's `info` field records cropping and
    changed score spans (rows cropped, spans shifted, spans clamped).
    """
    item = data[idx]
    task_type = task_meta["task_type"]
    num_fewshot = task_meta["num_fewshot"]
    continuation_delimiter = task_meta["continuation_delimiter"]

    fewshot_examples = sample_fewshot(idx, data, num_fewshot)

    if task_type == "multiple_choice":
        prompts = render_prompts_mc(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_mc(tokenizer, prompts)
    elif task_type == "schema":
        prompts = render_prompts_schema(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_schema(tokenizer, prompts)
    elif task_type == "language_modeling":
        prompts = render_prompts_lm(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_lm(tokenizer, prompts)
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    info = crop_info_for(tokens, start_idxs, end_idxs, max_seq_len, clamp_crop) if track_crop else None
    tokens, start_idxs, end_idxs = crop_to_max_seq_len(tokens, start_idxs, end_idxs, max_seq_len,
                                                       clamp=clamp_crop)

    return PreparedExample(
        task_type=task_type,
        tokens=tokens,
        starts=start_idxs,
        ends=end_idxs,
        gold=int(item["gold"]) if "gold" in item else -1,  # LM items have no gold
        idx=idx,
        info=info,
    )


def prepare_task(tokenizer, data, task_meta, max_seq_len=None, indices=None, clamp_crop=False,
                 track_crop=False):
    """Prepare many examples of one task. indices defaults to range(len(data)).

    With track_crop=True each PreparedExample carries an `info` dict recording
    cropping and changed score spans.
    """
    if indices is None:
        indices = range(len(data))
    return [
        prepare_example(i, tokenizer, data, task_meta, max_seq_len, clamp_crop=clamp_crop,
                        track_crop=track_crop)
        for i in indices
    ]


def shared_prompt_single_token(prepared):
    """Single-token shortcut eligibility check (shared cropped prompt, exactly
    one scored token per option).

    Returns (prompt_tokens, [target_id per option]) if every option row shares
    the identical prompt prefix and each scored span is exactly one token;
    else None. After per-option cropping, rows may differ, so the check runs
    on the cropped rows.
    """
    rows, starts, ends = prepared.tokens, prepared.starts, prepared.ends
    if not rows or len(starts) != len(rows) or len(ends) != len(rows):
        return None
    start = starts[0]
    if start <= 0:
        return None
    prompt = rows[0][:start]
    for row, s, e in zip(rows, starts, ends):
        if s != start or e != start + 1 or e > len(row) or row[:start] != prompt:
            return None
    return prompt, [row[start] for row in rows]


def common_prefix_length(prepared):
    """Genuinely shareable prefix tokens across the cropped option rows."""
    return find_common_length(prepared.tokens, direction="left")


# -----------------------------------------------------------------------------



# -----------------------------------------------------------------------------
# Fingerprinted on-disk cache of prepared records
# -----------------------------------------------------------------------------

def fingerprint(bundle_dir, task_meta, cap, tokenizer_fp, max_seq_len, clamp_crop=False,
                dataset_revision=None, dataset_config=None, bundle_hash=None, data_hash=None,
                sampling=None):
    """Cache key over (bundle, task data, task meta, cap, tokenizer, context,
    clamp, prepare version) and — on the dataset path — the pinned dataset
    revision + config. bundle_hash/data_hash let callers supply precomputed
    hashes (e.g. from the dataset manifest) so no raw file is read just to
    compute the key. sampling (default None) is only set by the opt-in
    stratified protocol so its prepared caches never mix with stock keys."""
    parts = {
        "bundle": bundle_hash if bundle_hash is not None else bundle_sha256(bundle_dir),
        "data_sha256": data_hash if data_hash is not None else data_file_sha256(bundle_dir, task_meta),
        "task": {k: task_meta[k] for k in ("label", "task_type", "dataset_uri", "num_fewshot",
                                            "continuation_delimiter")},
        "cap": cap,
        "tokenizer": tokenizer_fp,
        "max_seq_len": max_seq_len,
        "clamp_crop": bool(clamp_crop),
        "shuffle_seed": SHUFFLE_SEED,
        "fewshot_seed_offset": FEWSHOT_SEED_OFFSET,
        "prepare_version": PREPARE_VERSION,
    }
    if sampling is not None:
        parts["sampling"] = sampling
    # Pin the versioned HF dataset (revision + config) when the task data is
    # sourced from it, so prepared caches never mix dataset revisions.
    if dataset_revision is not None:
        parts["dataset_revision"] = dataset_revision
        parts["dataset_config"] = dataset_config
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def sidecar_path_for(pt_path):
    return pt_path[: -len(".pt")] + ".corebin" if pt_path.endswith(".pt") else pt_path + ".corebin"


def write_sidecar(pt_path, task_type, prepared_list):
    """Write the .corebin sidecar (flat little-endian arrays) next to the .pt
    cache; the Rust loader (rust_loader.load_blob) reads it directly on cache
    hits, without zip/pickle/torch.load.

    Layout per record: i64 idx, i64 gold, u32 n_rows, u32 info[3],
    u64 row_lens[n_rows], i64 tokens[sum(row_lens)], i64 starts[n_rows],
    i64 ends[n_rows].
    """
    import struct
    parts = [b"CEPB", struct.pack("<I", 2)]
    tt = task_type.encode()
    parts.append(struct.pack("<I", len(tt)) + tt)
    parts.append(struct.pack("<Q", len(prepared_list)))
    for p in prepared_list:
        info = p.info or {}
        parts.append(struct.pack("<qqI", p.idx, p.gold, len(p.tokens)))
        parts.append(struct.pack("<III", info.get("rows_cropped", 0),
                                 info.get("spans_shifted", 0), info.get("spans_clamped", 0)))
        parts.append(struct.pack(f"<{len(p.tokens)}Q", *(len(r) for r in p.tokens)))
        flat = [t for row in p.tokens for t in row]
        if flat:
            parts.append(struct.pack(f"<{len(flat)}q", *flat))
        parts.append(struct.pack(f"<{len(p.starts)}q", *p.starts))
        parts.append(struct.pack(f"<{len(p.ends)}q", *p.ends))
    tmp = f"{sidecar_path_for(pt_path)}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    with open(tmp, "wb") as f:
        f.write(b"".join(parts))
    os.replace(tmp, sidecar_path_for(pt_path))


def load_sidecar_arrays(pt_path):
    """Load the .corebin sidecar via the Rust extension into torch tensors.
    Returns (task_type, arrays_dict) or None if unavailable."""
    from . import rust_loader
    if not rust_loader.available():
        return None
    sc = sidecar_path_for(pt_path)
    if not os.path.exists(sc):
        return None
    blob = rust_loader.load_blob(sc)
    arrays = {}
    for name, entry in blob["arrays"].items():
        t = torch.frombuffer(bytearray(entry["bytes"]), dtype=torch.int64)
        arrays[name] = t.reshape(entry["shape"]) if entry["shape"] else t
    return blob["meta"]["task_type"], arrays


def prepared_from_arrays(task_type, arrays):
    """Rebuild list[PreparedExample] from flat sidecar arrays (Rust-loaded)."""
    tok = arrays["tokens"].tolist()
    row_lens, roff = arrays["row_lens"].tolist(), arrays["row_offsets"].tolist()
    starts, ends = arrays["starts"].tolist(), arrays["ends"].tolist()
    gold, idx, info = arrays["gold"].tolist(), arrays["idx"].tolist(), arrays["info"].tolist()
    toff = arrays["token_offsets"].tolist()
    out = []
    for r in range(len(idx)):
        ra, rb = roff[r], roff[r + 1]
        ta, tb = toff[r], toff[r + 1]
        rows, pos = [], ta
        for oi in range(ra, rb):
            ln = row_lens[oi]
            rows.append(tok[pos:pos + ln])
            pos += ln
        assert pos == tb
        out.append(PreparedExample(
            task_type=task_type,
            tokens=rows,
            starts=starts[ra:rb],
            ends=ends[ra:rb],
            gold=gold[r],
            idx=idx[r],
            info={"rows_cropped": info[r][0], "spans_shifted": info[r][1],
                  "spans_clamped": info[r][2]},
        ))
    return out


class PreparedCache:
    def __init__(self, root):
        self.root = os.fspath(root)
        os.makedirs(self.root, exist_ok=True)

    def path_for(self, fp):
        return os.path.join(self.root, f"prepared-{fp}.pt")

    def load(self, fp, prefer_rust=True):
        path = self.path_for(fp)
        if not os.path.exists(path):
            return None
        if prefer_rust:
            got = load_sidecar_arrays(path)
            if got is not None:
                task_type, arrays = got
                return prepared_from_arrays(task_type, arrays)
        blob = torch.load(path, map_location="cpu", weights_only=True)
        prepared = []
        for rec in blob["records"]:
            prepared.append(PreparedExample(
                task_type=blob["task_type"],
                tokens=[t.tolist() for t in rec["tokens"]],
                starts=rec["starts"].tolist(),
                ends=rec["ends"].tolist(),
                gold=int(rec["gold"]),
                idx=int(rec["idx"]),
                info=rec.get("info"),
            ))
        return prepared

    def save(self, fp, task_type, prepared_list):
        """Atomically persist a prepared cache entry.

        Both the .pt and the .corebin sidecar are written to a unique temp
        file (pid + uuid) and moved into place with os.replace, so concurrent
        cache creation in multiple processes never leaves a torn file: a
        reader sees either the old entry or the complete new one.
        """
        records = []
        for p in prepared_list:
            records.append({
                "tokens": [torch.tensor(t, dtype=torch.int64) for t in p.tokens],
                "starts": torch.tensor(p.starts, dtype=torch.int64),
                "ends": torch.tensor(p.ends, dtype=torch.int64),
                "gold": torch.tensor(p.gold, dtype=torch.int64),
                "idx": torch.tensor(p.idx, dtype=torch.int64),
                "info": p.info,
            })
        path = self.path_for(fp)
        tmp = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
        try:
            torch.save({"task_type": task_type, "records": records}, tmp)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        write_sidecar(path, task_type, prepared_list)
