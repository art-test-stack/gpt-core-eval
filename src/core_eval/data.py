"""Runtime data path for CORE evaluation: rendered-row loading (C1), the
prepared ``corebin`` v1 cache (C2) and flat-record collation.  Task D2.

Pinned stock references (inspected, exact revisions):

* nanochat ``karpathy/nanochat@92d63d4e8bb4df75c3b71618f31ddde2378b2bcd``
  (master), files ``nanochat/core_eval.py`` and ``nanochat/tokenizer.py``;
  CORE eval bundle ``https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip``
  (sha256 ``90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200``).
* GPT-Lab ``art-test-stack/gpt-lab@3a2b132a442c0896edd6c2f976c3ca43e885bf5c``,
  file ``src/gpt_lab/evaluate/core.py`` (adapted from the nanochat file above;
  identical tokenization/scoring semantics).

Stock tokenization preserved here (nanochat ``core_eval.py`` @ the pin):

* stock ``tokenizer(prompts, prepend=bos)`` semantics are reproduced through
  explicitly supported raw-content encoding, followed by one local BOS prepend.
  Native ``prepend_bos=False``, stock ``prepend=None`` and HF
  ``add_special_tokens=False`` disable automatic specials. No EOS is appended,
  and legitimate special-token IDs already in the content are preserved;
* mc: one row per option (answer order preserved); the scored span starts at
  the common *prefix* length of the option token sequences
  (``find_common_length(direction='left')``);
* schema: one row per option; the scored span is the common *suffix*
  (``direction='right'``), i.e. ``[len - suffix_len, len)``;
* lm: two prompts are rendered (without/with continuation); stock asserts the
  without-continuation tokens are a strict prefix of the with-continuation
  tokens, keeps only the with-continuation row and scores
  ``[len(without), len(with))``.  LM rows are a single row per question with
  ``gold = -1``; scoring is greedy argmax over the span (contract C6).
* representation of alternatives: mc/schema expand to one prepared row per
  option, written consecutively under the same ``question_id`` in original
  answer order (``option`` = index within that group).  Multi-token options
  are scored over their whole ``[score_start, score_end)`` span; single-token
  options of one question share the same predictor state (token
  ``score_start - 1``), which is what makes rank-only scoring well defined
  (C6).  The predictor of token ``i`` is always ``i - 1``; no negative
  predictors exist because ``score_start >= 1`` is enforced.
* crop behavior (stock ``evaluate_example``): when a row exceeds the context
  limit, keep the *last* ``max_context`` tokens and shift the span down by
  the cropped amount.  If the first scored token's predictor (``score_start -
  1``) does not survive the crop (``score_start < 1`` after shifting), the row
  is explicitly *unscorable*: the span is stored empty (``score_start ==
  score_end == 1``) with ``cropped = 1`` and is skipped/recorded by the
  evaluator — never silently scored.  This matches the layout-level crop in
  ``core_eval.layout._crop_row``.
* stock pads right with BOS (``stack_sequences``). ``get_pad_token_id`` resolves
  the tokenizer's declared PAD ID, falling back to BOS when PAD is unavailable.
  Callers pass that effective ID to collation; lengths and masks identify real
  content, including content whose IDs equal PAD, EOS or BOS.

``corebin`` v1 binary layout (little-endian, readable by Python and Rust)::

    header (48 bytes):
      0   8   magic = b"COREBIN\\0"
      8   u32 format_version = 1
      12  u32 n_rows
      16  u32 n_strings
      20  u32 reserved = 0
      24  u64 total_tokens     (= len(token_ids) = row_offsets[n_rows])
      32  u64 strings_bytes    (= string_offsets[n_strings])
      40  u64 total_size       (= exact file size incl. header and trailer)
    token_ids       i32 * total_tokens
    row_offsets     i64 * (n_rows + 1)     # [0]=0, monotonic, [n_rows]=total_tokens
    row_qid         i32 * n_rows           # index into the string table
    row_task        i32 * n_rows
    row_score_start i32 * n_rows
    row_score_end   i32 * n_rows
    row_gold        i32 * n_rows           # -1 for lm rows
    row_cropped     u8  * n_rows           # 0/1
    string_offsets  i64 * (n_strings + 1)  # [0]=0, monotonic, last=strings_bytes
    strings         u8  * strings_bytes    # utf-8
    trailer         32 bytes sha256 of all preceding bytes

Only ``.corebin`` is ever written for prepared content (never a parallel
``.pt``).  Writes are atomic (temp file in the same directory + fsync +
``os.replace`` + directory fsync), so a reader never observes a partial
file; an interrupted write leaves only a ``*.tmp-*.part`` file that is never
read.  A cache entry that fails validation is treated as a miss and is
atomically replaced.  The cache filename embeds the full prepared
fingerprint, so invalidation is by content identity, never by mutable file
sidecar attributes such as mtime.

Prepared-cache fingerprint (sha256 over canonical JSON) = dataset content
identity (manifest ``content_sha256`` + ``fingerprint`` + source repo
revision + config + cap) + tokenizer identity (class, name/revision, vocab
size, resolved special IDs, serialized encoder/settings, added/special tokens)
+ context/crop policy (``max_context``, crop mode) + format/preparation versions
(``corebin/1``, BOS-only preparation v2).  The cache is
looked up BEFORE any parquet parsing or tokenization (only the small
``manifests/<config>.json`` is read); pass a :class:`LoadStats` to observe
the actual call counts.  Rank-only selection (``rank_id``) is deliberately
NOT part of the fingerprint: it never invalidates unchanged full prepared
rows.
"""

from __future__ import annotations

import array
from collections.abc import Mapping
import hashlib
import inspect
import json
import os
import re
import struct
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import torch

from .layout import (
    KINDS,
    MAX_LOGICAL_CONTEXT,
    MAX_ROWS_PER_FORWARD,
    OrdinaryBatch,
    Row,
    RowMeta,
)

# ---------------------------------------------------------------------------
# Format constants (contract C2)
# ---------------------------------------------------------------------------

COREBIN_MAGIC = b"COREBIN\x00"
COREBIN_VERSION = 1
COREBIN_SUFFIX = ".corebin"
HEADER_SIZE = 48
TRAILER_SIZE = 32  # sha256
FORMAT_ID = "corebin/1"
CROP_POLICY = "left-keep-tail"
DEFAULT_MAX_CONTEXT = MAX_LOGICAL_CONTEXT  # 258 (laptop contract)
CONTENT_DIGEST_ID = b"corebin-content/1"

#: stock config name -> stock max_per_task (None = full population, stock -1)
CONFIG_CAPS = {"cap16": 16, "cap500": 500, "full": None}

#: C1 rendered-row columns
COLUMNS = [
    "task", "question_id", "source_index", "type", "prompt",
    "choices", "gold", "full", "demo_ids", "delimiter",
]

_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HUB_REPO = re.compile(r"^[\w.-]+/[\w.-]+$")


class DataError(ValueError):
    """Malformed artifact/cache input, or incompatible config/cap/context."""


class RustUnavailableError(RuntimeError):
    """The Rust reader was requested in strict mode but is not importable."""


# ---------------------------------------------------------------------------
# Rendered rows (C1) and artifact resolution (local dir or pinned Hub snapshot)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RenderedRow:
    """One C1 rendered row (tokenizer-independent dataset artifact)."""

    task: str
    question_id: str
    source_index: int
    type: str  # "mc" | "schema" | "lm"
    prompt: str
    choices: tuple[str, ...]  # mc/schema: fully rendered per-option prompts, original order
    gold: int  # mc/schema gold index; -1 for lm
    full: str  # lm: rendered prompt WITH continuation; "" otherwise
    demo_ids: tuple[str, ...]
    delimiter: str


@dataclass(frozen=True)
class ArtifactRef:
    """A resolved rendered-dataset artifact (local dir or Hub snapshot path)."""

    root: Path
    config: str
    manifest: dict
    parquet_paths: tuple[Path, ...]
    repo_id: str | None
    repo_type: str  # "local" | "dataset"
    revision: str  # manifest source revision (local) or exact Hub commit sha


@dataclass
class LoadStats:
    """Instrumented counters proving what a load actually did."""

    parquet_rows_read: int = 0
    parquet_files_hashed: int = 0
    tokenize_calls: int = 0
    tokenized_sequences: int = 0
    cache_hit: bool = False
    invalid_cache_entries: int = 0
    cache_writes: int = 0
    backend: str = "python"
    fallback_reason: str = ""
    fingerprint: str = ""
    rust_convert_seconds: float = 0.0
    load_seconds: float = 0.0


def load_manifest(root: str | os.PathLike, config: str) -> dict:
    """Read the small per-config manifest (cheap identity read)."""
    mpath = Path(root) / "manifests" / f"{config}.json"
    if not mpath.is_file():
        raise DataError(f"manifest not found: {mpath}")
    try:
        man = json.loads(mpath.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise DataError(f"manifest {mpath} is not valid JSON: {e}") from e
    if not isinstance(man, dict):
        raise DataError(f"manifest {mpath} must be a JSON object")
    return man


#: resolved Hub snapshot paths, reused instead of re-downloading
_SNAPSHOT_PATHS: dict[tuple[str, str], str] = {}


def _resolve_hub_snapshot(repo_id: str, revision: str, cache_dir: str | None) -> str:
    """Revision-pinned Hub snapshot via dataset APIs only (never model_info).

    Verifies the repository type with ``HfApi.dataset_info`` (which 404s for
    model repos), requires an exact immutable 40-hex commit sha, then reuses
    the local snapshot path on subsequent calls.
    """
    from huggingface_hub import DatasetInfo, HfApi, snapshot_download

    if not _HEX40.match(revision or ""):
        raise DataError(
            f"Hub dataset loads require an exact immutable 40-hex revision, got {revision!r}"
        )
    key = (repo_id, revision)
    if key in _SNAPSHOT_PATHS:
        return _SNAPSHOT_PATHS[key]
    api = HfApi()
    info = api.dataset_info(repo_id, revision=revision)  # dataset API, not model_info
    if not isinstance(info, DatasetInfo):
        raise DataError(f"{repo_id!r} is not a dataset repository (repo_type='dataset')")
    sha = getattr(info, "sha", None)
    if sha is not None and sha != revision:
        raise DataError(f"dataset_info sha {sha} != requested revision {revision}")
    path = snapshot_download(
        repo_id=repo_id, repo_type="dataset", revision=revision, cache_dir=cache_dir
    )
    _SNAPSHOT_PATHS[key] = path
    return path


def resolve_artifact(
    source: str | os.PathLike,
    config: str = "full",
    *,
    revision: str | None = None,
    hub_cache_dir: str | None = None,
) -> ArtifactRef:
    """Resolve a rendered artifact from a local dir or a pinned Hub snapshot.

    ``source`` is either an existing local artifact directory (with
    ``manifests/<config>.json`` and ``data/<config>/*.parquet``) or a Hub
    dataset repo id ``"owner/name"``, in which case an exact immutable
    ``revision`` (40-hex commit sha) is mandatory and the snapshot is fetched
    with ``repo_type="dataset"`` and the resolved path is reused.
    """
    if config not in CONFIG_CAPS:
        raise DataError(f"unknown config {config!r}; expected one of {sorted(CONFIG_CAPS)}")
    p = Path(str(source))
    if p.is_dir():
        root, repo_id, repo_type = p, None, "local"
        rev = None
    else:
        s = str(source)
        if not _HUB_REPO.match(s):
            raise DataError(
                f"source {s!r} is neither an existing local artifact dir nor a Hub "
                "dataset repo id 'owner/name'"
            )
        if revision is None:
            raise DataError("Hub dataset source requires an exact immutable `revision`")
        root = Path(_resolve_hub_snapshot(s, revision, hub_cache_dir))
        repo_id, repo_type = s, "dataset"
        rev = revision
    man = load_manifest(root, config)
    if man.get("config") != config:
        raise DataError(
            f"artifact manifest config {man.get('config')!r} != requested config {config!r}"
        )
    files = man.get("files") or []
    parquet_paths = tuple(root / e["path"] for e in files if str(e.get("path", "")).endswith(".parquet"))
    if not parquet_paths:
        # fall back to the standard layout if the manifest lists no parquet files
        ddir = root / "data" / config
        if ddir.is_dir():
            parquet_paths = tuple(sorted(ddir.glob("*.parquet")))
    if not parquet_paths:
        raise DataError(f"no parquet shards found for config {config!r} under {root}")
    missing = [str(pp) for pp in parquet_paths if not pp.is_file()]
    if missing:
        raise DataError(f"manifest lists missing parquet files: {missing}")
    src = man.get("source") or {}
    if rev is None:
        rev = str(src.get("revision") or "")
    return ArtifactRef(
        root=root,
        config=config,
        manifest=man,
        parquet_paths=parquet_paths,
        repo_id=repo_id,
        repo_type=repo_type,
        revision=rev,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_rendered_rows(artifact: ArtifactRef, stats: LoadStats | None = None) -> Iterator[RenderedRow]:
    """Stream C1 rows from the artifact's parquet shards (cold path only).

    On the cold path each shard's sha256 is verified against the manifest
    first (tamper detection); on a warm cache hit this function is never
    called.  ``stats.parquet_rows_read`` counts actual parsed rows.
    """
    import pyarrow.parquet as pq

    manifest_files = {e.get("path"): e.get("sha256") for e in artifact.manifest.get("files", [])}
    for pp in artifact.parquet_paths:
        rel = str(pp.relative_to(artifact.root))
        want = manifest_files.get(rel)
        if want is not None:
            got = _sha256_file(pp)
            if stats is not None:
                stats.parquet_files_hashed += 1
            if got != want:
                raise DataError(f"parquet shard {rel} sha256 mismatch: manifest {want} != actual {got}")
        table = pq.read_table(pp, columns=COLUMNS)
        for rec in table.to_pylist():
            if stats is not None:
                stats.parquet_rows_read += 1
            yield RenderedRow(
                task=str(rec["task"]),
                question_id=str(rec["question_id"]),
                source_index=int(rec["source_index"]),
                type=str(rec["type"]),
                prompt=str(rec["prompt"]),
                choices=tuple(str(c) for c in (rec.get("choices") or [])),
                gold=int(rec["gold"]),
                full=str(rec.get("full") or ""),
                demo_ids=tuple(str(d) for d in (rec.get("demo_ids") or [])),
                delimiter=str(rec.get("delimiter") or " "),
            )


# ---------------------------------------------------------------------------
# Tokenizer identity + prepared-cache fingerprint
# ---------------------------------------------------------------------------


def _special_token_id(tokenizer, name: str) -> int | None:
    getter = getattr(tokenizer, f"get_{name}_token_id", None)
    value = getter() if callable(getter) else getattr(tokenizer, f"{name}_token_id", None)
    return int(value) if value is not None else None


def get_bos_token_id(tokenizer) -> int:
    """Resolve required BOS through a native getter or Hugging Face ID."""
    value = _special_token_id(tokenizer, "bos")
    if value is None:
        raise DataError("tokenizer must define a BOS token ID")
    return value


def get_eos_token_id(tokenizer) -> int | None:
    """Resolve optional EOS without adding it to prepared text."""
    return _special_token_id(tokenizer, "eos")


def get_pad_token_id(tokenizer) -> int:
    """Physical padding uses the declared PAD ID, falling back to BOS."""
    value = _special_token_id(tokenizer, "pad")
    return get_bos_token_id(tokenizer) if value is None else value


def _encoding_state(tokenizer):
    hook = getattr(tokenizer, "core_eval_tokenizer_identity", None)
    if callable(hook):
        return hook()
    for attribute in ("backend_tokenizer", "enc", "main"):
        encoder = getattr(tokenizer, attribute, None)
        if callable(getattr(encoder, "to_str", None)):
            return {"backend": json.loads(encoder.to_str())}
        if encoder is not None and all(hasattr(encoder, key) for key in ("_mergeable_ranks", "_special_tokens", "_pat_str")):
            return {"pattern": encoder._pat_str,
                    "ranks": sorted((key.hex(), value) for key, value in encoder._mergeable_ranks.items()),
                    "special": encoder._special_tokens}
    return None


def tokenizer_identity(tokenizer) -> dict:
    """Tokenizer metadata plus encoding state, without tokenizing text.

    Custom tokenizers may supply ``core_eval_tokenizer_identity()`` returning
    JSON-serializable state that identifies their complete encoding behavior.
    Returning None disables persistent prepared-cache reuse.
    """
    ident: dict = {"class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"}
    ident["name_or_path"] = str(getattr(tokenizer, "name_or_path", "") or "")
    init_kwargs = getattr(tokenizer, "init_kwargs", None)
    ident["revision"] = (
        init_kwargs.get("revision") if isinstance(init_kwargs, dict) else None
    )
    try:
        ident["vocab_size"] = int(len(tokenizer))
    except Exception:
        ident["vocab_size"] = int(getattr(tokenizer, "vocab_size", -1))

    ident["bos_id"] = get_bos_token_id(tokenizer)
    ident["eos_id"] = get_eos_token_id(tokenizer)
    ident["pad_id"] = _special_token_id(tokenizer, "pad")
    ident["unk_id"] = _special_token_id(tokenizer, "unk")
    ident["mask_id"] = _special_token_id(tokenizer, "mask")
    ident["split_special_tokens"] = getattr(tokenizer, "split_special_tokens", None)
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if added:
        try:
            ident["added_tokens"] = {str(k): str(v.content) for k, v in sorted(added.items())}
        except Exception:
            ident["added_tokens"] = str(added)
    special = getattr(tokenizer, "special_tokens_map", None)
    if special:
        try:
            ident["special_tokens_map"] = {str(k): str(v) for k, v in sorted(special.items())}
        except Exception:
            ident["special_tokens_map"] = str(special)
    ident["encoding_state"] = _encoding_state(tokenizer)
    return ident


def tokenizer_encoding_fingerprint(tokenizer, identity: dict | None = None) -> str:
    """Immutable preparation semantics, independent of cosmetic wrapper metadata.

    Opaque encoders retain only their known special IDs/settings; this cannot
    establish compatibility of encoding behavior they do not expose.
    """
    if identity is None:
        identity = tokenizer_identity(tokenizer)
    semantic = {key: identity[key] for key in (
        "encoding_state", "bos_id", "eos_id", "pad_id", "unk_id", "mask_id", "split_special_tokens"
    )}
    if (not callable(getattr(tokenizer, "core_eval_tokenizer_identity", None))
            and callable(getattr(getattr(tokenizer, "backend_tokenizer", None), "to_str", None))):
        encoder = _batch_encoder(tokenizer, required=False)
        if encoder is None or encoder[1] == "add_special_tokens":
            # HF resets these options, and a preloaded-only wrapper need not expose encoding.
            semantic["encoding_state"] = {"backend": {
                key: value for key, value in identity["encoding_state"]["backend"].items()
                if key not in ("padding", "truncation")
            }}
    return _json_hash(semantic)


def tokenizer_fingerprint(tokenizer) -> str:
    """sha256 hex of the canonical tokenizer identity."""
    return _json_hash(tokenizer_identity(tokenizer))


def _json_hash(value) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def prepared_fingerprint(
    manifest: dict,
    config: str,
    tokenizer,
    *,
    max_context: int = DEFAULT_MAX_CONTEXT,
    crop_policy: str = CROP_POLICY,
    format_id: str = FORMAT_ID,
) -> str:
    """sha256 fingerprint of everything that changes prepared token IDs/spans.

    Dataset content/config/revision + tokenizer identity + context/crop
    policy + format version.  Rank-only selection is intentionally excluded.
    """
    return _prepared_fingerprint(manifest, config, tokenizer_identity(tokenizer),
                                 max_context, crop_policy, format_id)


def _prepared_fingerprint(manifest, config, identity, max_context,
                          crop_policy=CROP_POLICY, format_id=FORMAT_ID):
    src = manifest.get("source") or {}
    payload = {
        "format": format_id,
        "preparation_version": 2,
        "dataset": {
            "content_sha256": manifest.get("content_sha256"),
            "fingerprint": manifest.get("fingerprint"),
            "config": manifest.get("config", config),
            "cap": manifest.get("cap"),
            "source_repo": src.get("repo"),
            "source_revision": src.get("revision"),
            "bundle_content_hash": src.get("content_hash"),
        },
        "tokenizer_sha256": _json_hash(identity),
        "context": {"max_context": int(max_context), "crop": crop_policy},
    }
    return _json_hash(payload)


def default_cache_dir() -> Path:
    env = os.environ.get("CORE_EVAL_CACHE_DIR")
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "core_eval" / "prepared"


# ---------------------------------------------------------------------------
# Stock tokenization (nanochat core_eval.py @ 92d63d4) and preparation
# ---------------------------------------------------------------------------


def _batch_encoder(tokenizer, *, required=True):
    """Select only demonstrated explicit no-automatic-specials interfaces."""
    def accepts(method, keyword):
        if not callable(method):
            return False
        try:
            parameter = inspect.signature(method).parameters.get(keyword)
        except (TypeError, ValueError):
            return False
        return parameter is not None and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)

    batch = getattr(tokenizer, "encode_batch", None)
    if accepts(batch, "prepend_bos"):
        return batch, "prepend_bos"
    for method in (tokenizer, getattr(tokenizer, "encode", None)):
        if accepts(method, "prepend"):
            return method, "prepend"
    if accepts(tokenizer, "add_special_tokens"):
        return tokenizer, "add_special_tokens"
    if required:
        raise DataError("tokenizer needs an explicit prepend, encode_batch(prepend_bos), or add_special_tokens interface")
    return None


def _encode_batch(tokenizer, prompts: Sequence[str], bos: int, stats: LoadStats | None, *, encoding=None) -> list[list[int]]:
    """Encode content without automatic specials, then insert exactly one BOS.

    Content special IDs are preserved, including legitimate BOS/EOS repeats.
    Stock ``prepend=None`` and native ``prepend_bos=False`` request raw content;
    Hugging Face ``add_special_tokens=False`` disables BOS/EOS postprocessors.
    """
    encoder, keyword = encoding if encoding is not None else _batch_encoder(tokenizer)
    prompts = [str(prompt) for prompt in prompts]
    if stats is not None:
        stats.tokenize_calls += 1
        stats.tokenized_sequences += len(prompts)
    encoded = encoder(prompts, **{keyword: None if keyword == "prepend" else False})
    try:
        sequences = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
        out = [[bos] + [int(token) for token in
                       (sequence["input_ids"] if isinstance(sequence, Mapping) else sequence)]
               for sequence in sequences]
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise DataError("tokenizer batch encoding must return token-ID sequences") from error
    if len(out) != len(prompts):
        raise DataError("tokenizer batch encoding returned a different number of sequences")
    return out


def _common_prefix_len(seqs: Sequence[Sequence[int]]) -> int:
    """Stock ``find_common_length(direction='left')``."""
    if not seqs:
        return 0
    min_len = min(len(s) for s in seqs)
    for i in range(min_len):
        t = seqs[0][i]
        if any(s[i] != t for s in seqs):
            return i
    return min_len


def _common_suffix_len(seqs: Sequence[Sequence[int]]) -> int:
    """Stock ``find_common_length(direction='right')``."""
    if not seqs:
        return 0
    min_len = min(len(s) for s in seqs)
    for i in range(1, min_len + 1):
        t = seqs[0][-i]
        if any(s[-i] != t for s in seqs):
            return i - 1
    return min_len


def _crop_span(n: int, s: int, e: int, max_context: int) -> tuple[int, int, int, int]:
    """Stock crop: keep the last ``max_context`` tokens, shift the span.

    Returns ``(new_len, s, e, cropped)``.  If the predictor of the first
    scored token does not survive (``s < 1`` after the shift) the span is
    stored empty at 1 (explicitly unscorable), never silently scored.
    """
    cropped = 0
    if n > max_context:
        shift = n - max_context
        n = max_context
        s -= shift
        e -= shift
        cropped = 1
    if s < 1 or e < s:
        s = e = 1
    return n, s, e, cropped


@dataclass
class PreparedData:
    """In-memory flat prepared records (what gets serialized to corebin)."""

    token_ids: list[int] = field(default_factory=list)
    row_offsets: list[int] = field(default_factory=list)  # len n_rows+1
    qid_idx: list[int] = field(default_factory=list)
    task_idx: list[int] = field(default_factory=list)
    score_start: list[int] = field(default_factory=list)
    score_end: list[int] = field(default_factory=list)
    gold: list[int] = field(default_factory=list)
    cropped: list[int] = field(default_factory=list)
    strings: list[str] = field(default_factory=list)
    question_ids: list[str] = field(default_factory=list)  # per row, decoded
    tasks: list[str] = field(default_factory=list)
    options: list[int] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.row_offsets:
            self.row_offsets = [0]

    @property
    def n_rows(self) -> int:
        return len(self.row_offsets) - 1


def prepare_rows(
    rows: Iterable[RenderedRow],
    tokenizer,
    *,
    max_context: int = DEFAULT_MAX_CONTEXT,
    stats: LoadStats | None = None,
) -> PreparedData:
    """Tokenize rendered C1 rows exactly as stock and build flat records.

    mc/schema -> one row per option (original answer order); lm -> one row
    with span ``[len(without), len(with))``.  Rows are cropped to
    ``max_context`` with the stock left-crop; unscorable spans are stored
    empty.  BOS is preserved (prepended to every row).
    """
    if max_context < 1:
        raise DataError(f"max_context must be >= 1, got {max_context}")
    bos = get_bos_token_id(tokenizer)
    encoding = _batch_encoder(tokenizer)
    data = PreparedData()
    str_index: dict[str, int] = {}

    def intern(s: str) -> int:
        i = str_index.get(s)
        if i is None:
            i = len(data.strings)
            str_index[s] = i
            data.strings.append(s)
        return i

    for row in rows:
        kind = row.type
        if kind not in KINDS:
            raise DataError(f"unknown rendered row type {kind!r}; expected one of {KINDS}")
        if kind in ("mc", "schema"):
            if not row.choices:
                raise DataError(f"{row.question_id}: {kind} row has no choices")
            if not 0 <= row.gold < len(row.choices):
                raise DataError(
                    f"{row.question_id}: gold {row.gold} out of range for {len(row.choices)} choices"
                )
            toks = _encode_batch(tokenizer, list(row.choices), bos, stats, encoding=encoding)
            if kind == "mc":
                cp = _common_prefix_len(toks)
                spans = [(cp, len(t)) for t in toks]
            else:
                sf = _common_suffix_len(toks)
                spans = [(len(t) - sf, len(t)) for t in toks]
            row_tokens = toks
        else:  # lm
            wo, wi = _encode_batch(tokenizer, [row.prompt, row.full], bos, stats, encoding=encoding)
            if not (len(wo) < len(wi) and wi[: len(wo)] == wo):
                raise DataError(
                    f"{row.question_id}: stock LM prefix assertion failed: the "
                    "without-continuation tokens must be a strict prefix of the "
                    "with-continuation tokens"
                )
            row_tokens = [wi]
            spans = [(len(wo), len(wi))]
        qid_i = intern(row.question_id)
        task_i = intern(row.task)
        for option, (t_ids, (s, e)) in enumerate(zip(row_tokens, spans)):
            n = len(t_ids)
            n, s, e, cropped = _crop_span(n, s, e, max_context)
            if not 1 <= s <= e <= n:
                raise DataError(
                    f"{row.question_id}: invalid span [{s}, {e}) for row length {n}"
                )
            # when cropped, _crop_span reduced n to max_context: keep the last n tokens
            data.token_ids.extend(t_ids[-n:])
            data.row_offsets.append(len(data.token_ids))
            data.qid_idx.append(qid_i)
            data.task_idx.append(task_i)
            data.score_start.append(s)
            data.score_end.append(e)
            data.gold.append(int(row.gold))
            data.cropped.append(cropped)
            data.question_ids.append(row.question_id)
            data.tasks.append(row.task)
            data.options.append(option)
            data.kinds.append(kind)
    return data


# ---------------------------------------------------------------------------
# corebin v1 serialization (Python reference writer/reader)
# ---------------------------------------------------------------------------


def _le_bytes(typecode: str, values: Sequence[int]) -> bytes:
    a = array.array(typecode, values)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def corebin_size(n_rows: int, n_strings: int, total_tokens: int, strings_bytes: int) -> int:
    return (
        HEADER_SIZE
        + 4 * total_tokens
        + 8 * (n_rows + 1)
        + 4 * 5 * n_rows
        + 1 * n_rows
        + 8 * (n_strings + 1)
        + strings_bytes
        + TRAILER_SIZE
    )


def corebin_bytes(data: PreparedData) -> bytes:
    """Serialize flat records to corebin v1 bytes (header + sections + sha256)."""
    n_rows = data.n_rows
    strings_enc = [s.encode("utf-8") for s in data.strings]
    strings_b = b"".join(strings_enc)
    n_strings = len(data.strings)
    total_tokens = len(data.token_ids)
    total_size = corebin_size(n_rows, n_strings, total_tokens, len(strings_b))
    header = struct.pack(
        "<8sIIIIQQQ",
        COREBIN_MAGIC,
        COREBIN_VERSION,
        n_rows,
        n_strings,
        0,
        total_tokens,
        len(strings_b),
        total_size,
    )
    soffs = [0]
    acc = 0
    for b in strings_enc:
        acc += len(b)
        soffs.append(acc)
    parts = [
        header,
        _le_bytes("i", data.token_ids),
        _le_bytes("q", data.row_offsets),
        _le_bytes("i", data.qid_idx),
        _le_bytes("i", data.task_idx),
        _le_bytes("i", data.score_start),
        _le_bytes("i", data.score_end),
        _le_bytes("i", data.gold),
        _le_bytes("B", data.cropped),
        _le_bytes("q", soffs),
        strings_b,
    ]
    payload = b"".join(parts)
    trailer = hashlib.sha256(payload).digest()
    return payload + trailer


def write_corebin(path: str | os.PathLike, data: PreparedData) -> Path:
    """Atomically write corebin v1 (temp file + fsync + os.replace + dir fsync).

    Concurrent readers only ever see a complete old or new file; an
    interrupted write leaves a ``*.tmp-*.part`` file that is never read.
    Only ``.corebin`` is written — never a parallel ``.pt``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = corebin_bytes(data)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        tmp = None
        dfd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)
    return path


def _parse_corebin(raw: bytes, *, max_context: int | None) -> PreparedData:
    """Validate and decode corebin v1 bytes (strict; raises DataError)."""
    if len(raw) < HEADER_SIZE + TRAILER_SIZE:
        raise DataError(f"corebin too small: {len(raw)} bytes")
    magic, version, n_rows, n_strings, reserved, total_tokens, strings_bytes, total_size = struct.unpack(
        "<8sIIIIQQQ", raw[:HEADER_SIZE]
    )
    if magic != COREBIN_MAGIC:
        raise DataError(f"bad magic {magic!r}")
    if version != COREBIN_VERSION:
        raise DataError(f"unsupported corebin version {version}")
    if reserved != 0:
        raise DataError(f"reserved header field must be 0, got {reserved}")
    if total_size != len(raw):
        raise DataError(f"size mismatch: header total_size {total_size} != file size {len(raw)} (truncated/incomplete?)")
    if hashlib.sha256(raw[:-TRAILER_SIZE]).digest() != raw[-TRAILER_SIZE:]:
        raise DataError("integrity check failed: sha256 trailer mismatch")
    expected = corebin_size(n_rows, n_strings, total_tokens, strings_bytes)
    if expected != total_size:
        raise DataError(f"inconsistent header counts: sections need {expected} bytes, header says {total_size}")
    if n_rows < 0 or n_strings < 0 or total_tokens < 0 or strings_bytes < 0:
        raise DataError("negative counts in header")

    off = HEADER_SIZE

    def take(nbytes: int) -> bytes:
        nonlocal off
        if off + nbytes > len(raw) - TRAILER_SIZE:
            raise DataError("section overruns file")
        b = raw[off : off + nbytes]
        off += nbytes
        return b

    def i32s(count: int) -> list[int]:
        b = take(4 * count)
        a = array.array("i")
        a.frombytes(b)
        if sys.byteorder != "little":
            a.byteswap()
        return list(a)

    def i64s(count: int) -> list[int]:
        b = take(8 * count)
        a = array.array("q")
        a.frombytes(b)
        if sys.byteorder != "little":
            a.byteswap()
        return list(a)

    token_ids = i32s(total_tokens)
    row_offsets = i64s(n_rows + 1)
    qid_idx = i32s(n_rows)
    task_idx = i32s(n_rows)
    score_start = i32s(n_rows)
    score_end = i32s(n_rows)
    gold = i32s(n_rows)
    cropped_b = take(n_rows)
    soffs = i64s(n_strings + 1)
    strings_raw = take(strings_bytes)
    if off != len(raw) - TRAILER_SIZE:
        raise DataError("trailing bytes before integrity trailer")

    # ---- bounds/validation ----
    if row_offsets[0] != 0 or row_offsets[-1] != total_tokens:
        raise DataError("row_offsets must start at 0 and end at total_tokens")
    for i in range(n_rows):
        if row_offsets[i + 1] < row_offsets[i]:
            raise DataError(f"row_offsets not monotonic at row {i}")
    if soffs[0] != 0 or soffs[-1] != strings_bytes:
        raise DataError("string_offsets must start at 0 and end at strings_bytes")
    for i in range(n_strings):
        if soffs[i + 1] < soffs[i]:
            raise DataError(f"string_offsets not monotonic at {i}")
    try:
        strings = [strings_raw[soffs[i] : soffs[i + 1]].decode("utf-8") for i in range(n_strings)]
    except UnicodeDecodeError as e:
        raise DataError(f"string table is not valid utf-8: {e}") from e
    if any(not s for s in strings):
        raise DataError("string table contains an empty string")
    options: list[int] = []
    last_qid = -1
    qid_seen: set[int] = set()
    for i in range(n_rows):
        a, b = row_offsets[i], row_offsets[i + 1]
        n = b - a
        if n < 1:
            raise DataError(f"row {i} is empty")
        if max_context is not None and n > max_context:
            raise DataError(
                f"row {i} has {n} tokens > max_context {max_context}: cache incompatible with context policy"
            )
        s, e = score_start[i], score_end[i]
        if not 1 <= s <= e <= n:
            raise DataError(
                f"row {i}: invalid score span [{s}, {e}) for length {n} "
                "(need 1 <= score_start <= score_end <= len; predictor of token i is i-1)"
            )
        g = gold[i]
        if g < -1:
            raise DataError(f"row {i}: gold {g} < -1")
        c = cropped_b[i]
        if c not in (0, 1):
            raise DataError(f"row {i}: cropped must be 0/1, got {c}")
        qi, ti = qid_idx[i], task_idx[i]
        if not 0 <= qi < n_strings or not 0 <= ti < n_strings:
            raise DataError(f"row {i}: string index out of bounds (qid={qi}, task={ti}, n_strings={n_strings})")
        for tok in token_ids[a:b]:
            if tok < 0:
                raise DataError(f"row {i}: negative token id {tok}")
        if qi == last_qid:
            options.append(options[-1] + 1)
        else:
            if qi in qid_seen:
                raise DataError(f"row {i}: question_id string index {qi} is non-contiguous (answer order broken)")
            qid_seen.add(qi)
            last_qid = qi
            options.append(0)
    data = PreparedData(
        token_ids=token_ids,
        row_offsets=row_offsets,
        qid_idx=qid_idx,
        task_idx=task_idx,
        score_start=score_start,
        score_end=score_end,
        gold=gold,
        cropped=list(cropped_b),
        strings=strings,
        question_ids=[strings[q] for q in qid_idx],
        tasks=[strings[t] for t in task_idx],
        options=options,
        kinds=[""] * n_rows,
    )
    return data


class PreparedDataset:
    """Validated prepared records decoded from corebin v1 (flat arrays).

    Flat int32/int64/uint8 arrays feed collation directly without
    reconstructing nested Python lists.  ``task_types`` (from the artifact
    manifest, part of the pinned dataset identity) maps task -> kind.
    """

    def __init__(
        self,
        data: PreparedData,
        *,
        task_types: dict[str, str] | None = None,
        source: str = "",
        raw: bytes | None = None,
    ) -> None:
        self._data = data
        self.task_types = dict(task_types or {})
        self.source = source
        self._raw = raw
        # filled by load_prepared from the artifact manifest (cheap identity
        # read, available on warm cache hits too): per-task type/N_t/baseline
        # so downstream (E1) can aggregate without touching raw rendered rows
        self.config: str = ""
        self.task_table: list[dict] = []
        # Known only for load_prepared; direct corebin readers cannot infer these.
        self.preparation_encoding_fingerprint: str | None = None
        self.preparation_bos_token_id: int | None = None
        self.preparation_max_context: int | None = None
        # manifest content identity (also available on warm cache hits): lets
        # R2 validate a rank sidecar's dataset fingerprint without any parquet
        self.manifest_fingerprint: str = ""
        self.manifest_content_sha256: str = ""
        self.manifest_rank_text_sha256: str = ""
        d = data
        self.n_rows = d.n_rows
        self.strings = d.strings
        self.question_ids = d.question_ids
        self.tasks = d.tasks
        self.options = d.options
        self.kinds = list(d.kinds)
        self.token_ids = self._tensor("i", d.token_ids)
        self.row_offsets = self._tensor("q", d.row_offsets)
        self.score_start = self._tensor("i", d.score_start)
        self.score_end = self._tensor("i", d.score_end)
        self.gold = self._tensor("i", d.gold)
        self.cropped = self._tensor("B", d.cropped)
        self.qid_idx = self._tensor("i", d.qid_idx)
        self.task_idx = self._tensor("i", d.task_idx)

    @staticmethod
    def _tensor(typecode: str, values: Sequence[int]) -> torch.Tensor:
        dtype = {"i": torch.int32, "q": torch.int64, "B": torch.uint8}[typecode]
        return torch.tensor(list(values), dtype=dtype)

    # -- accessors ---------------------------------------------------------
    def row_lengths(self) -> torch.Tensor:
        return (self.row_offsets[1:] - self.row_offsets[:-1]).to(torch.int32)

    def kind_of(self, i: int) -> str:
        k = self.kinds[i]
        if k:
            return k
        task = self.tasks[i]
        k = self.task_types.get(task)
        if k is None:
            raise DataError(f"task {task!r} has no known type; pass task_types from the manifest")
        return k

    def row(self, i: int) -> Row:
        a, b = int(self.row_offsets[i]), int(self.row_offsets[i + 1])
        return Row(
            question_id=self.question_ids[i],
            option=int(self.options[i]),
            kind=self.kind_of(i),
            token_ids=self.token_ids[a:b].tolist(),
            score_start=int(self.score_start[i]),
            score_end=int(self.score_end[i]),
            gold=int(self.gold[i]),
            task=self.tasks[i],
            cropped=bool(int(self.cropped[i])),
        )

    def rows(self) -> list[Row]:
        """Materialize layout Rows (C2 -> C3) for ``layout.plan_*``."""
        return [self.row(i) for i in range(self.n_rows)]

    def batch(
        self,
        indices: Sequence[int],
        *,
        pad_token_id: int,
        max_rows: int = MAX_ROWS_PER_FORWARD,
        max_tokens: int = 1024,
        max_context: int = DEFAULT_MAX_CONTEXT,
    ) -> OrdinaryBatch:
        """Collate flat records into a right-padded OrdinaryBatch.

        Same semantics as ``layout._make_ordinary`` but built directly from
        the flat corebin arrays (no per-row Python token lists).
        """
        idx = [int(i) for i in indices]
        if not idx:
            raise DataError("batch needs at least one row index")
        if len(idx) > max_rows:
            raise DataError(f"{len(idx)} rows > max_rows {max_rows}")
        lens = [int(self.row_offsets[i + 1] - self.row_offsets[i]) for i in idx]
        width = max(lens)
        if width > max_context:
            raise DataError(f"row width {width} > max_context {max_context}")
        logical = sum(lens)
        if logical > max_tokens:
            raise DataError(f"{logical} logical tokens > max_tokens {max_tokens}")
        n = len(idx)
        input_ids = torch.full((n, width), int(pad_token_id), dtype=torch.int32)
        positions = torch.arange(width, dtype=torch.int32).repeat(n, 1)
        mask = torch.zeros((n, width), dtype=torch.bool)
        spans = torch.zeros((n, 2), dtype=torch.int32)
        meta: list[RowMeta] = []
        for r, i in enumerate(idx):
            L = lens[r]
            a, b = int(self.row_offsets[i]), int(self.row_offsets[i + 1])
            input_ids[r, :L] = self.token_ids[a:b]
            mask[r, :L] = True
            spans[r, 0] = int(self.score_start[i])
            spans[r, 1] = int(self.score_end[i])
            meta.append(
                RowMeta(
                    question_id=self.question_ids[i],
                    option=int(self.options[i]),
                    kind=self.kind_of(i),
                    gold=int(self.gold[i]),
                    task=self.tasks[i],
                    cropped=bool(int(self.cropped[i])),
                    original_length=L,
                    score_start=int(self.score_start[i]),
                    score_end=int(self.score_end[i]),
                    segment=r,
                )
            )
        return OrdinaryBatch(
            input_ids=input_ids,
            positions=positions,
            attention_mask=mask,
            score_spans=spans,
            row_meta=meta,
            width=width,
            logical_tokens=logical,
            pad_token_id=int(pad_token_id),
            max_rows=max_rows,
            max_tokens=max_tokens,
            max_context=max_context,
        )

    # -- cross-language digest --------------------------------------------
    def content_digest(self) -> str:
        """sha256 over the canonical decoded-record encoding.

        Identical algorithm in the Rust reader; equal digests prove Python
        and Rust decoded the same bytes to the same semantics.
        """
        h = hashlib.sha256()
        h.update(CONTENT_DIGEST_ID)
        h.update(struct.pack("<II", self.n_rows, len(self.strings)))
        for s in self.strings:
            b = s.encode("utf-8")
            h.update(struct.pack("<I", len(b)))
            h.update(b)
        tok_bytes = _le_bytes("i", self._data.token_ids)
        for i in range(self.n_rows):
            q = self.question_ids[i].encode("utf-8")
            t = self.tasks[i].encode("utf-8")
            a, b = int(self.row_offsets[i]), int(self.row_offsets[i + 1])
            n = b - a
            h.update(struct.pack("<I", len(q)))
            h.update(q)
            h.update(struct.pack("<I", len(t)))
            h.update(t)
            h.update(
                struct.pack(
                    "<iiiiBi",
                    int(self.options[i]),
                    int(self.score_start[i]),
                    int(self.score_end[i]),
                    int(self.gold[i]),
                    int(self.cropped[i]),
                    n,
                )
            )
            h.update(tok_bytes[4 * a : 4 * b])
        return h.hexdigest()

    def file_sha256(self) -> str:
        if self._raw is None:
            raise DataError("raw bytes not retained by this reader")
        return hashlib.sha256(self._raw).hexdigest()


def read_prepared(
    path: str | os.PathLike,
    *,
    max_context: int | None = DEFAULT_MAX_CONTEXT,
    task_types: dict[str, str] | None = None,
) -> PreparedDataset:
    """Read + strictly validate a corebin v1 file (Python reference reader).

    Validates magic, format version, exact size, section bounds, offsets,
    spans (``1 <= score_start <= score_end <= row_len``), string indices,
    utf-8, question grouping (answer order) and the sha256 integrity
    trailer.  Any violation raises :class:`DataError`.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise DataError(f"cannot read {path}: {e}") from e
    data = _parse_corebin(raw, max_context=max_context)
    ds = PreparedDataset(data, task_types=task_types, source=str(path), raw=raw)
    # fill kinds from task_types when available
    if task_types:
        ds.kinds = [task_types.get(t, "") for t in ds.tasks]
    return ds


# ---------------------------------------------------------------------------
# Rust reader integration (mandatory deliverable lives in rust/)
# ---------------------------------------------------------------------------


def rust_module_available() -> bool:
    """True if the compiled Rust extension module ``corebin_py`` is importable.

    Uses the same loader as :func:`read_prepared_rust` (honors
    ``CORE_EVAL_RUST_MODULE_DIR``), so "importable" and "invoked" report the
    same module.
    """
    try:
        _load_rust_module()
        return True
    except Exception:
        return False


def _load_rust_module():
    import importlib

    extra = os.environ.get("CORE_EVAL_RUST_MODULE_DIR")
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    return importlib.import_module("corebin_py")


def read_prepared_rust(
    path: str | os.PathLike,
    *,
    max_context: int | None = DEFAULT_MAX_CONTEXT,
    task_types: dict[str, str] | None = None,
    strict: bool = False,
    stats: LoadStats | None = None,
) -> PreparedDataset:
    """Read corebin via the Rust extension module (importable path).

    In ``strict`` mode a missing extension raises :class:`RustUnavailableError`
    — strict Rust never silently falls back to Python.  Otherwise the Python
    reference reader is used and the fallback is recorded in ``stats``.
    """
    t0 = time.perf_counter()
    try:
        mod = _load_rust_module()
    except Exception as e:
        if strict:
            raise RustUnavailableError(
                f"strict Rust reader requested but the corebin_py extension is not importable: {e}"
            ) from e
        if stats is not None:
            stats.backend = "python"
            stats.fallback_reason = f"rust extension unavailable: {e}"
        return read_prepared(path, max_context=max_context, task_types=task_types)
    try:
        payload = mod.read(str(path))  # dict of flat lists + digests, converted in Rust
    except ValueError as e:
        raise DataError(f"cannot read prepared cache {path}: {e}") from e
    if stats is not None:
        stats.backend = "rust"
        stats.rust_convert_seconds = time.perf_counter() - t0
    data = PreparedData(
        token_ids=[int(t) for t in payload["token_ids"]],
        row_offsets=[int(x) for x in payload["row_offsets"]],
        qid_idx=[int(x) for x in payload["qid_idx"]],
        task_idx=[int(x) for x in payload["task_idx"]],
        score_start=[int(x) for x in payload["score_start"]],
        score_end=[int(x) for x in payload["score_end"]],
        gold=[int(x) for x in payload["gold"]],
        cropped=[int(x) for x in payload["cropped"]],
        strings=[str(s) for s in payload["strings"]],
        question_ids=[str(s) for s in payload["question_ids"]],
        tasks=[str(s) for s in payload["tasks"]],
        options=[int(x) for x in payload["options"]],
        kinds=[""] * int(payload["n_rows"]),
    )
    ds = PreparedDataset(data, task_types=task_types, source=f"rust:{path}", raw=Path(path).read_bytes())
    if task_types:
        ds.kinds = [task_types.get(t, "") for t in ds.tasks]
    # enforce max_context on the Rust path too (same compatibility check)
    if max_context is not None:
        mx = int(ds.row_lengths().max()) if ds.n_rows else 0
        if mx > max_context:
            raise DataError(f"row length {mx} > max_context {max_context}: cache incompatible")
    # cross-check: Rust-computed digest must equal Python-computed digest
    rust_digest = str(payload.get("content_digest", ""))
    py_digest = ds.content_digest()
    if rust_digest and rust_digest != py_digest:
        raise DataError(f"Rust/Python content digest mismatch: {rust_digest} != {py_digest}")
    return ds


def read_prepared_via_cli(
    bin_path: str | os.PathLike,
    path: str | os.PathLike,
    *,
    max_context: int | None = DEFAULT_MAX_CONTEXT,
    task_types: dict[str, str] | None = None,
    stats: LoadStats | None = None,
) -> PreparedDataset:
    """Read corebin via the Rust CLI binary (Rust-invoked path, subprocess).

    Used when the extension module is not installed; the binary prints one
    JSON object with the flat records and both digests, which are converted
    here (conversion time recorded in ``stats.rust_convert_seconds``).
    """
    import subprocess

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(bin_path), str(path)], capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise DataError(f"rust corebin-dump failed ({proc.returncode}): {proc.stderr.strip()[:400]}")
    payload = json.loads(proc.stdout)
    if stats is not None:
        stats.backend = "rust-cli"
        stats.rust_convert_seconds = time.perf_counter() - t0
    data = PreparedData(
        token_ids=[int(t) for t in payload["token_ids"]],
        row_offsets=[int(x) for x in payload["row_offsets"]],
        qid_idx=[int(x) for x in payload["qid_idx"]],
        task_idx=[int(x) for x in payload["task_idx"]],
        score_start=[int(x) for x in payload["score_start"]],
        score_end=[int(x) for x in payload["score_end"]],
        gold=[int(x) for x in payload["gold"]],
        cropped=[int(x) for x in payload["cropped"]],
        strings=[str(s) for s in payload["strings"]],
        question_ids=[r["question_id"] for r in payload["rows"]],
        tasks=[r["task"] for r in payload["rows"]],
        options=[int(r["option"]) for r in payload["rows"]],
        kinds=[""] * payload["n_rows"],
    )
    ds = PreparedDataset(data, task_types=task_types, source=f"rust-cli:{path}", raw=Path(path).read_bytes())
    if task_types:
        ds.kinds = [task_types.get(t, "") for t in ds.tasks]
    if max_context is not None:
        mx = int(ds.row_lengths().max()) if ds.n_rows else 0
        if mx > max_context:
            raise DataError(f"row length {mx} > max_context {max_context}: cache incompatible")
    rust_digest = str(payload.get("content_digest", ""))
    py_digest = ds.content_digest()
    if rust_digest and rust_digest != py_digest:
        raise DataError(f"Rust/Python content digest mismatch: {rust_digest} != {py_digest}")
    return ds


# ---------------------------------------------------------------------------
# Top-level: cache-first loading
# ---------------------------------------------------------------------------


def _read_backend(
    path: Path,
    backend: str,
    *,
    max_context: int,
    task_types: dict[str, str],
    strict: bool,
    stats: LoadStats,
) -> PreparedDataset:
    if backend == "python":
        return read_prepared(path, max_context=max_context, task_types=task_types)
    if backend == "rust":
        return read_prepared_rust(
            path, max_context=max_context, task_types=task_types, strict=strict, stats=stats
        )
    if backend == "rust-cli":
        bin_path = os.environ.get("CORE_EVAL_RUST_BIN")
        if not bin_path:
            raise DataError("backend='rust-cli' requires CORE_EVAL_RUST_BIN to point at corebin-dump")
        return read_prepared_via_cli(
            bin_path, path, max_context=max_context, task_types=task_types, stats=stats
        )
    raise DataError(f"unknown backend {backend!r}; expected 'python', 'rust' or 'rust-cli'")


def load_prepared(
    source: str | os.PathLike,
    config: str = "full",
    *,
    tokenizer,
    max_context: int = DEFAULT_MAX_CONTEXT,
    cap: int | None = None,
    cache_dir: str | os.PathLike | None = None,
    revision: str | None = None,
    rank_id: int | None = None,
    stats: LoadStats | None = None,
    backend: str = "python",
    strict: bool = False,
    hub_cache_dir: str | None = None,
) -> PreparedDataset:
    """Load prepared records for ``source``/``config``, cache-first.

    Order of operations (contract C2):

    1. resolve the artifact (local dir, or revision-pinned Hub snapshot with
       ``repo_type="dataset"``) and read only the small manifest — this is
       the cheap identity read allowed before cache lookup;
    2. validate config/cap compatibility against the manifest BEFORE any
       heavy work;
    3. compute the prepared fingerprint and look up
       ``<cache_dir>/<fingerprint>.corebin`` — on a valid warm hit no
       parquet parsing and no tokenization happens (observe
       ``stats.parquet_rows_read``/``stats.tokenize_calls`` == 0);
    4. on a miss (or an invalid cache entry, e.g. from an interrupted
       write) prepare from the rendered rows with stock tokenization and
       atomically write the cache, then read it back through ``backend``.

    ``rank_id`` is accepted for the evaluator interface but is NOT part of
    the fingerprint: rank-only changes never invalidate unchanged full
    prepared rows.  ``backend`` selects the reader for the prepared file:
    ``"python"`` (reference), ``"rust"`` (extension module; ``strict=True``
    forbids silent fallback) or ``"rust-cli"`` (subprocess binary).

    The returned :class:`PreparedDataset` carries ``config`` and
    ``task_table`` (per-task ``type``/``N_t``/``random_baseline`` from the
    manifest, read on every load including warm hits), so the prepared cache
    plus manifest feed downstream aggregation (E1) without reading any raw
    rendered rows.
    """
    t0 = time.perf_counter()
    stats = stats if stats is not None else LoadStats()
    if max_context < 1:
        raise DataError(f"max_context must be >= 1, got {max_context}")
    if config not in CONFIG_CAPS:
        raise DataError(f"unknown config {config!r}; expected one of {sorted(CONFIG_CAPS)}")
    artifact = resolve_artifact(source, config, revision=revision, hub_cache_dir=hub_cache_dir)
    man = artifact.manifest
    if man.get("config") != config:
        raise DataError(f"manifest config {man.get('config')!r} != requested {config!r}")
    expected_cap = CONFIG_CAPS[config]
    if cap is not None:
        want = -1 if expected_cap is None else int(expected_cap)
        if int(cap) != want:
            raise DataError(
                f"cap {cap} incompatible with config {config!r} (stock max_per_task={want})"
            )
    if "cap" not in man or man["cap"] != expected_cap:
        raise DataError(f"manifest cap {man.get('cap')!r} != config {config!r} stock cap {expected_cap}")
    task_types = {str(t["task"]): str(t["type"]) for t in man.get("tasks", []) if isinstance(t, dict) and "task" in t}
    _batch_encoder(tokenizer)
    identity = tokenizer_identity(tokenizer)
    encoding_fingerprint = tokenizer_encoding_fingerprint(tokenizer, identity)
    fp = _prepared_fingerprint(man, config, identity, max_context)
    stats.fingerprint = fp
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    cpath = cache / f"{fp}{COREBIN_SUFFIX}"

    def _attach_manifest_identity(ds: PreparedDataset) -> PreparedDataset:
        # manifest was already read above (cheap identity read, also on warm
        # hits): carry config + task table so the prepared dataset alone feeds
        # downstream aggregation (E1) without any raw rendered-row access
        ds.config = config
        ds.task_table = [dict(t) for t in man.get("tasks", []) if isinstance(t, dict)]
        ds.preparation_encoding_fingerprint = encoding_fingerprint
        ds.preparation_bos_token_id = identity["bos_id"]
        ds.preparation_max_context = int(max_context)
        ds.manifest_fingerprint = str(man.get("fingerprint") or "")
        ds.manifest_content_sha256 = str(man.get("content_sha256") or "")
        ds.manifest_rank_text_sha256 = str((man.get("rank_text") or {}).get("sha256") or "")
        ds._rank_id = rank_id  # noqa: SLF001 - informational only, not part of fingerprint
        return ds

    reusable = identity["encoding_state"] is not None
    if reusable and cpath.exists():
        try:
            ds = _read_backend(cpath, backend, max_context=max_context, task_types=task_types, strict=strict, stats=stats)
            stats.cache_hit = True
            stats.load_seconds = time.perf_counter() - t0
            return _attach_manifest_identity(ds)
        except DataError:
            # invalid cache entry (corrupt/interrupted write): invalidate and re-prepare
            stats.invalid_cache_entries += 1
    # cold path: parse rendered rows + tokenize (instrumented)
    rows = iter_rendered_rows(artifact, stats)
    data = prepare_rows(rows, tokenizer, max_context=max_context, stats=stats)
    if reusable:
        write_corebin(cpath, data)
        stats.cache_writes += 1
        ds = _read_backend(cpath, backend, max_context=max_context, task_types=task_types, strict=strict, stats=stats)
    else:
        # Unknown encoding state cannot safely identify a persistent cache entry.
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as scratch:
            temporary = Path(scratch) / "prepared.corebin"
            write_corebin(temporary, data)
            ds = _read_backend(temporary, backend, max_context=max_context, task_types=task_types, strict=strict, stats=stats)
    stats.load_seconds = time.perf_counter() - t0
    return _attach_manifest_identity(ds)


# ---------------------------------------------------------------------------
# R1 rank sidecar loading / validation / nested selection (task R2, opt-in)
# ---------------------------------------------------------------------------
#
# The runtime NEVER imports ``dataset/rank.py`` (dataset rendering is a
# separate one-time workflow); the small read/validate side of the R1 sidecar
# contract is re-implemented here over the documented format:
#
#   <dataset_dir>/ranks/<name>.parquet   columns: task, question_id, stratum(i32), rank(i32)
#   <dataset_dir>/ranks/<name>.json      metadata: schema_version, name, config, seed,
#                                        dataset {fingerprint, content_sha256, num_rows},
#                                        clustering {tasks: [{task, N_t, H_t, strata:[{stratum, N}]}]},
#                                        num_rows, files[] sha256, content_sha256
#
# The rank content hash algorithm below is byte-identical to R1's
# ``dataset/rank.py::rank_content_hash`` (verified by tests against R1), so
# tampering with the parquet is detected here as well.  Loading a sidecar
# reads only the small parquet + json -- never the rendered rows -- and it is
# independent of the prepared cache: rank-only changes never invalidate
# prepared rows (the C2 fingerprint excludes them by design).

RANK_SCHEMA_VERSION = 1
RANK_COLUMNS = ["task", "question_id", "stratum", "rank"]


def _canonical_rank_bytes(row: dict) -> bytes:
    """Byte-identical to R1 ``dataset/rank.py::canonical_rank_bytes``."""
    return (
        json.dumps({k: row[k] for k in RANK_COLUMNS}, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def rank_content_hash(rows: Sequence[dict]) -> str:
    """sha256 over canonical rank rows sorted by (task, rank) — R1-compatible."""
    h = hashlib.sha256()
    h.update(
        json.dumps({"schema_version": RANK_SCHEMA_VERSION, "columns": RANK_COLUMNS},
                   separators=(",", ":")).encode("utf-8")
        + b"\n"
    )
    for row in sorted(rows, key=lambda r: (r["task"], r["rank"])):
        h.update(_canonical_rank_bytes(row))
    return "sha256:" + h.hexdigest()


@dataclass(frozen=True)
class RankSidecar:
    """A validated R1 rank sidecar keyed by stable question IDs.

    ``by_task`` maps task -> question_id -> (stratum, rank); ``strata_sizes``
    maps task -> stratum -> N_{t,h} (the FULL stratum population, counted
    from the validated rows and cross-checked against the metadata);
    ``task_sizes`` maps task -> N_t (cross-checked against the artifact
    manifest when given).  Population sizes always come from this verified
    metadata, never from observed sample counts.
    """

    name: str
    path: Path            # metadata .json path (or the .parquet for a bare sidecar)
    parquet_path: Path
    by_task: dict[str, dict[str, tuple[int, int]]]
    strata_sizes: dict[str, dict[int, int]]
    task_sizes: dict[str, int]
    seed: int | None
    config: str
    dataset_fingerprint: str
    dataset_content_sha256: str
    content_sha256: str   # rank content hash ("sha256:...")
    files: tuple[dict, ...]
    meta: dict | None

    def select(self, cap: int) -> dict[str, list[str]]:
        """Nested selection: per task, question IDs with rank <= min(cap, N_t),
        ordered by rank.  Structural nesting: every larger cap includes every
        smaller cap's selection."""
        cap = int(cap)
        if cap < 1:
            raise DataError(f"stratified cap must be >= 1, got {cap}")
        out: dict[str, list[str]] = {}
        for task, qmap in self.by_task.items():
            lim = min(cap, len(qmap))
            sel = sorted((r for r in qmap.items() if r[1][1] <= lim), key=lambda kv: kv[1][1])
            out[task] = [qid for qid, _ in sel]
        return out

    def stratum_of(self, question_id: str) -> tuple[str, int, int]:
        """(task, stratum, rank) for a question ID (KeyError if unknown)."""
        for task, qmap in self.by_task.items():
            hit = qmap.get(question_id)
            if hit is not None:
                return task, hit[0], hit[1]
        raise KeyError(question_id)


def resolve_rank_path(ranks: str | os.PathLike, artifact_root: str | os.PathLike | None = None) -> Path:
    """Resolve a rank sidecar reference to a concrete file path.

    ``ranks`` is either an explicit path to a ``<name>.json`` / ``<name>.parquet``
    file, or a bare sidecar ``name`` resolved as ``<artifact_root>/ranks/<name>.json``
    (the R1 layout).  Bare names require ``artifact_root``.
    """
    s = str(ranks)
    p = Path(s)
    if p.suffix in (".json", ".parquet"):
        if p.is_file():
            return p
        raise DataError(f"rank sidecar file not found: {p}")
    if p.is_file():  # explicit path without a standard suffix
        return p
    if artifact_root is None:
        raise DataError(
            f"ranks={s!r} is a bare sidecar name but no artifact root is known "
            "(pass an explicit ranks/<name>.json path when the dataset is a PreparedDataset)"
        )
    cand = Path(artifact_root) / "ranks" / f"{s}.json"
    if not cand.is_file():
        raise DataError(f"rank sidecar not found: {cand} (bare name {s!r} under {artifact_root})")
    return cand


def load_rank_sidecar(
    path: str | os.PathLike,
    *,
    manifest: dict | None = None,
    config: str = "full",
) -> RankSidecar:
    """Load and strictly validate an R1 rank sidecar (R2 read side).

    Validates: parquet has the RANK_COLUMNS; question IDs are globally unique;
    ranks are a complete permutation of 1..N_t within every task; stratum
    population sizes N_{t,h} counted from the rows match the sidecar metadata
    (when present); the rank content hash and per-file sha256 recompute; when
    ``manifest`` (the full-config artifact manifest) is given, the task set and
    per-task N_t match it and the sidecar's recorded dataset fingerprint /
    content_sha256 match the manifest.  Any violation raises :class:`DataError`.
    """
    import pyarrow.parquet as pq

    p = Path(path)
    if p.suffix == ".json":
        if not p.is_file():
            raise DataError(f"rank metadata not found: {p}")
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise DataError(f"rank metadata {p} is not valid JSON: {e}") from e
        pq_path = p.with_suffix(".parquet")
    elif p.suffix == ".parquet":
        pq_path = p
        meta_path = p.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None
    else:
        raise DataError(f"rank sidecar must be a .json or .parquet path, got {p}")
    if not pq_path.is_file():
        raise DataError(f"rank parquet not found: {pq_path}")

    try:
        table = pq.read_table(pq_path)
    except Exception as e:
        raise DataError(f"rank parquet {pq_path} is unreadable/corrupt: {e}") from e
    missing = [c for c in RANK_COLUMNS if c not in table.schema.names]
    if missing:
        raise DataError(f"rank parquet {pq_path} lacks columns {missing}; expected {RANK_COLUMNS}")
    rows = table.select(RANK_COLUMNS).to_pylist()
    for r in rows:
        r["task"] = str(r["task"])
        r["question_id"] = str(r["question_id"])
        r["stratum"] = int(r["stratum"])
        r["rank"] = int(r["rank"])

    by_task: dict[str, dict[str, tuple[int, int]]] = {}
    strata_sizes: dict[str, dict[int, int]] = {}
    seen: set[str] = set()
    for r in rows:
        qid = r["question_id"]
        if qid in seen:
            raise DataError(f"duplicate question_id in rank sidecar: {qid}")
        seen.add(qid)
        qmap = by_task.setdefault(r["task"], {})
        if qid in qmap:
            raise DataError(f"duplicate question_id in rank sidecar: {qid}")
        qmap[qid] = (r["stratum"], r["rank"])
        ssz = strata_sizes.setdefault(r["task"], {})
        ssz[r["stratum"]] = ssz.get(r["stratum"], 0) + 1
    for task, qmap in by_task.items():
        ranks = sorted(v[1] for v in qmap.values())
        if ranks != list(range(1, len(qmap) + 1)):
            raise DataError(
                f"task {task!r}: ranks are not a complete permutation of 1..{len(qmap)}"
            )
        if any(s < 0 for s in strata_sizes[task]):
            raise DataError(f"task {task!r}: negative stratum id")
    task_sizes = {t: len(q) for t, q in by_task.items()}

    # ---- metadata cross-checks (when present) ----
    seed = None
    ds_fp = ""
    ds_sha = ""
    files: tuple[dict, ...] = ()
    content_sha256 = rank_content_hash(rows)
    name = p.stem
    if meta is not None:
        if not isinstance(meta, dict):
            raise DataError(f"rank metadata {p} must be a JSON object")
        if meta.get("schema_version") != RANK_SCHEMA_VERSION:
            raise DataError(f"unsupported rank schema_version {meta.get('schema_version')!r}")
        if meta.get("config") not in (None, config):
            raise DataError(f"rank sidecar built for config {meta.get('config')!r}, expected {config!r}")
        name = str(meta.get("name") or p.stem)
        seed = meta.get("seed")
        if seed is not None:
            seed = int(seed)
        ds = meta.get("dataset") or {}
        if ds.get("config") not in (None, config):
            raise DataError(f"rank dataset built for config {ds.get('config')!r}, expected {config!r}")
        ds_fp = str(ds.get("fingerprint") or "")
        ds_sha = str(ds.get("content_sha256") or "")
        if meta.get("num_rows") is not None and int(meta["num_rows"]) != len(rows):
            raise DataError(f"rank metadata num_rows {meta['num_rows']} != {len(rows)} parquet rows")
        want = meta.get("content_sha256")
        if want is not None and want != content_sha256:
            raise DataError(f"rank content hash mismatch: metadata {want} != recomputed {content_sha256}")
        files = tuple(meta.get("files") or ())
        base = p.parent
        for fe in files:
            fp = Path(fe["path"])
            fpath = fp if fp.is_absolute() else base / fp.name
            if not fpath.is_file():
                raise DataError(f"rank metadata lists missing file {fe['path']}")
            if "sha256" in fe and _sha256_file(fpath) != fe["sha256"]:
                raise DataError(f"rank file {fe['path']} sha256 mismatch (tampered)")
        # strata/population counts in metadata must match the rows
        cm = {t.get("task"): t for t in (meta.get("clustering") or {}).get("tasks", [])}
        for task, qmap in by_task.items():
            tmeta = cm.get(task)
            if tmeta is None:
                raise DataError(f"rank metadata missing clustering entry for task {task!r}")
            if tmeta.get("N_t") is not None and int(tmeta["N_t"]) != len(qmap):
                raise DataError(
                    f"task {task!r}: metadata N_t {tmeta['N_t']} != {len(qmap)} rank rows"
                )
            meta_counts = {int(s["stratum"]): int(s["N"]) for s in tmeta.get("strata", [])}
            if meta_counts != strata_sizes[task]:
                raise DataError(
                    f"task {task!r}: metadata N_(t,h) {meta_counts} != row counts {strata_sizes[task]}"
                )

    # ---- manifest cross-checks (when given): verified population sizes ----
    if manifest is not None:
        man_tasks = {str(t["task"]): t for t in manifest.get("tasks", []) if isinstance(t, dict)}
        if set(man_tasks) != set(by_task):
            raise DataError(
                f"rank sidecar task set {sorted(by_task)} != manifest task set {sorted(man_tasks)}"
            )
        for task, t in man_tasks.items():
            if t.get("N_t") is not None and int(t["N_t"]) != task_sizes[task]:
                raise DataError(
                    f"task {task!r}: manifest N_t {t['N_t']} != rank population {task_sizes[task]}"
                )
        if meta is not None:
            if ds_fp and manifest.get("fingerprint") and ds_fp != manifest.get("fingerprint"):
                raise DataError(
                    f"rank sidecar dataset fingerprint {ds_fp} != manifest {manifest.get('fingerprint')}"
                )
            if ds_sha and manifest.get("content_sha256") and ds_sha != manifest.get("content_sha256"):
                raise DataError("rank sidecar dataset content_sha256 != manifest content_sha256")
            embedding = meta.get("embedding") or {}
            if embedding.get("kind") == "pinned_model":
                digest = (manifest.get("rank_text") or {}).get("sha256")
                if not digest or embedding.get("rank_text_sha256") != digest:
                    raise DataError("model-derived rank-text digest != full manifest rank_text.sha256")

    return RankSidecar(
        name=name,
        path=p,
        parquet_path=pq_path,
        by_task=by_task,
        strata_sizes=strata_sizes,
        task_sizes=task_sizes,
        seed=seed,
        config=config,
        dataset_fingerprint=ds_fp,
        dataset_content_sha256=ds_sha,
        content_sha256=content_sha256,
        files=files,
        meta=meta,
    )
