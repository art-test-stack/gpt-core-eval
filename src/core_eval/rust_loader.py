"""Guarded loader for the optional Rust data-loading path (core_eval.rust_loader).

The Rust extension (`_core_eval_dataloader`, built from rust/core_eval_dataloader
with maturin — see benchmarks/README commands) reads the `.corebin` sidecar of a
prepared cache directly into flat arrays, avoiding the zip/pickle/torch.load path.
When the extension is not built, `available()` is False and the Python baseline
(PreparedCache.load via torch.load) is used — the two are measured against each
other in benchmarks/step2_dataloading.py.
"""

import os

try:
    import _core_eval_dataloader as _rust
except ImportError:
    _rust = None

SIDECAR_SUFFIX = ".corebin"


def available():
    return _rust is not None


def load_blob(path):
    """Load a .corebin sidecar via the Rust extension. Returns the dict produced
    by the Rust `load_blob` (meta + arrays of {bytes, shape})."""
    if _rust is None:
        raise RuntimeError("Rust dataloader not built (run benchmarks/build_dataloader.sh)")
    return _rust.load_blob(os.fspath(path))


def load_text_blob(path):
    """Load a CETX v1 dataset text blob via the Rust extension (core_eval.dataset).
    Returns a list of row dicts (task_label, task_type, ..., options)."""
    if _rust is None:
        raise RuntimeError("Rust dataloader not built (run benchmarks/build_dataloader.sh)")
    return _rust.load_text_blob(os.fspath(path))
