# rust/ — corebin v1 Rust reader (task D2, contract C2)

One versioned prepared format (`corebin` v1, defined in `src/core_eval/data.py`)
readable by **both** Python (reference/fallback: `core_eval.data.read_prepared`)
and Rust (mandatory deliverable).  The Rust side never builds CUDA/Metal
kernels and is never compiled at runtime or during package installation.

Layout:

- `corebin/` — zero-dependency pure-Rust library crate (`cargo build`/`cargo
  test` offline) plus the `corebin-dump` CLI binary used as the
  *Rust-invoked* path (subprocess) and for cross-language verification.
  Integrity (sha256 trailer) and content digests use the in-crate FIPS 180-4
  implementation in `corebin/src/sha256.rs`, so **no crates.io access is
  needed**.
- `corebin_py/` — optional PyO3 extension crate (`corebin_py` module) providing
  the *Rust-importable* path.  Not built by default; requires the
  coordinator-approved `pyo3` dependency and a maturin/setuptools-rust
  packaging decision (see below).

## Reproducible build (isolated target dir, offline)

```sh
# library + CLI + tests (zero deps, works offline)
CARGO_TARGET_DIR=.tmp/codex/d2/cargo-target \
  cargo test --release --offline --manifest-path rust/corebin/Cargo.toml
CARGO_TARGET_DIR=.tmp/codex/d2/cargo-target \
  cargo build --release --offline --manifest-path rust/corebin/Cargo.toml
# binary lands in .tmp/codex/d2/cargo-target/release/corebin-dump

# optional Python extension (Rust-importable path); pyo3 0.23.5 is expected
# in the local cargo registry cache for offline builds.  On this host
# (macOS 27.2.1, Apple ld-27106.1) cdylibs with an indirect symbol table
# come out with a mis-aligned LINKEDIT string pool that dyld rejects
# ("mis-aligned LINKEDIT string pool"); pinning the platform version to
# 14.0 plus `-undefined dynamic_lookup` works around it (verified):
PYO3_PYTHON=$(command -v python3.10) \
RUSTFLAGS="-C link-args=-undefined -C link-args=dynamic_lookup -C link-args=-Wl,-platform_version,macos,14.0,14.0" \
CARGO_TARGET_DIR=.tmp/codex/d2/cargo-target-py \
  cargo build --release --offline --manifest-path rust/corebin_py/Cargo.toml
cp .tmp/codex/d2/cargo-target-py/release/libcorebin_py.dylib .tmp/codex/d2/corebin_py.so
CORE_EVAL_RUST_MODULE_DIR=.tmp/codex/d2 PYTHONPATH=src python3.10 -c \
  "import corebin_py; print(corebin_py.digest('<file.corebin>'))"
```

All build outputs go to `.tmp/codex/d2/...` (git-ignored); `rust/*/target/`
is also git-ignored.  No shared editable installs are used.

## Packaging proposal for coordinator approval (pyproject.toml untouched)

- **Recommended: maturin.** Add `maturin` as a build requirement and point
  `rust/corebin_py` at `[tool.maturin]` with `module-name = "corebin_py"`,
  building a wheel that ships the compiled extension.  The runtime package
  itself keeps `corebin` pure-Python; the wheel is an optional extra
  (`pip install core-eval[rust]`), so a plain install never compiles Rust.
- Alternative: **setuptools-rust** with a `Binding.EXTENSION` for
  `corebin_py`; more moving parts than maturin for a single small cdylib.
- Dependency to approve: `pyo3 = "0.23.5"` (with `extension-module`) for
  `rust/corebin_py` only; the `corebin` library crate stays at zero
  dependencies.  Version-pinned in `rust/corebin_py/Cargo.toml` and a
  committed `Cargo.lock` once approved.
- Runtime behavior: `core_eval.data.read_prepared_rust(strict=True)` raises
  `RustUnavailableError` when the extension is not importable — strict Rust
  mode never silently falls back to Python.  Non-strict mode falls back to
  the Python reference reader and records the reason in `LoadStats`.

## Cross-language verification

`corebin-dump <file>` prints one JSON object with the flat records,
`file_sha256` (raw bytes) and `content_digest` (canonical decoded records,
same algorithm as Python's `PreparedDataset.content_digest()`).
`tests/test_data.py` writes a tiny corebin with the Python writer and asserts
the Rust CLI/extension decode identical token IDs/spans/golds/IDs and an
identical `content_digest`.
