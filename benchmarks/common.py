"""Shared benchmark harness: devices, models, timing, result files.

Benchmark environment (recorded with every result):
  - Python 3.12.12, torch 2.11.0 (gpt-lab's pinned CPU/MPS-compatible build)
  - Apple MPS (no CUDA on this machine; Hopper measurements are pending)
  - CORE bundle sha256 90a7c19e... (see core_eval.EVAL_BUNDLE_SHA256)

Models:
  - "smollm2": HuggingFaceTB/SmolLM2-360M @ f8027fd0eaeea54caa13c31d31b9fdc459c38b49,
    BF16, SDPA, max_seq_len 2048 (the pinned model of GPT-Lab PRs #61/#62)
  - "gptlab-tiny": a native GPT-Lab DenseTransformer checkpoint built and
    saved locally (seeded random init; architecture from gpt_lab @ 3a2b132),
    BF16 on the eval device, max_context 2048. Used with the SmolLM2 tokenizer
    so its vocab matches.
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time

import torch

# transformers 5.x + kernels 0.18.x: LayerRepository now requires an explicit
# revision, which breaks `import transformers.activations` when `kernels` is
# importable. Block the module on non-Hopper machines so transformers takes
# its no-kernels branch (we never load hub kernels on MPS/CPU; Hopper FA3
# loading in core_eval.hopper is guarded separately).
_HOPPER = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 9
if not _HOPPER:
    sys.modules.setdefault("kernels", None)
os.environ.setdefault("USE_HUB_KERNELS", "false")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, ".tmp", "codex", "data")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")          # committed Hopper summaries
M2_RESULTS_DIR = os.path.join(REPO_ROOT, ".tmp", "codex", "benchmarks", "m2")  # local M2/CPU outputs (never committed)

# Laptop-run limits (M2/MPS or CPU). Larger models, contexts and batches are
# reserved for Hopper.
LAPTOP_MAX_LAYERS = 2
LAPTOP_ASPECT_RATIO = 32      # d_model / n_layers
LAPTOP_MAX_HEADS = 2
LAPTOP_MAX_SEQ_LEN = 258
LAPTOP_MAX_ROWS = 4           # input rows per forward, including expanded choices


def default_out(args, device, filename):
    """Local (M2/CPU) outputs go to .tmp/codex/benchmarks/m2/ and stay out of
    Git; Hopper outputs go to results/ and are committed as verified summaries."""
    base = RESULTS_DIR if getattr(device, "type", "") == "cuda" else M2_RESULTS_DIR
    return args.out or os.path.join(base, filename)

# Read-only reference checkout of GPT-Lab (used by parity_stock.py to replay
# the pinned evaluator). Override with GPTLAB_REPO.
GPTLAB_REPO = os.environ.get(
    "GPTLAB_REPO",
    os.path.join(os.path.dirname(REPO_ROOT), "gpt-lab")
    if os.path.isdir(os.path.join(os.path.dirname(REPO_ROOT), "gpt-lab"))
    else os.path.join(REPO_ROOT, ".tmp", "codex", "gpt-lab"),
)

SMOLLM2 = "HuggingFaceTB/SmolLM2-360M"
SMOLLM2_REVISION = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"

# Reference revisions (recorded with results)
REVISIONS = {
    "gpt_lab_evaluator": "3a2b132a442c0896edd6c2f976c3ca43e885bf5c",
    "gpt_lab_pr63": "9267733befd2139f25ac581ea741f850860db94d",
    "gpt_lab_pr61": "b4ec6bd6f0c7a25e8e07a0747e993269f3ccf2a0",
    "gpt_lab_pr62": "69f2d1d9a8e759a2f7faf4975fde15eaca5ef434",
    "eval_lab": "0bce1fd882ba0df121f6710d37dca93f51675471",
    "eval_bundle_sha256": "90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200",
    "smollm2_revision": SMOLLM2_REVISION,
    "trl_pr": "7328",
    "nanochat": "master (core_eval.py)",
}


def add_common_args(p):
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--gptlab-kv-heads", type=int, default=None,
                   help="GQA: n_kv_heads (default: n_heads, i.e. MHA)")
    p.add_argument("--gptlab-window-pattern", default="L")
    p.add_argument("--gptlab-window-size", type=int, default=None)
    p.add_argument("--device", default=None, help="auto: mps if available else cpu")
    p.add_argument("--model", default="hf-nano",
                   choices=["smollm2", "gptlab-tiny", "gptlab-nano", "hf-nano"],
                   help="hf-nano: tiny local HF Llama (<1M params) for local MPS tests; "
                        "gptlab-*/smollm2 are for the GPU benchmark machines")
    p.add_argument("--cap", type=int, default=16, help="max_per_task; -1 = full")
    p.add_argument("--out", default=None, help="JSON result path (default: results/<name>.json)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-seq-len", type=int, default=None,
                   help="override adapter.max_seq_len (local tests use short sequences)")
    p.add_argument("--max-example-len", type=int, default=None,
                   help="keep only prepared examples with all rows <= N tokens (local 256-token tests)")
    p.add_argument("--clamp-crop", action="store_true",
                   help="clamp score spans when cropping rows to --max-seq-len (local short-context tests)")
    p.add_argument("--max-rows", type=int, default=None,
                   help="hard cap on input rows per forward incl. expanded choices "
                        "(laptop runs enforce <= 4)")
    return p


def resolve_device(name=None):
    if name:
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def env_report(device):
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "platform": platform.platform(),
        "revisions": REVISIONS,
    }


def tokenizer_fp(name):
    return f"{name}@{SMOLLM2_REVISION}"


def load_hf_smollm2(device, dtype=torch.bfloat16):
    from transformers import AutoTokenizer, LlamaForCausalLM
    from core_eval import HFAdapter, HFTokenizerAdapter

    tok = AutoTokenizer.from_pretrained(SMOLLM2, revision=SMOLLM2_REVISION)
    model = LlamaForCausalLM.from_pretrained(
        SMOLLM2, revision=SMOLLM2_REVISION, torch_dtype=dtype)
    model = model.to(device)
    model.eval()
    return HFAdapter(model, max_seq_len=2048), HFTokenizerAdapter(tok)


def load_gptlab_tiny(device, dtype=torch.bfloat16, ckpt_dir=None, seed=0,
                     n_kv_heads=6, window_pattern="L", window_size=None):
    """Build a native GPT-Lab DenseTransformer, save + reload a checkpoint."""
    from gpt_lab.model.gpt import DenseTransformer
    from gpt_lab.utils.schemas import TransformerConfig
    from transformers import AutoTokenizer
    from core_eval import HFTokenizerAdapter
    from gptlab_glue import GPTLabAdapter

    tok = AutoTokenizer.from_pretrained(SMOLLM2, revision=SMOLLM2_REVISION)
    vocab = len(tok)
    torch.manual_seed(seed)
    config = TransformerConfig(
        vocab_size=vocab,
        max_context=2048,
        positional_encoding="rope",
        d_model=384,
        d_ffn=1024,
        n_heads=6,
        n_kv_heads=n_kv_heads,
        n_layers=6,
        d_head=64,
        window_pattern=window_pattern,
        window_size=window_size,
        softcap=18.0,
        attn_impl="sdpa",
    )
    model = DenseTransformer(config)
    model.init_weights()
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        path = os.path.join(ckpt_dir, "model.pt")
        tmp = path + ".tmp"
        torch.save(model.state_dict(), tmp)
        os.replace(tmp, path)  # atomic: a killed run never leaves a half-written checkpoint
        model = DenseTransformer(config)
        model.load_state_dict(torch.load(path, map_location="cpu"))
    model = model.to(device)
    model = model.to(dtype)
    model.eval()
    return GPTLabAdapter(model), HFTokenizerAdapter(tok), config


class ByteTokenizer:
    """Byte-level tokenizer (ids 0-255 = UTF-8 bytes, BOS = 256) for tiny local models."""

    vocab_size = 257

    def get_bos_token_id(self):
        return 256

    def __call__(self, texts, *, prepend=None):
        rows = [list(t.encode("utf-8")) for t in texts]
        if prepend is not None:
            rows = [[prepend] + r for r in rows]
        return rows


def load_gptlab_nano(device, dtype=torch.bfloat16, ckpt_dir=None, seed=0,
                     n_kv_heads=2, window_pattern="L", window_size=None, n_layers=2):
    """Tiny native GPT-Lab checkpoint for local testing: laptop-sized
    (<=2 layers, aspect ratio 32, <=2 heads), <1M params."""
    from gpt_lab.model.gpt import DenseTransformer
    from gpt_lab.utils.schemas import TransformerConfig
    from gptlab_glue import GPTLabAdapter

    torch.manual_seed(seed)
    config = TransformerConfig(
        vocab_size=ByteTokenizer.vocab_size,
        max_context=2048,
        positional_encoding="rope",
        d_model=64,
        d_ffn=256,
        n_heads=2,
        n_kv_heads=n_kv_heads,
        n_layers=n_layers,
        d_head=32,
        window_pattern=window_pattern,
        window_size=window_size,
        softcap=18.0,
        attn_impl="sdpa",
    )
    model = DenseTransformer(config)
    model.init_weights()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 1_000_000, f"gptlab-nano must stay <1M params, got {n_params}"
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        path = os.path.join(ckpt_dir, f"model-nano-{seed}-{n_kv_heads}-{window_pattern}-{window_size}.pt")
        if not os.path.exists(path):
            tmp = path + ".tmp"
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, path)
        model = DenseTransformer(config)
        model.load_state_dict(torch.load(path, map_location="cpu"))
    model = model.to(device).to(dtype)
    model.eval()
    return GPTLabAdapter(model), ByteTokenizer(), {
        "name": "gptlab-nano", "n_params": n_params, "config": str(config), "seed": seed,
        "arch": {"n_layers": n_layers, "d_model": 64, "n_heads": 2, "n_kv_heads": n_kv_heads}}


def load_hf_nano(device, dtype=torch.bfloat16, ckpt_dir=None, seed=0,
                 n_kv_heads=2, window_pattern=None, window_size=None, n_layers=2):
    """Tiny local HuggingFace Llama (random init, saved/reloaded checkpoint), <1M params.

    Laptop-sized: <=2 layers, d_model 64 (aspect ratio 32), <=2 heads.
    Uses the ByteTokenizer (vocab 257). No downloads, no gpt-lab. For local
    MPS/CPU verification only.
    """
    from transformers import LlamaConfig, LlamaForCausalLM
    from core_eval import HFAdapter

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=ByteTokenizer.vocab_size,
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=n_layers,
        num_attention_heads=2,
        num_key_value_heads=n_kv_heads,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 1_000_000, f"hf-nano must stay <1M params, got {n_params}"
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        path = os.path.join(ckpt_dir, f"hf-nano-{seed}-{n_kv_heads}-{n_layers}.pt")
        if not os.path.exists(path):
            tmp = path + ".tmp"
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, path)
        model = LlamaForCausalLM(cfg)
        model.load_state_dict(torch.load(path, map_location="cpu"))
    model = model.to(device).to(dtype)
    model.eval()
    return HFAdapter(model, max_seq_len=2048), ByteTokenizer(), {
        "name": "hf-nano", "n_params": n_params, "config": str(cfg), "seed": seed,
        "arch": {"n_layers": n_layers, "d_model": 64, "n_heads": 2, "n_kv_heads": n_kv_heads}}


def load_model(name, device, seed=0, ckpt_dir=None, **model_kwargs):
    if name == "smollm2":
        adapter, tok = load_hf_smollm2(device)
        return adapter, tok, {"name": SMOLLM2, "revision": SMOLLM2_REVISION}
    if name == "gptlab-nano":
        return load_gptlab_nano(device, ckpt_dir=ckpt_dir, seed=seed, **model_kwargs)
    if name == "hf-nano":
        return load_hf_nano(device, ckpt_dir=ckpt_dir, seed=seed, **model_kwargs)
    adapter, tok, config = load_gptlab_tiny(device, ckpt_dir=ckpt_dir, seed=seed, **model_kwargs)
    return adapter, tok, {"name": "gptlab-tiny", "config": str(config), "seed": seed,
                          **model_kwargs}


class Timer:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        sync(self.device)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync(self.device)
        self.elapsed = time.perf_counter() - self.t0
        return False


def save_result(out_path, payload):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"wrote {out_path}")


def peak_memory(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device)
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    return 0


_PEAK_FLOPS_CACHE = {}


def measure_peak_flops(device, dtype=None, repeats=7, warmup=2):
    """Empirical hardware peak (TFLOP/s) from a large GEMM on this device.

    MFU is only meaningful against a hardware peak; rather than trusting a
    spec sheet we measure the achievable GEMM rate here and record it with the
    results (keyed by device+dtype so it is measured once per run).
    """
    key = (str(device), str(dtype))
    if key in _PEAK_FLOPS_CACHE:
        return _PEAK_FLOPS_CACHE[key]
    if device.type == "cuda":
        n = 8192
        dt = dtype or torch.bfloat16
    elif device.type == "mps":
        n = 3072
        dt = dtype or torch.float32
    else:
        n = 4096
        dt = dtype or torch.float32
    a = torch.randn(n, n, device=device, dtype=dt)
    b = torch.randn(n, n, device=device, dtype=dt)
    for _ in range(warmup):
        c = a @ b
    sync(device)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        c = a @ b
        sync(device)
        times.append(time.perf_counter() - t0)
    med = sorted(times)[len(times) // 2]
    peak = 2.0 * n ** 3 / med / 1e12
    _PEAK_FLOPS_CACHE[key] = peak
    return peak


def reset_memory(device):
    import gc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()




def model_kwargs_from_args(args):
    if getattr(args, "model", None) in ("gptlab-tiny", "gptlab-nano", "hf-nano"):
        kw = {}
        if args.gptlab_kv_heads is not None:
            kw["n_kv_heads"] = args.gptlab_kv_heads
        if getattr(args, "model", None) != "hf-nano":
            kw["window_pattern"] = args.gptlab_window_pattern
            kw["window_size"] = args.gptlab_window_size
        return kw
    return {}


def apply_max_seq_len(adapter, args, device=None, model_info=None):
    """Apply --max-seq-len and enforce the laptop limits on M2/MPS/CPU runs.

    Returns a limits record dict. On laptop devices: at most 2 layers, aspect
    ratio d_model/n_layers == 32, at most 2 attention heads, max_seq_len <=
    258 (defaulted to 258), and max_rows <= 4 rows per forward.
    """
    rec = {"device": str(device), "enforced": False,
           "limits": {"max_layers": LAPTOP_MAX_LAYERS, "aspect_ratio": LAPTOP_ASPECT_RATIO,
                      "max_heads": LAPTOP_MAX_HEADS, "max_seq_len": LAPTOP_MAX_SEQ_LEN,
                      "max_rows": LAPTOP_MAX_ROWS}}
    if getattr(args, "max_seq_len", None):
        adapter.max_seq_len = args.max_seq_len
    if device is not None and device.type in ("mps", "cpu"):
        arch = (model_info or {}).get("arch", {})
        n_layers = arch.get("n_layers")
        d_model = arch.get("d_model")
        n_heads = arch.get("n_heads")
        if n_layers is not None:
            assert n_layers <= LAPTOP_MAX_LAYERS, \
                f"laptop runs allow at most {LAPTOP_MAX_LAYERS} layers, got {n_layers} (use Hopper)"
        if n_layers and d_model is not None:
            assert d_model // n_layers == LAPTOP_ASPECT_RATIO, \
                f"laptop runs require aspect ratio d_model/n_layers == {LAPTOP_ASPECT_RATIO}, " \
                f"got {d_model}/{n_layers}"
        if n_heads is not None:
            assert n_heads <= LAPTOP_MAX_HEADS, \
                f"laptop runs allow at most {LAPTOP_MAX_HEADS} attention heads, got {n_heads}"
        if adapter.max_seq_len is None or adapter.max_seq_len > LAPTOP_MAX_SEQ_LEN:
            adapter.max_seq_len = LAPTOP_MAX_SEQ_LEN
        assert adapter.max_seq_len <= LAPTOP_MAX_SEQ_LEN
        if getattr(args, "max_rows", None) is None:
            args.max_rows = LAPTOP_MAX_ROWS
        assert args.max_rows <= LAPTOP_MAX_ROWS, \
            f"laptop runs allow at most {LAPTOP_MAX_ROWS} input rows per forward, got {args.max_rows}"
        rec["enforced"] = True
        rec["max_seq_len"] = adapter.max_seq_len
        rec["max_rows"] = args.max_rows
        rec["arch"] = arch
    return adapter, rec
