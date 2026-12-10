"""C4 model adapter: wrap an already-in-memory causal LM + tokenizer.

Contract (TODO.md section 14, record C4):

- one native trunk forward per batch returning selected-position hidden states
  WITHOUT executing the full vocabulary projection (no hook that captures the
  hidden state and then still calls the full head);
- a native selected-head projection preserving final norm, embeddings,
  residuals, MLP, bias, tied weights, native head postprocessing, loss
  semantics, and dtype/autocast rules (projection compute/output dtype need
  not equal weight-storage dtype);
- attention call substitution with guaranteed restoration on normal AND
  exceptional exit, together with eval/train state;
- declared capability flags (native scale, softcaps, sliding window, GQA,
  head bias/dtype/softcap semantics).

The runtime stays model-agnostic: HF-style models are detected by duck typing
(the ``transformers`` package is only imported lazily, inside the attention
registry patch); every other model family is adapted through an explicit
``backend=`` object -- see ``benchmarks/gptlab.py`` for GPT-Lab
(art-test-stack/gpt-lab @ 3a2b132a442c0896edd6c2f976c3ca43e885bf5c).

Attention op contract (C5): ``op(q, k, v, *, segments, positions, scale,
softcap=None, window=None)`` with ``q`` of shape ``(T, Hq, D)`` and ``k``/``v``
of shape ``(T, Hkv, D)`` on a single contiguous token axis (no batch dim, no
page/gather API), ``segments`` an ``(R, 3)`` integer tensor of
``[start, end, prefix_len)`` spans, ``positions`` a ``(T,)`` integer tensor of
logical positions; returns ``(T, Hq, D)`` in query order.  The backend wrapper
adapts the native per-family layout to this contract.  Verified native
layouts (never guessed from tensor rank):

- GPT-Lab @ 3a2b132: ``CausalSelfAttention`` builds q/k/v as ``(B, T, H, D)``
  and ``flash_attn_func`` takes and returns ``(B, T, H, D)``.
- HF transformers 5.27 registry (``ALL_ATTENTION_FUNCTIONS``): attention
  functions take ``(B, H, T, D)`` and return ``(B, T, H, D)``.

Native ``(left, right)`` attention windows are normalized to the C5 left-only
window by :func:`normalize_window` before they reach the op (``right != 0`` is
rejected with :class:`UnsupportedModelError` in ``validate()``, before any
forward; ``left < 0`` -> ``None``; else ``int(left)``).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol, Sequence

import torch


class UnsupportedModelError(ValueError):
    """Raised before any forward when the wrapped model uses unsupported semantics."""


def normalize_window(window) -> Optional[int]:
    """Normalize a native ``(left, right)`` attention window to the C5 contract.

    C5 ``window`` is the LEFT-only logical window (``pos_q - pos_k < window``);
    under bottom-right causality the right extent is always 0.  Native
    ``(left, right)`` tuples are normalized here (external review finding,
    TODO §14): ``right != 0`` is rejected with :class:`UnsupportedModelError`
    before any forward, ``left < 0`` means no window (``None``), otherwise the
    plain ``int(left)`` is returned.
    """
    if window is None:
        return None
    if isinstance(window, bool):
        raise UnsupportedModelError(f"unsupported native window {window!r}")
    if isinstance(window, int):
        left, right = window, 0
    elif isinstance(window, (tuple, list)) and len(window) == 2:
        left, right = int(window[0]), int(window[1])
    else:
        raise UnsupportedModelError(
            f"unsupported native window {window!r}; expected an int or a (left, right) pair"
        )
    if left < 0 and right < 0:
        return None  # native "unset" sentinel (flash_attn default (-1, -1)): no window
    if right != 0:
        raise UnsupportedModelError(
            f"native attention window right={right} != 0 rejected: the C5 window is the "
            "LEFT-only logical window (bottom-right causality implies right == 0)"
        )
    if left < 0:
        return None
    return left


# C5 attention op: op(q, k, v, *, segments, positions, scale, softcap=None, window=None)
AttentionOp = Callable[..., torch.Tensor]


@dataclass(frozen=True)
class Capabilities:
    """Declared native features of the wrapped model (C4 capability flags)."""

    positional: str               # "rope" (the only supported positional mode)
    rope_type: str                # "default" (the only supported rope variant)
    native_scale: Optional[float]  # attention scale explicitly supplied by the model; None -> native kernel default 1/sqrt(d_head)
    logits_softcap: Optional[float]    # final-logit softcap applied by native head postprocessing
    attention_softcap: Optional[float]  # softcap inside attention; None -> native attention has none
    sliding_window: bool          # model uses per-layer sliding windows
    gqa: bool                     # grouped-query attention (n_kv_heads < n_heads)
    qk_norm: bool                 # Q/K normalization applied before attention kernel entry
    head_bias: bool               # lm_head has a bias
    head_dtype: torch.dtype       # lm_head weight storage dtype; projection compute dtype follows the trunk compute/autocast dtype, as native
    tied_embeddings: bool         # lm_head.weight is the input embedding
    max_context: int              # model capacity: physical width must fit this
    attn_layout: str              # native attention tensor layout: "BTHD" (GPT-Lab) or "BHTD" (HF registry)
    attn_impl: str                # native attention implementation name


@dataclass
class ForwardStats:
    """Instrumentation for one adapter forward (or cumulative on the adapter)."""

    trunk_calls: int = 0                                  # native trunk forwards executed
    head_calls: list[tuple[int, ...]] = field(default_factory=list)   # input shape of each native head call
    attention_calls: list[dict] = field(default_factory=list)         # one entry per substituted attention call

    def merge(self, other: "ForwardStats") -> None:
        self.trunk_calls += other.trunk_calls
        self.head_calls.extend(other.head_calls)
        self.attention_calls.extend(other.attention_calls)


@dataclass
class TrunkOutput:
    hidden: torch.Tensor   # (B, T, D) after the native final norm; full head NOT executed
    stats: ForwardStats


@dataclass
class SelectedOutput:
    hidden: torch.Tensor   # (S, D) selected predictor hidden states
    logits: torch.Tensor   # (S, V) native selected-head projection incl. postprocessing
    stats: ForwardStats


class ModelBackend(Protocol):
    """Model-family glue. GPT-Lab's implementation lives in benchmarks/gptlab.py."""

    attn_layout: str

    def validate(self, model) -> None:
        """Raise UnsupportedModelError for anything unsupported, BEFORE forward."""
        ...

    def capabilities(self, model) -> Capabilities: ...

    def compute_dtype(self, model) -> torch.dtype:
        """Native trunk/projection dtype outside autocast."""
        ...

    def trunk(self, model, input_ids: torch.Tensor, positions: Optional[torch.Tensor]) -> torch.Tensor:
        """One native trunk forward -> (B, T, D) hidden states; never calls the LM head."""
        ...

    def head(self, model, hidden_sel: torch.Tensor, *, upcast: bool = False) -> torch.Tensor:
        """Native selected-head projection on (S, D) -> (S, V) with native postprocessing."""
        ...

    def native_loss(self, model, logits: torch.Tensor, labels: torch.Tensor, *, reduction: str = "mean") -> torch.Tensor:
        """Native loss semantics on already-projected logits."""
        ...

    def install_attention(self, model, op: AttentionOp, segments, positions, stats: ForwardStats) -> object:
        """Substitute every native attention call with `op`; return a restoration handle."""
        ...

    def restore_attention(self, model, handle) -> None: ...


def _default_segments(B: int, T: int, device) -> torch.Tensor:
    # Ordinary batch: each row is an isolated segment with no shared prefix.
    return torch.tensor([[i * T, (i + 1) * T, 0] for i in range(B)], dtype=torch.int32, device=device)


def _default_positions(B: int, T: int, device) -> torch.Tensor:
    return torch.arange(T, dtype=torch.int64, device=device).repeat(B)


class ModelAdapter:
    """Wrap an already-in-memory causal LM + tokenizer (C4)."""

    def __init__(self, model, tokenizer, *, backend: Optional[ModelBackend] = None, max_rows: Optional[int] = None):
        if backend is None:
            backend = hf_backend(model)  # raises UnsupportedModelError if not HF-like
        self.model = model
        self.tokenizer = tokenizer
        self.backend = backend
        backend.validate(model)  # reject unsupported semantics before any forward
        self.capabilities = backend.capabilities(model)
        self.max_rows = max_rows
        self.stats = ForwardStats()

    # ------------------------------------------------------------------ #
    # validation                                                          #
    # ------------------------------------------------------------------ #

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def compute_dtype(self) -> torch.dtype:
        device_type = self.device.type
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
        return self.backend.compute_dtype(self.model)

    @property
    def vocab_size(self) -> int:
        return int(self.model.config.vocab_size)

    def check_batch(self, input_ids: torch.Tensor, positions: Optional[torch.Tensor] = None,
                    segments: Optional[torch.Tensor] = None) -> tuple[int, int]:
        if not isinstance(input_ids, torch.Tensor) or input_ids.dim() != 2:
            raise ValueError(f"input_ids must be a 2D tensor (B, T), got {type(input_ids)}")
        B, T = input_ids.shape
        if B < 1 or T < 1:
            raise ValueError(f"empty batch: B={B}, T={T}")
        cap = self.capabilities.max_context
        if T > cap:
            raise UnsupportedModelError(
                f"physical width T={T} exceeds model capacity max_context={cap}; "
                "packed width must fit actual model capacity (logical position reuse is not enough)")
        if self.max_rows is not None and B > self.max_rows:
            raise ValueError(f"batch has {B} rows > max_rows={self.max_rows}")
        if positions is not None:
            if positions.shape != (B, T):
                raise ValueError(f"positions must have shape {(B, T)}, got {tuple(positions.shape)}")
            if not positions.dtype in (torch.int32, torch.int64):
                raise ValueError(f"positions must be an integer tensor, got {positions.dtype}")
            pmin, pmax = int(positions.min()), int(positions.max())
            if pmin < 0 or pmax >= cap:
                raise UnsupportedModelError(
                    f"logical positions [{pmin}, {pmax}] outside model rope range [0, {cap})")
        if segments is not None:
            if segments.dim() != 2 or segments.shape[1] != 3:
                raise ValueError(f"segments must have shape (R, 3), got {tuple(segments.shape)}")
            if not segments.dtype in (torch.int32, torch.int64):
                raise ValueError(f"segments must be an integer tensor, got {segments.dtype}")
            s, e, p = segments[:, 0], segments[:, 1], segments[:, 2]
            if int(s.min()) < 0 or int(e.max()) > T or bool((s > e).any()):
                raise ValueError(f"segments [start, end) must satisfy 0 <= start <= end <= T={T}, got {segments.tolist()}")
            if int(p.min()) < 0 or int(p.max()) > T:
                raise ValueError(f"segment prefix_len must be within [0, T={T}], got {segments.tolist()}")
        return B, T

    # ------------------------------------------------------------------ #
    # attention substitution (C4/C5)                                      #
    # ------------------------------------------------------------------ #

    @contextlib.contextmanager
    def eval_mode(self):
        """Temporarily evaluate while preserving every module's training flag."""
        states = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            yield
        finally:
            for module, training in states:
                module.training = training

    @contextlib.contextmanager
    def attention_override(self, op: AttentionOp, *, segments: Optional[torch.Tensor] = None,
                           positions: Optional[torch.Tensor] = None, stats: Optional[ForwardStats] = None):
        """Substitute every native attention call with `op` (C5 signature).

        The native attention callables (and eval/train state) are restored on
        normal AND exceptional exit.
        """
        if not callable(op):
            raise TypeError("attention op must be callable with the C5 signature")
        stats = stats if stats is not None else self.stats
        handle = self.backend.install_attention(self.model, op, segments, positions, stats)
        try:
            with self.eval_mode():
                yield self
        finally:
            self.backend.restore_attention(self.model, handle)

    # ------------------------------------------------------------------ #
    # forwards                                                            #
    # ------------------------------------------------------------------ #

    def forward_hidden(self, input_ids: torch.Tensor, *, positions: Optional[torch.Tensor] = None,
                       segments: Optional[torch.Tensor] = None,
                       attention_op: Optional[AttentionOp] = None) -> TrunkOutput:
        """ONE native trunk forward per batch -> (B, T, D) hidden states.

        The full vocabulary projection is never executed.  `positions`
        (B, T) are logical (branch-local) positions passed through to the
        native trunk; `segments`/`attention_op` feed the C5 attention override.
        """
        if input_ids.dtype != torch.long:
            input_ids = input_ids.long()
        B, T = self.check_batch(input_ids, positions, segments)
        input_ids = input_ids.to(self.device)
        if positions is not None:
            positions = positions.to(self.device)
        stats = ForwardStats()
        if attention_op is not None:
            with self.attention_override(attention_op, segments=segments, positions=positions, stats=stats):
                hidden = self.backend.trunk(self.model, input_ids, positions)
        else:
            with self.eval_mode():
                hidden = self.backend.trunk(self.model, input_ids, positions)
        stats.trunk_calls = 1
        self.stats.merge(stats)
        return TrunkOutput(hidden=hidden, stats=stats)

    def head(self, hidden_sel: torch.Tensor, *, upcast: bool = False) -> torch.Tensor:
        """Native selected-head projection on selected (S, D) states -> (S, V) logits."""
        if hidden_sel.dim() != 2:
            raise ValueError(f"hidden_sel must be (S, D), got {tuple(hidden_sel.shape)}")
        stats = ForwardStats(head_calls=[tuple(hidden_sel.shape)])
        logits = self.backend.head(self.model, hidden_sel, upcast=upcast)
        self.stats.merge(stats)
        return logits

    def forward_selected(self, input_ids: torch.Tensor, *, select: torch.Tensor,
                         positions: Optional[torch.Tensor] = None,
                         segments: Optional[torch.Tensor] = None,
                         attention_op: Optional[AttentionOp] = None,
                         upcast: bool = False) -> SelectedOutput:
        """One trunk forward + native selected head at `select` (S, 2) (row, col) pairs."""
        B, T = input_ids.shape[0], input_ids.shape[-1]
        out = self.forward_hidden(input_ids, positions=positions, segments=segments, attention_op=attention_op)
        if select.dim() != 2 or select.shape[1] != 2:
            raise ValueError(f"select must be (S, 2) (row, col) pairs, got {tuple(select.shape)}")
        rows, cols = select[:, 0].to(self.device), select[:, 1].to(self.device)
        if rows.numel() and (int(rows.min()) < 0 or int(rows.max()) >= B or int(cols.min()) < 0 or int(cols.max()) >= T):
            raise ValueError(f"select indices out of range for input (B={B}, T={T}): {select.tolist()}")
        hidden_sel = out.hidden[rows, cols]
        logits = self.head(hidden_sel, upcast=upcast)
        return SelectedOutput(hidden=hidden_sel, logits=logits, stats=out.stats)

    def native_loss(self, logits: torch.Tensor, labels: torch.Tensor, *, reduction: str = "mean") -> torch.Tensor:
        """Native loss semantics on projected logits (fp32 upcast inside, as native)."""
        return self.backend.native_loss(self.model, logits, labels, reduction=reduction)

    def select_hidden(self, hidden: torch.Tensor, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Select and deduplicate predictor states from one trunk output (I2).

        ``hidden`` is ``(B, T, D)`` from :meth:`forward_hidden`; ``keys`` is a 1D
        int64 tensor of flat predictor keys into the ``(B, T)`` grid (ordinary:
        ``row * T + col``; packed: packed positions — the SAME operation for both
        strategies, no fork).  Returns ``(hidden_u, inverse)`` with ``hidden_u``
        the ``(U, D)`` unique predictor states (first occurrence of each key) and
        ``inverse`` ``(S,)`` such that ``keys == unique_keys[inverse]``; scoring
        then runs once per unique state.  No head call is executed here — the
        full vocabulary projection stays skipped (``stats.head_calls`` is not
        touched).
        """
        if not isinstance(hidden, torch.Tensor) or hidden.dim() != 3:
            raise ValueError(f"hidden must be a 3D tensor (B, T, D), got {type(hidden).__name__}")
        k = torch.as_tensor(keys, dtype=torch.long, device=hidden.device)
        if k.dim() != 1:
            raise ValueError(f"keys must be a 1D tensor of flat predictor keys, got shape {tuple(k.shape)}")
        hidden_flat = hidden.reshape(-1, hidden.shape[-1])
        sel = hidden_flat[k]  # (S, D) selected predictor states
        uniq, inverse = torch.unique(k, return_inverse=True)
        # first occurrence of each unique key -> deduplicated predictor states
        # (float scatter: exact for indices < 2**24, MPS-safe)
        n_sel = sel.shape[0]
        firstf = torch.full((uniq.numel(),), float(n_sel), dtype=torch.float32, device=hidden.device)
        firstf.scatter_reduce_(
            0, inverse, torch.arange(n_sel, dtype=torch.float32, device=hidden.device), reduce="amin"
        )
        hidden_u = sel[firstf.to(torch.long)]  # (U, D) unique predictor states
        return hidden_u, inverse.reshape(-1)


# ---------------------------------------------------------------------- #
# HF-style backend (transformers, lazily imported; duck-typed detection)  #
# ---------------------------------------------------------------------- #


def hf_backend(model) -> ModelBackend:
    """Return the built-in HF backend if `model` looks like a HF ForCausalLM."""
    cfg = getattr(model, "config", None)
    if (hasattr(model, "model") and hasattr(model, "lm_head")
            and cfg is not None and hasattr(cfg, "_attn_implementation")
            and hasattr(model.model, "layers")):
        return HFBackend()
    raise UnsupportedModelError(
        "model is not HF-style (needs .model/.lm_head/.config._attn_implementation); "
        "pass an explicit backend, e.g. benchmarks/gptlab.gptlab_adapter for GPT-Lab")


class HFBackend:
    """Backend for HF causal LMs (verified against transformers 5.27).

    Supported metadata (anything else is rejected in validate()):
    - native attention implementation "sdpa" or "eager" only; substituted
      eager requires registry dispatch (verified with Transformers 5.6.2).
      Older Llama eager implementations that bypass the registry are rejected
      by the per-layer interception guard; native eager forwards remain usable;
    - rope positional encoding with rope_type "default" only (checked in both
      config.rope_parameters["rope_type"] and the legacy config.rope_type);
      dynamic/length-dependent and absolute-position modes are rejected;
    - optional GQA, per-layer sliding windows (window=(left, 0)), Q/K norm
      modules when present (applied natively before the registry call);
    - optional logits softcap via config.logits_softcap using the standard HF
      tanh formula; attention softcap is rejected for sdpa (the native
      registry raises for it) and passed through for eager;
    - the attention scale actually supplied by each module (`scaling` kwarg,
      e.g. head_dim**-0.5) is forwarded to the injected op, never overridden.
    """

    attn_layout = "BHTD"  # HF registry: inputs (B,H,T,D), outputs (B,T,H,D)

    # -- validation / capabilities ------------------------------------ #

    def _impl(self, model) -> str:
        return getattr(model.config, "_attn_implementation", None) or "sdpa"

    def _rope_type(self, cfg) -> str:
        rp = dict(getattr(cfg, "rope_parameters", None) or {})
        return str(rp.get("rope_type", getattr(cfg, "rope_type", "default")))

    def validate(self, model) -> None:
        cfg = model.config
        impl = self._impl(model)
        if impl not in ("sdpa", "eager"):
            raise UnsupportedModelError(
                f"HF attn implementation {impl!r} unsupported by the adapter; supported: 'sdpa', 'eager'")
        pet = getattr(cfg, "position_embedding_type", "rope")
        if pet not in (None, "rope"):
            raise UnsupportedModelError(f"absolute-position mode position_embedding_type={pet!r} rejected; only rope")
        rp = dict(getattr(cfg, "rope_parameters", None) or {})
        rope_type = self._rope_type(cfg)
        if rope_type != "default" or "dynamic" in rope_type:
            raise UnsupportedModelError(
                f"rope_type {rope_type!r} rejected (dynamic/length-dependent positions unsupported); only 'default'")
        if rp and rp.get("partial_rotary_factor", 1.0) != 1.0:
            raise UnsupportedModelError("partial_rotary_factor != 1 rejected")
        if rp and rp.get("attention_factor") is not None:
            raise UnsupportedModelError("rope attention_factor rejected")
        if getattr(cfg, "final_logit_softcapping", False):
            raise UnsupportedModelError("final_logit_softcapping rejected; only config.logits_softcap tanh formula")
        attn_softcap = getattr(cfg, "attn_softcap", None)
        if attn_softcap is not None and impl == "sdpa":
            raise UnsupportedModelError(
                f"attn_softcap={attn_softcap} with sdpa attention is rejected (native sdpa raises for softcap)")
        if not hasattr(model.lm_head, "weight"):
            raise UnsupportedModelError("lm_head without weight rejected")
        if int(cfg.max_position_embeddings) < 1:
            raise UnsupportedModelError("max_position_embeddings must be positive")
        # normalize every per-layer native window BEFORE any forward: right != 0
        # is rejected here, left < 0 -> None, else the C5 left-only int
        for layer in model.model.layers:
            normalize_window(self._window_for_raw(layer.self_attn))

    def capabilities(self, model) -> Capabilities:
        cfg = model.config
        attn0 = model.model.layers[0].self_attn
        layer_types = getattr(cfg, "layer_types", None)
        sliding = getattr(cfg, "sliding_window", None) is not None or (
            layer_types is not None and any(lt == "sliding_attention" for lt in layer_types))
        return Capabilities(
            positional="rope",
            rope_type=self._rope_type(cfg),
            native_scale=getattr(attn0, "scaling", None),
            logits_softcap=getattr(cfg, "logits_softcap", None),
            attention_softcap=getattr(cfg, "attn_softcap", None),
            sliding_window=bool(sliding),
            gqa=int(cfg.num_attention_heads) != int(cfg.num_key_value_heads),
            qk_norm=hasattr(attn0, "q_norm") and hasattr(attn0, "k_norm"),
            head_bias=model.lm_head.bias is not None,
            head_dtype=model.lm_head.weight.dtype,
            tied_embeddings=bool(getattr(cfg, "tie_word_embeddings", False)),
            max_context=int(cfg.max_position_embeddings),
            attn_layout=self.attn_layout,
            attn_impl=self._impl(model),
        )

    # -- trunk / head / loss ------------------------------------------- #

    def compute_dtype(self, model) -> torch.dtype:
        return model.lm_head.weight.dtype

    def trunk(self, model, input_ids: torch.Tensor, positions: Optional[torch.Tensor]) -> torch.Tensor:
        kwargs = dict(input_ids=input_ids, attention_mask=None, use_cache=False)
        if positions is not None:
            kwargs["position_ids"] = positions
        out = model.model(**kwargs)  # native trunk: embeddings..final norm, no lm_head
        return out.last_hidden_state

    def head(self, model, hidden_sel: torch.Tensor, *, upcast: bool = False) -> torch.Tensor:
        logits = model.lm_head(hidden_sel)
        s = getattr(model.config, "logits_softcap", None)
        if s is not None:  # standard HF tanh formula (e.g. Gemma3)
            logits = logits / s
            logits = torch.tanh(logits)
            logits = logits * s
        if upcast:
            logits = logits.float()
        return logits

    def native_loss(self, model, logits: torch.Tensor, labels: torch.Tensor, *, reduction: str = "mean") -> torch.Tensor:
        del reduction  # HF loss_function fixes its own reduction
        return model.loss_function(logits=logits, labels=labels, vocab_size=model.config.vocab_size)

    # -- attention substitution ---------------------------------------- #

    def _window_for_raw(self, module) -> Optional[tuple[int, int]]:
        """The native ``(left, right)`` window of one attention module (or None)."""
        cfg = module.config
        layer_types = getattr(cfg, "layer_types", None)
        if layer_types is not None:
            idx = getattr(module, "layer_idx", None)
            lt = layer_types[idx] if idx is not None and idx < len(layer_types) else "full_attention"
            if lt != "sliding_attention":
                return None
        w = getattr(module, "sliding_window", None)
        if w is None:
            w = getattr(cfg, "sliding_window", None)
        return (int(w), 0) if w else None

    def _window_for(self, module) -> Optional[int]:
        """C5 left-only logical window: native (left, right) normalized.

        ``right != 0`` -> :class:`UnsupportedModelError` (rejected in validate(),
        before any forward); ``left < 0`` -> None; else ``int(left)``.
        """
        return normalize_window(self._window_for_raw(module))

    def install_attention(self, model, op: AttentionOp, segments, positions, stats: ForwardStats):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # lazy: bench-only dep
        try:
            from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        except ImportError:
            ALL_MASK_ATTENTION_FUNCTIONS = None  # older HF keeps its native mask allocation

        reg = ALL_ATTENTION_FUNCTIONS
        key = self._impl(model)
        registries = [reg]
        if ALL_MASK_ATTENTION_FUNCTIONS is not None:
            registries.append(ALL_MASK_ATTENTION_FUNCTIONS)
        saved = [(r, key in r._local_mapping, r._local_mapping.get(key)) for r in registries]
        expected = [layer.self_attn for layer in model.model.layers]
        intercepted = []
        # C5 metadata is compact integer branch/position data; the op receives
        # it on CPU.  Hoist the host copy OUT of the per-layer wrapper: one
        # install == one batch, so the metadata is copied to host exactly once
        # per batch, never per layer/forward (I1: no repeated per-layer
        # transfers/probes; a device backend transfers it to its device once
        # per batch in its own op factory).
        seg_cpu = segments.cpu() if segments is not None else None
        pos_cpu = positions.reshape(-1).cpu() if positions is not None else None
        default_cache: dict = {}

        def wrapper(module, q, k, v, attention_mask=None, dropout=0.0, scaling=None, is_causal=None, **kwargs):
            # Native HF registry layout: q (B,Hq,T,D), k/v (B,Hkv,T,D); return (B,T,Hq,D).
            del attention_mask, is_causal  # visibility comes from segments/positions via the op
            B, Hq, T, D = q.shape
            Hkv = k.shape[1]
            qf = q.transpose(1, 2).reshape(B * T, Hq, D)
            kf = k.transpose(1, 2).reshape(B * T, Hkv, D)
            vf = v.transpose(1, 2).reshape(B * T, Hkv, D)
            # CPU metadata keeps the op device-portable (the Torch oracle builds
            # its dense mask on CPU and moves it to q.device itself).
            seg = seg_cpu if seg_cpu is not None else default_cache.setdefault(
                ("seg", B, T), _default_segments(B, T, "cpu"))
            pos = pos_cpu if pos_cpu is not None else default_cache.setdefault(
                ("pos", B, T), _default_positions(B, T, "cpu"))
            # actual supplied scale; None -> native kernel default 1/sqrt(d_head). Never overridden.
            scale = scaling if scaling is not None else 1.0 / math.sqrt(D)
            window_raw = self._window_for_raw(module)          # native (left, right) for provenance
            window = normalize_window(window_raw)              # C5 left-only; right != 0 rejected in validate()
            softcap = kwargs.get("softcap", None)
            out = op(qf, kf, vf, segments=seg, positions=pos, scale=scale, softcap=softcap, window=window)
            intercepted.append(module)
            stats.attention_calls.append({
                "native_shape": tuple(q.shape), "T": B * T, "Hq": Hq, "Hkv": Hkv,
                "scale": scale, "window": window_raw, "window_c5": window, "softcap": softcap,
            })
            return out.reshape(B, T, Hq, D), None  # registry returns (B,T,H,D)

        def verify_interception(module, args, output):
            complete = intercepted == expected
            intercepted.clear()
            if output is not None and not complete:
                raise UnsupportedModelError("HF attention override did not intercept every layer exactly once")

        hook = model.model.register_forward_hook(verify_interception, always_call=True)
        reg[key] = wrapper  # instance-local mapping only; global registry untouched
        if ALL_MASK_ATTENTION_FUNCTIONS is not None:
            ALL_MASK_ATTENTION_FUNCTIONS[key] = lambda **kwargs: None
        return (saved, key, hook)

    def restore_attention(self, model, handle) -> None:
        saved, key, hook = handle
        hook.remove()
        for reg, had_local, old_local in saved:
            if had_local:
                reg._local_mapping[key] = old_local
            else:
                reg._local_mapping.pop(key, None)
