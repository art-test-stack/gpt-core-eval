"""Layout planning for CORE evaluation (contract C3, TODO section 14).

Two strategies are provided:

* :func:`plan_ordinary` — ordinary cross-question batching. Answer alternatives
  are flattened into rows up front; batches are planned under row/token/width
  limits and right-padded with a pad id.  Right padding can never alter a valid
  causal position: real tokens keep positions ``0..len-1`` at the left of the
  row and pad positions are set past the last valid position, so padded keys
  are never causally visible even if a mask were dropped.

* :func:`pack_shared_prefix` / :func:`plan_packed` — contiguous shared-prefix
  packing.  Rows of one question share their *actual cropped token prefix*,
  which is stored exactly once in a single contiguous buffer (``input_ids``),
  together with branch-local logical ``positions``, compact ``segments`` and an
  exact ``score_map``.  Rows of different questions never share a prefix: they
  are packed as independent rows (``prefix_len == 0``) and stay isolated.

Segment semantics (``segments`` is an ``(S, 3)`` int32 tensor of
``[start, end, prefix_len)`` rows forming an ordered partition of ``[0, T)``):

* segment ``r`` owns packed tokens ``[start, end)``;
* if ``prefix_len > 0``, the shared root prefix occupies packed positions
  ``[0, prefix_len)`` (the root segment itself has ``prefix_len == 0``) and
  every sharing branch has ``start >= prefix_len``;
* ``prefix_len == 0`` marks an independent row: it sees only its own segment.

Limits (laptop contract): at most ``max_rows`` (default 4) rows per forward
*including expanded options*, logical context ``<= max_context`` (default 258),
and the packed/padded physical width is bounded by ``max_width`` / the batch
token budget and recorded separately from the logical context.  Oversize rows
are cropped (never silently skipped) and recorded via ``cropped`` /
``original_length``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import torch

MAX_ROWS_PER_FORWARD = 4
MAX_LOGICAL_CONTEXT = 258

KINDS = ("mc", "schema", "lm")


class LayoutError(ValueError):
    """Rows or limits violate the layout contract."""


class PackedTooWide(LayoutError):
    """A packed batch would exceed the physical width bound."""


@dataclass(frozen=True)
class Row:
    """One flattened prepared row (C2): a (question, option) pair for mc/schema
    or a single LM continuation row.

    ``score_start``/``score_end`` are the declared scored span ``[start, end)``
    in row coordinates.  The predictor of token ``i`` is ``i - 1``; therefore a
    non-empty span must satisfy ``score_start >= 1`` so position 0 never
    predicts a negative index.  An empty span (``score_start == score_end``)
    scores nothing.
    """

    question_id: str
    option: int
    kind: str
    token_ids: Sequence[int]
    score_start: int
    score_end: int
    gold: int = 0
    task: str = ""
    cropped: bool = False

    def __post_init__(self) -> None:
        ids = tuple(int(t) for t in self.token_ids)
        if not ids:
            raise LayoutError("row must contain at least one token")
        if self.kind not in KINDS:
            raise LayoutError(f"unknown row kind {self.kind!r}; expected one of {KINDS}")
        n = len(ids)
        s, e = int(self.score_start), int(self.score_end)
        if not 1 <= s <= e <= n:
            raise LayoutError(
                f"invalid score span [{s}, {e}) for a row of length {n}: "
                "need 1 <= score_start <= score_end <= len(token_ids) "
                "(position 0 never predicts a negative index)"
            )
        object.__setattr__(self, "token_ids", ids)
        object.__setattr__(self, "score_start", s)
        object.__setattr__(self, "score_end", e)
        object.__setattr__(self, "option", int(self.option))
        object.__setattr__(self, "gold", int(self.gold))

    @property
    def length(self) -> int:
        return len(self.token_ids)

    @property
    def scorable(self) -> bool:
        return self.score_end > self.score_start


@dataclass(frozen=True)
class RowMeta:
    """Per flattened-row metadata carried by every batch."""

    question_id: str
    option: int
    kind: str
    gold: int
    task: str
    cropped: bool
    original_length: int
    score_start: int  # effective (post-crop) span in row coordinates
    score_end: int
    segment: int  # packed: index into segments; ordinary: row index


@dataclass
class OrdinaryBatch:
    """Right-padded cross-question batch of flattened rows."""

    input_ids: torch.Tensor  # (R, W) int32, right-padded with pad_token_id
    positions: torch.Tensor  # (R, W) int32; pads get `length` (never causally visible)
    attention_mask: torch.Tensor  # (R, W) bool, True = real token
    score_spans: torch.Tensor  # (R, 2) int32 effective spans in row coordinates
    row_meta: list[RowMeta]
    width: int  # physical padded width W, recorded separately from logical tokens
    logical_tokens: int  # sum of real row lengths
    pad_token_id: int
    max_rows: int
    max_tokens: int
    max_context: int

    @property
    def n_rows(self) -> int:
        return self.input_ids.shape[0]

    @property
    def row_map(self) -> list[tuple[str, int]]:
        """Flattened row -> (question_id, option)."""
        return [(m.question_id, m.option) for m in self.row_meta]


@dataclass
class PackedBatch:
    """Contiguous shared-prefix packed batch (C3).

    ``input_ids`` is a 1D int32 tensor of contiguous tokens with the shared
    prefix stored exactly once.  ``segments`` is the (S, 3) int32 segment
    table (see module docstring); the root prefix segment comes first when
    present.  ``score_map[r]`` is an (M, 2) int32 tensor of packed
    (predictor, target) positions for row ``r`` — exactly the declared span,
    never a tail by assumption.
    """

    input_ids: torch.Tensor  # (T,) int32
    positions: torch.Tensor  # (T,) int32 branch-local logical positions
    segments: torch.Tensor  # (S, 3) int32 [start, end, prefix_len)
    score_map: list[torch.Tensor]  # per row: (M, 2) int32 (predictor, target)
    row_meta: list[RowMeta]
    row_segment: torch.Tensor  # (R,) int32 segment index per flattened row
    prefix_len: int
    physical_width: int  # T, recorded separately from logical context
    logical_context: int  # max logical position + 1
    max_rows: int
    max_context: int
    max_width: int

    @property
    def n_rows(self) -> int:
        return len(self.row_meta)

    @property
    def n_segments(self) -> int:
        return int(self.segments.shape[0])

    @property
    def row_map(self) -> list[tuple[str, int]]:
        return [(m.question_id, m.option) for m in self.row_meta]


def _crop_row(row: Row, max_context: int) -> Row:
    """Left-crop a row to ``max_context`` tokens, keeping the scored tail.

    The effective span keeps only tokens whose predictor survives the crop
    (``score_start >= 1`` in the cropped row); the crop is recorded, never
    silent.
    """
    if row.length <= max_context:
        return row
    shift = row.length - max_context
    ids = row.token_ids[shift:]
    n = len(ids)
    s = max(row.score_start - shift, 1)
    e = row.score_end - shift
    if e < s:
        e = s  # empty span
    return Row(
        question_id=row.question_id,
        option=row.option,
        kind=row.kind,
        token_ids=ids,
        score_start=s,
        score_end=e,
        gold=row.gold,
        task=row.task,
        cropped=True,
    )


def _common_prefix_len(seqs: Sequence[Sequence[int]]) -> int:
    if not seqs:
        return 0
    pl = 0
    for toks in zip(*seqs):
        if len(set(toks)) == 1:
            pl += 1
        else:
            break
    return pl


def _chunks(items: Sequence, size: int) -> Iterator[Sequence]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _check_limits(max_rows: int, max_context: int) -> None:
    if max_rows < 1:
        raise LayoutError(f"max_rows must be >= 1, got {max_rows}")
    if max_context < 1:
        raise LayoutError(f"max_context must be >= 1, got {max_context}")


def plan_ordinary(
    rows: Sequence[Row],
    max_rows: int = MAX_ROWS_PER_FORWARD,
    max_tokens: int = 1024,
    *,
    max_context: int = MAX_LOGICAL_CONTEXT,
    pad_token_id: int = 0,
) -> list[OrdinaryBatch]:
    """Plan ordinary cross-question batches over flattened rows.

    Greedy, stable (input order preserved).  Each batch holds at most
    ``max_rows`` rows and at most ``max_tokens`` logical tokens; the padded
    physical width ``W`` is bounded by ``max_tokens`` and recorded separately.
    A single row longer than ``min(max_context, max_tokens)`` is cropped to
    that bound and recorded as ``cropped`` (limits are never silently
    disabled).  Oversize questions are split across microbatches; reassemble
    them with :func:`question_row_index`.
    """
    _check_limits(max_rows, max_context)
    if max_tokens < 1:
        raise LayoutError(f"max_tokens must be >= 1, got {max_tokens}")
    row_cap = min(max_context, max_tokens)
    prepped: list[tuple[int, Row]] = []
    for r in rows:
        if not isinstance(r, Row):
            raise LayoutError(f"expected Row, got {type(r).__name__}")
        prepped.append((r.length, _crop_row(r, row_cap)))

    batches: list[OrdinaryBatch] = []
    cur: list[tuple[int, Row]] = []
    cur_tokens = 0
    for item in prepped:
        r = item[1]
        if cur and (len(cur) + 1 > max_rows or cur_tokens + r.length > max_tokens):
            batches.append(_make_ordinary(cur, max_rows, max_tokens, max_context, pad_token_id))
            cur, cur_tokens = [], 0
        cur.append(item)
        cur_tokens += r.length
    if cur:
        batches.append(_make_ordinary(cur, max_rows, max_tokens, max_context, pad_token_id))
    return batches


def _make_ordinary(
    prepped: Sequence[tuple[int, Row]],
    max_rows: int,
    max_tokens: int,
    max_context: int,
    pad_token_id: int,
) -> OrdinaryBatch:
    n = len(prepped)
    width = max(r.length for _, r in prepped)
    input_ids = torch.full((n, width), int(pad_token_id), dtype=torch.int32)
    positions = torch.zeros((n, width), dtype=torch.int32)
    mask = torch.zeros((n, width), dtype=torch.bool)
    spans = torch.zeros((n, 2), dtype=torch.int32)
    meta: list[RowMeta] = []
    for i, (orig_len, r) in enumerate(prepped):
        input_ids[i, : r.length] = torch.tensor(r.token_ids, dtype=torch.int32)
        positions[i, : r.length] = torch.arange(r.length, dtype=torch.int32)
        # Right padding cannot alter valid causal positions: real tokens keep
        # positions 0..len-1, pads sit past the last valid position.
        positions[i, r.length :] = r.length
        mask[i, : r.length] = True
        spans[i, 0] = r.score_start
        spans[i, 1] = r.score_end
        meta.append(
            RowMeta(
                question_id=r.question_id,
                option=r.option,
                kind=r.kind,
                gold=r.gold,
                task=r.task,
                cropped=r.cropped,
                original_length=orig_len,
                score_start=r.score_start,
                score_end=r.score_end,
                segment=i,
            )
        )
    return OrdinaryBatch(
        input_ids=input_ids,
        positions=positions,
        attention_mask=mask,
        score_spans=spans,
        row_meta=meta,
        width=width,
        logical_tokens=sum(r.length for _, r in prepped),
        pad_token_id=int(pad_token_id),
        max_rows=max_rows,
        max_tokens=max_tokens,
        max_context=max_context,
    )


def pack_shared_prefix(
    rows: Sequence[Row],
    *,
    max_rows: int = MAX_ROWS_PER_FORWARD,
    max_context: int = MAX_LOGICAL_CONTEXT,
    max_width: int = 4096,
) -> PackedBatch:
    """Pack ``rows`` into one contiguous shared-prefix :class:`PackedBatch`.

    The largest same-question group (ties: longer common prefix) shares its
    actual cropped token prefix, stored once at packed positions
    ``[0, prefix_len)``; all other rows become independent rows
    (``prefix_len == 0``) and stay isolated from the group and each other.
    Sharing is only used within one ``question_id`` — sharing across questions
    is not semantically valid.

    Raises :class:`LayoutError` if there are more than ``max_rows`` rows and
    :class:`PackedTooWide` if the physical width would exceed ``max_width``.
    """
    _check_limits(max_rows, max_context)
    if max_width < 1:
        raise LayoutError(f"max_width must be >= 1, got {max_width}")
    if len(rows) > max_rows:
        raise LayoutError(
            f"pack_shared_prefix got {len(rows)} rows but max_rows={max_rows} "
            "(limit counts expanded options); split the question across microbatches"
        )
    prepped: list[tuple[int, Row]] = []
    for r in rows:
        if not isinstance(r, Row):
            raise LayoutError(f"expected Row, got {type(r).__name__}")
        prepped.append((r.length, _crop_row(r, max_context)))

    # Choose the shareable group: same question_id, >= 2 rows, common prefix >= 1.
    groups: dict[str, list[int]] = {}
    for i, (_, r) in enumerate(prepped):
        groups.setdefault(r.question_id, []).append(i)
    prefix_len = 0
    group_idx: list[int] = []
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        pl = _common_prefix_len([prepped[i][1].token_ids for i in idxs])
        if pl >= 1 and (len(idxs), pl) > (len(group_idx), prefix_len):
            prefix_len, group_idx = pl, idxs
    shared = set(group_idx)

    segments: list[list[int]] = []
    input_ids: list[int] = []
    positions: list[int] = []
    row_segment: list[int] = []
    score_map: list[torch.Tensor] = []
    meta: list[RowMeta] = []

    if prefix_len > 0:
        segments.append([0, prefix_len, 0])  # shared root segment
        input_ids.extend(prepped[group_idx[0]][1].token_ids[:prefix_len])
        positions.extend(range(prefix_len))

    offset = prefix_len
    order = [i for i in range(len(prepped)) if i in shared] + [
        i for i in range(len(prepped)) if i not in shared
    ]
    for i in order:
        orig_len, r = prepped[i]
        seg_idx = len(segments)
        if i in shared:
            branch = r.token_ids[prefix_len:]
            start, end = offset, offset + len(branch)
            segments.append([start, end, prefix_len])
            input_ids.extend(branch)
            positions.extend(range(prefix_len, prefix_len + len(branch)))

            def mapping(j: int, start: int = start) -> int:
                return j if j < prefix_len else start + (j - prefix_len)

        else:
            start, end = offset, offset + r.length
            segments.append([start, end, 0])
            input_ids.extend(r.token_ids)
            positions.extend(range(r.length))

            def mapping(j: int, start: int = start) -> int:
                return start + j

        offset = end
        row_segment.append(seg_idx)
        sm = [[mapping(t - 1), mapping(t)] for t in range(r.score_start, r.score_end)]
        score_map.append(torch.tensor(sm, dtype=torch.int32).reshape(-1, 2))
        meta.append(
            RowMeta(
                question_id=r.question_id,
                option=r.option,
                kind=r.kind,
                gold=r.gold,
                task=r.task,
                cropped=r.cropped,
                original_length=orig_len,
                score_start=r.score_start,
                score_end=r.score_end,
                segment=seg_idx,
            )
        )

    physical_width = offset
    if physical_width > max_width:
        raise PackedTooWide(
            f"packed physical width {physical_width} exceeds max_width={max_width}"
        )
    seg_t = torch.tensor(segments, dtype=torch.int32).reshape(-1, 3)
    pos_t = torch.tensor(positions, dtype=torch.int32)
    logical_context = int(pos_t.max().item()) + 1 if physical_width else 0
    if logical_context > max_context:
        raise LayoutError(
            f"logical context {logical_context} exceeds max_context={max_context}"
        )
    return PackedBatch(
        input_ids=torch.tensor(input_ids, dtype=torch.int32),
        positions=pos_t,
        segments=seg_t,
        score_map=score_map,
        row_meta=meta,
        row_segment=torch.tensor(row_segment, dtype=torch.int32),
        prefix_len=prefix_len,
        physical_width=physical_width,
        logical_context=logical_context,
        max_rows=max_rows,
        max_context=max_context,
        max_width=max_width,
    )


def plan_packed(
    rows: Sequence[Row],
    *,
    max_rows: int = MAX_ROWS_PER_FORWARD,
    max_context: int = MAX_LOGICAL_CONTEXT,
    max_width: int = 4096,
    max_tokens: int | None = None,
) -> list[PackedBatch]:
    """Plan packed batches over all flattened rows.

    Questions are processed in first-appearance order; rows of different
    questions may share one forward (one question shares its prefix, the rest
    ride along as isolated independent rows).  Oversize questions are split
    across microbatches — reassemble with :func:`question_row_index`.
    """
    _check_limits(max_rows, max_context)
    row_cap = min(max_context, max_width)
    prepped: list[tuple[int, Row]] = []
    for r in rows:
        if not isinstance(r, Row):
            raise LayoutError(f"expected Row, got {type(r).__name__}")
        prepped.append((r.length, _crop_row(r, row_cap)))

    by_q: dict[str, list[tuple[int, Row]]] = {}
    for item in prepped:
        by_q.setdefault(item[1].question_id, []).append(item)

    batches: list[PackedBatch] = []
    pending: list[tuple[int, Row]] = []

    def flush() -> None:
        nonlocal pending
        if pending:
            batches.append(
                pack_shared_prefix(
                    [r for _, r in pending],
                    max_rows=max_rows,
                    max_context=row_cap,
                    max_width=max_width,
                )
            )
            pending = []

    for qid in by_q:
        for chunk in _chunks(by_q[qid], max_rows):
            candidate = pending + list(chunk)
            fits = len(candidate) <= max_rows and (
                max_tokens is None
                or sum(r.length for _, r in candidate) <= max_tokens
            )
            if fits:
                try:
                    pack_shared_prefix(
                        [r for _, r in candidate],
                        max_rows=max_rows,
                        max_context=row_cap,
                        max_width=max_width,
                    )
                    pending = candidate
                    continue
                except PackedTooWide:
                    pass
            flush()
            batches.extend(_pack_chunk(list(chunk), max_rows, row_cap, max_width, max_tokens))
    flush()
    return batches


def _pack_chunk(
    chunk: list[tuple[int, Row]],
    max_rows: int,
    max_context: int,
    max_width: int,
    max_tokens: int | None,
) -> list[PackedBatch]:
    """Pack one question chunk, splitting further only if physically too wide."""
    if len(chunk) == 1 and max_tokens is not None and chunk[0][1].length > max_tokens:
        orig_len, r = chunk[0]
        chunk = [(orig_len, _crop_row(r, max_tokens))]
    try:
        return [
            pack_shared_prefix(
                [r for _, r in chunk],
                max_rows=max_rows,
                max_context=max_context,
                max_width=max_width,
            )
        ]
    except PackedTooWide:
        if len(chunk) == 1:
            raise
        mid = len(chunk) // 2
        return _pack_chunk(chunk[:mid], max_rows, max_context, max_width, max_tokens) + _pack_chunk(
            chunk[mid:], max_rows, max_context, max_width, max_tokens
        )


def question_row_index(batches: Sequence) -> dict[str, list[tuple[int, int]]]:
    """Microbatch reassembly map: question_id -> [(batch_idx, row_idx), ...].

    Works for both :class:`OrdinaryBatch` and :class:`PackedBatch` lists; an
    oversize question split across microbatches is reassembled by collecting
    all its ``(batch, row)`` entries.
    """
    index: dict[str, list[tuple[int, int]]] = {}
    for b, batch in enumerate(batches):
        for r, m in enumerate(batch.row_meta):
            index.setdefault(m.question_id, []).append((b, r))
    return index
