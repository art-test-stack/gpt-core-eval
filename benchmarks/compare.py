"""Output-comparison guard for benchmark arms (repo-side, not part of src/).

Before any two arms' outputs are compared, the prepared inputs must be
identical: same question IDs, same option rows (targets), same score spans.
compare_details REJECTS (raises) structural mismatches on EITHER side —
missing or duplicate question IDs, different option/token counts, nonfinite
losses, or different actual inputs/spans — and only then reports the numeric
drift stats. Token savings are derived from the executed layout after
cropping (LayoutStats), not from a theoretical measure.
"""

import math
import struct


def require_identical_examples(label, a, b):
    """Require identical question IDs, options (token rows), targets and score
    spans between two prepared lists for one task. Raises AssertionError with
    the first mismatch; returns True otherwise."""
    assert len(a) == len(b), f"[{label}] example count differs: {len(a)} vs {len(b)}"
    for x, y in zip(a, b):
        assert x.idx == y.idx, f"[{label}] question id differs: {x.idx} vs {y.idx}"
        assert x.task_type == y.task_type, f"[{label}] q{x.idx} task type differs"
        assert x.tokens == y.tokens, f"[{label}] q{x.idx} options/targets differ"
        assert x.starts == y.starts and x.ends == y.ends, \
            f"[{label}] q{x.idx} score spans differ: {(x.starts, x.ends)} vs {(y.starts, y.ends)}"
        assert x.gold == y.gold, f"[{label}] q{x.idx} gold differs"
    return True


def _key_of(d):
    """(task, idx) key of a detail dict or a PreparedExample-like input."""
    if isinstance(d, dict):
        return (d.get("task"), d["idx"])
    task = getattr(d, "task", None) or getattr(d, "task_label", None)
    return (task, d.idx)


def _index_by_id(details, side):
    """Index details by (task, idx); reject duplicate IDs on this side."""
    out = {}
    for d in details:
        key = _key_of(d)
        if key in out:
            raise AssertionError(f"[{side}] duplicate question id {key}")
        out[key] = d
    return out


def compare_details(ref_details, cand_details, ref_inputs=None, cand_inputs=None):
    """Compare per-question scoring details of two arms. REJECTS (raises
    AssertionError) on: missing question IDs on EITHER side, duplicate IDs on
    EITHER side, different option counts, different per-option token counts,
    nonfinite losses (nan/inf), and — when ref_inputs/cand_inputs (prepared
    examples keyed the same way) are given — different actual inputs or score
    spans. Otherwise reports per-option mean-NLL drift (max abs + bitwise
    count), winner flips and decision changes (MC/schema winner or LM
    exact-match)."""
    R = _index_by_id(ref_details, "reference")
    C = _index_by_id(cand_details, "candidate")
    missing_in_cand = sorted(set(R) - set(C), key=str)
    missing_in_ref = sorted(set(C) - set(R), key=str)
    if missing_in_cand or missing_in_ref:
        raise AssertionError(
            f"question IDs missing on one side: {len(missing_in_cand)} missing in candidate "
            f"{missing_in_cand[:5]}, {len(missing_in_ref)} missing in reference {missing_in_ref[:5]}")
    if ref_inputs is not None and cand_inputs is not None:
        RI = _index_by_id(list(ref_inputs), "reference inputs")
        CI = _index_by_id(list(cand_inputs), "candidate inputs")
        if set(RI) != set(CI):
            raise AssertionError("input sets differ between arms")
        for key in RI:
            x, y = RI[key], CI[key]
            if x.tokens != y.tokens or x.starts != y.starts or x.ends != y.ends:
                raise AssertionError(f"actual inputs/spans differ for {key}")
    nll_abs_max = 0.0
    bitwise_equal = 0
    total_options = 0
    total_tokens = 0
    winner_flips = 0
    decision_changes = 0
    for key in R:
        r, d = R[key], C[key]
        if len(r["mean_nll"]) != len(d["mean_nll"]):
            raise AssertionError(f"option count differs for {key}: "
                                 f"{len(r['mean_nll'])} vs {len(d['mean_nll'])}")
        rt, ct = r.get("token_nlls"), d.get("token_nlls")
        if rt is not None and ct is not None:
            if len(rt) != len(ct):
                raise AssertionError(f"token-count layout differs for {key}")
            for a_row, b_row in zip(rt, ct):
                if len(a_row) != len(b_row):
                    raise AssertionError(f"token count differs for {key}: "
                                         f"{len(a_row)} vs {len(b_row)}")
        total_options += len(d["mean_nll"])
        vals = list(r["mean_nll"]) + list(d["mean_nll"])
        if rt is not None:
            vals += [x for row in rt for x in row]
        if ct is not None:
            vals += [x for row in ct for x in row]
        for v in vals:
            if not math.isfinite(v):
                raise AssertionError(f"nonfinite loss for {key}: {v}")
        if rt is not None and ct is not None:
            total_tokens += sum(len(row) for row in rt)
        for a, b in zip(r["mean_nll"], d["mean_nll"]):
            if struct.pack("!d", a) == struct.pack("!d", b):
                bitwise_equal += 1
            nll_abs_max = max(nll_abs_max, abs(a - b))
        if d["winner"] != r["winner"]:
            winner_flips += 1
        if bool(d["correct"]) != bool(r["correct"]):
            decision_changes += 1
    return {
        "questions_compared": len(R),
        "options_compared": total_options,
        "tokens_compared": total_tokens,
        "bitwise_equal_options": bitwise_equal,
        "max_abs_mean_nll_drift": nll_abs_max,
        "winner_flips": winner_flips,
        "decision_changes": decision_changes,
    }


def token_savings(executed_stats, reference_stats):
    """Token savings derived from the executed layouts (post-crop), padded and real."""
    ref_pad = reference_stats.get("tokens_padded", 0)
    out_pad = executed_stats.get("tokens_padded", 0)
    ref_real = reference_stats.get("tokens_real", 0)
    out_real = executed_stats.get("tokens_real", 0)
    return {
        "reference": {"forwards": reference_stats.get("forwards"),
                      "rows": reference_stats.get("rows"),
                      "tokens_padded": ref_pad, "tokens_real": ref_real},
        "candidate": {"forwards": executed_stats.get("forwards"),
                      "rows": executed_stats.get("rows"),
                      "tokens_padded": out_pad, "tokens_real": out_real},
        "saved_padded_fraction": (ref_pad - out_pad) / ref_pad if ref_pad else 0.0,
        "saved_real_fraction": (ref_real - out_real) / ref_real if ref_real else 0.0,
        "saved_tokens_padded": ref_pad - out_pad,
        "saved_tokens_real": ref_real - out_real,
    }
