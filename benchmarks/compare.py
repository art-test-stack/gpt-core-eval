"""Output-comparison guard for benchmark arms (repo-side, not part of src/).

Before any two arms' outputs are compared, the prepared inputs must be
identical: same question IDs, same option rows (targets), same score spans.
Token savings are derived from the executed layout after cropping
(LayoutStats), not from a theoretical measure.
"""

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


def compare_details(ref_details, cand_details):
    """Compare per-question scoring details of two arms over identical inputs:
    per-option mean-NLL drift (max abs + bitwise count), winner flips, decision
    changes (MC/schema winner or LM exact-match)."""
    by_idx_ref = {(d.get("task"), d["idx"]): d for d in ref_details}
    nll_abs_max = 0.0
    bitwise_equal = 0
    total_options = 0
    winner_flips = 0
    decision_changes = 0
    missing = 0
    for d in cand_details:
        r = by_idx_ref.get((d.get("task"), d["idx"]))
        if r is None:
            missing += 1
            continue
        assert len(r["mean_nll"]) == len(d["mean_nll"]), \
            f"option count differs for {(d.get('task'), d['idx'])}"
        total_options += len(d["mean_nll"])
        for a, b in zip(r["mean_nll"], d["mean_nll"]):
            if struct.pack("!d", a) == struct.pack("!d", b):
                bitwise_equal += 1
            nll_abs_max = max(nll_abs_max, abs(a - b))
        if d["winner"] != r["winner"]:
            winner_flips += 1
        if bool(d["correct"]) != bool(r["correct"]):
            decision_changes += 1
    return {
        "options_compared": total_options,
        "bitwise_equal_options": bitwise_equal,
        "max_abs_mean_nll_drift": nll_abs_max,
        "winner_flips": winner_flips,
        "decision_changes": decision_changes,
        "missing_ref": missing,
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
