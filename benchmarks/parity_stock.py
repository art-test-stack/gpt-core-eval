"""Parity replay against the pinned GPT-Lab reference evaluator.

Loads src/gpt_lab/evaluate/core.py at commit
3a2b132a442c0896edd6c2f976c3ca43e885bf5c from the gpt-lab checkout via git and
runs it on the same model/tokenizer/device/cap as this package's reference
strategy. Compares:
  - per-option mean NLLs computed with the STOCK forward_model/stack_sequences
    on our prepared records vs this package's reference scorer (bitwise + drift)
  - per-question decisions (winner / LM exact-match)
  - full stock evaluate_core vs our CoreEvaluator(strategy="reference"):
    per-task accuracy, core/accuracy, core/core

Command:
  python benchmarks/parity_stock.py --model gptlab-tiny --device mps --cap 16
"""

import argparse
import importlib.util
import json
import os
import random
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (default_out, apply_max_seq_len, DEFAULT_DATA_DIR, GPTLAB_REPO, RESULTS_DIR, Timer, add_common_args,
                    env_report, load_model, model_kwargs_from_args, resolve_device, save_result,
                    tokenizer_fp)

import torch

STOCK_COMMIT = "3a2b132a442c0896edd6c2f976c3ca43e885bf5c"


class _HFStockScorer(torch.nn.Module):
    """PR #62's Scorer: adapt a HF causal LM to CORE's pre-shifted targets."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward_logits(self, input_ids):
        return self.model(input_ids=input_ids, use_cache=False).logits

    @staticmethod
    def loss_from_logits(logits, labels, reduction="none"):
        import torch.nn.functional as F
        return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                               ignore_index=-1, reduction=reduction)

    def forward(self, input_ids, labels, reduction="none", **kwargs):
        from types import SimpleNamespace
        logits = self.forward_logits(input_ids)
        return SimpleNamespace(logits=logits, loss=self.loss_from_logits(logits, labels, reduction))


def load_stock_core():
    out = subprocess.check_output(
        ["git", "show", f"{STOCK_COMMIT}:src/gpt_lab/evaluate/core.py"], cwd=GPTLAB_REPO)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".tmp", "codex",
                        "stock_core_3a2b132.py")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(out)
    spec = importlib.util.spec_from_file_location("stock_core_3a2b132", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--name", default="parity_stock")
    p.add_argument("--tasks", type=int, default=None)
    p.add_argument("--per-task", type=int, default=None, help="NLL parity on first N questions per task")
    p.add_argument("--skip-full", action="store_true", help="skip full stock evaluate_core replay")
    p.add_argument("--padded-width", type=int, default=None,
                   help="right-pad our reference forwards to a fixed width (bounds MPS kernel shapes)")
    args = p.parse_args()

    device = resolve_device(args.device)
    adapter, tok, model_info = load_model(args.model, device, seed=args.seed,
                                          ckpt_dir=os.path.join(args.data_dir, "ckpt"),
                                          **model_kwargs_from_args(args))
    adapter, laptop_limits = apply_max_seq_len(adapter, args, device, model_info)
    if args.model in ("smollm2", "hf-nano"):
        # stock core.py calls model(input_ids, target_ids, reduction='none');
        # wrap the HF model with PR #62's scorer signature
        model = _HFStockScorer(adapter.model)
        model.max_seq_len = adapter.max_seq_len
    else:
        model = adapter.model  # raw model with gpt-lab call signature + max_seq_len
    fp = tokenizer_fp(args.model)
    cap = args.cap

    import core_eval.data as bundle_mod
    from core_eval import CoreEvaluator
    from core_eval.data import prepare_task

    stock = load_stock_core()
    # point the stock module's DATA_DIR at our bundle
    stock_data_root = os.path.join(args.data_dir, "stock_root", "core")
    os.makedirs(stock_data_root, exist_ok=True)
    link = os.path.join(stock_data_root, "eval_bundle")
    if not os.path.exists(link):
        os.symlink(os.path.join(args.data_dir, "eval_bundle"), link)
    from pathlib import Path
    stock.DATA_DIR = Path(os.path.join(args.data_dir, "stock_root"))

    bundle_dir = bundle_mod.ensure_bundle(args.data_dir)
    tasks = bundle_mod.load_tasks(bundle_dir)
    if args.tasks:
        tasks = tasks[: args.tasks]

    report = {"env": env_report(device), "model": model_info, "laptop_limits": laptop_limits, "cap": cap,
              "stock_commit": STOCK_COMMIT, "tasks": {}}

    # ---- per-question NLL parity: stock forward on our prepared records ----
    nll_report = {"options": 0, "bitwise_equal": 0, "max_abs_drift": 0.0, "decision_mismatches": 0}
    for task in tasks:
        meta = bundle_mod.task_meta_of(task)
        data, _ = bundle_mod.load_task_data(bundle_dir, meta, cap)
        prepared = prepare_task(tok, data, meta, adapter.max_seq_len, clamp_crop=getattr(args, "clamp_crop", False))
        if getattr(args, "max_example_len", None):
            prepared = [p for p in prepared if max(p.row_lengths()) <= args.max_example_len]
        if args.per_task:
            prepared = prepared[: args.per_task]
        pad = tok.get_bos_token_id()
        task_rep = {"questions": len(prepared), "options": 0, "bitwise_equal": 0,
                    "max_abs_drift": 0.0, "decision_mismatches": 0}
        with torch.inference_mode():
            for ex in prepared:
                input_ids = stock.stack_sequences(ex.tokens, pad).to(device)
                losses, predictions = stock.forward_model(model, input_ids)
                if ex.task_type == "language_modeling":
                    s, e = ex.starts[0], ex.ends[0]
                    correct = torch.all(predictions[0, s - 1 : e - 1] == input_ids[0, s:e]).item()
                    stock_nll = [losses[0, s - 1 : e - 1].mean().item()]
                    ours_correct, ours_nll, ours_winner = _ours_reference(adapter, ex, pad, device)  # unpadded: bitwise vs stock
                    if correct != ours_correct:
                        task_rep["decision_mismatches"] += 1
                else:
                    stock_nll = [losses[i, s - 1 : e - 1].mean().item()
                                 for i, (s, e) in enumerate(zip(ex.starts, ex.ends))]
                    stock_winner = stock_nll.index(min(stock_nll))
                    ours_correct, ours_nll, ours_winner = _ours_reference(adapter, ex, pad, device)  # unpadded: bitwise vs stock
                    if stock_winner != ours_winner or (stock_winner == ex.gold) != ours_correct:
                        task_rep["decision_mismatches"] += 1
                for a, b in zip(stock_nll, ours_nll):
                    task_rep["options"] += 1
                    nll_report["options"] += 1
                    if struct.pack("!d", a) == struct.pack("!d", b):
                        task_rep["bitwise_equal"] += 1
                        nll_report["bitwise_equal"] += 1
                    d = abs(a - b)
                    task_rep["max_abs_drift"] = max(task_rep["max_abs_drift"], d)
                    nll_report["max_abs_drift"] = max(nll_report["max_abs_drift"], d)
        report["tasks"][meta["label"]] = task_rep
        nll_report["decision_mismatches"] += task_rep["decision_mismatches"]
        print(f"{meta['label']}: options={task_rep['options']} bitwise={task_rep['bitwise_equal']} "
              f"maxdrift={task_rep['max_abs_drift']:.3e} mismatches={task_rep['decision_mismatches']}",
              flush=True)
    report["nll_parity"] = nll_report

    # ---- full stock evaluate_core vs our reference evaluator ----
    if not args.skip_full:
        ev = CoreEvaluator(args.data_dir, cache_dir=os.path.join(args.data_dir, "prepared-cache"),
                           strategy="reference", padded_width=args.padded_width,
                           max_rows=getattr(args, "max_rows", None),
                           max_example_len=getattr(args, "max_example_len", None), clamp_crop=getattr(args, "clamp_crop", False))
        if args.tasks:
            orig = bundle_mod.load_tasks
            bundle_mod.load_tasks = lambda bd: orig(bd)[: args.tasks]
        try:
            with Timer(device) as t_ours:
                ours = ev.evaluate(adapter, tok, device, max_per_task=cap, tokenizer_fp=fp)
        finally:
            if args.tasks:
                bundle_mod.load_tasks = orig
        with Timer(device) as t_stock:
            stock_results = stock.evaluate_core(model, tok, device, max_per_task=cap)
        report["full_replay"] = {
            "ours": {"core/accuracy": ours["core/accuracy"], "core/core": ours["core/core"],
                     "warm_e2e_s": t_ours.elapsed,
                     "tasks": {k: v["accuracy"] for k, v in ours["all_core_results"].items()}},
            "stock": {"core/accuracy": stock_results["core/accuracy"], "core/core": stock_results["core/core"],
                      "warm_e2e_s": t_stock.elapsed,
                      "tasks": {k: v["accuracy"] for k, v in stock_results["all_core_results"].items()}},
            "core_core_equal": ours["core/core"] == stock_results["core/core"],
            "per_task_equal": all(
                ours["all_core_results"][k]["accuracy"] == stock_results["all_core_results"][k]["accuracy"]
                for k in ours["all_core_results"]),
        }
        print("full replay: ours core=", ours["core/core"], " stock core=", stock_results["core/core"],
              flush=True)

    out_path = args.out or default_out(args, device, f"{args.name}_{args.model}_cap{cap}.json")
    save_result(out_path, report)


def _ours_reference(adapter, ex, pad, device, padded_width=None):
    from core_eval.strategies import score_question_reference
    return score_question_reference(adapter, ex, pad, device, padded_width=padded_width)


if __name__ == "__main__":
    main()
