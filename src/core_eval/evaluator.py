"""Portable entry point (CoreEvaluator) + step-1 workload measurement.

Usage:
    from core_eval import CoreEvaluator, HFAdapter, HFTokenizerAdapter
    ev = CoreEvaluator(data_dir="...", strategy="selected")
    results = ev.evaluate(adapter, tokenizer, device, max_per_task=16)

`evaluate` runs under torch.inference_mode() with eval() semantics and restores
the model's previous training state. Results mirror the stock log_dict:
core/accuracy, core/core, core/step_time_ms, all_core_results (per-task
accuracy, num_examples, random_baseline, centered_result, elapsed_time), plus
a "core/strategy" tag and preparation timing.
"""

import os
import statistics
import time

import torch

from .data import (PreparedCache, bundle_sha256, ensure_bundle, fingerprint,
                   load_random_baselines, load_task_data, load_tasks, prepare_task,
                   shared_prompt_single_token, task_meta_of)
from .model import inference_eval_mode
from .strategies import (LayoutStats, TaskTimer, aggregate, centered_result,
                         discover_rank_world, evaluate_task_batched,
                         evaluate_task_reference, plan_batches_for, reduce_correct_total,
                         score_batch_selected, score_batch_single_token, shard_indices)
from . import stratified

STRATEGIES = ("reference", "batched", "selected", "single_token", "packed")


class CoreEvaluator:
    def __init__(self, data_dir, cache_dir=None, strategy="reference",
                 max_questions=None, token_budget=None, padded_width=None,
                 max_example_len=None, clamp_crop=False, max_rows=None,
                 bundle_url=None, dataset_dir=None, dataset_config=None,
                 backend="torch", strict=False, task_labels=None,
                 sampling="stock", ranks_path=None, alpha=0.0):
        # sampling: "stock" (default, unchanged) or "stratified" — the opt-in
        # embedding-based stratified protocol (core_eval.stratified; ranks are
        # generated offline by dataset/ranks.py). Stratified requires a
        # dataset_dir on a FULL (cap=-1) config plus ranks_path; max_per_task
        # then acts as the nested rank cap n, applied AFTER the (cap-independent)
        # prepared-cache lookup so tokenized records are reused across caps.
        self.data_dir = os.fspath(data_dir)
        self.bundle_dir = ensure_bundle(self.data_dir,
                                        url=bundle_url or "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip")
        self.cache = PreparedCache(cache_dir) if cache_dir else None
        # Optional versioned HF dataset of tokenizer-independent preprocessing
        # (core_eval.dataset). When set, task data is loaded from the dataset
        # (Rust CETX blob on warm hits) and the dataset revision + config are
        # pinned into the prepared-cache fingerprint.
        self.dataset_dir = os.fspath(dataset_dir) if dataset_dir else None
        self.dataset_config = dataset_config
        self.dataset_revision = None
        if self.dataset_dir:
            from .dataset import dataset_revision as _ds_rev
            self.dataset_revision = _ds_rev(self.dataset_dir)
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if sampling not in ("stock", "stratified"):
            raise ValueError("sampling must be 'stock' or 'stratified'")
        if sampling == "stratified":
            if not dataset_dir or not ranks_path:
                raise ValueError("sampling='stratified' requires dataset_dir and ranks_path")
            from .dataset import load_manifest
            manifest = load_manifest(dataset_dir)
            cfg = dataset_config or next(iter(manifest["configs"]))
            cap = manifest["configs"].get(cfg, {}).get("cap")
            if cap != -1:
                raise ValueError(f"sampling='stratified' requires a full (cap=-1) dataset "
                                 f"config; {cfg!r} has cap={cap}")
        self.sampling = sampling
        self.ranks_path = os.fspath(ranks_path) if ranks_path else None
        self.alpha = float(alpha)
        self.strategy = strategy
        self.max_questions = max_questions
        self.token_budget = token_budget
        self.padded_width = padded_width
        self.max_example_len = max_example_len
        self.clamp_crop = clamp_crop
        self.max_rows = max_rows  # hard cap on input rows per forward (incl. expanded choices)
        # packed strategy: attention backend for the packed shared-prefix forward
        # (hopper.BACKENDS); strict=True rejects unexpected fallbacks (raises).
        self.backend = backend
        self.strict = strict
        self.task_labels = set(task_labels) if task_labels else None

    def evaluate(self, adapter, tokenizer, device, max_per_task=-1, tokenizer_fp="unknown",
                 rank=0, world_size=1):
        """Run CORE. Returns the stock-shaped results dict plus diagnostics.

        Distributed ranks are discovered from torch.distributed when
        initialized; each task's examples are sharded once (stock stride) and
        correct/total counts are reduced globally before aggregation.
        """
        rank, world_size = discover_rank_world(rank, world_size)
        model = adapter.model
        pad_token_id = tokenizer.get_bos_token_id()
        max_seq_len = getattr(adapter, "max_seq_len", None)

        tasks = load_tasks(self.bundle_dir)
        if self.task_labels is not None:
            tasks = [t for t in tasks if task_meta_of(t)["label"] in self.task_labels]
        baselines = load_random_baselines(self.bundle_dir)

        # opt-in stratified protocol: load + validate the rank sidecar against
        # the actual dataset manifest (revision, bundle hash, full config)
        ranks = None
        ranks_sha = None
        if self.sampling == "stratified":
            ranks = stratified.load_ranks(self.ranks_path, expect_dataset=self.dataset_dir,
                                          expect_config=self.dataset_config)
            ranks_sha = stratified.sha256_file(self.ranks_path)
            missing = [task_meta_of(t)["label"] for t in tasks
                       if task_meta_of(t)["label"] not in ranks.tasks]
            if missing:
                raise ValueError(f"rank sidecar {self.ranks_path} has no entries for "
                                 f"tasks {missing}")
        # stratified always prepares the FULL task once (rank cap applied after
        # the cache lookup), so prepared records are reused across caps/rank sets
        cap_load = -1 if ranks is not None else max_per_task

        prep_cold_s = 0.0
        prep_warm_s = 0.0
        task_results = {}
        layout_stats = LayoutStats()

        with inference_eval_mode(model):
            for task in tasks:
                timer = TaskTimer()
                meta = task_meta_of(task)
                label = meta["label"]
                data, full_len = load_task_data(self.bundle_dir, meta, cap_load)

                ds_rows = None
                if self.dataset_dir:
                    # versioned dataset path: rows carry the stock cap/shuffle/
                    # few-shot/render already; only tokenization remains here
                    from .dataset import load_dataset_rows, meta_from_row
                    ds_rows = load_dataset_rows(self.dataset_dir, self.dataset_config,
                                                task_label=label)
                    data = ds_rows
                    full_len = len(ds_rows)
                    meta = meta_from_row(ds_rows[0]) if ds_rows else meta

                fp = None
                prepared = None
                if self.cache is not None:
                    fp = fingerprint(self.bundle_dir, meta, cap_load,
                                     tokenizer_fp, max_seq_len, self.clamp_crop,
                                     dataset_revision=self.dataset_revision,
                                     dataset_config=self.dataset_config,
                                     sampling="stratified" if ranks is not None else None)
                    t0 = time.perf_counter()
                    prepared = self.cache.load(fp)
                    prep_warm_s += time.perf_counter() - t0
                if prepared is None:
                    t0 = time.perf_counter()
                    if ds_rows is not None:
                        from .dataset import prepare_from_rows
                        prepared = prepare_from_rows(tokenizer, ds_rows, max_seq_len,
                                                     clamp_crop=self.clamp_crop, track_crop=True)
                    else:
                        prepared = prepare_task(tokenizer, data, meta, max_seq_len,
                                                clamp_crop=self.clamp_crop, track_crop=True)
                    prep_cold_s += time.perf_counter() - t0
                    if self.cache is not None:
                        self.cache.save(fp, meta["task_type"], prepared)
                if ranks is not None:
                    # nested rank cap over the FULL prepared task (post-cache, so
                    # the tokenized records above are shared across caps)
                    prepared = stratified.select_prepared(prepared, ranks, label, max_per_task)
                crop_rec = {"rows_cropped": 0, "spans_shifted": 0, "spans_clamped": 0}
                for p in prepared:
                    if p.info:
                        for k in crop_rec:
                            crop_rec[k] += p.info.get(k, 0)
                if self.max_example_len is not None:
                    kept = [p for p in prepared if max(p.row_lengths()) <= self.max_example_len]
                    skipped = len(prepared) - len(kept)
                    prepared = kept
                else:
                    skipped = 0

                # shard once per task (stock stride), then reduce globally
                shard_pos = shard_indices(len(prepared), rank, world_size)
                shard = [prepared[i] for i in shard_pos]

                if self.strategy == "reference":
                    _, details = evaluate_task_reference(
                        adapter, shard, pad_token_id, device, 0, 1,
                        padded_width=self.padded_width, stats=layout_stats)
                elif self.strategy == "batched":
                    _, details = evaluate_task_batched(
                        adapter, shard, pad_token_id, device,
                        max_questions=self.max_questions, token_budget=self.token_budget,
                        padded_width=self.padded_width, rank=0, world_size=1,
                        stats=layout_stats, max_rows=self.max_rows)
                elif self.strategy == "selected":
                    _, details = self._evaluate_selected(
                        adapter, shard, pad_token_id, device, single_token=False,
                        stats=layout_stats)
                elif self.strategy == "packed":
                    _, details = self._evaluate_packed(
                        adapter, shard, pad_token_id, device, stats=layout_stats)
                else:
                    _, details = self._evaluate_selected(
                        adapter, shard, pad_token_id, device, single_token=True,
                        stats=layout_stats)

                correct = torch.zeros(len(prepared), dtype=torch.float32)
                for pos, d in zip(shard_pos, details):
                    correct[pos] = float(d["correct"])
                correct, total = reduce_correct_total(correct, device)
                accuracy = (correct.sum() / total).item() if total else 0.0

                rb = baselines[label]
                task_results[label] = {
                    "accuracy": accuracy,
                    "num_examples": len(prepared),
                    "num_examples_total": len(data),
                    "examples_skipped_long": skipped,
                    "cropping": crop_rec,
                    "random_baseline": rb,
                    "centered_result": centered_result(accuracy, rb),
                    "elapsed_time": timer.elapsed(),
                }
                if rank == 0:
                    for d in details:
                        d["task"] = label
                    task_results[label]["details"] = details
                if ranks is not None:
                    # stratified estimate attached alongside the stock diagnostics
                    # (which are preserved untouched); any missing prediction for
                    # a selected question invalidates the estimate explicitly
                    correct_by_id = {int(p.idx): float(correct[pos])
                                     for pos, p in enumerate(prepared)}
                    task_results[label]["stratified"] = stratified.estimate_task(
                        correct_by_id, label, ranks,
                        max_per_task if (max_per_task and max_per_task > 0) else None)

        results = aggregate(task_results)
        if ranks is not None:
            # C_alpha overlay on top of the stock results (diagnostics preserved)
            results = stratified.aggregate_stratified(
                task_results,
                {l: task_results[l]["num_examples_total"] for l in task_results},
                baselines, alpha=self.alpha, base=results)
            results["core/ranks_sha256"] = ranks_sha
            results["core/ranks_model"] = ranks.provenance.get("model")
            results["core/ranks_seed"] = ranks.provenance.get("seed")
        else:
            results["core/sampling_protocol"] = "stock"
        results["core/max_per_task"] = max_per_task
        results["core/strategy"] = self.strategy
        results["core/prep_cold_s"] = prep_cold_s
        results["core/prep_warm_s"] = prep_warm_s
        results["core/rank"] = rank
        results["core/world_size"] = world_size
        results["core/executed_layout"] = layout_stats.as_dict()
        if self.dataset_dir:
            results["core/dataset"] = {"dir": self.dataset_dir,
                                       "config": self.dataset_config,
                                       "revision": self.dataset_revision}
        if self.strategy == "packed":
            from . import hopper
            results["core/backend"] = self.backend
            results["core/strict"] = self.strict
            results["core/dispatch_log_tail"] = list(hopper.DISPATCH_LOG)[-16:]
        return results

    def _evaluate_packed(self, adapter, prepared_list, pad_token_id, device, stats=None):
        """Packed shared-prefix strategy through the public evaluator: plan batches
        bounded by token_budget (default: max_seq_len * max_rows when both are set,
        which bounds the packed input width on laptop runs), build the packed layout
        per batch and score it with the configured attention backend."""
        from . import hopper

        token_budget = self.token_budget
        if token_budget is None and self.max_rows and getattr(adapter, "max_seq_len", None):
            token_budget = adapter.max_seq_len * self.max_rows  # bound packed width
        batches = plan_batches_for(prepared_list, token_budget=token_budget,
                                   padded_width=self.padded_width)
        correct = torch.zeros(len(prepared_list), dtype=torch.float32)
        details = []
        for batch_indices in batches:
            batch = [prepared_list[i] for i in batch_indices]
            layout = hopper.build_layout(batch)
            if stats is not None:
                stats.add(1, layout.width, layout.width)
            results = hopper.score_packed_hf(adapter, batch, layout, pad_token_id, device,
                                             backend=self.backend, strict=self.strict)
            for qi, res in zip(batch_indices, results):
                correct[qi] = float(res["correct"])
                details.append({"idx": prepared_list[qi].idx, **res})
        accuracy = correct.mean().item() if len(correct) else 0.0
        return accuracy, details

    def _evaluate_selected(self, adapter, prepared_list, pad_token_id, device, single_token,
                           stats=None):
        local = prepared_list
        batches = plan_batches_for(local, max_questions=self.max_questions,
                                   token_budget=self.token_budget,
                                   padded_width=self.padded_width, max_rows=self.max_rows)
        correct = torch.zeros(len(prepared_list), dtype=torch.float32)
        details = []
        scorer = score_batch_single_token if single_token else score_batch_selected
        for batch_indices in batches:
            batch = [local[i] for i in batch_indices]
            results = scorer(adapter, batch, pad_token_id, device,
                             padded_width=self.padded_width, stats=stats, max_rows=self.max_rows)
            for qi, res in zip(batch_indices, results):
                correct[qi] = float(res["correct"])
                details.append({"idx": local[qi].idx, **res})
        accuracy = correct.mean().item() if len(correct) else 0.0
        return accuracy, details


def evaluate_core(adapter, tokenizer, device, data_dir, max_per_task=-1, **kwargs):
    """Convenience wrapper mirroring the stock evaluate_core entry point's role."""
    ev = CoreEvaluator(data_dir, **kwargs)
    return ev.evaluate(adapter, tokenizer, device, max_per_task=max_per_task)


# -----------------------------------------------------------------------------
# Step-1 workload measurement
# -----------------------------------------------------------------------------

def _dist(values):
    if not values:
        return {}
    vs = sorted(values)
    n = len(vs)
    return {
        "count": n, "min": vs[0],
        "p05": vs[max(0, int(0.05 * n) - 1)], "p25": vs[max(0, int(0.25 * n) - 1)],
        "median": vs[n // 2], "p75": vs[min(n - 1, int(0.75 * n))],
        "p95": vs[min(n - 1, int(0.95 * n) - 1)], "max": vs[-1],
        "mean": statistics.fmean(values), "total": sum(values),
    }


def measure_slice(tokenizer, data_dir, cap=16, max_seq_len=None, tokenizer_fp=None,
                  cache=None, verbose=False, clamp_crop=False):
    """Workload distributions over a capped CORE slice (default cap=16 -> the
    352-question slice): prompt/answer lengths, choices, stock padding,
    single-token choices, shareable prefix tokens, eligible-question and
    shareable-token fractions."""
    bundle_dir = ensure_bundle(data_dir)
    tasks = load_tasks(bundle_dir)

    report = {"cap": cap, "max_seq_len": max_seq_len, "tokenizer_fp": tokenizer_fp,
              "tasks": {}, "aggregate": {}}
    agg = {"questions": 0, "rows": 0, "prompt_len": [], "answer_len": [], "row_len": [],
           "choices": [], "padding_stock": [], "single_token_options": 0, "total_options": 0,
           "eligible_questions": 0, "mc_questions": 0, "mc_rows": 0, "mc_tokens_stock": 0,
           "mc_tokens_shared": 0}

    for task in tasks:
        meta = task_meta_of(task)
        label = meta["label"]
        data, full_len = load_task_data(bundle_dir, meta, cap)
        if cache is not None:
            fp = fingerprint(bundle_dir, meta, cap, tokenizer_fp, max_seq_len, clamp_crop)
            prepared = cache.load(fp)
            if prepared is None:
                prepared = prepare_task(tokenizer, data, meta, max_seq_len, clamp_crop=clamp_crop)
                cache.save(fp, meta["task_type"], prepared)
        else:
            prepared = prepare_task(tokenizer, data, meta, max_seq_len, clamp_crop=clamp_crop)

        t = {"task_type": meta["task_type"], "num_examples": len(data), "full_length": full_len,
             "num_fewshot": meta["num_fewshot"], "prompt_len": [], "answer_len": [],
             "row_len": [], "choices": [], "padding_stock": [], "single_token_options": 0,
             "total_options": 0, "eligible_single_token": 0, "shared_prefix_tokens": [],
             "cropped_rows": 0, "mc_tokens_stock": 0, "mc_tokens_shared": 0}
        for p in prepared:
            from .data import common_prefix_length
            width = max(p.row_lengths())
            eligible = shared_prompt_single_token(p) is not None
            prefix = common_prefix_length(p)
            for oi in range(p.num_options):
                alen = p.ends[oi] - p.starts[oi]
                rlen = len(p.tokens[oi])
                t["answer_len"].append(alen)
                t["row_len"].append(rlen)
                t["padding_stock"].append(width - rlen)
                t["prompt_len"].append(p.starts[oi])
                t["total_options"] += 1
                if alen == 1:
                    t["single_token_options"] += 1
                if max_seq_len is not None and rlen == max_seq_len:
                    t["cropped_rows"] += 1
            t["choices"].append(p.num_options)
            t["shared_prefix_tokens"].append(prefix)
            if eligible:
                t["eligible_single_token"] += 1
            if p.task_type == "multiple_choice":
                t["mc_tokens_stock"] += sum(p.row_lengths())
                t["mc_tokens_shared"] += prefix + sum(p.ends[oi] - p.starts[oi]
                                                      for oi in range(p.num_options))
            agg["questions"] += 1
            agg["rows"] += p.num_options
            agg["prompt_len"] += [p.starts[oi] for oi in range(p.num_options)]
            agg["answer_len"] += [p.ends[oi] - p.starts[oi] for oi in range(p.num_options)]
            agg["row_len"] += p.row_lengths()
            agg["choices"].append(p.num_options)
            agg["padding_stock"] += [width - len(r) for r in p.tokens]
            agg["single_token_options"] += sum(1 for oi in range(p.num_options)
                                               if p.ends[oi] - p.starts[oi] == 1)
            agg["total_options"] += p.num_options
            if eligible:
                agg["eligible_questions"] += 1
            if p.task_type == "multiple_choice":
                agg["mc_questions"] += 1
                agg["mc_rows"] += p.num_options
                agg["mc_tokens_stock"] += sum(p.row_lengths())
                agg["mc_tokens_shared"] += prefix + sum(
                    p.ends[oi] - p.starts[oi] for oi in range(p.num_options))

        t_out = {k: v for k, v in t.items() if k not in (
            "prompt_len", "answer_len", "row_len", "choices", "padding_stock",
            "shared_prefix_tokens")}
        for key in ("prompt_len", "answer_len", "row_len", "choices", "padding_stock",
                    "shared_prefix_tokens"):
            t_out[key] = _dist(t[key])
        report["tasks"][label] = t_out
        if verbose:
            print(f"{label}: {t_out['num_examples']} examples, type={meta['task_type']}")

    report["aggregate"] = {
        "questions": agg["questions"], "rows": agg["rows"],
        "choices_per_question": _dist(agg["choices"]),
        "prompt_len": _dist(agg["prompt_len"]), "answer_len": _dist(agg["answer_len"]),
        "row_len": _dist(agg["row_len"]), "padding_stock": _dist(agg["padding_stock"]),
        "single_token_option_fraction": agg["single_token_options"] / max(1, agg["total_options"]),
        "eligible_single_token_question_fraction": agg["eligible_questions"] / max(1, agg["questions"]),
        "eligible_single_token_questions": agg["eligible_questions"],
        "mc_questions": agg["mc_questions"], "mc_rows": agg["mc_rows"],
        "mc_token_sharing_saved_fraction": (
            (agg["mc_tokens_stock"] - agg["mc_tokens_shared"]) / agg["mc_tokens_stock"]
            if agg["mc_tokens_stock"] else 0.0),
        "mc_tokens_stock": agg["mc_tokens_stock"], "mc_tokens_shared": agg["mc_tokens_shared"],
        "mc_tokens_saved": agg["mc_tokens_stock"] - agg["mc_tokens_shared"],
        "all_tokens_stock": sum(agg["row_len"]),
    }
    return report
