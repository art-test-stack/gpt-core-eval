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

from .data import (BundleHashes, PreparedCache, derive_tokenizer_fingerprint,
                   ensure_bundle, fingerprint, load_random_baselines, load_task_data,
                   load_tasks, prepare_task, shared_prompt_single_token, task_meta_of)
from .model import inference_eval_mode
from .strategies import (LayoutStats, TaskTimer, aggregate, centered_result,
                         discover_rank_world, evaluate_task_batched,
                         evaluate_task_reference, plan_batches_for, reduce_correct_total,
                         score_batch_selected, score_batch_single_token, shard_indices)

STRATEGIES = ("reference", "batched", "selected", "single_token", "packed")
SCORE_MODES = ("native", "candidate_exact", "candidate_rank")


class CoreEvaluator:
    def __init__(self, data_dir, cache_dir=None, strategy="reference",
                 max_questions=None, token_budget=None, padded_width=None,
                 max_example_len=None, clamp_crop=False, max_rows=None,
                 bundle_url=None, dataset_dir=None, dataset_config=None,
                 backend="torch", strict=False, task_labels=None,
                 score_mode="native", score_backend="auto"):
        self.data_dir = os.fspath(data_dir)
        self.bundle_url = bundle_url
        self.bundle_dir = None  # resolved lazily: the dataset path never needs the raw bundle
        self.cache = PreparedCache(cache_dir) if cache_dir else None
        self._hashes = BundleHashes(os.path.join(self.cache.root, "bundle-hashes.json")
                                    if self.cache else None)
        # Optional versioned HF dataset of tokenizer-independent preprocessing
        # (core_eval.dataset). When set, task metadata comes from the dataset
        # manifest (no raw bundle read), the config cap must match max_per_task,
        # and the dataset revision + config are pinned into the cache key.
        self.dataset_dir = os.fspath(dataset_dir) if dataset_dir else None
        self.dataset_config = dataset_config
        self.dataset_revision = None
        self._manifest = None
        if self.dataset_dir:
            from .dataset import dataset_revision as _ds_rev, load_manifest
            self._manifest = load_manifest(self.dataset_dir)
            self.dataset_revision = _ds_rev(self.dataset_dir)
            if self.dataset_config is None:
                self.dataset_config = next(iter(self._manifest["configs"]))
            if self.dataset_config not in self._manifest["configs"]:
                raise ValueError(f"unknown dataset config {self.dataset_config!r}; manifest "
                                 f"has {sorted(self._manifest['configs'])}")
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if score_mode not in SCORE_MODES:
            raise ValueError(f"score_mode must be one of {SCORE_MODES}")
        self.strategy = strategy
        self.score_mode = score_mode
        self.score_backend = score_backend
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

    def _ensure_bundle(self):
        if self.bundle_dir is None:
            self.bundle_dir = ensure_bundle(
                self.data_dir, url=self.bundle_url or
                "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip")
        return self.bundle_dir

    def _task_metas(self, max_per_task):
        """(labels, metas, baselines) — from the dataset manifest when set (no
        raw bundle read), else from the bundle's core.yaml + meta csv."""
        if self.dataset_dir:
            from .dataset import manifest_tasks, config_cap
            labels, metas = manifest_tasks(self.dataset_dir, self.dataset_config)
            cap = config_cap(self.dataset_dir, self.dataset_config)
            requested = max_per_task if (max_per_task and max_per_task > 0) else -1
            if cap != requested:
                raise ValueError(
                    f"dataset config {self.dataset_config!r} was built with cap={cap} but "
                    f"max_per_task={max_per_task}; rebuild the dataset for this cap or pass a "
                    "matching config (cap=-1 == full)")
            baselines = {m["label"]: float(m["random_baseline"]) for m in metas}
        else:
            bundle_dir = self._ensure_bundle()
            tasks = load_tasks(bundle_dir)
            metas = [task_meta_of(t) for t in tasks]
            labels = [m["label"] for m in metas]
            baselines = load_random_baselines(bundle_dir)
        if self.task_labels is not None:
            keep = [(l, m) for l, m in zip(labels, metas) if l in self.task_labels]
            labels = [l for l, _ in keep]
            metas = [m for _, m in keep]
        return labels, metas, baselines

    def evaluate(self, adapter, tokenizer, device, max_per_task=-1, tokenizer_fp="unknown",
                 rank=0, world_size=1):
        """Run CORE. Returns the stock-shaped results dict plus diagnostics.

        The prepared cache is checked FIRST (its key is computed from manifest
        metadata / memoized hashes, without reading raw JSONL or rendered
        rows); raw data is loaded only on a cache miss. Distributed ranks are
        discovered from torch.distributed when initialized; each task's
        examples are sharded once (stock stride) and LOCAL correct counts are
        reduced globally (the total is the full task length, not summed per
        rank) before aggregation.
        """
        rank, world_size = discover_rank_world(rank, world_size)
        model = adapter.model
        pad_token_id = tokenizer.get_bos_token_id()
        max_seq_len = getattr(adapter, "max_seq_len", None)

        # Tokenizer fingerprint: derive a reliable one (incl. special tokens)
        # when possible; an unknown fingerprint is rejected when caching, since
        # a cache keyed on "unknown" would silently mix tokenizers.
        if tokenizer_fp in (None, "unknown"):
            derived = derive_tokenizer_fingerprint(tokenizer)
            if derived is not None:
                tokenizer_fp = derived
            elif self.cache is not None:
                raise ValueError(
                    "tokenizer_fp='unknown' and no reliable fingerprint could be derived from "
                    "the tokenizer; refusing to key the prepared cache on an unknown tokenizer "
                    "(pass an explicit tokenizer_fp or a tokenizer with get_vocab())")

        labels, metas, baselines = self._task_metas(max_per_task)

        prep_cold_s = 0.0
        prep_warm_s = 0.0
        task_results = {}
        layout_stats = LayoutStats()

        with inference_eval_mode(model):
            for label, meta in zip(labels, metas):
                timer = TaskTimer()

                # ---- cache key from metadata only; cache lookup BEFORE any raw load ----
                fp = None
                prepared = None
                data = None
                full_len = None
                if self.cache is not None:
                    if self.dataset_dir:
                        cfg = self._manifest["configs"][self.dataset_config]
                        fp = fingerprint(None, meta, max_per_task, tokenizer_fp, max_seq_len,
                                         self.clamp_crop, dataset_revision=self.dataset_revision,
                                         dataset_config=self.dataset_config,
                                         bundle_hash=self._manifest["bundle_sha256"],
                                         data_hash=cfg["revision"])
                    else:
                        bundle_dir = self._ensure_bundle()
                        fp = fingerprint(bundle_dir, meta, max_per_task, tokenizer_fp, max_seq_len,
                                         self.clamp_crop,
                                         data_hash=self._hashes.data_hash(bundle_dir, meta))
                    t0 = time.perf_counter()
                    prepared = self.cache.load(fp)
                    prep_warm_s += time.perf_counter() - t0
                if prepared is None:
                    # ---- cold path: only now read raw JSONL / dataset rows ----
                    t0 = time.perf_counter()
                    if self.dataset_dir:
                        from .dataset import load_dataset_rows, prepare_from_rows
                        ds_rows = load_dataset_rows(self.dataset_dir, self.dataset_config,
                                                    task_label=label)
                        full_len = len(ds_rows)
                        prepared = prepare_from_rows(tokenizer, ds_rows, max_seq_len,
                                                     clamp_crop=self.clamp_crop, track_crop=True)
                    else:
                        bundle_dir = self._ensure_bundle()
                        data, full_len = load_task_data(bundle_dir, meta, max_per_task)
                        prepared = prepare_task(tokenizer, data, meta, max_seq_len,
                                                clamp_crop=self.clamp_crop, track_crop=True)
                    prep_cold_s += time.perf_counter() - t0
                    if self.cache is not None:
                        self.cache.save(fp, meta["task_type"], prepared)
                if full_len is None:
                    full_len = len(prepared)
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
                    "num_examples_total": full_len,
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

        results = aggregate(task_results)
        results["core/max_per_task"] = max_per_task
        results["core/strategy"] = self.strategy
        results["core/score_mode"] = self.score_mode
        results["core/score_backend"] = self.score_backend
        results["core/tokenizer_fp"] = tokenizer_fp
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
            results["core/notes"] = list(getattr(self, "_packed_notes", []))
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
        notes = []
        layer_params = None
        lap = getattr(adapter, "layer_attention_params", None)
        if callable(lap):
            layer_params = lap()
        for batch_indices in batches:
            batch = [prepared_list[i] for i in batch_indices]
            layout = hopper.build_layout(batch)
            if stats is not None:
                stats.add(1, layout.width, layout.width)
            results = hopper.score_packed(adapter, batch, layout, pad_token_id, device,
                                          backend=self.backend, strict=self.strict,
                                          layer_params=layer_params, notes=notes)
            for qi, res in zip(batch_indices, results):
                correct[qi] = float(res["correct"])
                details.append({"idx": prepared_list[qi].idx, **res})
        accuracy = correct.mean().item() if len(correct) else 0.0
        self._packed_notes = notes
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
                             padded_width=self.padded_width, stats=stats, max_rows=self.max_rows,
                             score_mode=self.score_mode, score_backend=self.score_backend)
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
            prepared = cache.load(fp)  # cache first; prepare only on a miss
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
