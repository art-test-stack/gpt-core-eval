"""CoreEvaluator: the portable entry point (stock-shaped results dict).

Usage: ev = CoreEvaluator(data_dir, strategy=...); results = ev.evaluate(
adapter, tokenizer, device, max_per_task=16). Runs under inference_mode with
eval() semantics and restores the model's prior training state afterwards
(inference_eval_mode). The prepared cache is checked first; raw data is read
only on a miss. Distributed ranks shard once (stock stride) and reduce LOCAL
correct counts globally.
"""

import os
import time

import torch

from .data import (BundleHashes, PreparedCache, derive_tokenizer_fingerprint,
                   ensure_bundle, fingerprint, load_random_baselines, load_task_data,
                   load_tasks, prepare_task, task_meta_of)
from .model import inference_eval_mode
from .strategies import (LayoutStats, TaskTimer, aggregate, centered_result,
                         discover_rank_world, plan_batches_for, reduce_correct_total,
                         score_batch_batched, score_batch_selected,
                         score_batch_single_token, shard_indices)
from . import stratified

STRATEGIES = ("reference", "batched", "selected", "single_token", "packed")
SCORE_MODES = ("native", "candidate_exact", "candidate_rank")


class CoreEvaluator:
    def __init__(self, data_dir, cache_dir=None, strategy="reference",
                 max_questions=None, token_budget=None, padded_width=None,
                 max_example_len=None, clamp_crop=False, max_rows=None,
                 bundle_url=None, dataset_dir=None, dataset_config=None,
                 backend="torch", strict=False, task_labels=None,
                 score_mode="native", score_backend="auto",
                 sampling="stock", ranks_path=None, alpha=0.0):
        # sampling: "stock" (default, unchanged) or "stratified" — the opt-in
        # embedding-based stratified protocol (core_eval.stratified). Stratified
        # requires dataset_dir on a FULL (cap=-1) config plus ranks_path to a
        # rank sidecar; max_per_task then acts as the nested rank cap n and
        # aggregation is C_alpha (core_eval.stratified.aggregate_stratified).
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
        if sampling not in ("stock", "stratified"):
            raise ValueError("sampling must be 'stock' or 'stratified'")
        if sampling == "stratified" and (not dataset_dir or not ranks_path):
            raise ValueError("sampling='stratified' requires dataset_dir and ranks_path")
        self.sampling = sampling
        self.ranks_path = os.fspath(ranks_path) if ranks_path else None
        self.alpha = float(alpha)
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
            if self.sampling == "stratified":
                # stratified protocol: always the FULL config; max_per_task is the
                # nested rank cap applied via the rank sidecar, not a config cap
                if cap != -1:
                    raise ValueError(
                        f"sampling='stratified' requires a full (cap=-1) dataset config; "
                        f"{self.dataset_config!r} was built with cap={cap}")
            elif cap != requested:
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

        # opt-in stratified protocol: load the rank sidecar once
        ranks = None
        ranks_sha = None
        if self.sampling == "stratified":
            ranks = stratified.RankIndex.from_file(self.ranks_path)
            ranks_sha = stratified.sha256_file(self.ranks_path)
            missing = [l for l in labels if l not in ranks.tasks]
            if missing:
                raise ValueError(f"rank sidecar {self.ranks_path} has no entries for "
                                 f"tasks {missing}")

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
                                         data_hash=cfg["revision"],
                                         sampling=(("stratified", ranks_sha, max_per_task)
                                                   if self.sampling == "stratified" else None))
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
                        if self.sampling == "stratified":
                            # nested rank cap over the FULL rendered rows (no re-render)
                            ds_rows = stratified.select_rows(
                                ds_rows, ranks, label,
                                max_per_task if (max_per_task and max_per_task > 0) else None)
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
                if self.sampling == "stratified":
                    full_len = ranks.population(label)  # full task population N_t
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

                if self.strategy == "packed":
                    details = self._evaluate_packed(
                        adapter, shard, pad_token_id, device, stats=layout_stats)
                else:
                    details = self._evaluate_rows(
                        adapter, shard, pad_token_id, device, stats=layout_stats)

                correct = torch.zeros(len(prepared), dtype=torch.float32)
                for pos, d in zip(shard_pos, details):
                    correct[pos] = float(d["correct"])
                correct, total = reduce_correct_total(correct, device)

                rb = baselines[label]
                if self.sampling == "stratified":
                    correct_by_id = {int(p.idx): float(correct[pos])
                                     for pos, p in enumerate(prepared)}
                    est = stratified.estimate_task(
                        correct_by_id, label, ranks,
                        max_per_task if (max_per_task and max_per_task > 0) else None)
                    est["num_examples"] = len(prepared)
                    accuracy = est["accuracy"]  # None when cap < coverage
                    task_results[label] = {
                        "accuracy": accuracy,
                        "num_examples": len(prepared),
                        "num_examples_total": full_len,
                        "examples_skipped_long": skipped,
                        "cropping": crop_rec,
                        "random_baseline": rb,
                        "centered_result": (centered_result(accuracy, rb)
                                            if accuracy is not None else None),
                        "elapsed_time": timer.elapsed(),
                        "stratified": est,
                    }
                else:
                    accuracy = (correct.sum() / total).item() if total else 0.0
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

        if self.sampling == "stratified":
            # C_alpha over full-population weights; changing alpha needs no new inference
            results = stratified.aggregate_stratified(
                {l: task_results[l]["stratified"] for l in task_results},
                {l: task_results[l]["num_examples_total"] for l in task_results},
                baselines, alpha=self.alpha)
            results["core/ranks_sha256"] = ranks_sha
            results["core/ranks_model"] = ranks.provenance.get("model")
            results["core/ranks_seed"] = ranks.provenance.get("seed")
        else:
            results = aggregate(task_results)
        results["core/sampling_protocol"] = self.sampling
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
        per batch and score it with the configured attention backend.
        Returns the per-question details; the caller computes accuracy."""
        from . import hopper

        token_budget = self.token_budget
        if token_budget is None and self.max_rows and getattr(adapter, "max_seq_len", None):
            token_budget = adapter.max_seq_len * self.max_rows  # bound packed width
        batches = plan_batches_for(prepared_list, token_budget=token_budget,
                                   padded_width=self.padded_width)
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
                details.append({"idx": prepared_list[qi].idx, **res})
        self._packed_notes = notes
        return details

    def _evaluate_rows(self, adapter, prepared_list, pad_token_id, device, stats=None):
        """One loop over planned batches for every row-based strategy.
        reference = full-projection scorer with single-question batches (stock);
        batched/selected/single_token = their scorer under the batch plan.
        Returns the per-question details; the caller computes accuracy."""
        if self.strategy == "reference":
            scorer, mq = score_batch_batched, 1
        elif self.strategy == "batched":
            scorer, mq = score_batch_batched, self.max_questions
        elif self.strategy == "selected":
            scorer, mq = score_batch_selected, self.max_questions
        else:
            scorer, mq = score_batch_single_token, self.max_questions
        local = prepared_list
        batches = plan_batches_for(local, max_questions=mq,
                                   token_budget=self.token_budget,
                                   padded_width=self.padded_width, max_rows=self.max_rows)
        # score_mode/score_backend only apply to the selected-position head ops;
        # reference/batched always use the model's full projection
        head_kwargs = {} if scorer is score_batch_batched else {
            "score_mode": self.score_mode, "score_backend": self.score_backend}
        details = []
        for batch_indices in batches:
            batch = [local[i] for i in batch_indices]
            results = scorer(adapter, batch, pad_token_id, device,
                             padded_width=self.padded_width, stats=stats, max_rows=self.max_rows,
                             **head_kwargs)
            for qi, res in zip(batch_indices, results):
                details.append({"idx": local[qi].idx, **res})
        return details
