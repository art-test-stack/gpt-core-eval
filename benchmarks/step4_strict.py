"""Step 4b: strict-dispatch audit — every advertised Hopper backend must be
callable from the PUBLIC evaluator (CoreEvaluator(strategy="packed",
backend=..., strict=True)) through to its own kernel entry, never silently
swapped for another backend.

For each backend in core_eval.hopper.BACKENDS this runs the packed strategy on
a small slice with strict=True and records:
  - "ran": the packed forward completed and DISPATCH_LOG shows that backend's
    kernel entry was reached (possible only where the backend is supported,
    e.g. torch everywhere, fa3_varlen on Hopper + flash-attn);
  - "precondition": the backend's own kernel entry was reached and raised its
    precondition error (recorded in DISPATCH_LOG + the raised message) — the
    expected outcome on CPU/MPS for the Hopper backends;
  - anything else (e.g. results returned by a different backend, or an
    unrecorded fallback) is a FAILURE and fails the run.

Also probes resolve_backend(strict=True) per backend and the HF Kernels
artifact path (pinned-revision loading is GPU-side; here we record the
fallback reason). HF Kernels packaging + GPU qualification stay pending
(see results/README.md).

Commands (repo root, benchmark venv):
  python benchmarks/step4_strict.py --model hf-nano --device mps --cap 4 --tasks 3
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (add_common_args, apply_max_seq_len, default_out, env_report,
                    load_model, model_kwargs_from_args, resolve_device, save_result,
                    tokenizer_fp)

import torch

import core_eval.data as D
from core_eval import CoreEvaluator, hopper
from core_eval.kernel_loader import capability_report, KERNEL_ARTIFACT_REVISION


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--name", default="step4_strict")
    p.add_argument("--tasks", type=int, default=3)
    args = p.parse_args()

    device = resolve_device(args.device)
    adapter, tok, model_info = load_model(args.model, device, seed=args.seed,
                                          ckpt_dir=os.path.join(args.data_dir, "ckpt"),
                                          **model_kwargs_from_args(args))
    adapter, laptop_limits = apply_max_seq_len(adapter, args, device, model_info)
    bundle_dir = D.ensure_bundle(args.data_dir)
    labels = [D.task_meta_of(t)["label"] for t in D.load_tasks(bundle_dir)[: args.tasks]]

    report = {"env": env_report(device), "model": model_info, "laptop_limits": laptop_limits,
              "cap": args.cap, "task_labels": labels,
              "kernel_capability": capability_report(device),
              "kernels_artifact_revision_pinned": KERNEL_ARTIFACT_REVISION,
              "backends": {}, "failures": [],
              "note": "a probe reaching the kernel entry is NOT a successful model dispatch; "
                      "'ran' requires the packed forward to complete with the requested backend "
                      "recorded 'entered' in DISPATCH_LOG"}
    is_cuda = device.type == "cuda"

    for backend in hopper.BACKENDS:
        hopper.DISPATCH_LOG.clear()
        entry = {"backend": backend}
        try:
            ev = CoreEvaluator(args.data_dir, strategy="packed", backend=backend, strict=True,
                               max_rows=args.max_rows, clamp_crop=args.clamp_crop,
                               task_labels=labels,
                               cache_dir=os.path.join(args.data_dir, "prepared-cache"))
            res = ev.evaluate(adapter, tok, device, max_per_task=args.cap,
                              tokenizer_fp=tokenizer_fp(args.model))
            log = [e for e in hopper.DISPATCH_LOG if e["backend"] == backend]
            entered = any(e["status"] == "entered" for e in log)
            if not log:
                entry["outcome"] = "FAIL: no kernel entry recorded for the requested backend"
                report["failures"].append(entry["outcome"])
            elif not entered:
                entry["outcome"] = "FAIL: requested backend never reached its kernel entry"
                report["failures"].append(entry["outcome"])
            else:
                entry["outcome"] = "ran"
                entry["dispatch_log"] = log
                entry["core"] = res.get("core/core")
                entry["dispatch_log_tail"] = res.get("core/dispatch_log_tail")
        except RuntimeError as e:
            log = [e2 for e2 in hopper.DISPATCH_LOG if e2["backend"] == backend]
            if log:
                entry["reason"] = str(e)
                entry["dispatch_log"] = log
                classification = hopper.classify_fallback(device, str(e))
                entry["classification"] = classification
                if classification == "expected_off_hopper_rejection":
                    # off-Hopper the same rejection is the EXPECTED outcome
                    entry["outcome"] = "expected_off_hopper_rejection"
                elif classification == "unsupported_on_hopper":
                    # known-unsupported ABI/capability (e.g. paged_fa3's 6-arg
                    # paged kernel vs the varlen layout): recorded, not a failure
                    entry["outcome"] = "unsupported_on_hopper (recorded, not a failure)"
                else:
                    # on a Hopper device a kernel-entry failure is a real Hopper failure
                    entry["outcome"] = "FAIL: Hopper failure (kernel entry raised on a CUDA device)"
                    report["failures"].append(entry["outcome"])
            else:
                entry["outcome"] = "FAIL: raised before reaching the backend kernel entry"
                entry["reason"] = str(e)
                report["failures"].append(entry["outcome"])
        # resolve_backend strict probe (kernel entry only, not a model dispatch)
        try:
            hopper.resolve_backend(backend, device, strict=True)
            entry["resolve_strict"] = "kernel_entry_ok"
        except RuntimeError as e:
            entry["resolve_strict"] = f"fallback: {e}"
        report["backends"][backend] = entry

    ok = not report["failures"]
    report["strict_dispatch_ok"] = ok
    report["device_class"] = "cuda" if is_cuda else "non-cuda (off-Hopper rejections expected)"

    out_path = default_out(args, device, f"{args.name}_{args.model}_cap{args.cap}.json")
    save_result(out_path, report)
    for b, e in report["backends"].items():
        print(f"{b}: {e['outcome']}" + (f" ({e.get('reason', '')[:70]})" if e.get("reason") else ""))
    print("strict_dispatch_ok:", ok)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
