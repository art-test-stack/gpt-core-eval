"""Build/install the forward-only CUDA output-scoring extension.

  python -m core_eval.kernels.build_output --install

Requires nvcc and a CUDA-enabled torch build (this is GPU-toolchain work; on
CPU/MPS hosts the build is skipped and core_eval.scoring reports the PyTorch
reference path as the active backend). The built module is installed as
`_core_eval_output_scoring` (importable by name, like the Rust loader), so
`core_eval.scoring.cuda_output_kernel_available()` flips to True and the
scoring modes dispatch to the fused kernels. No performance is claimed until
the kernel is compiled AND benchmarked on Hopper (benchmarks/step3_scoring_kernel.py
--backend cuda).

Arch flags come from TORCH_CUDA_ARCH_LIST (default includes sm_90a for Hopper).
"""

import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "output_scoring.cu")
EXT_NAME = "_core_eval_output_scoring"


def build(build_dir, verbose=False):
    import torch
    from torch.utils.cpp_extension import load

    from torch.utils.cpp_extension import CUDA_HOME
    if torch.version.cuda is None or CUDA_HOME is None:
        print("[build_output] no CUDA toolchain (torch built without CUDA and/or no "
              "CUDA_HOME/nvcc); skipping compile. The PyTorch reference path in "
              "core_eval.scoring stays active. On a Hopper host with a cu12x torch: "
              "python -m core_eval.kernels.build_output --install",
              file=sys.stderr)
        return None
    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "9.0a")
    extra_cuda_cflags = ["-O3", "--use_fast_math", "--expt-relaxed-constexpr"]
    for a in arch_list.split(";"):
        a = a.strip()
        if not a:
            continue
        base, _, suffix = a.partition("+")
        major = base.split(".")[0]
        minor = base.split(".")[1] if "." in base else "0"
        arch = f"{major}{minor}{suffix}"
        extra_cuda_cflags.append(f"-gencode=arch=compute_{arch},code=sm_{arch}")
    os.makedirs(build_dir, exist_ok=True)
    return load(
        name=EXT_NAME,
        sources=[SOURCE],
        with_cuda=True,
        extra_cuda_cflags=extra_cuda_cflags,
        build_directory=build_dir,
        verbose=verbose,
    )


def install(build_dir):
    """Copy the built extension into site-packages so it imports by name."""
    import site
    so = os.path.join(build_dir, EXT_NAME + ".so")
    if not os.path.exists(so):
        # torch may suffix the build dir; search one level deep
        for root, _dirs, files in os.walk(build_dir):
            if EXT_NAME + ".so" in files:
                so = os.path.join(root, EXT_NAME + ".so")
                break
    if not os.path.exists(so):
        raise RuntimeError(f"built extension not found under {build_dir}")
    targets = [p for p in site.getsitepackages() if os.path.isdir(p)]
    dest = os.path.join(targets[0], EXT_NAME + ".so")
    shutil.copyfile(so, dest)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default=os.path.join(HERE, "build_output"))
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    mod = build(args.build_dir, verbose=args.verbose)
    if mod is None:
        print("[build_output] skipped (no CUDA toolchain/device); scoring stays on the "
              "PyTorch reference path. On a Hopper host: "
              "python -m core_eval.kernels.build_output --install")
        return 1
    print(f"[build_output] built {EXT_NAME}: {mod.__file__}")
    if args.install:
        dest = install(args.build_dir)
        print(f"[build_output] installed {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
