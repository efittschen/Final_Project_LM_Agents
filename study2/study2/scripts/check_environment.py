"""Verify Study 2 dependencies without loading research-model weights."""
import argparse
import importlib
from importlib.metadata import version
import json
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Also test CUDA and vLLM's compiled extension")
    args = parser.parse_args()
    modules = {
        "torch": "torch", "vllm": "vllm", "transformers": "transformers",
        "accelerate": "accelerate", "sentence-transformers": "sentence_transformers",
        "textstat": "textstat", "matplotlib": "matplotlib", "numpy": "numpy",
        "Jinja2": "jinja2",
    }
    versions = {}
    for package, module in modules.items():
        importlib.import_module(module)
        versions[package] = version(package)
    from study2.inference import check_template_dependencies
    check_template_dependencies()
    report = {"python": sys.version.split()[0], "executable": sys.executable,
              "packages": versions}
    if args.cuda:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; run inside a GPU allocation")
        # vLLM >=0.2x ships its kernels as _C_stable_libtorch; older wheels as _C.
        try:
            importlib.import_module("vllm._C_stable_libtorch")
        except ImportError:
            importlib.import_module("vllm._C")
        x = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
        y = x @ x
        torch.cuda.synchronize()
        if not torch.all(y == 32).item():
            raise RuntimeError("CUDA matrix-multiplication check failed")
        report["gpu"] = torch.cuda.get_device_name()
        report["torch_cuda"] = torch.version.cuda
        report["cuda_smoke_test"] = "passed"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
