"""Check the exact runtime and a small BF16 kernel on each visible A5."""

import argparse
import importlib.metadata as metadata
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path


def matches_release_line(installed, expected):
    # Daily, rc and vendor-local builds can retain the same public API line.
    match = re.match(r"^(\d+)\.(\d+)(?:\.|$|[a-z+])", installed, re.IGNORECASE)
    return match is not None and match.groups() == tuple(expected.split(".")[:2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-devices", type=int, default=1)
    args = parser.parse_args()
    if args.min_devices < 1:
        parser.error("--min-devices must be positive")
    errors = []
    print(f"{platform.system()} {platform.machine()}, Python {platform.python_version()}")
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        errors.append("Expected Linux aarch64")
    if sys.version_info < (3, 12):
        errors.append("Expected Python >= 3.12")
    if not os.environ.get("TORCHTITAN_NPU_HOME"):
        errors.append("Activate the environment first (source env/activate.sh)")
    if not shutil.which("npu-smi"):
        errors.append("npu-smi missing from PATH")
    # The plugin is bundled as source. The image supplies its dependencies.
    for name, expected in {
        "torchtitan": "0.3.0", "torch": "2.14.0", "torch-npu": "2.14.0",
        "attn-gym": "0.0.16", "safetensors": "0.8.0", "tokenizers": "0.23.2",
        "torchvision": "0.29.0", "triton-ascend": "3.2.1",
    }.items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            errors.append(f"Missing package {name}")
            continue
        print(f"{name} {installed}")
        if installed.split("+")[0] != expected:
            msg = f"{name} differs from upstream requirements ({expected})"
            if name in ("torchtitan", "torch", "torch-npu") and not matches_release_line(installed, expected):
                errors.append(msg)
            else:
                print(f"WARNING: {msg}", file=sys.stderr)
    if errors:
        raise SystemExit("\n".join(errors))
    subprocess.run(["npu-smi", "info"], check=True, timeout=60)

    import torch
    import torch_npu
    from torchtitan.train import main as _train  # noqa: F401
    import torchtitan_npu
    from torchtitan_npu.models.deepseek_v4_1 import config_registry

    runtime = Path(os.environ["TORCHTITAN_NPU_HOME"]).resolve()
    if not Path(torchtitan_npu.__file__).resolve().is_relative_to(runtime):
        raise SystemExit(f"Unexpected TorchTitan-NPU import: {torchtitan_npu.__file__}")
    if not callable(config_registry.deepseek_v4_1_flash_text):
        raise SystemExit("Missing DeepSeek V4.1 text recipe")
    if not callable(getattr(torch_npu.profiler, "profile", None)):
        raise SystemExit("torch_npu.profiler.profile unavailable")
    count = torch.npu.device_count()
    if not torch.npu.is_available() or count < args.min_devices:
        raise SystemExit(f"Need {args.min_devices} visible NPUs, got {count}")
    for index in range(count):
        device = f"npu:{index}"
        name = torch.npu.get_device_name(index)
        if not name.startswith("Ascend950"):
            raise SystemExit(f"Expected Ascend950 on {device}, got {name}")
        x = torch.ones((32, 32), dtype=torch.bfloat16, device=device, requires_grad=True)
        (x @ x).float().sum().backward()
        if not torch.all(x.grad.cpu() == 64).item():
            raise SystemExit(f"Unexpected BF16 gradient on {device}")
        print(f"{device} {name} BF16 matmul and backward OK")
    print(f"Training imports and {count} device checks passed")


if __name__ == "__main__":
    main()
