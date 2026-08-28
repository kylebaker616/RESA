"""Machine-readable environment doctor for the RESA-Full track."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from pom_resa_full import TRACK_ID, __version__
from pom_resa_full.paths import environment_dir, repo_root
from pom_resa_full.telemetry.artifact_manifest import write_json


def _sysctl_int(name: str) -> int | None:
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(["sysctl", "-n", name], text=True).strip()
        return int(out)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def _cpu_brand() -> str:
    if sys.platform == "darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return platform.processor() or "unknown"
    return platform.processor() or platform.machine()


def _ram_bytes() -> int | None:
    if sys.platform == "darwin":
        return _sysctl_int("hw.memsize")
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size)
    except (ValueError, OSError):
        return None


def collect_doctor() -> dict[str, Any]:
    """Collect Python/PyTorch/Transformers/CUDA/GPU/provider/rate/disk/CPU/RAM."""
    disk = shutil.disk_usage(str(repo_root()))
    payload: dict[str, Any] = {
        "track_id": TRACK_ID,
        "package_version": __version__,
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": _cpu_brand(),
        },
        "cpu": {
            "logical_count": os.cpu_count(),
            "brand": _cpu_brand(),
        },
        "ram": {
            "bytes": _ram_bytes(),
        },
        "disk": {
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
        },
        "pytorch": None,
        "transformers": None,
        "cuda": {"available": False},
        "gpu": {"name": None, "backend": "cpu"},
        "provider": {
            "name": "local",
            "quoted_usd_per_hour": 0.0,
            "charged_usd_per_hour": 0.0,
            "rate_source": "local workstation; no rental meter",
        },
    }
    try:
        import torch

        backend = "cpu"
        gpu_name = None
        if torch.cuda.is_available():
            backend = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
        elif torch.backends.mps.is_available():
            backend = "mps"
            gpu_name = _cpu_brand()
        payload["pytorch"] = {
            "version": torch.__version__,
            "mps_available": bool(torch.backends.mps.is_available()),
            "cuda_available": bool(torch.cuda.is_available()),
        }
        payload["cuda"] = {
            "available": bool(torch.cuda.is_available()),
            "version": getattr(torch.version, "cuda", None),
            "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        }
        payload["gpu"] = {"name": gpu_name, "backend": backend}
    except ImportError:
        payload["pytorch"] = {"version": None, "import_error": "torch not installed"}
    try:
        import transformers

        payload["transformers"] = {"version": transformers.__version__}
    except ImportError:
        payload["transformers"] = {"version": None, "import_error": "transformers not installed"}
    return payload


def write_doctor(path: Path | None = None) -> Path:
    destination = path or (environment_dir() / "resa_full_doctor.json")
    write_json(destination, collect_doctor())
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write environment/resa_full_doctor.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    path = write_doctor(args.out)
    print(json.dumps({"wrote": str(path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
