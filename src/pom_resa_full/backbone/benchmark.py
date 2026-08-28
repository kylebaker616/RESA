"""Frozen decoder forward + sidecar-gradient throughput benchmark."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from pom_resa_full.backbone.cache_policy import assert_no_kv_in_outputs, scientific_forward_kwargs
from pom_resa_full.backbone.freeze import (
    assert_backbone_frozen,
    assert_no_backbone_grads,
    count_parameters,
    freeze_module,
)
from pom_resa_full.backbone.sidecar import LinearSidecar
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.telemetry.artifact_manifest import sha256_file, write_json


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(f"expected mapping in {path}")
    return loaded


def _select_device(requested: str) -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return requested


def _select_dtype(name: str, device: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    dtype = mapping.get(name)
    if dtype is None:
        raise InvalidConfigError(f"unsupported dtype {name!r}")
    if device == "cpu" and dtype is torch.float16:
        return torch.float32
    return dtype


def _peak_bytes(device: str) -> int:
    if device == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    if device == "mps" and hasattr(torch, "mps"):
        allocated = int(torch.mps.current_allocated_memory())
        driver = int(torch.mps.driver_allocated_memory())
        return max(allocated, driver)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss)


def _reset_peak(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def run_sidecar_benchmark(config_path: Path | None = None) -> dict[str, Any]:
    """Benchmark frozen backbone forward plus sidecar backward.

    Does not train memory. Sidecar weights are randomly initialized and discarded.
    """
    root = repo_root()
    cfg_path = config_path or (root / "configs" / "resa_full" / "resource_baseline.yaml")
    cfg = _load_yaml(cfg_path)
    bench = cfg["sidecar_benchmark"]
    backbone_cfg = cfg["backbone"]
    provider = cfg["provider"]

    device = _select_device(str(bench.get("device", "auto")))
    dtype = _select_dtype(str(backbone_cfg.get("dtype", "float16")), device)
    model_id = str(backbone_cfg["model_id"])
    revision = str(backbone_cfg["revision"])
    seq_len = int(bench["sequence_length"])
    batch_size = int(bench["batch_size"])
    warmup = int(bench["warmup_steps"])
    timed = int(bench["timed_steps"])
    bottleneck = int(bench.get("sidecar_bottleneck", 256))

    from transformers import AutoModelForCausalLM

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    freeze_module(cast(nn.Module, model))
    model.to(device)  # type: ignore[arg-type]
    hidden_size = int(model.config.hidden_size)
    sidecar = LinearSidecar(hidden_size, bottleneck=bottleneck).to(device=device, dtype=dtype)
    sidecar.train()
    optimizer = torch.optim.SGD(sidecar.parameters(), lr=1e-3)

    assert_backbone_frozen(cast(nn.Module, model))
    load_s = time.perf_counter() - t0

    vocab = int(getattr(model.config, "vocab_size", 32000))
    torch.manual_seed(int(bench.get("seed", 0)))
    input_ids = torch.randint(0, min(vocab, 1000), (batch_size, seq_len), device=device)

    def _step() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        kwargs = scientific_forward_kwargs(
            input_ids=input_ids,
            use_cache=False,
        )
        decoder = model.model if hasattr(model, "model") else model
        outputs = decoder(**kwargs)
        assert_no_kv_in_outputs(outputs, context="sidecar_benchmark")
        hidden = outputs.last_hidden_state
        pred = sidecar(hidden)
        loss = pred.float().pow(2).mean()
        loss.backward()
        assert_no_backbone_grads(cast(nn.Module, model))
        optimizer.step()
        detached = loss.detach()
        return cast(torch.Tensor, detached)

    for _ in range(warmup):
        _step()
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()

    _reset_peak(device)
    t1 = time.perf_counter()
    last_loss = None
    for _ in range(timed):
        last_loss = _step()
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
    elapsed_s = time.perf_counter() - t1

    tokens = batch_size * seq_len * timed
    tokens_per_s = tokens / elapsed_s if elapsed_s > 0 else 0.0
    peak = _peak_bytes(device)
    quoted = float(provider.get("quoted_usd_per_hour", 0.0))
    charged_hours = elapsed_s / 3600.0
    charged_usd = charged_hours * float(provider.get("charged_usd_per_hour", quoted))

    result: dict[str, Any] = {
        "model_id": model_id,
        "revision": revision,
        "license": backbone_cfg.get("license"),
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "sequence_length": seq_len,
        "batch_size": batch_size,
        "warmup_steps": warmup,
        "timed_steps": timed,
        "sidecar_bottleneck": bottleneck,
        "load_wall_s": load_s,
        "timed_wall_s": elapsed_s,
        "accelerator_time_s": elapsed_s,
        "tokens": tokens,
        "tokens_per_s": tokens_per_s,
        "examples_per_s": (batch_size * timed) / elapsed_s if elapsed_s > 0 else 0.0,
        "peak_memory_bytes": peak,
        "peak_memory_mib": peak / (1024 * 1024),
        "quoted_usd_per_hour": quoted,
        "charged_usd_per_hour": float(provider.get("charged_usd_per_hour", quoted)),
        "effective_usd_per_hour": float(provider.get("charged_usd_per_hour", quoted)),
        "charged_usd": charged_usd,
        "provider": provider.get("name"),
        "gpu_name": provider.get("gpu_name"),
        "backbone_parameter_counts": count_parameters(cast(nn.Module, model)),
        "sidecar_parameter_counts": count_parameters(sidecar),
        "last_loss": None if last_loss is None else float(last_loss.cpu()),
        "use_cache": False,
        "backbone_frozen": True,
    }
    out_dir = artifacts_dir() / "F00"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sidecar_benchmark.json"
    write_json(out_path, result)
    result["artifact_path"] = str(out_path)
    result["artifact_sha256"] = sha256_file(out_path)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="F00 frozen-forward + sidecar-gradient benchmark")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="resource_baseline.yaml path",
    )
    args = parser.parse_args(argv)
    result = run_sidecar_benchmark(args.config)
    print(json.dumps({k: result[k] for k in result if k != "last_loss"}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
