import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from src.models.batched import BatchedMoE
from src.models.moe import MoE, PackedMoE


def configure(device, threads=1):
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable. Check nvidia-smi and torch.cuda.is_available()."
        )
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")


def convert(layer, name):
    if name == "reference":
        return layer
    if name == "packed":
        copy = PackedMoE(
            layer.router.in_features,
            layer.experts[0].ffn1.out_features,
            layer.num_experts,
            layer.top_k,
        )
        copy.load_state_dict(layer.state_dict(), assign=True)
        return copy.eval()
    if name == "batched":
        return BatchedMoE(layer).eval()
    if name == "triton":
        from src.models.moe_triton import TritonMoE

        return TritonMoE(layer).eval()
    raise ValueError(name)


def case(n, e, k, d, h, device="cpu", seed=42, routing="random"):
    torch.manual_seed(seed + e * 1009)
    ref = MoE(d, h, e, k).eval()
    g = torch.Generator().manual_seed(seed + n * 31 + d)
    x = torch.randn(n, d, generator=g)
    if routing == "hot":
        # Identical winning experts for every row, with no ties between winners.
        x[:, 0] = 1
        with torch.no_grad():
            ref.router.weight.zero_()
            ref.router.weight[:k, 0] = torch.arange(k, 0, -1)
    return ref.to(device), x.to(device)


def check(actual, expected):
    y, aux, counts = actual
    y0, aux0, counts0 = expected
    torch.testing.assert_close(y, y0, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(aux, aux0, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(counts, counts0, rtol=0, atol=0)
    return (y - y0).abs().max().item()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment(device):
    try:
        triton = version("triton")
    except PackageNotFoundError:
        triton = None
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            s.split(":")[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        )
    meta = {
        "date_utc": datetime.now(UTC).isoformat(),
        "cpu": cpu,
        "device": device,
        "threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "triton": triton,
        "precision": torch.get_float32_matmul_precision(),
        "cuda": torch.version.cuda,
    }
    if device == "cuda":
        meta.update(
            gpu=torch.cuda.get_device_name(),
            capability=torch.cuda.get_device_capability(),
            vram_bytes=torch.cuda.get_device_properties(0).total_memory,
        )
        try:
            meta["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            meta["driver"] = None
    return meta


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")
