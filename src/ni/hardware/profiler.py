"""Read-only hardware capability profiler.

The product should adapt to user hardware instead of asking a normal user to
choose CoreML/OpenVINO/CUDA/TensorRT settings by hand.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RuntimeRecommendation:
    """Recommended execution mode for this machine."""

    mode: str
    sample_fps: float
    inference_backend: str
    enable_vlm: bool
    reason: str


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Machine and software capability report."""

    os: str
    arch: str
    machine: str
    cpu_count: int
    memory_gb: float | None
    is_apple_silicon: bool
    ffmpeg_path: str | None
    ffprobe_path: str | None
    ffmpeg_hwaccels: list[str]
    onnxruntime_available: bool
    onnxruntime_providers: list[str]
    model_available: bool
    mlx_available: bool
    transformers_available: bool
    recommendation: RuntimeRecommendation

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def profile_hardware(model_path: str = "models/export/yolov8n.onnx") -> HardwareProfile:
    """Collect a read-only capability profile for the current host."""
    system = platform.system()
    machine = platform.machine()
    arch = platform.processor() or machine
    providers = _onnxruntime_providers()
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    ffmpeg_hwaccels = _ffmpeg_hwaccels(ffmpeg_path)
    is_apple_silicon = system == "Darwin" and machine in {"arm64", "aarch64"}

    profile_without_rec = {
        "system": system,
        "machine": machine,
        "is_apple_silicon": is_apple_silicon,
        "providers": providers,
        "ffmpeg_hwaccels": ffmpeg_hwaccels,
        "cpu_count": os.cpu_count() or 1,
        "memory_gb": _memory_gb(),
        "mlx_available": importlib.util.find_spec("mlx") is not None,
        "transformers_available": importlib.util.find_spec("transformers") is not None,
    }
    recommendation = _recommend(profile_without_rec)

    return HardwareProfile(
        os=system,
        arch=arch,
        machine=machine,
        cpu_count=profile_without_rec["cpu_count"],
        memory_gb=profile_without_rec["memory_gb"],
        is_apple_silicon=is_apple_silicon,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        ffmpeg_hwaccels=ffmpeg_hwaccels,
        onnxruntime_available=bool(providers),
        onnxruntime_providers=providers,
        model_available=Path(model_path).exists(),
        mlx_available=profile_without_rec["mlx_available"],
        transformers_available=profile_without_rec["transformers_available"],
        recommendation=recommendation,
    )


def explain_profile(profile: HardwareProfile) -> str:
    """Render a human-readable doctor report."""
    rec = profile.recommendation
    lines = [
        "Neighborhood Intelligence Hardware Doctor",
        "",
        f"OS/arch: {profile.os} {profile.machine} ({profile.arch})",
        f"CPU cores: {profile.cpu_count}",
        f"Memory: {profile.memory_gb:.1f} GB" if profile.memory_gb else "Memory: unknown",
        f"Apple Silicon: {'yes' if profile.is_apple_silicon else 'no'}",
        f"ffmpeg: {profile.ffmpeg_path or 'missing'}",
        f"ffprobe: {profile.ffprobe_path or 'missing'}",
        f"FFmpeg hwaccels: {', '.join(profile.ffmpeg_hwaccels) or 'none reported'}",
        f"ONNX Runtime providers: {', '.join(profile.onnxruntime_providers) or 'unavailable'}",
        f"Model available: {'yes' if profile.model_available else 'no'}",
        f"MLX available: {'yes' if profile.mlx_available else 'no'}",
        f"Transformers available: {'yes' if profile.transformers_available else 'no'}",
        "",
        "Recommendation",
        f"  mode: {rec.mode}",
        f"  backend: {rec.inference_backend}",
        f"  sample_fps: {rec.sample_fps:g}",
        f"  VLM enrichment: {'enabled' if rec.enable_vlm else 'disabled'}",
        f"  reason: {rec.reason}",
    ]
    return "\n".join(lines)


def _onnxruntime_providers() -> list[str]:
    try:
        import onnxruntime as ort
    except Exception:
        return []
    try:
        return list(ort.get_available_providers())
    except Exception:
        return []


def _ffmpeg_hwaccels(ffmpeg_path: str | None) -> list[str]:
    if not ffmpeg_path:
        return []
    try:
        result = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-hwaccels"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return []

    accels = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if line and not line.lower().startswith("hardware acceleration"):
            accels.append(line)
    return accels


def _memory_gb() -> float | None:
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024**3), 2)
        except (OSError, ValueError):
            return None
    return None


def _recommend(profile: dict) -> RuntimeRecommendation:
    providers = set(profile["providers"])
    cpu_count = profile["cpu_count"]
    memory_gb = profile["memory_gb"] or 0.0

    if "TensorrtExecutionProvider" in providers:
        return RuntimeRecommendation(
            mode="realtime",
            sample_fps=5.0,
            inference_backend="TensorRT",
            enable_vlm=memory_gb >= 12,
            reason="TensorRT is available, so this host can run the fastest NVIDIA path.",
        )
    if "CUDAExecutionProvider" in providers:
        return RuntimeRecommendation(
            mode="realtime",
            sample_fps=5.0,
            inference_backend="CUDA",
            enable_vlm=memory_gb >= 12,
            reason="CUDA is available; use GPU inference with TensorRT as a later optimization.",
        )
    if profile["is_apple_silicon"]:
        backend = "CoreML" if "CoreMLExecutionProvider" in providers else "CPU"
        return RuntimeRecommendation(
            mode="realtime" if backend == "CoreML" else "low_power",
            sample_fps=5.0 if backend == "CoreML" else 2.0,
            inference_backend=backend,
            enable_vlm=bool(profile["mlx_available"] or profile["transformers_available"]),
            reason=(
                "Apple Silicon detected; use CoreML when available, with MLX/Transformers "
                "for optional local VLM enrichment."
            ),
        )
    if "OpenVINOExecutionProvider" in providers:
        return RuntimeRecommendation(
            mode="low_power",
            sample_fps=3.0,
            inference_backend="OpenVINO",
            enable_vlm=False,
            reason="OpenVINO is available for Intel CPU/iGPU acceleration.",
        )
    if cpu_count >= 8 and memory_gb >= 8:
        return RuntimeRecommendation(
            mode="low_power",
            sample_fps=2.0,
            inference_backend="CPU",
            enable_vlm=False,
            reason=(
                "No accelerator detected, but CPU resources are sufficient for sampled digest mode."
            ),
        )
    return RuntimeRecommendation(
        mode="overnight_batch",
        sample_fps=1.0,
        inference_backend="CPU",
        enable_vlm=False,
        reason="No accelerator detected; use low-rate or batch processing instead of realtime.",
    )
