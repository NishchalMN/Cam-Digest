"""Tests for hardware recommendation logic."""

from ni.hardware.profiler import _recommend


def _profile(**overrides):
    base = {
        "system": "Linux",
        "machine": "x86_64",
        "is_apple_silicon": False,
        "providers": ["CPUExecutionProvider"],
        "ffmpeg_hwaccels": [],
        "cpu_count": 4,
        "memory_gb": 8.0,
        "mlx_available": False,
        "transformers_available": False,
    }
    base.update(overrides)
    return base


def test_recommends_tensorrt_when_available():
    rec = _recommend(_profile(providers=["TensorrtExecutionProvider", "CPUExecutionProvider"]))

    assert rec.mode == "realtime"
    assert rec.inference_backend == "TensorRT"


def test_recommends_coreml_for_apple_silicon():
    rec = _recommend(
        _profile(
            system="Darwin",
            machine="arm64",
            is_apple_silicon=True,
            providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
            mlx_available=True,
        )
    )

    assert rec.mode == "realtime"
    assert rec.inference_backend == "CoreML"
    assert rec.enable_vlm is True


def test_recommends_openvino_when_available():
    rec = _recommend(_profile(providers=["OpenVINOExecutionProvider", "CPUExecutionProvider"]))

    assert rec.mode == "low_power"
    assert rec.inference_backend == "OpenVINO"


def test_cpu_fallback_is_valid_mode():
    rec = _recommend(_profile(cpu_count=2, memory_gb=4.0, providers=["CPUExecutionProvider"]))

    assert rec.mode == "overnight_batch"
    assert rec.inference_backend == "CPU"
