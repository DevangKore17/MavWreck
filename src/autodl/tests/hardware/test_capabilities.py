from dataclasses import FrozenInstanceError

import pytest
import torch

from autodl.hardware.capabilities import (
    DeviceCapabilities,
    HardwareCapabilities,
    HardwareReport,
    PrecisionCapabilities,
    detect_cpu_precision,
    detect_gpu_precision,
    detect_hardware_capabilities,
    generate_hardware_report,
)
from autodl.hardware.hardware_info import GPUInfo, HardwareInfo


def _make_hardware_info(gpus: tuple[GPUInfo, ...] = ()) -> HardwareInfo:
    return HardwareInfo(
        cpu_name="Mock CPU",
        architecture="x86_64",
        physical_cores=4,
        logical_cores=8,
        total_ram=16 * 1024**3,
        available_ram=8 * 1024**3,
        gpus=gpus,
        os_name="Linux",
        os_release="6.8.0",
        os_version="#1 SMP",
    )


def test_detect_cpu_precision():
    precision = detect_cpu_precision()

    assert isinstance(precision, PrecisionCapabilities)
    assert precision.supports_fp32 is True
    for value in (
        precision.supports_fp16,
        precision.supports_bf16,
        precision.supports_int8_acceleration,
        precision.supports_fp16_conversion,
    ):
        assert value is None or isinstance(value, bool)


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((5, 0), PrecisionCapabilities(True, False, False, False, None)),
        ((5, 3), PrecisionCapabilities(True, True, False, False, None)),
        ((6, 1), PrecisionCapabilities(True, True, False, True, None)),
        ((8, 0), PrecisionCapabilities(True, True, True, True, None)),
    ],
)
def test_detect_gpu_precision_tiers(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: capability)

    assert detect_gpu_precision(0) == expected


def test_detect_hardware_capabilities_cpu_only():
    hw = _make_hardware_info(gpus=())

    caps = detect_hardware_capabilities(hw)

    assert isinstance(caps, HardwareCapabilities)
    assert len(caps.devices) == 1
    assert isinstance(caps.devices[0], DeviceCapabilities)
    assert caps.devices[0].device_type == "CPU"
    assert caps.devices[0].device_name == "Mock CPU"


def test_detect_hardware_capabilities_with_gpus(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: (8, 6))
    hw = _make_hardware_info(
        gpus=(GPUInfo(device_index=0, name="Mock RTX", total_memory=12 * 1024**3),)
    )

    caps = detect_hardware_capabilities(hw)

    assert len(caps.devices) == 2
    assert caps.devices[0].device_type == "CPU"
    assert caps.devices[1].device_type == "GPU"
    assert caps.devices[1].device_name == "Mock RTX"
    assert caps.devices[1].precision_capabilities.supports_bf16 is True


def test_generate_hardware_report():
    report = generate_hardware_report()

    assert isinstance(report, HardwareReport)
    assert isinstance(report.hardware_info, HardwareInfo)
    assert isinstance(report.hardware_capabilities, HardwareCapabilities)

    assert {
        "torch_version",
        "cuda_available",
        "device_count",
    } <= set(report.pytorch_runtime_info.keys())

    assert {
        "available",
        "onnxruntime_version",
        "available_providers",
        "cpu_available",
        "cuda_available",
    } <= set(report.onnx_runtime_info.keys())
    assert report.onnx_runtime_info["cpu_available"] is True

    with pytest.raises(FrozenInstanceError):
        report.hardware_info = _make_hardware_info()
