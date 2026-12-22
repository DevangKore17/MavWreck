from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import psutil
import pytest
import torch

from autodl.hardware.detector import (
    detect_hardware,
    get_cpu_info,
    get_gpu_info,
    get_os_info,
    get_ram_info,
)
from autodl.hardware.hardware_info import GPUInfo, HardwareInfo


def test_get_cpu_info():
    expected = {"cpu_name", "architecture", "physical_cores", "logical_cores"}

    result = get_cpu_info()

    assert isinstance(result, dict)
    assert set(result.keys()) == expected
    assert isinstance(result["cpu_name"], str) and len(result["cpu_name"]) > 0
    assert isinstance(result["architecture"], str) and len(result["architecture"]) > 0
    assert isinstance(result["physical_cores"], int) and result["physical_cores"] >= 1
    assert isinstance(result["logical_cores"], int)
    assert result["logical_cores"] >= result["physical_cores"]


def test_get_cpu_info_raises_when_cores_unavailable(monkeypatch):
    monkeypatch.setattr(psutil, "cpu_count", lambda logical=True: None)

    with pytest.raises(RuntimeError, match="Unable to determine CPU core count"):
        get_cpu_info()


def test_get_ram_info():
    expected = {"total_ram", "available_ram"}

    result = get_ram_info()

    assert isinstance(result, dict)
    assert set(result.keys()) == expected
    assert isinstance(result["total_ram"], int) and result["total_ram"] > 0
    assert isinstance(result["available_ram"], int)
    assert 0 < result["available_ram"] <= result["total_ram"]


def test_get_gpu_info():
    result = get_gpu_info()

    assert isinstance(result, tuple)
    if torch.cuda.is_available():
        assert len(result) == torch.cuda.device_count()
        for idx, gpu in enumerate(result):
            assert isinstance(gpu, GPUInfo)
            assert gpu.device_index == idx
            assert isinstance(gpu.name, str) and len(gpu.name) > 0
            assert isinstance(gpu.total_memory, int) and gpu.total_memory > 0
    else:
        assert result == ()


def test_get_gpu_info_with_mocked_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: f"Mock GPU {idx}")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(total_memory=(idx + 1) * 8 * 1024**3),
    )

    result = get_gpu_info()

    assert result == (
        GPUInfo(device_index=0, name="Mock GPU 0", total_memory=8 * 1024**3),
        GPUInfo(device_index=1, name="Mock GPU 1", total_memory=16 * 1024**3),
    )


def test_get_os_info():
    expected = {"os_name", "os_release", "os_version"}

    result = get_os_info()

    assert isinstance(result, dict)
    assert set(result.keys()) == expected
    for key in expected:
        assert isinstance(result[key], str) and len(result[key]) > 0


def test_detect_hardware():
    cpu = get_cpu_info()
    ram = get_ram_info()
    gpus = get_gpu_info()
    os_info = get_os_info()

    info = detect_hardware()

    assert isinstance(info, HardwareInfo)
    assert info.cpu_name == cpu["cpu_name"]
    assert info.architecture == cpu["architecture"]
    assert info.physical_cores == cpu["physical_cores"]
    assert info.logical_cores == cpu["logical_cores"]
    assert info.total_ram == ram["total_ram"]
    assert 0 < info.available_ram <= info.total_ram
    assert info.gpus == gpus
    assert info.os_name == os_info["os_name"]
    assert info.os_release == os_info["os_release"]
    assert info.os_version == os_info["os_version"]

    with pytest.raises(FrozenInstanceError):
        info.logical_cores = 999
