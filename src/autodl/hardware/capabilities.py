from dataclasses import dataclass
import cpuinfo
import torch
from autodl.hardware.detector import detect_hardware
from autodl.hardware.hardware_info import HardwareInfo
from autodl.runtimes.pytorch_runtime import PyTorchRuntime
from autodl.runtimes.onnx_runtime import ONNXRuntime

@dataclass(frozen=True)
class PrecisionCapabilities:
    """Represents the precision capabilities of a hardware device."""

    supports_fp32: bool | None
    supports_fp16: bool | None
    supports_bf16: bool | None
    supports_int8_acceleration: bool | None
    supports_fp16_conversion: bool | None

@dataclass(frozen=True)
class DeviceCapabilities:
    """Represents the capabilities of a hardware device."""

    device_name: str
    device_type: str  # e.g., 'GPU', 'CPU'
    precision_capabilities: PrecisionCapabilities

@dataclass(frozen=True)
class HardwareCapabilities:
    """Represents the capabilities of the hardware."""

    devices: tuple[DeviceCapabilities, ...]

@dataclass(frozen=True)
class HardwareReport:
    """Represents a comprehensive report of the hardware capabilities."""

    hardware_info: HardwareInfo
    hardware_capabilities: HardwareCapabilities
    pytorch_runtime_info: dict
    onnx_runtime_info: dict

def get_cpu_info() -> dict:
    """Retrieves CPU information using the cpuinfo library."""
    info = cpuinfo.get_cpu_info()
    return {
        "brand": info.get("brand_raw", "Unknown"),
        "arch": info.get("arch", "Unknown"),
        "bits": info.get("bits", "Unknown"),
        "count": info.get("count", 0),
        "flags": info.get("flags", []),
    }


def detect_cpu_precision() -> PrecisionCapabilities: 
    """Detects the precision capabilities of the CPU."""
    cpu_info = get_cpu_info()
    flags = set(cpu_info.get("flags", []))
    cpu_arch= cpu_info.get("arch", "").upper()
    supports_fp32 = None
    if cpu_arch in {"X86_64", "AMD64", "AARCH64", "ARM64"}:
        supports_fp32 = True
    supports_fp16 = None     
    if cpu_arch in {"X86_64", "AMD64"}:
       if "avx512_fp16" in flags:
           supports_fp16 = True
    elif cpu_arch in {"AARCH64", "ARM64"}:
        if "asimdhp" in flags:
            supports_fp16 = True

    supports_fp16_conversion = None
    if cpu_arch in {"X86_64", "AMD64"}:
        supports_fp16_conversion = "f16c" in flags
    elif cpu_arch in {"AARCH64", "ARM64"}:
        supports_fp16_conversion = "asimdhp" in flags
    supports_bf16 = None
    if cpu_arch in {"X86_64", "AMD64"}:
        if "avx512_bf16" in flags:
            supports_bf16 = True
    elif cpu_arch in {"AARCH64", "ARM64"}:
        if "bf16" in flags:
            supports_bf16 = True
    supports_int8_acceleration = None
    if cpu_arch in {"X86_64", "AMD64"}:
        if {"avx512_vnni", "avx_vnni", "avx_vnni_int8"} & flags:
            supports_int8_acceleration = True
    elif cpu_arch in {"AARCH64", "ARM64"}:
        if {"asimddp", "i8mm"} & flags:
            supports_int8_acceleration = True
    return PrecisionCapabilities(
        supports_fp32=supports_fp32,
        supports_fp16=supports_fp16,
        supports_bf16=supports_bf16,
        supports_int8_acceleration=supports_int8_acceleration,
        supports_fp16_conversion=supports_fp16_conversion,
    )

def get_gpu_capability(device_index: int) -> tuple[int,int]:
    """Returns the CUDA compute capability of a GPU."""
    capability = torch.cuda.get_device_capability(device_index)
    return capability

def detect_gpu_precision(device_index: int=0 ) -> PrecisionCapabilities:
    """Detects the precision capabilities of a GPU."""
    major, minor = get_gpu_capability(device_index)
    capability = (major, minor)
    supports_fp32 = True  # All CUDA-capable GPUs support FP32
    supports_fp16 = capability >= (5, 3)  # FP
    supports_bf16 = capability >= (8, 0)  # BF16
    supports_int8_acceleration = capability >= (6, 1)
    supports_fp16_conversion = None
    return PrecisionCapabilities(
        supports_fp32=supports_fp32,
        supports_fp16=supports_fp16,
        supports_bf16=supports_bf16,
        supports_int8_acceleration=supports_int8_acceleration,
        supports_fp16_conversion=supports_fp16_conversion,
    )

def generate_hardware_report()->HardwareReport:
    hardware_inventory= detect_hardware()
    hardware_capability=detect_hardware_capabilities(hardware_inventory)
    pytorchruntime=PyTorchRuntime().detect()
    onnxruntime=ONNXRuntime().detect()
    return HardwareReport(
        hardware_info=hardware_inventory,
        hardware_capabilities=hardware_capability,
        pytorch_runtime_info=pytorchruntime,
        onnx_runtime_info=onnxruntime
    )


def detect_hardware_capabilities(hardware_inventory) -> HardwareCapabilities:
    hardware_info = hardware_inventory
    devices : list[DeviceCapabilities] = []
    # Detect CPU capabilities
    cpu_precision = detect_cpu_precision()
    cpu_device = DeviceCapabilities(
        device_name=hardware_info.cpu_name,
        device_type="CPU",
        precision_capabilities=cpu_precision,
    )
    devices.append(cpu_device)
    # Detect GPU capabilities
    for gpu in hardware_info.gpus:
        gpu_precision = detect_gpu_precision(gpu.device_index)
        gpu_device = DeviceCapabilities(
            device_name=gpu.name,
            device_type="GPU",
            precision_capabilities=gpu_precision,
        )
        devices.append(gpu_device)
    return HardwareCapabilities(devices=tuple(devices))

