from dataclasses import dataclass

@dataclass(frozen=True)
class GPUInfo:
    device_index: int
    name: str
    total_memory: int

@dataclass(frozen=True)
class HardwareInfo:

    """Hardware information.

       Stores the results of hardware analysis."""

    cpu_name: str
    architecture: str
    physical_cores: int
    logical_cores: int
    total_ram: int
    available_ram: int
    gpus: tuple[GPUInfo, ...]
    os_name: str
    os_release: str
    os_version: str
    

