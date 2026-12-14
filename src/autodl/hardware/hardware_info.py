from dataclasses import dataclass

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
    gpu_available: bool
    gpu_name: str | None
    gpu_memory: int | None