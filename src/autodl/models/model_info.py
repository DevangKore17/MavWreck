from dataclasses import dataclass
import typing

@dataclass(frozen=True)
class ModelInfo:
    """Model information.

       Stores the results of model analysis."""


    
    total_params: int
    trainable_params: int
    parameter_memory: int
    buffer_memory: int
    layers: dict
    devices: set
    dtypes: set
    output_shapes: typing.Any

