
import torch
import torch.nn as nn

from autodl.models.model_info import ModelInfo

def analyze_parameters(model: nn.Module):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def analyze_memory(model: nn.Module):
    total_params_size = sum(p.numel() * p.element_size() for p in model.parameters())
    total_buff_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return total_params_size, total_buff_size

def analyze_layers(model:nn.Module):
    layer_info = {}
    for name,layer in model.named_modules():
        if not list(layer.children()):
            layer_info[name] = {
                "type": type(layer).__name__,
                "num_parameters": sum(p.numel() for p in layer.parameters()),
                "num_buffers": sum(b.numel() for b in layer.buffers())
            }
    return layer_info

def analyze_device_dtype(model: nn.Module):

    devices=set()
    dtypes=set()
    for p in model.parameters():
        devices.add(p.device)
        dtypes.add(p.dtype)
    for b in model.buffers():
        devices.add(b.device)
        dtypes.add(b.dtype)

    return devices, dtypes

def analyze_input_output(model: nn.Module, input_shape: tuple):
       
    model_devices, model_dtypes = analyze_device_dtype(model)
    if len(model_devices) > 1:
        raise ValueError(
             f"Model has parameters/buffers on multiple devices: {model_devices}"
        )

    torch_device = (
        next(iter(model_devices))
        if model_devices
        else torch.device("cpu")
    )

    floating_dtypes = {
    dtype for dtype in model_dtypes
    if dtype.is_floating_point
    }
    
    if len(floating_dtypes) > 1:
        raise ValueError(
            f"Model has parameters/buffers with multiple dtypes: {floating_dtypes}"
        )
    torch_dtype = (
        next(iter(floating_dtypes))
        if floating_dtypes
        else torch.float32
    )

    dummy_input = torch.randn(input_shape, device=torch_device, dtype=torch_dtype)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model(dummy_input)
    finally:
        model.train(was_training)

    if isinstance(output, torch.Tensor):
        return tuple(output.shape)
    
    elif isinstance(output, (list, tuple)):
    
        if any(not isinstance(item, torch.Tensor) for item in output):
            raise TypeError(
                "Model output contains non-tensor elements in a list/tuple."
            )
       
        return tuple(tuple(o.shape) for o in output)
    
    elif isinstance(output, dict):
    
        if any(not isinstance(value, torch.Tensor) for value in output.values()):
            raise TypeError(
                "Model output contains non-tensor values in a dictionary."
            )
        
        return {key: tuple(value.shape) for key, value in output.items()}
    raise TypeError(
    f"Unsupported model output type: {type(output).__name__}"
)

def analyze_model(model: nn.Module, input_shape: tuple) -> ModelInfo:
    total_params, trainable_params = analyze_parameters(model)
    parameter_memory, buffer_memory = analyze_memory(model)
    layers = analyze_layers(model)
    devices, dtypes = analyze_device_dtype(model)
    output_shapes = analyze_input_output(model, input_shape)

    return ModelInfo(
        total_params=total_params,
        trainable_params=trainable_params,
        parameter_memory=parameter_memory,
        buffer_memory=buffer_memory,
        layers=layers,
        devices=devices,
        dtypes=dtypes,
        output_shapes=output_shapes
    )