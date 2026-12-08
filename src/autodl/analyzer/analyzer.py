import torch.nn as nn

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
