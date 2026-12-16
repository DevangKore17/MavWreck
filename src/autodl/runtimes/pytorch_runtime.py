import torch

class PyTorchRuntime:
    """Detects and provides information about the PyTorch runtime environment."""

    def detect(self) -> dict:
        """Detects the PyTorch runtime environment.

        Returns:
            dict: A dictionary containing information about the PyTorch runtime.
        """
        cuda_available = torch.cuda.is_available()
        device=torch.cuda.current_device() if cuda_available else None
        device_count = torch.cuda.device_count() if cuda_available else 0
            
        return {
            "torch_version": torch.__version__,
            "cuda_available": cuda_available,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "device_count": device_count,
            "device_info": {
                i: {
                    "name": torch.cuda.get_device_name(i),
                    "total_memory": torch.cuda.get_device_properties(i).total_memory    
                } for i in range(device_count)
            },
            "current_device": device,
            "device_name": torch.cuda.get_device_name(device) if cuda_available else None,
        }