import onnxruntime as ort


class ONNXRuntime:
    """Detects and provides information about the ONNX Runtime environment."""

    def detect(self) -> dict:
        """Detects the ONNX Runtime environment.

        
        Returns:
            dict: A dictionary containing information about the ONNX Runtime.
        """
        version = ort.__version__
        detected_providers = ort.get_available_providers()
        
        return {
            "available": True,
            "onnxruntime_version": version,
            "available_providers": detected_providers,
            "cpu_available": "CPUExecutionProvider" in detected_providers,
            "cuda_available": "CUDAExecutionProvider" in detected_providers,
        }
