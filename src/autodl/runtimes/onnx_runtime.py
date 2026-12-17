import onnxruntime as ort
import onnx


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

    def load_model(self, model_path: str,providers:list[str] | None=None) -> ort.InferenceSession:
        """Loads an ONNX model using ONNX Runtime.

        Args:
            model_path (str): The path to the ONNX model file.
            providers (list[str] | None): A list of execution providers to use.

        Returns:
            ort.InferenceSession: An ONNX Runtime inference session for the loaded model.
        """
        available_providers = ort.get_available_providers()
        if providers is not None:
           missing_providers = set(providers) - set(available_providers)

           if missing_providers:
                raise ValueError(
                    f"Unavailable execution providers: {missing_providers}"
             )
        return ort.InferenceSession(model_path, providers=providers)

    def run_inference(self, session: ort.InferenceSession, input_data: dict) -> dict:
        """Runs inference on the provided input data using the ONNX Runtime session.

        Args:
            session (ort.InferenceSession): The ONNX Runtime inference session.
            input_data (dict): A dictionary containing input data for the model.

        Returns:
            dict: A dictionary containing the model's output.
        """
        outputs = session.run(None, input_data)
        return {session.get_outputs()[i].name: outputs[i] for i in range(len(outputs))}
    
    def get_execution_providers(self,session: ort.InferenceSession) -> list[str]:
        """Returns the execution providers registered with the given ONNX Runtime session.
        Returns:
            list[str]: A list of available execution providers.
        """ 
        return session.get_providers()

    def get_model_metadata(self,session:ort.InferenceSession) ->dict:
        input_meta=session.get_inputs()
        output_meta=session.get_outputs()
        input=[    
            {
                "name":item.name,
                "shape":item.shape,
                "type":item.type
            }
            for item in input_meta 
        ]

        output=[    
            {
                "name":item.name,
                "shape":item.shape,
                "type":item.type
            }
            for item in output_meta 
        ]
        metadata={}
        metadata["inputs"]=input
        metadata["outputs"]=output
        return metadata 

    def validate_model(self,model_path:str) ->bool:
        model=onnx.load(model_path)
        onnx.checker.check_model(model)
        return True
         