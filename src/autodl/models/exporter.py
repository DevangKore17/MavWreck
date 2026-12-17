import torch
import torch.onnx
import onnx

class ONNXExporter:
    def export(self, model, input_shape, output_path,opset_version=17):
        

        # Create a dummy input tensor with the specified shape
        
        if model is None:
            raise ValueError("Model is not defined.")
        original_mode = model.training  # Store the original training mode
        try:
            model.eval()  # Set the model to evaluation mode
            device = next(model.parameters()).device  # Ensure the model is on the correct device
            dummy_input = torch.randn(*input_shape).to(device)
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
            dynamo=False
            torch.onnx.export(model, dummy_input, output_path, opset_version=opset_version, dynamic_axes=dynamic_axes, input_names=['input'], output_names=['output'],dynamo=dynamo)
            exported_model = onnx.load(output_path)
            onnx.checker.check_model(exported_model)
            return output_path
        finally:
            model.train(original_mode)  # Restore the original training mode

