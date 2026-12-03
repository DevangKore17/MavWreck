from collections.abc import Callable
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import WeightsEnum
from dataclasses import dataclass

@dataclass(frozen=True)
class ModuleSpec: 
        builder:Callable[...,nn.Module]
        default_weights:WeightsEnum
        


_Model_Regestry:dict[str,ModuleSpec]={
    "resnet18":ModuleSpec(models.resnet18 ,models.ResNet18_Weights.DEFAULT),
    "resnet50":ModuleSpec(models.resnet50 ,models.ResNet50_Weights.DEFAULT),
    "mobilenetv2":ModuleSpec(models.mobilenet_v2, models.MobileNet_V2_Weights.DEFAULT)
}

def list_supported_models() -> list[str]:
        """Return sorted names of supported pretrained models."""
        return sorted(_Model_Regestry.keys())



def load_model(modelName:str,pretrainedWeights:bool=True,device:str='cpu')->nn.Module:
        target_device=torch.device(device)
        key=modelName.strip().lower()

        if(key not in _Model_Regestry):
                raise ValueError(f"This particular model is not supported. \n Supported Models:{list_supported_models()} ")

        if(target_device.type=='cuda' and not torch.cuda.is_available()):
                raise RuntimeError('Cuda is not supported by your device.\n Try another device ')


        spec=_Model_Regestry[key]
        builder_fn=spec.builder
        defaultWeights=spec.default_weights

        defaultWeights=defaultWeights if pretrainedWeights else None

        model=builder_fn(weights=defaultWeights)


        model=model.to(target_device)
        model.eval()        
        return model

