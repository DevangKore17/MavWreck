import pytest
import torch
import torch.nn as nn

from autodl.models.loader import list_supported_models, load_model

def test_list_supported_models():
    # Arrange
    expected_models = ["mobilenetv2", "resnet18", "resnet50"]

    # Act
    result = list_supported_models()

    # Assert
    assert isinstance(result, list)
    assert result == expected_models

def test_load_model():
    # Arrange
    model_name = "resnet18"

    # Act
    result = load_model(model_name, pretrainedWeights=False)

    # Assert
    assert isinstance(result, nn.Module)

def test_model_is_in_eval_mode():
    # Arrange
    model_name = "resnet18"
    pretrainedWeights = False
    device = torch.device("cpu")

    # Act
    model = load_model(model_name, pretrainedWeights=pretrainedWeights, device=device)

    # Assert
    assert not model.training

def test_model_is_on_cpu():
    # Arrange
    model_name = "resnet18"
    pretrainedWeights = False
    device = torch.device("cpu")

    # Act
    model = load_model(model_name, pretrainedWeights=pretrainedWeights, device=device)

    # Assert
    assert all(param.device.type == "cpu" for param in model.parameters())