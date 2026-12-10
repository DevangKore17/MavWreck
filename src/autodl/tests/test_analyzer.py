import pytest
import torch
import torch.nn as nn

from autodl.analyzer.analyzer import analyze_device_dtype, analyze_input_output, analyze_layers, analyze_memory, analyze_parameters

def test_analyze_parameters():
    # Arrange
    model = nn.Linear(10, 5)
    expected_total_params = 55  # 10*5 + 5
    expected_trainable_params = 55

    # Act
    total_params, trainable_params = analyze_parameters(model)

    # Assert
    assert total_params == expected_total_params
    assert trainable_params == expected_trainable_params

def test_analyze_parameters_with_frozen_bias():
    # Arrange
    model = nn.Linear(10, 5)
    model.bias.requires_grad = False
    expected_total_params = 55  # 10*5 + 5
    expected_trainable_params = 50  # 10*5

    # Act
    total_params, trainable_params = analyze_parameters(model)

    # Assert
    assert total_params == expected_total_params
    assert trainable_params == expected_trainable_params

def test_analyze_memory():

    #arrange
    model = nn.BatchNorm1d(4)
    expected_total_params_size = 32
    expected_total_buff_size = 40

     #Act
    total_params_size, total_buff_size = analyze_memory(model)

    #assert
    assert total_params_size == expected_total_params_size
    assert total_buff_size == expected_total_buff_size

def test_analyze_layers():
    # Arrange
    model = nn.Sequential(
        nn.Linear(10, 5),
        nn.ReLU(),
        nn.Linear(5, 2)
    )
    expected_layer_info = {
        '0': {'type': 'Linear', 'num_parameters': 55, 'num_buffers': 0},
        '1': {'type': 'ReLU', 'num_parameters': 0, 'num_buffers': 0},
        '2': {'type': 'Linear', 'num_parameters': 12, 'num_buffers': 0}
    }

    # Act
    layer_info = analyze_layers(model)

    # Assert
    assert isinstance(layer_info, dict)
    assert len(layer_info) == 3
    assert layer_info == expected_layer_info

def test_analyze_devices_dtypes():
    #Arrange
    model = nn.Linear(10, 5)
    expected_devices = {torch.device("cpu")}
    expected_dtypes = {torch.float32}

    #Act
    devices, dtypes = analyze_device_dtype(model)

    #Assert
    assert devices == expected_devices
    assert dtypes == expected_dtypes

def test_analyze_input_output():
    # Arrange
    model = nn.Linear(10, 5)
    input_shape = (1, 10)
    expected_input_shape = (1, 10)
    expected_output_shape = (1, 5)

    # Act
    input_shape, output_shape = analyze_input_output(model, input_shape)

    # Assert
    assert input_shape == expected_input_shape
    assert output_shape == expected_output_shape