import pytest
import torch
import torch.nn as nn

from autodl.analyzer.analyzer import analyze_parameters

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