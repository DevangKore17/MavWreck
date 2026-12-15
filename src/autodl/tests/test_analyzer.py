
import pytest
import torch
import torch.nn as nn

from autodl.models.analyzer import (
    analyze_device_dtype,
    analyze_input_output,
    analyze_layers,
    analyze_memory,
    analyze_model,
    analyze_parameters,
)
from autodl.models.model_info import ModelInfo


# Custom models for output testing

class TupleOutputModel(nn.Module):
    def forward(self, x):
        return x, x[:, :5]


class ListOutputModel(nn.Module):
    def forward(self, x):
        return [x, x[:, :5]]


class DictOutputModel(nn.Module):
    def forward(self, x):
        return {
            "scores": x,
            "features": x[:, :5]
        }


class InvalidListOutputModel(nn.Module):
    def forward(self, x):
        return [x, 123]


class InvalidTupleOutputModel(nn.Module):
    def forward(self, x):
        return (x, "invalid")


class InvalidDictOutputModel(nn.Module):
    def forward(self, x):
        return {"scores": x, "invalid": 123}


class UnsupportedOutputModel(nn.Module):
    def forward(self, x):
        return "invalid output"


class EmptyListOutputModel(nn.Module):
    def forward(self, x):
        return []


class EmptyTupleOutputModel(nn.Module):
    def forward(self, x):
        return ()


class EmptyDictOutputModel(nn.Module):
    def forward(self, x):
        return {}


# Parameter analysis

def test_analyze_parameters():
    model = nn.Linear(10, 5)

    total_params, trainable_params = analyze_parameters(model)

    assert total_params == 55
    assert trainable_params == 55


def test_analyze_parameters_with_frozen_bias():
    model = nn.Linear(10, 5)
    model.bias.requires_grad = False

    total_params, trainable_params = analyze_parameters(model)

    assert total_params == 55
    assert trainable_params == 50


# Memory analysis

def test_analyze_memory():
    model = nn.BatchNorm1d(4)

    total_params_size, total_buff_size = analyze_memory(model)

    assert total_params_size == 32
    assert total_buff_size == 40


# Layer analysis

def test_analyze_layers():
    model = nn.Sequential(
        nn.Linear(10, 5),
        nn.ReLU(),
        nn.Linear(5, 2)
    )

    expected_layer_info = {
        "0": {
            "type": "Linear",
            "num_parameters": 55,
            "num_buffers": 0
        },
        "1": {
            "type": "ReLU",
            "num_parameters": 0,
            "num_buffers": 0
        },
        "2": {
            "type": "Linear",
            "num_parameters": 12,
            "num_buffers": 0
        }
    }

    layer_info = analyze_layers(model)

    assert isinstance(layer_info, dict)
    assert len(layer_info) == 3
    assert layer_info == expected_layer_info


# Device and dtype analysis

def test_analyze_devices_dtypes():
    model = nn.Linear(10, 5)

    devices, dtypes = analyze_device_dtype(model)

    assert devices == {torch.device("cpu")}
    assert dtypes == {torch.float32}


# Input/output analysis

def test_analyze_input_output():
    model = nn.Linear(10, 5)
    model.train()

    input_shape = (1, 10)
    expected_output_shape = (1, 5)

    output_shape = analyze_input_output(model, input_shape)

    assert model.training is True
    assert output_shape == expected_output_shape


def test_analyze_input_output_preserves_eval_mode():
    model = nn.Linear(10, 5)
    model.eval()

    input_shape = (1, 10)
    expected_output_shape = (1, 5)

    output_shape = analyze_input_output(model, input_shape)

    assert model.training is False
    assert output_shape == expected_output_shape


def test_analyze_input_output_multiple_devices():
    model = nn.Sequential(
        nn.Linear(10, 5).to("cpu"),
        nn.Linear(5, 2).to("meta")
    )

    input_shape = (1, 10)

    with pytest.raises(
        ValueError,
        match="Model has parameters/buffers on multiple devices"
    ):
        analyze_input_output(model, input_shape)


# Tuple output tests

def test_analyze_input_output_tuple():
    model = TupleOutputModel()

    output_shape = analyze_input_output(model, (1, 10))

    assert output_shape == ((1, 10), (1, 5))


# List output tests

def test_analyze_input_output_list():
    model = ListOutputModel()

    output_shape = analyze_input_output(model, (1, 10))

    assert output_shape == ((1, 10), (1, 5))


# Dictionary output tests

def test_analyze_input_output_dict():
    model = DictOutputModel()

    output_shape = analyze_input_output(model, (1, 10))

    assert output_shape == {
        "scores": (1, 10),
        "features": (1, 5)
    }


# Invalid collection element tests

def test_analyze_input_output_invalid_list():
    model = InvalidListOutputModel()

    with pytest.raises(TypeError, match="non-tensor elements"):
        analyze_input_output(model, (1, 10))


def test_analyze_input_output_invalid_tuple():
    model = InvalidTupleOutputModel()

    with pytest.raises(TypeError, match="non-tensor elements"):
        analyze_input_output(model, (1, 10))


def test_analyze_input_output_invalid_dict():
    model = InvalidDictOutputModel()

    with pytest.raises(TypeError, match="non-tensor values"):
        analyze_input_output(model, (1, 10))


# Unsupported output test

def test_analyze_input_output_unsupported_type():
    model = UnsupportedOutputModel()

    with pytest.raises(TypeError, match="Unsupported model output type"):
        analyze_input_output(model, (1, 10))


# Empty collection tests

def test_analyze_input_output_empty_list():
    model = EmptyListOutputModel()

    output_shape = analyze_input_output(model, (1, 10))

    assert output_shape == ()


def test_analyze_input_output_empty_tuple():
    model = EmptyTupleOutputModel()

    output_shape = analyze_input_output(model, (1, 10))

    assert output_shape == ()


def test_analyze_input_output_empty_dict():
    model = EmptyDictOutputModel()

    output_shape = analyze_input_output(model, (1, 10))

    assert output_shape == {}

def test_analyze_model_info():
    model = nn.Linear(10, 5)
    input_shape = (1, 10)

    model_info = analyze_model(model, input_shape)

    assert isinstance(model_info, ModelInfo)
    assert model_info.total_params == 55
    assert model_info.trainable_params == 55
    assert model_info.parameter_memory == 220
    assert model_info.buffer_memory == 0
    assert isinstance(model_info.layers, dict)
    assert isinstance(model_info.devices, set)
    assert isinstance(model_info.dtypes, set)
    assert model_info.layers[""]["type"] == "Linear"
    assert model_info.layers[""]["num_parameters"] == 55
    assert model_info.output_shapes == (1, 5)
