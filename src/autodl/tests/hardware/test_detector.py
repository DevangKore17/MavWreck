import pytest
from autodl.hardware.detector import detect_hardware,get_cpu_info,get_gpu_info,get_ram_info
from dataclasses import FrozenInstanceError
from autodl.hardware.hardware_info import HardwareInfo





def test_get_cpu_info():
    expected={'cpu_name','architecture','physical_cores','logical_cores'} 

    result=get_cpu_info()
    

    assert isinstance(result,dict)
    assert expected==set(result.keys())
    assert isinstance(result['cpu_name'],str)
    assert isinstance(result['architecture'],str)
    assert isinstance(result['physical_cores'],int)
    assert isinstance(result['logical_cores'],int)
    assert len(result["architecture"]) > 0
    assert result["physical_cores"] >= 1
    assert result["logical_cores"] >= result["physical_cores"]

def test_get_ram_info():
    expected={'total_ram','available_ram'}

    result=get_ram_info()

    assert isinstance(result,dict)
    assert expected==set(result.keys())
    assert isinstance(result['total_ram'],int)
    assert isinstance(result['available_ram'],int)
    assert result["total_ram"] > 0
    assert 0 < result["available_ram"] <= result["total_ram"]

def test_get_gpu_info():

    expected={'gpu_available','gpu_name','gpu_memory'}

    result=get_gpu_info()

    assert isinstance(result,dict)
    assert expected==set(result.keys())
    assert isinstance(result["gpu_available"], bool)
    if result["gpu_available"]:
        assert isinstance(result["gpu_name"], str) and len(result["gpu_name"]) > 0
        assert isinstance(result["gpu_memory"], int) and result["gpu_memory"] > 0
    else:
        assert result["gpu_name"] is None
        assert result["gpu_memory"] is None

def test_detect_hardware():
    # Arrange: collect individual baseline dicts
    cpu = get_cpu_info()
    ram = get_ram_info()
    gpu = get_gpu_info()

     # Act
    info = detect_hardware()

     # Assert: returned type and wired fields
    assert isinstance(info, HardwareInfo)
    assert info.cpu_name == cpu["cpu_name"]
    assert info.architecture == cpu["architecture"]
    assert info.physical_cores == cpu["physical_cores"]
    assert info.logical_cores == cpu["logical_cores"]
    assert info.total_ram == ram["total_ram"]
    assert 0 < info.available_ram <= info.total_ram
    assert info.gpu_available == gpu["gpu_available"]
    assert info.gpu_name == gpu["gpu_name"]
    assert info.gpu_memory == gpu["gpu_memory"]

     # Assert: HardwareInfo is immutable (frozen=True)
    with pytest.raises(FrozenInstanceError):
        info.logical_cores = 999

