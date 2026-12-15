import platform
import psutil 
import torch

from autodl.hardware.hardware_info import HardwareInfo

def get_cpu_info()->dict:
    
    cpu_info={}
    
    cpu_info['cpu_name']=platform.processor()
    cpu_info['architecture']=platform.machine()
    cpu_info['physical_cores']=psutil.cpu_count(logical=False)
    cpu_info['logical_cores']=psutil.cpu_count(logical=True)
    
    if (cpu_info['physical_cores'] is None) or (cpu_info['logical_cores'] is None):
        raise RuntimeError("Unable to determine CPU core count.")
    
    return cpu_info

def get_ram_info()->dict:
    ram_info={}
    
    virtual_memory=psutil.virtual_memory()
    ram_info['total_ram']=virtual_memory.total
    ram_info['available_ram']=virtual_memory.available
    
    return ram_info

def get_gpu_info()->dict:
    gpu_info={}
    
    if torch.cuda.is_available():
        gpu_info['gpu_available']=True
        gpu_info['gpu_name']=torch.cuda.get_device_name(0)
        gpu_info['gpu_memory']=torch.cuda.get_device_properties(0).total_memory
    else:
        gpu_info['gpu_available']=False
        gpu_info['gpu_name']=None
        gpu_info['gpu_memory']=None
    
    return gpu_info

def detect_hardware()->HardwareInfo:
    cpu_info=get_cpu_info()
    ram_info=get_ram_info()
    gpu_info=get_gpu_info()
    
    hardware_info=HardwareInfo(
        cpu_name=cpu_info['cpu_name'],
        architecture=cpu_info['architecture'],
        physical_cores=cpu_info['physical_cores'],
        logical_cores=cpu_info['logical_cores'],
        total_ram=ram_info['total_ram'],
        available_ram=ram_info['available_ram'],
        gpu_available=gpu_info['gpu_available'],
        gpu_name=gpu_info['gpu_name'],
        gpu_memory=gpu_info['gpu_memory']
    )
    
    return hardware_info