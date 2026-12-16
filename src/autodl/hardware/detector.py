import platform
import psutil 
import torch
import cpuinfo

from autodl.hardware.hardware_info import GPUInfo, HardwareInfo

def get_cpu_info()->dict:
    
    cpu_info={}
    info=cpuinfo.get_cpu_info()
    cpu_info['cpu_name']=info.get('brand_raw', 'Unknown')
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

def get_gpu_info()->tuple[GPUInfo, ...]:
    gpus =[]
    
    if torch.cuda.is_available():
        device_count=torch.cuda.device_count()
        for device_index in range(device_count):
            device_name=torch.cuda.get_device_name(device_index)
            device_properties=torch.cuda.get_device_properties(device_index)
            total_memory=device_properties.total_memory
            
            gpu_info=GPUInfo(
                device_index=device_index,
                name=device_name,
                total_memory=total_memory
            )
            
            gpus.append(gpu_info)
       
    
    return tuple(gpus)

def get_os_info()->dict:
    os_info={}
    
    os_info['os_name']=platform.system()
    os_info['os_release']=platform.release()
    os_info['os_version']=platform.version()
    
    return os_info

def detect_hardware()->HardwareInfo:
    cpu_info=get_cpu_info()
    ram_info=get_ram_info()
    gpu_info=get_gpu_info()
    os_info=get_os_info()
    
    hardware_info=HardwareInfo(
        cpu_name=cpu_info['cpu_name'],
        architecture=cpu_info['architecture'],
        physical_cores=cpu_info['physical_cores'],
        logical_cores=cpu_info['logical_cores'],
        total_ram=ram_info['total_ram'],
        available_ram=ram_info['available_ram'],
        gpus=gpu_info,
        os_name=os_info['os_name'],
        os_release=os_info['os_release'],
        os_version=os_info['os_version']
    )
    
    return hardware_info