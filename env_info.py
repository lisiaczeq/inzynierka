from __future__ import annotations

import ctypes
from datetime import datetime
import importlib.metadata as importlib_metadata
import os
import platform
import sys

import torch


OUTPUT_FILE = 'env_info.txt'

PACKAGES = [
    'torch',
    'torchvision',
    'facenet-pytorch',
    'opencv-python',
    'Pillow',
    'scikit-learn',
    'matplotlib',
    'numpy',
]


def get_package_version(pkg_name: str) -> str:
    try:
        return importlib_metadata.version(pkg_name)
    except importlib_metadata.PackageNotFoundError:
        return 'niezainstalowany'


def get_cpu_name() -> str:
    system = platform.system()
    if system == 'Windows':
        try:
            import winreg

            key_path = r'HARDWARE\DESCRIPTION\System\CentralProcessor\0'
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                name, _ = winreg.QueryValueEx(key, 'ProcessorNameString')
                if name:
                    return str(name).strip()
        except OSError:
            pass
    elif system == 'Linux':
        try:
            with open('/proc/cpuinfo', 'r', encoding='utf-8') as f:
                for line in f:
                    if line.startswith('model name'):
                        return line.split(':', 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or 'nieznany'


def get_cpu_cores() -> tuple[int | None, int | None]:
    logical_cores = os.cpu_count()
    physical_cores: int | None = None

    try:
        import psutil  # type: ignore

        physical_cores = psutil.cpu_count(logical=False)
        logical_cores = psutil.cpu_count(logical=True) or logical_cores
        return physical_cores, logical_cores
    except ImportError:
        pass

    system = platform.system()
    if system == 'Windows':
        try:
            kernel32 = ctypes.windll.kernel32
            buf_len = ctypes.c_uint32(0)
            # RelationshipProcessorCore = 0
            kernel32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(buf_len))
            if buf_len.value > 0:
                buf = ctypes.create_string_buffer(buf_len.value)
                ok = kernel32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(buf_len))
                if ok:
                    offset = 0
                    cores = 0
                    while offset < buf_len.value:
                        size = ctypes.c_uint32.from_buffer_copy(buf.raw[offset + 4:offset + 8]).value
                        if size == 0:
                            break
                        cores += 1
                        offset += size
                    physical_cores = cores
        except (AttributeError, OSError):
            pass
    elif system == 'Linux':
        try:
            core_pairs: set[tuple[str, str]] = set()
            phys_id = '0'
            core_id = None
            with open('/proc/cpuinfo', 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        if core_id is not None:
                            core_pairs.add((phys_id, core_id))
                        phys_id = '0'
                        core_id = None
                    elif line.startswith('physical id'):
                        phys_id = line.split(':', 1)[1].strip()
                    elif line.startswith('core id'):
                        core_id = line.split(':', 1)[1].strip()
            if core_pairs:
                physical_cores = len(core_pairs)
        except OSError:
            pass

    return physical_cores, logical_cores


def get_ram_bytes() -> int | None:
    try:
        import psutil  # type: ignore

        return int(psutil.virtual_memory().total)
    except ImportError:
        pass

    system = platform.system()
    if system == 'Windows':
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys)
        except (AttributeError, OSError):
            pass
    elif system == 'Linux':
        try:
            with open('/proc/meminfo', 'r', encoding='utf-8') as f:
                for line in f:
                    if line.startswith('MemTotal:'):
                        kb = int(line.split()[1])
                        return kb * 1024
        except (OSError, ValueError, IndexError):
            pass

    return None


def collect_env_report() -> str:
    lines: list[str] = []
    lines.append('=' * 68)
    lines.append('INFORMACJE O ŚRODOWISKU URUCHOMIENIOWYM I SPRZĘCIE')
    lines.append('=' * 68)
    lines.append(f"Data odczytu:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f'System operacyjny:  {platform.platform()} ({platform.machine()})')
    lines.append(f'Wersja Pythona:     {platform.python_version()} ({sys.version.splitlines()[0]})')
    lines.append('')
    lines.append('--- Wersje bibliotek ---')
    for pkg in PACKAGES:
        lines.append(f'{pkg:<18}: {get_package_version(pkg)}')

    lines.append('')
    lines.append('--- Środowisko GPU / CUDA / cuDNN ---')
    cuda_available = torch.cuda.is_available()
    lines.append(f'CUDA dostępne:      {cuda_available}')
    lines.append(f'Wersja CUDA (torch):{torch.version.cuda or "brak"}')
    cudnn_avail = torch.backends.cudnn.is_available()
    cudnn_ver = torch.backends.cudnn.version() if cudnn_avail else None
    lines.append(f'cuDNN dostępne:     {cudnn_avail}')
    lines.append(f'Wersja cuDNN:       {cudnn_ver if cudnn_ver is not None else "brak"}')

    if cuda_available:
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            vram_gib = props.total_memory / (1024 ** 3)
            vram_mib = props.total_memory / (1024 ** 2)
            lines.append(f'GPU [{idx}] nazwa:      {props.name}')
            lines.append(
                f'GPU [{idx}] VRAM:       {vram_gib:.2f} GiB ({vram_mib:.0f} MiB) | '
                f'Compute Capability: {props.major}.{props.minor}'
            )
    else:
        lines.append('GPU:                brak (urządzenie niedostępne)')

    lines.append('')
    lines.append('--- Procesor i pamięć RAM ---')
    phys_cores, logical_cores = get_cpu_cores()
    lines.append(f'Procesor (CPU):     {get_cpu_name()}')
    lines.append(f'Rdzenie fizyczne:   {phys_cores if phys_cores is not None else "nieznane"}')
    lines.append(f'Wątki logiczne:     {logical_cores if logical_cores is not None else "nieznane"}')

    ram_bytes = get_ram_bytes()
    if ram_bytes is not None:
        ram_gib = ram_bytes / (1024 ** 3)
        ram_gb = ram_bytes / (1000 ** 3)
        lines.append(
            f'Pamięć RAM (OS):    {ram_gib:.2f} GiB ({ram_gb:.2f} GB) '
            '[widoczna dla systemu; iGPU może rezerwować część pamięci fizycznej]'
        )
    else:
        lines.append('Pamięć RAM (OS):    nieznana')

    lines.append('=' * 68)
    return '\n'.join(lines) + '\n'


def main() -> None:
    report = collect_env_report()
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write(report)
    print(report, end='')
    print(f'[OK] Zapisano dane środowiskowe do: {OUTPUT_FILE}')


if __name__ == '__main__':
    main()
