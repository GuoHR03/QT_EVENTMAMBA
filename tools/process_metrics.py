"""Read current Windows process resources, including native allocations."""

import ctypes
from ctypes import wintypes
import os


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class ProcessResourceSampler:
    def __init__(self):
        if os.name != "nt":
            raise RuntimeError("Process resource sampling currently requires Windows")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.argtypes = []
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        self._process = kernel.GetCurrentProcess()
        self._memory = psapi.GetProcessMemoryInfo
        self._memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCounters), wintypes.DWORD]
        self._memory.restype = wintypes.BOOL
        self._handles = kernel.GetProcessHandleCount
        self._handles.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        self._handles.restype = wintypes.BOOL

    def sample(self):
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        handles = wintypes.DWORD()
        if not self._memory(self._process, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        if not self._handles(self._process, ctypes.byref(handles)):
            raise ctypes.WinError(ctypes.get_last_error())
        return {
            "rss_bytes": counters.WorkingSetSize,
            "private_bytes": counters.PrivateUsage,
            "handle_count": handles.value,
        }
