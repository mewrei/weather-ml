#!/usr/bin/env python3
# Copyright 2026 weather-ml contributors
# SPDX-License-Identifier: Apache-2.0
"""Run a weather-ml PowerShell script without a console window.

Usage: pythonw.exe run_hidden.py C:\\path\\to\\script.ps1

Task Scheduler starts this launcher with the venv's pythonw.exe so the
Interactive logon can keep using the mapped data share and the user profile
without flashing a console. PowerShell is created with CREATE_NO_WINDOW and
assigned to a job object before it runs. The launcher returns the script's
exit code. If Task Scheduler stops the task, closing the job kills the
PowerShell process tree.
"""
from __future__ import annotations

import os
import subprocess
import sys
import traceback

CREATE_SUSPENDED = 0x00000004
CREATE_NO_WINDOW = 0x08000000
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
STARTF_USESHOWWINDOW = 0x00000001
SW_HIDE = 0

_kernel32 = None
_ntdll = None


def log_error(message: str) -> None:
    try:
        import datetime

        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_hidden_errors.log")
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(
                datetime.datetime.now().isoformat(timespec="seconds") + " " + message + "\n"
            )
    except Exception:
        pass


def _windows_apis():
    """Load kernel32/ntdll and job-object structures. Windows only."""
    global _kernel32, _ntdll
    if _kernel32 is not None:
        return _kernel32, _ntdll

    import ctypes
    from ctypes import wintypes

    class BasicLimit(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [
            (name, ctypes.c_ulonglong)
            for name in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )
        ]

    class ExtendedLimit(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimit),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.ExitProcess.argtypes = [wintypes.UINT]
    ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    ntdll.NtResumeProcess.restype = ctypes.c_long

    kernel32._ExtendedLimit = ExtendedLimit  # type: ignore[attr-defined]
    kernel32._wintypes = wintypes  # type: ignore[attr-defined]
    kernel32._ctypes = ctypes  # type: ignore[attr-defined]
    _kernel32 = kernel32
    _ntdll = ntdll
    return kernel32, ntdll


def set_job_limits(job, flags: int) -> None:
    kernel32, _ = _windows_apis()
    ctypes = kernel32._ctypes
    info = kernel32._ExtendedLimit()
    info.BasicLimitInformation.LimitFlags = flags
    if not kernel32.SetInformationJobObject(
        job,
        JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
        ctypes.byref(info),
        ctypes.sizeof(info),
    ):
        raise ctypes.WinError(ctypes.get_last_error())


def powershell_path() -> str:
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    return os.path.join(
        system_root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"
    )


def run_script(script: str) -> int:
    kernel32, ntdll = _windows_apis()
    ctypes = kernel32._ctypes
    wintypes = kernel32._wintypes

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())

    proc = None
    try:
        set_job_limits(job, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= STARTF_USESHOWWINDOW
        startup.wShowWindow = SW_HIDE
        proc = subprocess.Popen(
            [
                powershell_path(),
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                script,
            ],
            startupinfo=startup,
            creationflags=CREATE_NO_WINDOW | CREATE_SUSPENDED,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        handle = wintypes.HANDLE(int(proc._handle))
        try:
            if not kernel32.AssignProcessToJobObject(job, handle):
                raise ctypes.WinError(ctypes.get_last_error())
            status = ntdll.NtResumeProcess(handle)
            if status != 0:
                raise OSError("Could not resume PowerShell: " + str(status))
        except Exception:
            proc.kill()
            raise
        code = proc.wait()
        # On normal completion, leave any remaining child processes as the
        # original task action did. Forced termination still closes the job
        # and kills them.
        set_job_limits(job, 0)
        return code
    finally:
        kernel32.CloseHandle(job)


def main() -> int:
    if sys.platform != "win32":
        log_error("run_hidden.py requires Windows.")
        return 2
    if len(sys.argv) != 2:
        log_error("Expected exactly one PowerShell script path.")
        return 2
    script = os.path.abspath(sys.argv[1])
    if not os.path.isfile(script):
        log_error("Script not found: " + script)
        return 2
    return run_script(script)


if __name__ == "__main__":
    try:
        result = main()
    except Exception:
        log_error(traceback.format_exc())
        result = 1
    if sys.platform == "win32":
        kernel32, _ = _windows_apis()
        kernel32.ExitProcess(result & 0xFFFFFFFF)
    sys.exit(result)
