import subprocess
import sys
from typing import Optional

_PS = "(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples.CookedValue"


def query_gpu_mem_mib() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=3,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        pass
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", _PS], text=True, timeout=10,
        )
        return int(max(float(x) for x in out.split()) // (1024 * 1024))
    except Exception:
        return None
