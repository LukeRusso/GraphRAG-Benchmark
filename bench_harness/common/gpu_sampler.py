"""Per-job GPU sampling via nvidia-smi loop mode."""

import shutil
import subprocess
from pathlib import Path


def start_sampler(csv_path, interval_ms=1000):
    """Start an nvidia-smi sampler writing CSV to csv_path.

    Return a (proc, file_handle) tuple to pass to stop_sampler, or None
    when nvidia-smi is unavailable.
    """
    if shutil.which("nvidia-smi") is None:
        return None
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w")
    try:
        proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu",
                "--format=csv,noheader",
                "--loop-ms=" + str(interval_ms),
            ],
            stdout=handle,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        handle.close()
        return None
    return (proc, handle)


def stop_sampler(handle):
    """Stop a sampler returned by start_sampler. No-op when handle is None."""
    if handle is None:
        return
    proc, file_handle = handle
    try:
        try:
            proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    finally:
        file_handle.close()
