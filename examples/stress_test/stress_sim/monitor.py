"""CPU / GPU / memory sampling for 3D DOTS conversion benchmarks.

The point of this module is honesty: a conversion benchmark that only reports
wall-clock time hides the two things that actually decide whether a heavy
``max`` run is usable -- how much of the CPU is busy while Python builds the
frames, and how much VRAM and GPU utilization the resulting WebGL page needs.

Design constraints:

* no hard dependency beyond the standard library (``psutil`` is used when it is
  installed, and the module degrades to ``/proc``-free approximations without
  it);
* GPU samples come from ``nvidia-smi`` when an NVIDIA driver is present, so no
  ``pynvml``/CUDA Python bindings are required;
* sampling happens on a background thread, so the measured interval is not
  skewed by the work being measured.

Typical use::

    with ResourceMonitor(poll=0.25) as monitor:
        model = build_model(...)
        model.export("preview.html")
    report = monitor.report()
    print(report.as_dict())
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any

try:  # psutil is optional; the stress harness installs it via [test]
    import psutil
except Exception:  # pragma: no cover - optional dependency
    psutil = None  # type: ignore[assignment]


NVIDIA_SMI = shutil.which("nvidia-smi")
_GPU_QUERY = (
    "name,utilization.gpu,memory.used,memory.total,temperature.gpu,"
    "power.draw,clocks.sm"
)


@dataclass(frozen=True, slots=True)
class GpuSample:
    """One point-in-time GPU reading from ``nvidia-smi``."""

    name: str
    utilization_pct: float
    memory_used_mib: float
    memory_total_mib: float
    temperature_c: float | None = None
    power_w: float | None = None
    clock_mhz: float | None = None

    @property
    def memory_pct(self) -> float:
        if self.memory_total_mib <= 0:
            return 0.0
        return 100.0 * self.memory_used_mib / self.memory_total_mib

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "utilization_pct": round(self.utilization_pct, 1),
            "memory_used_mib": round(self.memory_used_mib, 1),
            "memory_total_mib": round(self.memory_total_mib, 1),
            "memory_pct": round(self.memory_pct, 1),
            "temperature_c": self.temperature_c,
            "power_w": self.power_w,
            "clock_mhz": self.clock_mhz,
        }


def _to_float(value: str) -> float | None:
    try:
        return float(value.strip())
    except (TypeError, ValueError):
        return None


def query_gpu() -> GpuSample | None:
    """Return the first NVIDIA GPU's current state, or ``None`` if unavailable."""

    if not NVIDIA_SMI:
        return None
    try:
        completed = subprocess.run(
            [NVIDIA_SMI, f"--query-gpu={_GPU_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0 or not completed.stdout.strip():
        return None
    row = completed.stdout.strip().splitlines()[0]
    fields = [part.strip() for part in row.split(",")]
    if len(fields) < 4:
        return None
    utilization = _to_float(fields[1])
    used = _to_float(fields[2])
    total = _to_float(fields[3])
    if utilization is None or used is None or total is None:
        return None
    return GpuSample(
        name=fields[0],
        utilization_pct=utilization,
        memory_used_mib=used,
        memory_total_mib=total,
        temperature_c=_to_float(fields[4]) if len(fields) > 4 else None,
        power_w=_to_float(fields[5]) if len(fields) > 5 else None,
        clock_mhz=_to_float(fields[6]) if len(fields) > 6 else None,
    )


def gpu_inventory() -> list[dict[str, Any]]:
    """Describe the installed GPUs (name + total VRAM) for benchmark headers."""

    if not NVIDIA_SMI:
        return []
    try:
        completed = subprocess.run(
            [
                NVIDIA_SMI,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if completed.returncode != 0:
        return []
    out: list[dict[str, Any]] = []
    for line in completed.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        out.append(
            {
                "name": parts[0],
                "memory_total_mib": _to_float(parts[1]),
                "driver": parts[2] if len(parts) > 2 else None,
            }
        )
    return out


def cpu_inventory() -> dict[str, Any]:
    """Describe the CPU and installed RAM for benchmark headers."""

    info: dict[str, Any] = {
        "logical_cpus": None,
        "physical_cpus": None,
        "ram_total_gib": None,
    }
    if psutil is not None:
        info["logical_cpus"] = psutil.cpu_count(logical=True)
        info["physical_cpus"] = psutil.cpu_count(logical=False)
        try:
            info["ram_total_gib"] = round(
                psutil.virtual_memory().total / (1024**3), 1
            )
        except Exception:  # pragma: no cover - defensive
            pass
    else:  # pragma: no cover - psutil is present in the test environment
        import os

        info["logical_cpus"] = os.cpu_count()
    return info


@dataclass(slots=True)
class ResourceReport:
    """Aggregated CPU/GPU/memory usage for one measured operation."""

    label: str
    wall_seconds: float
    cpu_percent_avg: float
    cpu_percent_peak: float
    process_cpu_percent_avg: float
    rss_mib_peak: float
    rss_mib_start: float
    gpu_util_avg: float | None
    gpu_util_peak: float | None
    gpu_memory_mib_peak: float | None
    gpu_memory_total_mib: float | None
    gpu_name: str | None
    samples: int
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def rss_mib_delta(self) -> float:
        return self.rss_mib_peak - self.rss_mib_start

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "wall_seconds": round(self.wall_seconds, 3),
            "cpu_percent_avg": round(self.cpu_percent_avg, 1),
            "cpu_percent_peak": round(self.cpu_percent_peak, 1),
            "process_cpu_percent_avg": round(self.process_cpu_percent_avg, 1),
            "rss_mib_start": round(self.rss_mib_start, 1),
            "rss_mib_peak": round(self.rss_mib_peak, 1),
            "rss_mib_delta": round(self.rss_mib_delta, 1),
            "gpu_name": self.gpu_name,
            "gpu_util_avg": None if self.gpu_util_avg is None else round(self.gpu_util_avg, 1),
            "gpu_util_peak": None if self.gpu_util_peak is None else round(self.gpu_util_peak, 1),
            "gpu_memory_mib_peak": (
                None
                if self.gpu_memory_mib_peak is None
                else round(self.gpu_memory_mib_peak, 1)
            ),
            "gpu_memory_total_mib": self.gpu_memory_total_mib,
            "samples": self.samples,
            "extra": dict(self.extra),
        }


class ResourceMonitor:
    """Background CPU/GPU sampler usable as a context manager."""

    def __init__(self, poll: float = 0.25, *, gpu: bool = True) -> None:
        self.poll = max(0.05, float(poll))
        self.sample_gpu = bool(gpu) and NVIDIA_SMI is not None
        self._label = "operation"
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._cpu: list[float] = []
        self._proc_cpu: list[float] = []
        self._rss: list[float] = []
        self._gpu_util: list[float] = []
        self._gpu_mem: list[float] = []
        self._gpu_name: str | None = None
        self._gpu_total: float | None = None
        self._started = 0.0
        self._finished = 0.0
        self._rss_start = 0.0
        self._process = None
        if psutil is not None:
            try:
                self._process = psutil.Process()
                self._process.cpu_percent(None)
            except Exception:  # pragma: no cover - defensive
                self._process = None

    # -- sampling ----------------------------------------------------
    def _sample_once(self) -> None:
        if psutil is not None:
            try:
                self._cpu.append(float(psutil.cpu_percent(None)))
                rss = self._process.memory_info().rss if self._process else 0
                self._rss.append(rss / (1024**2))
                if self._process is not None:
                    self._proc_cpu.append(float(self._process.cpu_percent(None)))
            except Exception:  # pragma: no cover - defensive
                pass
        if self.sample_gpu:
            sample = query_gpu()
            if sample is not None:
                self._gpu_util.append(sample.utilization_pct)
                self._gpu_mem.append(sample.memory_used_mib)
                self._gpu_name = sample.name
                self._gpu_total = sample.memory_total_mib

    def _run(self) -> None:
        # Prime psutil so the first delta is meaningful.
        if psutil is not None:
            try:
                psutil.cpu_percent(None)
            except Exception:  # pragma: no cover
                pass
        self._sample_once()
        while not self._stop.wait(self.poll):
            self._sample_once()

    # -- context manager ---------------------------------------------
    def start(self, label: str = "operation") -> ResourceMonitor:
        if self._thread is not None:
            raise RuntimeError("monitor already running")
        with self._lock:
            self._label = label
            self._cpu.clear()
            self._proc_cpu.clear()
            self._rss.clear()
            self._gpu_util.clear()
            self._gpu_mem.clear()
        if self._process is not None:
            try:
                self._rss_start = self._process.memory_info().rss / (1024**2)
            except Exception:  # pragma: no cover
                self._rss_start = 0.0
        self._stop.clear()
        self._started = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self, **extra: Any) -> ResourceReport:
        if self._thread is None:
            raise RuntimeError("monitor is not running")
        self._finished = time.perf_counter()
        self._stop.set()
        self._thread.join(timeout=5.0)
        self._thread = None
        if self._process is not None and not self._rss_start:
            try:
                self._rss_start = self._rss[0]
            except IndexError:  # pragma: no cover
                self._rss_start = 0.0
        samples = max(len(self._cpu), len(self._gpu_util), 1)

        def _avg(values: list[float]) -> float:
            return sum(values) / len(values) if values else 0.0

        def _peak(values: list[float]) -> float:
            return max(values) if values else 0.0

        return ResourceReport(
            label=self._label,
            wall_seconds=self._finished - self._started,
            cpu_percent_avg=_avg(self._cpu),
            cpu_percent_peak=_peak(self._cpu),
            process_cpu_percent_avg=_avg(self._proc_cpu),
            rss_mib_peak=_peak(self._rss),
            rss_mib_start=self._rss_start,
            gpu_util_avg=_avg(self._gpu_util) if self._gpu_util else None,
            gpu_util_peak=_peak(self._gpu_util) if self._gpu_util else None,
            gpu_memory_mib_peak=_peak(self._gpu_mem) if self._gpu_mem else None,
            gpu_memory_total_mib=self._gpu_total,
            gpu_name=self._gpu_name,
            samples=samples,
            extra=dict(extra),
        )

    def __enter__(self) -> ResourceMonitor:
        if self._thread is None:
            self.start(self._label)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._thread is not None:
            self.stop()


def hardware_header() -> dict[str, Any]:
    """One dict describing the machine, for benchmark JSON headers."""

    return {
        "cpu": cpu_inventory(),
        "gpu": gpu_inventory(),
        "nvidia_smi": NVIDIA_SMI,
        "psutil": None if psutil is None else getattr(psutil, "__version__", "?"),
    }


def format_report(report: ResourceReport) -> str:
    """One human-readable line for a resource report."""

    gpu = "n/a"
    if report.gpu_util_avg is not None:
        gpu = (
            f"{report.gpu_util_avg:.0f}% util"
            f" / {report.gpu_memory_mib_peak or 0:.0f}MiB"
        )
    return (
        f"{report.label:<28} {report.wall_seconds:6.2f}s  "
        f"cpu {report.cpu_percent_avg:5.1f}% avg {report.cpu_percent_peak:5.1f}% pk  "
        f"rss {report.rss_mib_peak:7.0f}MiB ({report.rss_mib_delta:+.0f})  "
        f"gpu {gpu}"
    )
