"""Process-level CPU and RAM cost measurement for enrollment and recognition."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import threading
import time
import tracemalloc

import psutil


_TRACE_LOCK = threading.Lock()


@dataclass(slots=True)
class ResourceCost:
    """CPU and RAM usage summary for a single operation."""

    wall_seconds: float
    cpu_time_seconds: float
    cpu_user_seconds: float
    cpu_system_seconds: float
    cpu_percent_single_core: float
    cpu_percent_total_capacity: float
    logical_cores: int
    baseline_ram_mb: float
    peak_ram_mb: float
    end_ram_mb: float
    ram_delta_mb: float
    python_heap_peak_mb: float

    def to_dict(self) -> dict[str, float | int]:
        """Return JSON-serializable dictionary with rounded metrics."""
        raw = asdict(self)
        return {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in raw.items()
        }

    def format_summary(self, label: str = "Resource Cost") -> str:
        """Format a concise human-readable summary line."""
        return (
            f"{label}: wall={self.wall_seconds:.2f}s | "
            f"cpu_time={self.cpu_time_seconds:.3f}s "
            f"(avg={self.cpu_percent_single_core:.1f}% 1-core, "
            f"{self.cpu_percent_total_capacity:.1f}% of {self.logical_cores} cores) | "
            f"ram_base={self.baseline_ram_mb:.1f} MB, "
            f"ram_peak={self.peak_ram_mb:.1f} MB "
            f"(+{self.ram_delta_mb:.2f} MB), "
            f"py_heap_peak={self.python_heap_peak_mb:.2f} MB"
        )


class ResourceMonitor:
    """Context manager measuring process CPU time, wall time, and peak RSS RAM."""

    def __init__(self, sample_interval_sec: float = 0.05) -> None:
        self._process = psutil.Process(os.getpid())
        self._logical_cores = psutil.cpu_count(logical=True) or 1
        self._sample_interval = max(0.01, float(sample_interval_sec))
        self._stop_event = threading.Event()
        self._sampler_thread: threading.Thread | None = None

        self._t0 = 0.0
        self._cpu0_user = 0.0
        self._cpu0_sys = 0.0
        self._baseline_ram_mb = 0.0
        self._peak_ram_mb = 0.0
        self._started_tracemalloc = False
        self.result: ResourceCost | None = None

    def _current_rss_mb(self) -> float:
        return float(self._process.memory_info().rss) / (1024.0 * 1024.0)

    def sample(self) -> None:
        """Manually sample current RSS memory to update peak RAM."""
        rss = self._current_rss_mb()
        if rss > self._peak_ram_mb:
            self._peak_ram_mb = rss

    def _sample_loop(self) -> None:
        while not self._stop_event.wait(self._sample_interval):
            self.sample()

    def __enter__(self) -> ResourceMonitor:
        self._baseline_ram_mb = self._current_rss_mb()
        self._peak_ram_mb = self._baseline_ram_mb

        cpu_times = self._process.cpu_times()
        self._cpu0_user = float(cpu_times.user)
        self._cpu0_sys = float(cpu_times.system)
        self._t0 = time.perf_counter()

        with _TRACE_LOCK:
            if not tracemalloc.is_tracing():
                tracemalloc.start()
                self._started_tracemalloc = True
            else:
                tracemalloc.reset_peak()

        self._stop_event.clear()
        self._sampler_thread = threading.Thread(
            target=self._sample_loop, daemon=True
        )
        self._sampler_thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop_event.set()
        if self._sampler_thread is not None:
            self._sampler_thread.join(timeout=1.0)

        self.sample()
        end_ram_mb = self._current_rss_mb()
        wall_seconds = max(1e-6, time.perf_counter() - self._t0)

        cpu_times = self._process.cpu_times()
        user_delta = max(0.0, float(cpu_times.user) - self._cpu0_user)
        sys_delta = max(0.0, float(cpu_times.system) - self._cpu0_sys)
        cpu_total = user_delta + sys_delta

        cpu_single = (cpu_total / wall_seconds) * 100.0
        cpu_capacity = cpu_single / float(self._logical_cores)

        with _TRACE_LOCK:
            _, heap_peak_bytes = tracemalloc.get_traced_memory()
            if self._started_tracemalloc:
                tracemalloc.stop()
                self._started_tracemalloc = False

        self.result = ResourceCost(
            wall_seconds=wall_seconds,
            cpu_time_seconds=cpu_total,
            cpu_user_seconds=user_delta,
            cpu_system_seconds=sys_delta,
            cpu_percent_single_core=cpu_single,
            cpu_percent_total_capacity=cpu_capacity,
            logical_cores=self._logical_cores,
            baseline_ram_mb=self._baseline_ram_mb,
            peak_ram_mb=self._peak_ram_mb,
            end_ram_mb=end_ram_mb,
            ram_delta_mb=max(0.0, self._peak_ram_mb - self._baseline_ram_mb),
            python_heap_peak_mb=float(heap_peak_bytes) / (1024.0 * 1024.0),
        )


def combine_resource_costs(*costs: ResourceCost) -> ResourceCost:
    """Combine sequential ResourceCost phases into a single end-to-end summary."""
    valid = [c for c in costs if c is not None]
    if not valid:
        raise ValueError("At least one ResourceCost is required.")
    if len(valid) == 1:
        return valid[0]

    wall = max(1e-6, sum(c.wall_seconds for c in valid))
    user_s = sum(c.cpu_user_seconds for c in valid)
    sys_s = sum(c.cpu_system_seconds for c in valid)
    cpu_total = user_s + sys_s
    cores = valid[0].logical_cores
    cpu_single = (cpu_total / wall) * 100.0
    cpu_cap = cpu_single / float(cores)
    base_ram = valid[0].baseline_ram_mb
    peak_ram = max(c.peak_ram_mb for c in valid)
    return ResourceCost(
        wall_seconds=wall,
        cpu_time_seconds=cpu_total,
        cpu_user_seconds=user_s,
        cpu_system_seconds=sys_s,
        cpu_percent_single_core=cpu_single,
        cpu_percent_total_capacity=cpu_cap,
        logical_cores=cores,
        baseline_ram_mb=base_ram,
        peak_ram_mb=peak_ram,
        end_ram_mb=valid[-1].end_ram_mb,
        ram_delta_mb=max(0.0, peak_ram - base_ram),
        python_heap_peak_mb=max(c.python_heap_peak_mb for c in valid),
    )
