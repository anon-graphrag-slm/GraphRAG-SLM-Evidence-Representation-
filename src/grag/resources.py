"""
Latency, memory and power readings for a stretch of work.

    with ResourceMeter() as meter:
        replies = generator.greedy(prompts)
    print(meter.reading(questions=len(prompts)))

What each number can and cannot say:

  * GPU power and device memory come from `nvidia-smi`, which reads the whole
    card. Anything else on the GPU counts too, so `other_gpu_mib` records what
    was already in use at the start: a reading with a large value there is
    shared, not this experiment's alone.
  * `gpu_net_energy_j` subtracts the card's draw measured just before the work
    starts, with the model already loaded.
  * CPU energy comes from RAPL, which is usually readable only by root. When it
    is not readable the value is None; it is never estimated.
  * Memory is the peak, process-wide. `process_rss_peak_mib` therefore includes
    the graph held in memory, not only the model.
"""

from __future__ import annotations

import math
import statistics
import subprocess
import threading
import time
from pathlib import Path

RAPL = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
IDLE_SECONDS = 3.0
INTERVAL = 0.5


def read_gpu() -> tuple[float, float] | None:
    """(watts, MiB in use) for the first card, or None without one."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True).stdout
        watts, memory = out.splitlines()[0].split(",")
        return float(watts), float(memory)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def read_rapl() -> int | None:
    """CPU package energy counter in microjoules, or None when not readable."""
    try:
        return int(RAPL.read_text())
    except (OSError, ValueError):
        return None


def read_rss() -> float | None:
    """This process's resident memory in MiB."""
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2 ** 20
    except ImportError:
        return None


def integrate(samples: list[tuple[float, float]]) -> float:
    """Joules from (seconds, watts) samples, by the trapezium rule."""
    return sum((t2 - t1) * (w1 + w2) / 2
               for (t1, w1), (t2, w2) in zip(samples, samples[1:]))


class ResourceMeter:
    """Samples the GPU and process memory on a thread while the block runs."""

    def __init__(self, idle_seconds: float = IDLE_SECONDS, interval: float = INTERVAL,
                 gpu=read_gpu, rss=read_rss, rapl=read_rapl):
        self.idle_seconds, self.interval = idle_seconds, interval
        self.gpu, self.rss, self.rapl = gpu, rss, rapl
        self.power: list[tuple[float, float]] = []
        self.memory: list[float] = []
        self.rss_peak = 0.0
        self.idle_watts = None
        self.other_mib = None
        self.seconds = 0.0
        self.cpu_joules = None
        self.torch_allocated = self.torch_reserved = None

    def _sample(self) -> None:
        reading = self.gpu()
        if reading:
            self.power.append((time.perf_counter(), reading[0]))
            self.memory.append(reading[1])
        rss = self.rss()
        if rss:
            self.rss_peak = max(self.rss_peak, rss)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def _torch(self):
        try:
            import torch

            return torch if torch.cuda.is_available() else None
        except ImportError:
            return None

    def __enter__(self) -> "ResourceMeter":
        idle = []
        end = time.perf_counter() + self.idle_seconds
        while time.perf_counter() < end:
            reading = self.gpu()
            if reading is None:
                break
            idle.append(reading)
            time.sleep(self.interval)
        if idle:
            self.idle_watts = statistics.mean(w for w, _ in idle)
            self.other_mib = idle[-1][1]
        torch = self._torch()
        if torch:
            torch.cuda.reset_peak_memory_stats()
            # What this process holds is ours; the rest of the card is not.
            self.other_mib = (None if self.other_mib is None else
                              max(0.0, self.other_mib - torch.cuda.memory_reserved() / 2 ** 20))
        self._rapl_start = self.rapl()
        self._started = time.perf_counter()
        self._sample()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()
        self.seconds = time.perf_counter() - self._started
        end = self.rapl()
        if self._rapl_start is not None and end is not None and end >= self._rapl_start:
            self.cpu_joules = (end - self._rapl_start) / 1e6
        torch = self._torch()
        if torch:
            self.torch_allocated = torch.cuda.max_memory_allocated() / 2 ** 20
            self.torch_reserved = torch.cuda.max_memory_reserved() / 2 ** 20

    def reading(self, questions: int = 0) -> dict:
        joules = integrate(self.power) if len(self.power) > 1 else None
        net = (None if joules is None or self.idle_watts is None
               else max(0.0, joules - self.idle_watts * self.seconds))

        def per(value):
            return round(value / questions, 2) if value is not None and questions else None

        def rounded(value, digits=1):
            return None if value is None else round(value, digits)

        return {
            "seconds": round(self.seconds, 2),
            "seconds_per_question": per(self.seconds),
            "gpu_idle_w": rounded(self.idle_watts),
            "gpu_mean_w": rounded(statistics.mean(w for _, w in self.power)
                                  if self.power else None),
            "gpu_peak_w": rounded(max((w for _, w in self.power), default=None)),
            "gpu_energy_j": rounded(joules),
            "gpu_net_energy_j": rounded(net),
            "gpu_joules_per_question": per(joules),
            "gpu_net_joules_per_question": per(net),
            "cpu_energy_j": rounded(self.cpu_joules),
            "gpu_device_peak_mib": rounded(max(self.memory, default=None)),
            "other_gpu_mib": rounded(self.other_mib),
            "torch_allocated_peak_mib": rounded(self.torch_allocated),
            "torch_reserved_peak_mib": rounded(self.torch_reserved),
            "process_rss_peak_mib": rounded(self.rss_peak or None),
            "samples": len(self.power),
        }


def percentiles(values: list[float]) -> dict:
    """Mean, median and 95th percentile (nearest rank) of some timings."""
    if not values:
        return {"mean": None, "p50": None, "p95": None}
    ordered = sorted(values)
    rank = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {"mean": round(statistics.mean(ordered), 4),
            "p50": round(statistics.median(ordered), 4),
            "p95": round(ordered[rank], 4)}


def latency_probe(prompts: list[str], generator, max_new_tokens: int,
                  retrieval_seconds: list[float] | None = None) -> dict:
    """
    One prompt at a time, so each question has its own time. Evaluation runs in
    batches, which gives only an average; p50 and p95 need this pass.
    """
    timings, tokens = [], 0
    for prompt in prompts:
        started = time.perf_counter()
        reply = generator.greedy([prompt], max_new_tokens=max_new_tokens)[0]
        timings.append(time.perf_counter() - started)
        tokens += generator.count_tokens(reply["text"])
    result = {"generation_s": percentiles(timings),
              "output_tokens_per_s": round(tokens / sum(timings), 1) if sum(timings) else None}
    if retrieval_seconds is not None:
        result["retrieval_s"] = percentiles(retrieval_seconds)
        result["end_to_end_s"] = percentiles(
            [r + g for r, g in zip(retrieval_seconds, timings)])
    return result


def render(readings: dict) -> str:
    """A table of `{name: reading}`, with the shared-GPU warning when it applies."""
    lines = [f"{'resources':<22}{'s/q':>7}{'mean W':>8}{'peak W':>8}{'J/q':>8}{'net J/q':>8}"
             f"{'torch MiB':>11}{'device MiB':>12}{'RSS MiB':>9}{'others MiB':>12}", "-" * 105]

    def cell(value, width, digits=1):
        return f"{'-':>{width}}" if value is None else f"{value:>{width}.{digits}f}"

    for name, r in readings.items():
        lines.append(
            f"{name:<22}{cell(r['seconds_per_question'], 7, 2)}{cell(r['gpu_mean_w'], 8)}"
            f"{cell(r['gpu_peak_w'], 8)}{cell(r['gpu_joules_per_question'], 8)}"
            f"{cell(r['gpu_net_joules_per_question'], 8)}{cell(r['torch_allocated_peak_mib'], 11, 0)}"
            f"{cell(r['gpu_device_peak_mib'], 12, 0)}{cell(r['process_rss_peak_mib'], 9, 0)}"
            f"{cell(r['other_gpu_mib'], 12, 0)}")
    lines += ["", "Power and device memory are whole-card readings; 'others' is what the card "
                  "held beyond this process at the start.",
              "CPU energy: " + ("measured, see the JSON." if read_rapl() is not None
                                else "not measured (RAPL needs root).")]
    return "\n".join(lines)
