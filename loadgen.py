"""
loadgen.py - Python wrapper for loadgen (background CPU/RAM/VRAM load) plus
benchmark helpers, so models can be benchmarked on a partially-available machine.

Usage:
    from loadgen import LoadGen, benchmark, compare, limit_process

    with LoadGen(percent=25):                 # reserves 25% CPU + RAM + VRAM
        stats = benchmark(lambda: model(x))

    compare(lambda: model(x), loads=(0, 10, 25, 50))   # table across load levels
"""
from __future__ import annotations

import os
import signal
import statistics
import subprocess
import threading
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "loadgen.cpp"
_BIN = _HERE / "loadgen"


def build(force: bool = False) -> Path:
    """Compile loadgen.cpp if the binary is missing or out of date."""
    if not _SRC.exists():
        raise FileNotFoundError(f"{_SRC} not found (keep loadgen.cpp next to loadgen.py)")
    if force or not _BIN.exists() or _SRC.stat().st_mtime > _BIN.stat().st_mtime:
        cmd = ["g++", "-O2", "-std=c++17", "-pthread", str(_SRC), "-o", str(_BIN), "-ldl"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"loadgen build failed:\n{res.stderr}")
    return _BIN


class LoadGen:
    """Context manager that runs loadgen in the background.

    percent : CPU + RAM reservation (0-90).
    vram    : VRAM reservation percent. None = same as `percent`, 0 = off.
    gpu     : GPU index for VRAM (NVIDIA only).
    """

    def __init__(self, percent: float = 2.0, vram: float | None = None,
                 gpu: int = 0, ready_timeout: float = 60.0):
        self.percent, self.vram, self.gpu = percent, vram, gpu
        self.ready_timeout = ready_timeout
        self.log: list[str] = []
        self._proc: subprocess.Popen | None = None
        self._ready = threading.Event()
        self._reader: threading.Thread | None = None

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "LoadGen":
        if self._proc is not None:
            raise RuntimeError("LoadGen already started")
        cmd = [str(build()), "-p", str(self.percent), "-g", str(self.gpu)]
        if self.vram is not None:
            cmd += ["-v", str(self.vram)]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, bufsize=1)
        self._reader = threading.Thread(target=self._drain, daemon=True)
        self._reader.start()

        deadline = time.monotonic() + self.ready_timeout
        while not self._ready.wait(0.1):
            if self._proc.poll() is not None:
                raise RuntimeError("loadgen exited early:\n" + "\n".join(self.log))
            if time.monotonic() > deadline:
                self.stop()
                raise TimeoutError("loadgen did not become ready in time")
        return self

    def stop(self) -> None:
        p = self._proc
        if p is None:
            return
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        if self._reader:
            self._reader.join(timeout=2)
        self._proc = None

    def _drain(self) -> None:
        for line in self._proc.stdout:
            line = line.rstrip("\n")
            self.log.append(line)
            if line == "READY":
                self._ready.set()

    def __enter__(self) -> "LoadGen":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- info --------------------------------------------------------------
    @property
    def vram_reserved(self) -> bool:
        return any("VRAM allocation active" in l for l in self.log)


# ---------------------------------------------------------------------------
# Optional: cap the Python process's own share of the machine
# ---------------------------------------------------------------------------
def limit_process(vram_fraction: float | None = None,
                  cpus: int | list[int] | None = None, gpu: int = 0) -> None:
    """Restrict this process. Call before loading the model.

    vram_fraction : 0-1, caps PyTorch's CUDA allocator on `gpu`.
    cpus          : number of CPUs (first N) or an explicit list of CPU ids.
    """
    if cpus is not None:
        ids = list(range(cpus)) if isinstance(cpus, int) else list(cpus)
        os.sched_setaffinity(0, ids)
    if vram_fraction is not None:
        import torch
        torch.cuda.set_per_process_memory_fraction(vram_fraction, gpu)


# ---------------------------------------------------------------------------
# Benchmark helpers
# ---------------------------------------------------------------------------
def _auto_sync():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.synchronize
    except ImportError:
        pass
    return None


def benchmark(fn, warmup: int = 3, iters: int = 20, sync=None) -> dict:
    """Time fn() and return latency stats in ms. Syncs CUDA automatically if torch is present."""
    sync = sync or _auto_sync()
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "mean_ms": statistics.fmean(times),
        "p50_ms": times[len(times) // 2],
        "p95_ms": times[min(len(times) - 1, int(len(times) * 0.95))],
        "min_ms": times[0],
        "max_ms": times[-1],
        "throughput_per_s": 1000 / statistics.fmean(times),
    }


def compare(fn, loads=(0, 10, 25, 50), vram: float | None = None,
            print_table: bool = True, **bench_kwargs) -> list[dict]:
    """Benchmark fn() at several background-load levels (0 = no load)."""
    rows = []
    for pct in loads:
        if pct == 0:
            stats = benchmark(fn, **bench_kwargs)
        else:
            with LoadGen(pct, vram=vram):
                stats = benchmark(fn, **bench_kwargs)
        rows.append({"load_pct": pct, **stats})

    base = rows[0]["mean_ms"]
    for r in rows:
        r["slowdown"] = r["mean_ms"] / base

    if print_table:
        print(f"{'load %':>7} | {'mean ms':>9} | {'p50 ms':>9} | {'p95 ms':>9} | {'slowdown':>8}")
        print("-" * 56)
        for r in rows:
            print(f"{r['load_pct']:>7} | {r['mean_ms']:>9.2f} | {r['p50_ms']:>9.2f} | "
                  f"{r['p95_ms']:>9.2f} | {r['slowdown']:>7.2f}x")
    return rows