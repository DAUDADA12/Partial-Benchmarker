"""
partial_bench.py - CPU vs GPU benchmark suite + scoring, run under controlled
background load (loadgen) to see how performance holds up on a *partial* machine.

    python partial_bench.py                       # baseline (0%) + 10/25/50% load
    python partial_bench.py --loads 0 30 60 --llm # add the LLM test
    python partial_bench.py --quick               # smaller sizes, fewer iterations
    python partial_bench.py --no-plot             # skip saving chart PNGs

Score system
  * Each test yields a raw metric (higher = better): GFLOPS, GB/s, Mpairs/s, tok/s.
  * Test score     = 1000 * raw / raw_at_0%_load   (baseline machine = 1000)
  * Category score = geometric mean of its test scores (CPU, GPU, MEMORY, AI)
  * OVERALL        = geometric mean of the category scores
  A score of 700 means the machine kept 70% of its unloaded performance.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import platform
from collections import namedtuple
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from loadgen import LoadGen, benchmark

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------
try:
    import torch
    HAS_TORCH, HAS_CUDA = True, torch.cuda.is_available()
except ImportError:
    torch, HAS_TORCH, HAS_CUDA = None, False, False

try:
    from numba import cuda as nb_cuda, float32 as nb_f32, njit
    HAS_NUMBA = True
    try:
        HAS_NUMBA_CUDA = bool(nb_cuda.is_available())
    except Exception:
        HAS_NUMBA_CUDA = False
except Exception:
    HAS_NUMBA = HAS_NUMBA_CUDA = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    plt, HAS_MPL = None, False

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
NOSYNC = lambda: None          # skip CUDA sync for pure-CPU timing
TILE = 16

# ---------------------------------------------------------------------------
# Numba kernels (naive = notebook version; tiled = corrected indexing)
# ---------------------------------------------------------------------------
if HAS_NUMBA:
    @njit
    def _mm_numba(A, B):
        out = np.zeros((A.shape[0], B.shape[1]), dtype=np.float32)
        for i in range(A.shape[0]):
            for j in range(B.shape[1]):
                for k in range(A.shape[1]):
                    out[i, j] += A[i, k] * B[k, j]
        return out

if HAS_NUMBA_CUDA:
    @nb_cuda.jit
    def _k_naive(A, B, C):
        i, j = nb_cuda.grid(2)
        if i < C.shape[0] and j < C.shape[1]:
            tmp = 0.0
            for k in range(A.shape[1]):
                tmp += A[i, k] * B[k, j]
            C[i, j] = tmp

    @nb_cuda.jit
    def _k_tiled(A, B, C):
        sA = nb_cuda.shared.array((TILE, TILE), nb_f32)
        sB = nb_cuda.shared.array((TILE, TILE), nb_f32)
        tx, ty = nb_cuda.threadIdx.x, nb_cuda.threadIdx.y
        row = nb_cuda.blockIdx.y * TILE + ty
        col = nb_cuda.blockIdx.x * TILE + tx
        tmp = nb_f32(0.0)
        for t in range((A.shape[1] + TILE - 1) // TILE):
            ka = t * TILE + tx
            kb = t * TILE + ty
            sA[ty, tx] = A[row, ka] if (row < A.shape[0] and ka < A.shape[1]) else 0.0
            sB[ty, tx] = B[kb, col] if (kb < B.shape[0] and col < B.shape[1]) else 0.0
            nb_cuda.syncthreads()
            for k in range(TILE):
                tmp += sA[ty, k] * sB[k, tx]
            nb_cuda.syncthreads()
        if row < C.shape[0] and col < C.shape[1]:
            C[row, col] = tmp


# ---------------------------------------------------------------------------
# Config / helpers
# ---------------------------------------------------------------------------
def make_cfg(a) -> argparse.Namespace:
    q = a.quick
    return argparse.Namespace(
        n_cpu=1024 if q else 2048, n_gpu=2048 if q else 4096,
        n_numba=128 if q else 256, n_kernel=512 if q else 1024,
        n_xfer=2048 if q else 4096, n_bw=8_000_000 if q else 16_000_000,
        pts=4096 if q else 8192, ctrs=256, dim=128,
        warmup=2 if q else 3, iters=5 if q else 10,
        llm_tokens=30 if q else 50, llm_iters=2 if q else 3, llm=a.llm, vram=a.vram)


def gflops(n, ms):
    return 2 * n ** 3 / (ms / 1e3) / 1e9


def rss_mb():
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except OSError:
        return None


def geomean(xs):
    xs = [x for x in xs if x is not None and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def rand32(*shape):
    return np.random.rand(*shape).astype(np.float32)


# ---------------------------------------------------------------------------
# Tests: each returns (raw_value, mem_mb)
# ---------------------------------------------------------------------------
def t_cpu_numpy(c):
    A, B = rand32(c.n_cpu, c.n_cpu), rand32(c.n_cpu, c.n_cpu)
    s = benchmark(lambda: A @ B, c.warmup, c.iters, NOSYNC)
    return gflops(c.n_cpu, s["mean_ms"]), rss_mb()


def t_cpu_numba(c):
    A, B = rand32(c.n_numba, c.n_numba), rand32(c.n_numba, c.n_numba)
    s = benchmark(lambda: _mm_numba(A, B), c.warmup, c.iters, NOSYNC)
    return gflops(c.n_numba, s["mean_ms"]), rss_mb()


def t_dist_cpu(c):
    X, C = rand32(c.pts, c.dim), rand32(c.ctrs, c.dim)

    def fn():
        d2 = (X * X).sum(1)[:, None] - 2 * X @ C.T + (C * C).sum(1)[None, :]
        return np.sqrt(np.maximum(d2, 0))
    s = benchmark(fn, c.warmup, c.iters, NOSYNC)
    return c.pts * c.ctrs / 1e6 / (s["mean_ms"] / 1e3), rss_mb()


def t_ram_bw(c):
    a, b = rand32(c.n_bw), rand32(c.n_bw)
    out = np.empty_like(a)
    s = benchmark(lambda: np.add(a, b, out=out), c.warmup, c.iters, NOSYNC)
    return 3 * a.nbytes / (s["mean_ms"] / 1e3) / 1e9, rss_mb()     # 2 reads + 1 write


def t_gpu_torch(c):
    A = torch.randn(c.n_gpu, c.n_gpu, device="cuda")
    B = torch.randn(c.n_gpu, c.n_gpu, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    s = benchmark(lambda: torch.mm(A, B), c.warmup, c.iters, torch.cuda.synchronize)
    return gflops(c.n_gpu, s["mean_ms"]), torch.cuda.max_memory_allocated() / 1e6


def _numba_gpu(kernel, c):
    n = c.n_kernel
    A, B = rand32(n, n), rand32(n, n)
    dA, dB = nb_cuda.to_device(A), nb_cuda.to_device(B)
    dC = nb_cuda.device_array((n, n), np.float32)
    grid, block = (math.ceil(n / TILE),) * 2, (TILE, TILE)
    kernel[grid, block](dA, dB, dC)
    nb_cuda.synchronize()
    if not np.allclose(dC.copy_to_host(), A @ B, rtol=1e-3, atol=1e-2):
        raise RuntimeError("kernel result does not match numpy")
    s = benchmark(lambda: kernel[grid, block](dA, dB, dC), c.warmup, c.iters, nb_cuda.synchronize)
    return gflops(n, s["mean_ms"]), None


def t_gpu_naive(c): return _numba_gpu(_k_naive, c)
def t_gpu_tiled(c): return _numba_gpu(_k_tiled, c)


def t_dist_gpu(c):
    X = torch.rand(c.pts, c.dim, device="cuda")
    C = torch.rand(c.ctrs, c.dim, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    s = benchmark(lambda: torch.cdist(X, C), c.warmup, c.iters, torch.cuda.synchronize)
    return c.pts * c.ctrs / 1e6 / (s["mean_ms"] / 1e3), torch.cuda.max_memory_allocated() / 1e6


def _h2d(pinned, c):
    x = torch.randn(c.n_xfer, c.n_xfer)
    x = x.pin_memory() if pinned else x
    s = benchmark(lambda: x.to("cuda", non_blocking=True), c.warmup, c.iters, torch.cuda.synchronize)
    return x.numel() * 4 / (s["mean_ms"] / 1e3) / 1e9, torch.cuda.memory_allocated() / 1e6


def t_h2d_pageable(c): return _h2d(False, c)
def t_h2d_pinned(c): return _h2d(True, c)


_TOK = {}


def _llm(device, c):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not _TOK:
        _TOK["tok"] = AutoTokenizer.from_pretrained("distilgpt2")
    tok = _TOK["tok"]
    inp = tok("The history of artificial intelligence began", return_tensors="pt")
    m = AutoModelForCausalLM.from_pretrained("distilgpt2").to(device).eval()
    ids, mask = inp["input_ids"].to(device), inp["attention_mask"].to(device)

    def fn():
        with torch.no_grad():
            return m.generate(ids, attention_mask=mask, max_new_tokens=c.llm_tokens,
                              do_sample=False, pad_token_id=tok.eos_token_id)
    n_new = fn().shape[1] - ids.shape[1]
    sync = torch.cuda.synchronize if device == "cuda" else NOSYNC
    s = benchmark(fn, 0, c.llm_iters, sync)
    mem = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else rss_mb()
    del m
    return n_new / (s["mean_ms"] / 1e3), mem


def t_llm_cpu(c): return _llm("cpu", c)
def t_llm_gpu(c): return _llm("cuda", c)


Test = namedtuple("Test", "name cat unit fn skip")


def build_tests(c):
    def T(name, cat, unit, fn, ok=True, why=""):
        return Test(name, cat, unit, fn, None if ok else why)
    tests = [
        T("cpu_matmul_numpy", "CPU", "GFLOPS", t_cpu_numpy),
        T("cpu_matmul_numba", "CPU", "GFLOPS", t_cpu_numba, HAS_NUMBA, "numba not installed"),
        T("cpu_euclid_dist", "CPU", "Mpairs/s", t_dist_cpu),
        T("gpu_matmul_torch", "GPU", "GFLOPS", t_gpu_torch, HAS_CUDA, "no CUDA GPU"),
        T("gpu_kernel_naive", "GPU", "GFLOPS", t_gpu_naive, HAS_NUMBA_CUDA, "numba CUDA unavailable"),
        T("gpu_kernel_tiled", "GPU", "GFLOPS", t_gpu_tiled, HAS_NUMBA_CUDA, "numba CUDA unavailable"),
        T("gpu_euclid_dist", "GPU", "Mpairs/s", t_dist_gpu, HAS_CUDA, "no CUDA GPU"),
        T("ram_bandwidth", "MEMORY", "GB/s", t_ram_bw),
        T("h2d_pageable", "MEMORY", "GB/s", t_h2d_pageable, HAS_CUDA, "no CUDA GPU"),
        T("h2d_pinned", "MEMORY", "GB/s", t_h2d_pinned, HAS_CUDA, "no CUDA GPU"),
    ]
    if c.llm:
        ok = HAS_TORCH and HAS_TRANSFORMERS
        tests += [T("llm_cpu", "AI", "tok/s", t_llm_cpu, ok, "needs torch + transformers"),
                  T("llm_gpu", "AI", "tok/s", t_llm_gpu, ok and HAS_CUDA, "needs CUDA + transformers")]
    return tests


# ---------------------------------------------------------------------------
# Running + scoring
# ---------------------------------------------------------------------------
def hardware_info():
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
    print("=== Hardware ===")
    print(f"CPU   : {cpu} ({os.cpu_count()} logical cores)")
    print(f"RAM   : {ram:.1f} GB")
    if HAS_CUDA:
        p = torch.cuda.get_device_properties(0)
        print(f"GPU   : {p.name} | {p.total_memory / 1024 ** 3:.1f} GB VRAM | {p.multi_processor_count} SMs")
    else:
        print("GPU   : none detected (GPU tests will be skipped)")
    print(f"Numba : {'CUDA ok' if HAS_NUMBA_CUDA else ('CPU only' if HAS_NUMBA else 'not installed')}\n")


def run_suite(tests, c, load):
    ctx = LoadGen(load, vram=c.vram) if load > 0 else nullcontext()
    out = {}
    with ctx:
        for t in tests:
            if t.skip:
                out[t.name] = {"value": None, "mem_mb": None, "note": t.skip}
                continue
            try:
                v, mem = t.fn(c)
                out[t.name] = {"value": v, "mem_mb": mem, "note": ""}
            except Exception as e:
                out[t.name] = {"value": None, "mem_mb": None, "note": f"{type(e).__name__}: {str(e)[:70]}"}
            if HAS_CUDA:
                torch.cuda.empty_cache()
            print(f"  load {load:>2}% | {t.name:<18} "
                  + (f"{out[t.name]['value']:>10.2f} {t.unit}" if out[t.name]["value"] else f"skipped/failed ({out[t.name]['note']})"))
    return out


def score_all(tests, results, loads):
    base = results[0]
    scores = {}
    for ld in loads:
        ts = {t.name: (1000 * results[ld][t.name]["value"] / base[t.name]["value"]
                       if results[ld][t.name]["value"] and base[t.name]["value"] else None)
              for t in tests}
        cats = {}
        for cat in ("CPU", "GPU", "MEMORY", "AI"):
            cats[cat] = geomean([ts[t.name] for t in tests if t.cat == cat])
        scores[ld] = {"tests": ts, "categories": cats, "overall": geomean(list(cats.values()))}
    return scores


def rating(score):
    return ("Excellent" if score >= 900 else "Good" if score >= 750 else
            "Fair" if score >= 500 else "Poor") if score else "-"


def print_report(tests, results, scores, loads):
    w = 11
    head = "".join(f"{str(l) + '%':>{w}}" for l in loads)
    print("\n=== Raw results ===")
    print(f"{'test':<20}{'unit':<10}{head}")
    for t in tests:
        row = "".join(f"{results[l][t.name]['value']:>{w}.1f}" if results[l][t.name]["value"] else f"{'-':>{w}}" for l in loads)
        print(f"{t.name:<20}{t.unit:<10}{row}")

    print("\n=== Scores (0% load = 1000) ===")
    print(f"{'category':<30}{head}")
    for cat in ("CPU", "GPU", "MEMORY", "AI"):
        if all(scores[l]["categories"][cat] is None for l in loads):
            continue
        row = "".join(f"{scores[l]['categories'][cat]:>{w}.0f}" if scores[l]["categories"][cat] else f"{'-':>{w}}" for l in loads)
        print(f"{cat:<30}{row}")
    print("-" * (30 + w * len(loads)))
    print(f"{'OVERALL':<30}" + "".join(f"{scores[l]['overall']:>{w}.0f}" for l in loads))
    print(f"{'Rating':<30}" + "".join(f"{rating(scores[l]['overall']):>{w}}" for l in loads))


def save(tests, results, scores, loads, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "benchmark_results.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["load_pct", "test", "category", "unit", "value", "score", "mem_mb", "note"])
        for l in loads:
            for t in tests:
                r = results[l][t.name]
                wr.writerow([l, t.name, t.cat, t.unit, r["value"], scores[l]["tests"][t.name], r["mem_mb"], r["note"]])
    with open(out_dir / "benchmark_scores.json", "w") as f:
        json.dump({str(l): {"categories": scores[l]["categories"], "overall": scores[l]["overall"]}
                   for l in loads}, f, indent=2)
    print(f"\nSaved: {out_dir / 'benchmark_results.csv'}, {out_dir / 'benchmark_scores.json'}")


def plot_results(tests, results, scores, loads, out_dir):
    if not HAS_MPL:
        print("Skipping graphs: matplotlib is not installed.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    x_labels = [f"{l}%" for l in loads]
    x = np.arange(len(loads))

    # 1. Category + OVERALL retention scores
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for cat in ("CPU", "GPU", "MEMORY", "AI"):
        vals = [scores[l]["categories"][cat] for l in loads]
        if any(v is not None for v in vals):
            ax.plot(x, [v if v is not None else np.nan for v in vals], marker="o", linewidth=1.8, label=cat)

    overall_vals = [scores[l]["overall"] if scores[l]["overall"] is not None else np.nan for l in loads]
    ax.plot(x, overall_vals, marker="s", linewidth=2.6, linestyle="-", color="black", label="OVERALL")
    ax.axhline(1000, color="gray", linestyle="--", linewidth=1.0, alpha=0.8, label="Baseline (1000)")

    ax.set_title("Performance Retention Score vs. Background Load")
    ax.set_xlabel("Background Load")
    ax.set_ylabel("Score (0% Load = 1000)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    score_plot = out_dir / "benchmark_scores.png"
    fig.savefig(score_plot, dpi=150)
    plt.close(fig)

    # 2. Raw throughput metrics grouped by unit
    active_tests = [
        t for t in tests
        if any(results[l][t.name]["value"] is not None for l in loads)
    ]
    units = list(dict.fromkeys(t.unit for t in active_tests))
    saved_plots = [score_plot]

    if units:
        fig, axes = plt.subplots(len(units), 1, figsize=(8.5, max(3.5, 3.2 * len(units))), sharex=True)
        if len(units) == 1:
            axes = [axes]

        for ax, unit in zip(axes, units):
            unit_tests = [t for t in active_tests if t.unit == unit]
            for t in unit_tests:
                ys = [results[l][t.name]["value"] if results[l][t.name]["value"] is not None else np.nan for l in loads]
                ax.plot(x, ys, marker="o", linewidth=1.8, label=t.name)
            ax.set_ylabel(unit)
            ax.set_title(f"Raw Throughput ({unit})")
            ax.set_ylim(bottom=0)
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(loc="best", fontsize="small")

        axes[-1].set_xlabel("Background Load")
        axes[-1].set_xticks(x)
        axes[-1].set_xticklabels(x_labels)
        fig.tight_layout()
        raw_plot = out_dir / "benchmark_raw_metrics.png"
        fig.savefig(raw_plot, dpi=150)
        plt.close(fig)
        saved_plots.append(raw_plot)

    print("Saved graphs:", ", ".join(str(p) for p in saved_plots))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loads", type=float, nargs="+", default=[0, 10, 25, 50],
                    help="background load percentages (0 is always included as baseline)")
    ap.add_argument("--vram", type=float, default=None, help="VRAM reservation %% (default = same as load, 0 = off)")
    ap.add_argument("--llm", action="store_true", help="include distilgpt2 generation tests")
    ap.add_argument("--quick", action="store_true", help="smaller sizes / fewer iterations")
    ap.add_argument("--out", default="results", help="output directory")
    ap.add_argument("--no-plot", action="store_true", help="skip generating output graphs")
    a = ap.parse_args()

    loads = sorted({int(x) if float(x).is_integer() else x for x in a.loads} | {0})
    cfg = make_cfg(a)
    np.random.seed(42)
    if HAS_TORCH:
        torch.manual_seed(42)

    hardware_info()
    tests = build_tests(cfg)
    results = {}
    for ld in loads:
        print(f"--- load {ld}% ---")
        results[ld] = run_suite(tests, cfg, ld)

    scores = score_all(tests, results, loads)
    print_report(tests, results, scores, loads)
    out_dir = Path(a.out)
    save(tests, results, scores, loads, out_dir)
    if not a.no_plot:
        plot_results(tests, results, scores, loads, out_dir)


if __name__ == "__main__":
    main()