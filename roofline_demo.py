#!/usr/bin/env python3
"""Demonstrate the Roofline Model with NumPy kernels.

The script intentionally keeps the model simple for teaching:

    achieved GFLOP/s <= min(compute ceiling, memory bandwidth * intensity)

Arithmetic intensity is measured in FLOPs per byte moved. The vector kernels
exercise the memory-bound side of the roofline; matrix multiply moves toward
the compute-bound side.
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import vectorize


GB = 1_000_000_000
GF = 1_000_000_000


@vectorize(["float32(float32)"], target="cpu", fastmath=True)
def reuse4(value: np.float32) -> np.float32:
    value = value * np.float32(1.00010) + np.float32(0.00030)
    value = value * np.float32(1.00011) + np.float32(0.00032)
    value = value * np.float32(1.00012) + np.float32(0.00034)
    value = value * np.float32(1.00013) + np.float32(0.00036)
    return value


@vectorize(["float32(float32)"], target="cpu", fastmath=True)
def reuse8(value: np.float32) -> np.float32:
    value = value * np.float32(1.00010) + np.float32(0.00030)
    value = value * np.float32(1.00011) + np.float32(0.00032)
    value = value * np.float32(1.00012) + np.float32(0.00034)
    value = value * np.float32(1.00013) + np.float32(0.00036)
    value = value * np.float32(1.00014) + np.float32(0.00038)
    value = value * np.float32(1.00015) + np.float32(0.00040)
    value = value * np.float32(1.00016) + np.float32(0.00042)
    value = value * np.float32(1.00017) + np.float32(0.00044)
    return value


@vectorize(["float32(float32)"], target="cpu", fastmath=True)
def reuse16(value: np.float32) -> np.float32:
    value = value * np.float32(1.00010) + np.float32(0.00030)
    value = value * np.float32(1.00011) + np.float32(0.00032)
    value = value * np.float32(1.00012) + np.float32(0.00034)
    value = value * np.float32(1.00013) + np.float32(0.00036)
    value = value * np.float32(1.00014) + np.float32(0.00038)
    value = value * np.float32(1.00015) + np.float32(0.00040)
    value = value * np.float32(1.00016) + np.float32(0.00042)
    value = value * np.float32(1.00017) + np.float32(0.00044)
    value = value * np.float32(1.00018) + np.float32(0.00046)
    value = value * np.float32(1.00019) + np.float32(0.00048)
    value = value * np.float32(1.00020) + np.float32(0.00050)
    value = value * np.float32(1.00021) + np.float32(0.00052)
    value = value * np.float32(1.00022) + np.float32(0.00054)
    value = value * np.float32(1.00023) + np.float32(0.00056)
    value = value * np.float32(1.00024) + np.float32(0.00058)
    value = value * np.float32(1.00025) + np.float32(0.00060)
    return value


@vectorize(["float32(float32)"], target="cpu", fastmath=True)
def reuse32(value: np.float32) -> np.float32:
    value = value * np.float32(1.00010) + np.float32(0.00030)
    value = value * np.float32(1.00011) + np.float32(0.00032)
    value = value * np.float32(1.00012) + np.float32(0.00034)
    value = value * np.float32(1.00013) + np.float32(0.00036)
    value = value * np.float32(1.00014) + np.float32(0.00038)
    value = value * np.float32(1.00015) + np.float32(0.00040)
    value = value * np.float32(1.00016) + np.float32(0.00042)
    value = value * np.float32(1.00017) + np.float32(0.00044)
    value = value * np.float32(1.00018) + np.float32(0.00046)
    value = value * np.float32(1.00019) + np.float32(0.00048)
    value = value * np.float32(1.00020) + np.float32(0.00050)
    value = value * np.float32(1.00021) + np.float32(0.00052)
    value = value * np.float32(1.00022) + np.float32(0.00054)
    value = value * np.float32(1.00023) + np.float32(0.00056)
    value = value * np.float32(1.00024) + np.float32(0.00058)
    value = value * np.float32(1.00025) + np.float32(0.00060)
    value = value * np.float32(1.00026) + np.float32(0.00062)
    value = value * np.float32(1.00027) + np.float32(0.00064)
    value = value * np.float32(1.00028) + np.float32(0.00066)
    value = value * np.float32(1.00029) + np.float32(0.00068)
    value = value * np.float32(1.00030) + np.float32(0.00070)
    value = value * np.float32(1.00031) + np.float32(0.00072)
    value = value * np.float32(1.00032) + np.float32(0.00074)
    value = value * np.float32(1.00033) + np.float32(0.00076)
    value = value * np.float32(1.00034) + np.float32(0.00078)
    value = value * np.float32(1.00035) + np.float32(0.00080)
    value = value * np.float32(1.00036) + np.float32(0.00082)
    value = value * np.float32(1.00037) + np.float32(0.00084)
    value = value * np.float32(1.00038) + np.float32(0.00086)
    value = value * np.float32(1.00039) + np.float32(0.00088)
    value = value * np.float32(1.00040) + np.float32(0.00090)
    value = value * np.float32(1.00041) + np.float32(0.00092)
    return value


REUSE_KERNELS = {
    4: reuse4,
    8: reuse8,
    16: reuse16,
    32: reuse32,
}


@dataclass(frozen=True)
class Result:
    name: str
    size: str
    seconds: float
    flops: float
    bytes_moved: float
    arithmetic_intensity: float
    group: str

    @property
    def gflops(self) -> float:
        return self.flops / self.seconds / GF if self.flops else 0.0

    @property
    def bandwidth_gbs(self) -> float:
        return self.bytes_moved / self.seconds / GB


def time_kernel(
    fn: Callable[[], object],
    *,
    repeats: int,
    warmups: int,
) -> float:
    for _ in range(warmups):
        fn()

    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        value = fn()
        # Keep reductions from being optimized away by Python-level callers.
        if isinstance(value, np.generic):
            float(value)
        timings.append(time.perf_counter() - start)

    return min(timings)


def vector_copy(n: int, repeats: int, warmups: int) -> Result:
    x = np.random.rand(n).astype(np.float32)
    y = np.empty_like(x)

    seconds = time_kernel(lambda: np.copyto(y, x), repeats=repeats, warmups=warmups)
    bytes_moved = n * x.itemsize * 2
    return Result("vector copy: y = x", f"{n:,} float32", seconds, 0, bytes_moved, 0.0, "memory")


def vector_scale(n: int, repeats: int, warmups: int) -> Result:
    x = np.random.rand(n).astype(np.float32)
    y = np.empty_like(x)
    a = np.float32(1.25)

    seconds = time_kernel(lambda: np.multiply(a, x, out=y), repeats=repeats, warmups=warmups)
    flops = n
    bytes_moved = n * x.itemsize * 2
    return Result("vector scale: y = a*x", f"{n:,} float32", seconds, flops, bytes_moved, flops / bytes_moved, "memory")


def vector_add(n: int, repeats: int, warmups: int) -> Result:
    x = np.random.rand(n).astype(np.float32)
    z = np.random.rand(n).astype(np.float32)
    y = np.empty_like(x)

    seconds = time_kernel(lambda: np.add(x, z, out=y), repeats=repeats, warmups=warmups)
    flops = n
    bytes_moved = n * x.itemsize * 3
    return Result("vector add: y = x + z", f"{n:,} float32", seconds, flops, bytes_moved, flops / bytes_moved, "memory")


def saxpy(n: int, repeats: int, warmups: int) -> Result:
    x = np.random.rand(n).astype(np.float32)
    y = np.random.rand(n).astype(np.float32)
    tmp = np.empty_like(x)
    a = np.float32(1.25)

    def kernel() -> None:
        np.multiply(a, x, out=tmp)
        np.add(tmp, y, out=y)

    seconds = time_kernel(kernel, repeats=repeats, warmups=warmups)
    flops = n * 2
    bytes_moved = n * x.itemsize * 5
    return Result("SAXPY: y = a*x + y", f"{n:,} float32", seconds, flops, bytes_moved, flops / bytes_moved, "memory")


def vector_triad(n: int, repeats: int, warmups: int) -> Result:
    x = np.random.rand(n).astype(np.float32)
    z = np.random.rand(n).astype(np.float32)
    y = np.empty_like(x)
    tmp = np.empty_like(x)
    a = np.float32(1.25)

    def kernel() -> None:
        np.multiply(a, x, out=tmp)
        np.add(tmp, z, out=y)

    seconds = time_kernel(kernel, repeats=repeats, warmups=warmups)
    flops = n * 2
    bytes_moved = n * x.itemsize * 5
    return Result("triad: y = a*x + z", f"{n:,} float32", seconds, flops, bytes_moved, flops / bytes_moved, "memory")


def vector_poly2(n: int, repeats: int, warmups: int) -> Result:
    x = np.random.rand(n).astype(np.float32)
    y = np.empty_like(x)
    tmp = np.empty_like(x)
    a = np.float32(1.25)
    b = np.float32(0.75)

    def kernel() -> None:
        np.multiply(x, x, out=tmp)
        np.multiply(a, tmp, out=tmp)
        np.add(tmp, b, out=y)

    seconds = time_kernel(kernel, repeats=repeats, warmups=warmups)
    flops = n * 3
    bytes_moved = n * x.itemsize * 6
    return Result("poly2 stream: y = a*x*x + b", f"{n:,} float32", seconds, flops, bytes_moved, flops / bytes_moved, "memory")


def dot_product(n: int, repeats: int, warmups: int) -> Result:
    x = np.random.rand(n).astype(np.float32)
    y = np.random.rand(n).astype(np.float32)

    seconds = time_kernel(lambda: np.dot(x, y), repeats=repeats, warmups=warmups)
    flops = n * 2
    bytes_moved = n * x.itemsize * 2
    return Result("dot product: sum(x*y)", f"{n:,} float32", seconds, flops, bytes_moved, flops / bytes_moved, "memory")


def matmul(n: int, repeats: int, warmups: int) -> Result:
    a = np.random.rand(n, n).astype(np.float32)
    b = np.random.rand(n, n).astype(np.float32)

    seconds = time_kernel(lambda: a @ b, repeats=repeats, warmups=warmups)
    flops = 2 * n**3
    bytes_moved = 3 * n**2 * a.itemsize
    return Result(f"matrix multiply: {n}x{n}", f"{n}x{n} float32", seconds, flops, bytes_moved, flops / bytes_moved, "compute")


def register_reuse_stream(n: int, steps: int, repeats: int, warmups: int) -> Result:
    if steps not in REUSE_KERNELS:
        raise ValueError("register-reuse stream supports steps 4, 8, 16, and 32")

    kernel = REUSE_KERNELS[steps]
    x = np.random.rand(n).astype(np.float32)
    y = np.empty_like(x)

    seconds = time_kernel(lambda: kernel(x, out=y), repeats=repeats, warmups=warmups)
    flops = n * steps * 2
    bytes_moved = n * x.itemsize * 2
    return Result(
        f"register reuse stream: {steps} FMAs/elem",
        f"{n:,} float32, {steps} FMAs/elem",
        seconds,
        flops,
        bytes_moved,
        flops / bytes_moved,
        "ridge",
    )


def fit_memory_slope_gbs(results: list[Result], max_ai: float) -> tuple[float, list[Result]]:
    fit_points = [
        r
        for r in results
        if r.group == "memory"
        and r.arithmetic_intensity > 0
        and r.arithmetic_intensity <= max_ai
        and r.gflops > 0
    ]
    if not fit_points:
        raise ValueError("no positive-arithmetic-intensity memory points are available for slope fitting")

    xs = np.array([r.arithmetic_intensity for r in fit_points], dtype=np.float64)
    ys = np.array([r.gflops for r in fit_points], dtype=np.float64)
    slope_gbs = float(np.dot(xs, ys) / np.dot(xs, xs))
    return slope_gbs, fit_points


def print_table(results: list[Result], memory_roof_gbs: float, compute_roof_gflops: float, fit_points: list[Result]) -> None:
    print()
    print("System")
    print(f"  Python:   {platform.python_version()}")
    print(f"  NumPy:    {np.__version__}")
    print(f"  Machine:  {platform.machine()} / {platform.processor() or 'unknown CPU'}")
    print()
    print("Estimated roofs from this run")
    print(f"  Memory slope fit: {memory_roof_gbs:8.2f} GB/s from {len(fit_points)} streaming kernels")
    print(f"  Compute roof:     {compute_roof_gflops:8.2f} GFLOP/s")
    print()

    fit_names = {r.name for r in fit_points}
    headers = ("kernel", "size", "time s", "AI flop/byte", "GB/s", "GFLOP/s", "fit", "bottleneck")
    rows = []
    for r in results:
        memory_limited_gflops = memory_roof_gbs * r.arithmetic_intensity
        bottleneck = "memory" if r.arithmetic_intensity == 0 or memory_limited_gflops < compute_roof_gflops else "compute"
        rows.append(
            (
                r.name,
                r.size,
                f"{r.seconds:.4f}",
                f"{r.arithmetic_intensity:.3f}",
                f"{r.bandwidth_gbs:.2f}",
                f"{r.gflops:.2f}",
                "yes" if r.name in fit_names else "",
                bottleneck,
            )
        )

    widths = [max(len(str(row[i])) for row in (headers, *rows)) for i in range(len(headers))]
    print("  ".join(str(headers[i]).ljust(widths[i]) for i in range(len(headers))))
    print("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        print("  ".join(str(row[i]).ljust(widths[i]) for i in range(len(row))))
    print()


def write_csv(results: list[Result], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kernel", "group", "size", "seconds", "flops", "bytes_moved", "arithmetic_intensity", "GB_per_s", "GFLOP_per_s"])
        for r in results:
            writer.writerow([r.name, r.group, r.size, r.seconds, r.flops, r.bytes_moved, r.arithmetic_intensity, r.bandwidth_gbs, r.gflops])


def plot_label(result: Result) -> str:
    if result.group == "ridge":
        return f"AI {result.arithmetic_intensity:.1f}"
    if result.group == "compute":
        return result.name.removeprefix("matrix multiply: ")
    return result.name.split(":")[0]


def plot_roofline(results: list[Result], memory_roof_gbs: float, compute_roof_gflops: float, fit_points: list[Result], path: Path) -> None:
    positive_ai = [r.arithmetic_intensity for r in results if r.arithmetic_intensity > 0]
    min_ai = min(positive_ai) / 2
    max_ai = max(positive_ai) * 2
    xs = np.logspace(np.log10(min_ai), np.log10(max_ai), 300)
    ys = np.minimum(compute_roof_gflops, memory_roof_gbs * xs)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.loglog(xs, ys, label="Roofline", color="#1f77b4", linewidth=2.5)
    ax.axhline(compute_roof_gflops, color="#d62728", linestyle="--", linewidth=1.5, label="Compute ceiling")
    ax.loglog(xs, memory_roof_gbs * xs, color="#2ca02c", linestyle="--", linewidth=1.5, label=f"Memory slope fit ({memory_roof_gbs:.1f} GB/s)")

    fit_set = set(fit_points)
    largest_memory_size = max((r.bytes_moved for r in results if r.group == "memory"), default=0)
    for r in results:
        if r.arithmetic_intensity <= 0:
            continue
        marker_by_group = {"memory": "o", "ridge": "^", "compute": "s"}
        color_by_group = {"memory": "#2ca02c", "ridge": "#ff7f0e", "compute": "#9467bd"}
        marker = marker_by_group.get(r.group, "o")
        color = color_by_group.get(r.group, "#1f77b4")
        edgecolor = "#111111" if r in fit_set else "none"
        size = 46 if r.group == "memory" else 78
        ax.scatter(r.arithmetic_intensity, max(r.gflops, 1e-6), s=size, marker=marker, color=color, edgecolor=edgecolor, linewidth=1.0, alpha=0.86)
        should_label = r.group in {"ridge", "compute"} or (r.group == "memory" and r.bytes_moved == largest_memory_size)
        if should_label:
            ax.annotate(plot_label(r), (r.arithmetic_intensity, max(r.gflops, 1e-6)), xytext=(6, 6), textcoords="offset points", fontsize=9)

    ax.set_title("Roofline Model Demo")
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("Achieved performance (GFLOP/s)")
    ax.grid(True, which="both", linestyle=":", linewidth=0.7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a NumPy Roofline Model demonstration.")
    parser.add_argument("--vector-size", type=int, default=20_000_000, help="Number of float32 elements for vector kernels.")
    parser.add_argument("--memory-sizes", type=int, nargs="+", help="Optional explicit vector sizes for memory-slope experiments.")
    parser.add_argument("--ridge-size", type=int, help="Number of float32 elements for intermediate register-reuse stream experiments.")
    parser.add_argument("--ridge-steps", type=int, nargs="+", default=[4, 8, 16, 32], help="FMA-like operations per element for intermediate AI experiments.")
    parser.add_argument("--matmul-sizes", type=int, nargs="+", default=[512, 1024, 1536, 2048], help="Square matrix sizes to benchmark.")
    parser.add_argument("--repeats", type=int, default=3, help="Timed repetitions; best time is used.")
    parser.add_argument("--warmups", type=int, default=1, help="Warmup repetitions before timing.")
    parser.add_argument("--memory-fit-max-ai", type=float, default=0.30, help="Maximum AI to include in the memory-slope regression.")
    parser.add_argument("--output", type=Path, default=Path("roofline.png"), help="Output plot path.")
    parser.add_argument("--csv", type=Path, default=Path("roofline_results.csv"), help="Output CSV path.")
    parser.add_argument("--quick", action="store_true", help="Use small sizes for a fast smoke test.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.vector_size = 2_000_000
        args.memory_sizes = [500_000, 1_000_000, 2_000_000]
        args.ridge_size = 2_000_000
        args.ridge_steps = [4, 8, 16, 32]
        args.matmul_sizes = [256, 512, 768]
        args.repeats = min(args.repeats, 2)
    elif args.memory_sizes is None:
        args.memory_sizes = [max(1, args.vector_size // 4), max(1, args.vector_size // 2), args.vector_size]
    if args.ridge_size is None:
        args.ridge_size = args.vector_size

    np.random.seed(7)

    memory_kernels = [vector_copy, vector_add, vector_scale, saxpy, vector_triad, vector_poly2, dot_product]
    results = []
    for n in args.memory_sizes:
        for kernel in memory_kernels:
            results.append(kernel(n, args.repeats, args.warmups))
    for steps in args.ridge_steps:
        results.append(register_reuse_stream(args.ridge_size, steps, args.repeats, args.warmups))
    for n in args.matmul_sizes:
        results.append(matmul(n, args.repeats, args.warmups))

    memory_roof_gbs, fit_points = fit_memory_slope_gbs(results, args.memory_fit_max_ai)
    compute_candidates = [r.gflops for r in results if r.flops > 0]
    compute_roof_gflops = max(compute_candidates)

    print_table(results, memory_roof_gbs, compute_roof_gflops, fit_points)
    write_csv(results, args.csv)
    plot_roofline(results, memory_roof_gbs, compute_roof_gflops, fit_points, args.output)

    print(f"Wrote {args.csv}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
