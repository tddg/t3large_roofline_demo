# Roofline Model Demo

This repository contains a small Python benchmark for demonstrating the
Roofline Model in class:

```text
Achievable FLOP/s = min(Peak Compute, Memory Bandwidth x Arithmetic Intensity)
```

The demo measures several kernels with different arithmetic intensities,
prints a results table, writes a CSV file, and saves a roofline plot.

## What The Demo Shows

The benchmark is organized into three groups of kernels:

| Group | Plot marker | Purpose |
| --- | --- | --- |
| Low-AI streaming kernels | Green circles | Estimate the memory-bound slope with a linear regression |
| Register-reuse streaming kernels | Orange triangles | Fill the AI range near `10^0` to `10^1` |
| Dense matrix multiply | Purple squares | Estimate the compute ceiling |

The main visual point is that low-arithmetic-intensity kernels are limited by
memory bandwidth, while high-arithmetic-intensity kernels can approach the
compute ceiling.

## Requirements

- Linux, macOS, or WSL
- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/)

Install `uv` if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then install the project dependencies:

```bash
uv sync
```

## Run The Demo

Quick smoke test:

```bash
./run_demo.sh quick
```

Class-sized run:

```bash
./run_demo.sh class
```

The class run produces:

```text
roofline.png
roofline_results.csv
```

These generated files are ignored by Git so each student can run the benchmark
locally without committing machine-specific results.

You can also call the Python script directly:

```bash
uv run python roofline_demo.py
```

## Useful Options

Use a larger vector size:

```bash
./run_demo.sh class --vector-size 30000000
```

Use more repetitions:

```bash
./run_demo.sh class --repeats 5
```

Choose matrix multiply sizes:

```bash
./run_demo.sh class --matmul-sizes 512 1024 1536 2048
```

Choose the intermediate register-reuse kernels:

```bash
./run_demo.sh class --ridge-steps 4 8 16 32
```

Write to custom output files:

```bash
./run_demo.sh class --output roofline_my_machine.png --csv roofline_my_machine.csv
```

## Kernel Details

### Memory-Slope Kernels

The low-AI streaming kernels include vector add, vector scale, SAXPY, triad,
`poly2`, and dot product. These are run at multiple vector sizes. The script
uses positive-AI streaming points up to `--memory-fit-max-ai`, default `0.30`,
to fit the memory slope:

```text
GFLOP/s ~= Memory Bandwidth x Arithmetic Intensity
```

The fit is a through-origin least-squares regression of measured GFLOP/s
against arithmetic intensity.

### Register-Reuse Kernels

The intermediate kernels use Numba vectorized elementwise functions. For each
array element, they read one `float32`, perform `K` multiply-add steps while the
value is still in a register, and write one `float32` result:

```text
value = x[i]
repeat K times:
    value = value * a + b
y[i] = value
```

Modeled traffic is `8 bytes` per element: one `float32` read and one `float32`
write. Each multiply-add step counts as `2 FLOPs`, so:

```text
Arithmetic Intensity = (2 x K) / 8 = K / 4 FLOP/byte
```

The default `K` values are `4, 8, 16, 32`, producing AI values near
`1, 2, 4, 8`.

### Matrix Multiply Kernels

The dense matrix multiply kernels use NumPy:

```python
C = A @ B
```

These provide high-AI points and estimate the compute ceiling from the best
observed GFLOP/s.

## Notes For AWS T3 Instances

T3 instances are burstable, so measurements can fluctuate when CPU credits or
throttling are involved. This is acceptable for a classroom proof of concept.
For more stable measurements, use a non-burstable instance such as `c7i`,
`m7i`, or `c6i`.

## Interpreting The Plot

- The sloped roof is the fitted memory-bandwidth limit.
- The flat roof is the observed compute ceiling.
- Points near the sloped roof are memory-bandwidth bound.
- Points near the flat roof are compute bound.
- Points below both roofs are limited by other effects such as vectorization,
  cache behavior, library overhead, allocation, or instruction mix.
