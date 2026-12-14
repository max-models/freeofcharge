r"""Time freeofcharge's stages on the CPU and on the GPU.

The ITER-like case of ``examples/iter_like_injection.py``: a 1 MeV deuterium beam
of 16.5 MW in a Solov'ev equilibrium, 25 shells. Each stage is warmed up (the
GPU is power-capped and slow from idle) and then timed ``--repeats`` times; the
median is printed.

    python benchmarks/gpu/benchmark.py --backend numpy --markers 5000
    python benchmarks/gpu/benchmark.py --backend cupy --markers 5000

``--compare`` runs the two backends in separate processes, one after the other,
and prints the speedups.

    python benchmarks/gpu/benchmark.py --compare --markers 5000
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time

import cunumpy as xp
import numpy as np

import freeofcharge as foc


def _timed(name, function, repeats):
    """Warm up once, then return the median wall time [s]."""
    function()
    xp.synchronize()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        xp.synchronize()
        times.append(time.perf_counter() - start)
    return name, statistics.median(times)


def run(backend: str, markers: int, step: float, repeats: int) -> dict:
    """Time the stages of the ITER-like case on ``backend``."""
    with xp.use_backend(backend, strict=(backend == "cupy")):
        equilibrium = foc.Equilibrium.solovev(6.2, 1.8, 1.7, 5.3, wall_psi_n=1.3)
        origin, direction = foc.tangential_injection(5.3, 12.0)
        beam = foc.NeutralBeam.gaussian(
            origin,
            direction,
            1.0e6,
            16.5e6,
            width=0.3,
            divergence=0.005,
            markers=markers,
            seed=1,
        )
        plasma = foc.Plasma.parabolic(
            1e20, 2.0e4, ions={"D": (2, 1, 0.96), "He": (4, 2, 0.02)}
        )
        rho_edges = np.linspace(0.0, 1.0, 26)
        xp.synchronize()

        stages = {}
        equilibrium._surface_cache.clear()
        start = time.perf_counter()
        surfaces = equilibrium.flux_surfaces(rho_edges)
        xp.synchronize()
        stages["flux_surfaces (cold)"] = time.perf_counter() - start
        stages["flux_surfaces (cached)"] = _timed(
            "flux_surfaces (cached)",
            lambda: equilibrium.flux_surfaces(rho_edges),
            repeats,
        )[1]
        deposition = None

        def deposit_once():
            nonlocal deposition
            deposition = foc.deposit(
                beam,
                equilibrium,
                plasma,
                step=step,
                births_per_marker=4,
                rho_edges=rho_edges,
                seed=2,
            )

        stages["deposit"] = _timed("deposit", deposit_once, repeats)[1]
        object.__setattr__(surfaces, "_pitch_modes_cache", {})
        start = time.perf_counter()
        foc.slow_down(deposition, plasma, surfaces)
        xp.synchronize()
        stages["slow_down (cold)"] = time.perf_counter() - start
        stages["slow_down (warm)"] = _timed(
            "slow_down (warm)",
            lambda: foc.slow_down(deposition, plasma, surfaces),
            repeats,
        )[1]
        return stages


def main() -> None:
    """Run the benchmark, or both backends with ``--compare``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--markers", type=int, default=5000)
    parser.add_argument("--step", type=float, default=0.02)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.compare:
        results = {}
        for backend in ("numpy", "cupy"):
            command = [
                sys.executable,
                __file__,
                "--backend",
                backend,
                "--markers",
                str(args.markers),
                "--step",
                str(args.step),
                "--repeats",
                str(args.repeats),
                "--json",
            ]
            output = subprocess.run(
                command, capture_output=True, text=True, check=True
            ).stdout
            results[backend] = json.loads(output.strip().splitlines()[-1])
        print(f"\n{'stage':24s} {'CPU [ms]':>10s} {'GPU [ms]':>10s} {'speedup':>9s}")
        for stage in results["numpy"]:
            cpu = 1e3 * results["numpy"][stage]
            gpu = 1e3 * results["cupy"][stage]
            print(f"{stage:24s} {cpu:10.2f} {gpu:10.2f} {cpu / gpu:8.1f}x")
        return

    stages = run(args.backend, args.markers, args.step, args.repeats)
    if args.json:
        print(json.dumps(stages))
        return
    print(f"backend {args.backend}, {args.markers} markers, step {args.step} m")
    for stage, seconds in stages.items():
        print(f"  {stage:24s} {1e3 * seconds:9.2f} ms")


if __name__ == "__main__":
    main()
