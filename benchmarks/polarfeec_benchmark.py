"""Benchmark PolarFEEC's Python wrapper against freeofcharge's GVEC adapter.

Evaluates rho and B at a sample of Cartesian points on one GVEC equilibrium and
prints the timings and the agreement. Run with the PolarFEEC.jl Python package
installed (``uv pip install -e <PolarFEEC.jl>/python``) and ``gvec``:

    python benchmarks/polarfeec_benchmark.py PARAMETERFILE STATEFILE --points 100000

The fixture in PolarFEEC.jl's test data (``lib/PolarFEECEquilibria/test/data/
gvec/gframe_stellarator``) is a 3D stellarator equilibrium; a W7-X GVEC run is
used the same way.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from freeofcharge.gvec_equilibrium import GVECEquilibrium
from freeofcharge.polarfeec_equilibrium import PolarFEECEquilibrium


def main(argv=None) -> int:
    """Run the benchmark on the given GVEC equilibrium."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameterfile", type=Path)
    parser.add_argument("statefile", type=Path)
    parser.add_argument("--points", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    import polarfeec

    parameter, state = args.parameterfile, args.statefile
    polar = PolarFEECEquilibrium.from_gvec_files(parameter, state)
    gvec_eq = GVECEquilibrium.from_files(parameter, state)
    direct = polarfeec.Equilibrium((str(parameter), str(state)))

    lower, upper = gvec_eq.bounds
    rng = np.random.default_rng(args.seed)
    points = lower + (upper - lower) * rng.random((args.points, 3))
    # warm up both paths (Julia and the GVEC splines)
    probe = points[:8]
    gvec_eq.rho_at(probe)
    gvec_eq.field_at(probe)
    polar.rho_at(probe)
    polar.field_at(probe)
    direct.rho(probe)
    direct.field_at(probe)

    def timed(label: str, function) -> np.ndarray:
        start = time.perf_counter()
        result = function()
        elapsed = time.perf_counter() - start
        print(
            f"{label:28s} {elapsed:8.3f} s  {elapsed / args.points * 1e6:8.2f} us/point"
        )
        return np.asarray(result)

    rho_gvec = timed("GVEC rho", lambda: gvec_eq.rho_at(points))
    rho_polar = timed("PolarFEEC adaptor rho", lambda: polar.rho_at(points))
    rho_direct = timed("PolarFEEC direct rho", lambda: direct.rho(points))
    inside = rho_gvec < 1.0
    field_gvec = timed("GVEC B", lambda: gvec_eq.field_at(points[inside]))
    field_polar = timed("PolarFEEC adaptor B", lambda: polar.field_at(points[inside]))
    field_direct = timed("PolarFEEC direct B", lambda: direct.field_at(points[inside]))
    agree = inside & (rho_polar < 1.0) & (rho_direct < 1.0)
    good = (
        agree & np.isfinite(rho_gvec) & np.isfinite(rho_polar) & np.isfinite(rho_direct)
    )
    print(
        f"inside: {int(inside.sum())} of {len(points)} points; same cells: {int(good.sum())}"
    )
    print(
        "rho: max |diff| adaptor vs GVEC = "
        f"{np.nanmax(np.abs(rho_polar[good] - rho_gvec[good])):.3e}, "
        "direct vs GVEC = "
        f"{np.nanmax(np.abs(rho_direct[good] - rho_gvec[good])):.3e}"
    )
    finite = (
        np.isfinite(field_gvec).all(axis=1)
        & np.isfinite(field_polar).all(axis=1)
        & np.isfinite(field_direct).all(axis=1)
    )
    print(
        "B: max |diff| adaptor vs GVEC = "
        f"{np.nanmax(np.abs(field_polar[finite] - field_gvec[finite])):.3e}, "
        "direct vs GVEC = "
        f"{np.nanmax(np.abs(field_direct[finite] - field_gvec[finite])):.3e}; "
        f"{int((~finite).sum())} non-finite"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
