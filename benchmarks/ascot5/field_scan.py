"""Scan the toroidal field in ASCOT5: does the orbit width lower the fast-ion current?

In the Solov'ev case the field changes only the orbit widths, as 1/B, so
freeofcharge's current is the same at every field and ASCOT5's should approach
it as B grows. Each field is run in independent batches of markers, which give
the standard error. Every finished batch is a file in ``--work``: the same
command goes on after an interruption, and refuses batches of other settings.
Writes ``field_scan.json`` next to this script (or ``--out``) for
``freeofcharge.ascot5.orbit_width_limit``.

    python benchmarks/ascot5/field_scan.py --ascot5 /path/to/ascot5/build
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

from run_ascot5 import (
    Ascot,
    bbnbi_run,
    moments,
    run,
    slowing_down,
    slowing_down_options,
    write_inputs,
)

from freeofcharge import ascot5

HERE = Path(__file__).resolve().parent


def commit(folder: Path) -> str:
    """Return the commit of the checkout ``folder`` is in, marked if it has changes."""
    command = ["git", "-C", str(folder), "describe", "--always", "--dirty"]
    return subprocess.run(
        command, check=True, capture_output=True, text=True
    ).stdout.strip()


def births(args: argparse.Namespace, field: float) -> tuple[Path, ascot5.BenchmarkCase]:
    """Return the file with BBNBI5's births at ``field`` and the case, run if missing."""
    case = ascot5.benchmark_case(markers=args.beamlets, toroidal_field=field)
    path = args.work / f"births_{field:g}T_{args.beamlets}_{args.bbnbi_markers}.h5"
    if not path.exists():
        partial = path.with_suffix(".partial.h5")
        write_inputs(partial, case, case.parameters["ne0"])
        run(
            [
                str(args.ascot5 / "bbnbi5"),
                f"--in={partial}",
                f"--n={args.bbnbi_markers}",
                "--d=BIRTHS",
            ]
        )
        if bbnbi_run(Ascot(str(partial))) is None:
            raise RuntimeError(f"BBNBI5 left no run in {partial}")
        partial.rename(path)
    return path, case


def batch(args: argparse.Namespace, field: float, seed: int, settings: dict) -> dict:
    """Return one batch at ``field``, from its file or by running it."""
    out = args.work / f"batch_{field:g}T_{seed}.json"
    if out.exists():
        stored = ascot5.load_results(out)
        if stored["settings"] != settings:
            raise SystemExit(f"{out} has other settings; use another --work")
        return stored["batch"]
    source, case = births(args, field)
    path = args.work / f"batch_{field:g}T_{seed}.h5"
    shutil.copyfile(source, path)
    a5 = slowing_down(path, args.markers, seed)
    result = {"toroidal_field": field, "seed": seed, "markers": args.markers}
    for name, orbits in (("orbits", True), ("local", False)):
        options = slowing_down_options(case, args.cpu_time, orbits)
        a5.data.create_input("opt", **options, desc=name.upper(), activate=True)
        seconds = run(
            [
                str(args.ascot5 / "ascot5_main"),
                f"--in={path}",
                f"--d={name.upper()}",
            ]
        )
        full = moments(path, case)
        result[name] = {"wall_time": seconds} | {
            key: full[key]
            for key in (
                "fast_ion_current",
                "fast_ions",
                "birth_power",
                "lost_power",
                "end_conditions",
            )
        }
    partial = out.with_suffix(".partial")
    ascot5.save_results(partial, {"settings": settings, "batch": result})
    partial.rename(out)
    path.unlink()
    return result


def main(argv: list[str] | None = None) -> None:
    """Run the missing batches of every field and write the scan."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--ascot5", type=Path, required=True, help="the build folder")
    parser.add_argument("--work", type=Path, default=HERE / "work" / "field_scan")
    parser.add_argument("--out", type=Path, default=HERE / "field_scan.json")
    parser.add_argument("--fields", type=float, nargs="+", default=[2.5, 5.0, 10.0])
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--markers", type=int, default=256, help="per batch")
    parser.add_argument("--beamlets", type=int, default=2000)
    parser.add_argument("--bbnbi-markers", type=int, default=50000)
    parser.add_argument("--cpu-time", type=float, default=600.0)
    args = parser.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    args.ascot5 = args.ascot5.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    settings = {
        "ascot5": commit(args.ascot5.parent),
        "freeofcharge": commit(HERE),
        "markers": args.markers,
        "beamlets": args.beamlets,
        "bbnbi_markers": args.bbnbi_markers,
        "cpu_time": args.cpu_time,
        "omp_threads": int(os.environ["OMP_NUM_THREADS"]),
    }
    results = []
    # one batch of every field first, so that an early stop still has all fields
    for seed in range(1, args.batches + 1):
        for field in args.fields:
            results.append(batch(args, field, seed, settings))
            orbits = results[-1]["orbits"]
            print(
                f"{field:g} T, batch {seed}: {orbits['fast_ion_current'] / 1e3:.1f} kA, "
                f"{orbits['wall_time']:.0f} s, {orbits['end_conditions']}",
                flush=True,
            )
    ascot5.save_results(args.out, {"settings": settings, "batches": results})
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
