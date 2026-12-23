"""Scan the toroidal field in ASCOT5: does the orbit width lower the fast-ion current?

In the Solov'ev case the field changes only the orbit widths, as 1/B, so
freeofcharge's current is the same at every field and ASCOT5's should approach
it as B grows. The scan runs in independent batches, which give the standard
error; a batch slows the same births down at every field (they do not depend on
it), so that their noise cancels in the trend, and has a random seed of its own
(``seeding.py``; ASCOT5 itself uses the same one in every run). Every finished
batch is a file in ``--work``: the same command goes on after an interruption, and
refuses births and batches of other settings or commits.
Writes ``field_scan.json`` next to this script (or ``--out``) for
``freeofcharge.ascot5.orbit_width_limit``.

    python benchmarks/ascot5/field_scan.py --ascot5 /path/to/ascot5/build
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import uuid
from pathlib import Path

from run_ascot5 import (
    moments,
    run,
    slowing_down,
    slowing_down_options,
    write_inputs,
)
from seeding import build_library, random_seed, run_seeded

from freeofcharge import ascot5

HERE = Path(__file__).resolve().parent


def commit(folder: Path) -> str:
    """Return the commit of the checkout ``folder`` is in, with a hash of its changes.

    The stored scan itself does not count: writing it must not end the scan.
    """

    def git(*command: str) -> str:
        return subprocess.run(
            ["git", "-C", str(folder), *command],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    name = git("describe", "--always")
    changes = git(
        "diff", "HEAD", "--", ":(top,exclude)benchmarks/ascot5/field_scan.json"
    )
    if changes:
        name += "-dirty-" + hashlib.sha256(changes.encode()).hexdigest()[:8]
    return name


def births_record(path: Path) -> Path:
    """Return the file with the settings of the births in ``path``."""
    return path.with_suffix(".json")


def births(args: argparse.Namespace) -> Path:
    """Return the file with BBNBI5's births, run if missing.

    Births of other settings or commits, or of unknown ones, are refused.
    """
    path = args.work / f"births_{args.beamlets}_{args.bbnbi_markers}.h5"
    settings = {
        "ascot5": commit(args.ascot5.parent),
        "freeofcharge": commit(HERE),
        "beamlets": args.beamlets,
        "bbnbi_markers": args.bbnbi_markers,
    }
    record = births_record(path)
    if path.exists():
        stored = ascot5.load_results(record) if record.exists() else {}
        if stored.get("settings") != settings:
            raise SystemExit(f"{path} has other settings; use another --work")
    else:
        case = ascot5.benchmark_case(markers=args.beamlets)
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
        # the record first: births without one are refused
        ascot5.save_results(record, {"settings": settings, "id": uuid.uuid4().hex})
        partial.rename(path)
    return path


def batch(
    args: argparse.Namespace,
    field: float,
    seed: int,
    settings: dict,
    born: Path,
    library: Path,
) -> dict:
    """Return one batch at ``field``, from its file or by running it."""
    out = args.work / f"batch_{field:g}T_{seed}.json"
    if out.exists():
        stored = ascot5.load_results(out)
        if stored["settings"] != settings:
            raise SystemExit(f"{out} has other settings; use another --work")
        return stored["batch"]
    case = ascot5.benchmark_case(markers=args.beamlets, toroidal_field=field)
    path = args.work / f"batch_{field:g}T_{seed}.h5"
    write_inputs(path, case, case.parameters["ne0"])
    a5 = slowing_down(path, args.markers, seed, born)
    result = {
        "toroidal_field": field,
        "seed": seed,
        "random_seed": random_seed(seed),
        "markers": args.markers,
    }
    for name, orbits in (("orbits", True), ("local", False)):
        options = slowing_down_options(case, args.cpu_time, orbits)
        a5.data.create_input("opt", **options, desc=name.upper(), activate=True)
        seconds = run_seeded(
            [
                str(args.ascot5 / "ascot5_main"),
                f"--in={path}",
                f"--d={name.upper()}",
            ],
            result["random_seed"],
            library,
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
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--markers", type=int, default=128, help="per batch")
    parser.add_argument("--beamlets", type=int, default=2000)
    parser.add_argument("--bbnbi-markers", type=int, default=50000)
    parser.add_argument("--cpu-time", type=float, default=600.0)
    args = parser.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    args.ascot5 = args.ascot5.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    library = build_library(args.work)
    born = births(args)
    births_of = ascot5.load_results(births_record(born))
    settings = {
        "ascot5": births_of["settings"]["ascot5"],
        "freeofcharge": births_of["settings"]["freeofcharge"],
        "births": births_of["id"],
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
            results.append(batch(args, field, seed, settings, born, library))
            orbits = results[-1]["orbits"]
            print(
                f"{field:g} T, batch {seed}: {orbits['fast_ion_current'] / 1e3:.1f} kA, "
                f"{orbits['wall_time']:.0f} s, {orbits['end_conditions']}",
                flush=True,
            )
    ascot5.save_results(args.out, {"settings": settings, "batches": results})
    print(f"written {args.out}")
    if args.batches < 2 or len(args.fields) < 2:
        print("no limit: it needs at least two batches and two fields")
        return
    ours = ascot5.run_freeofcharge(ascot5.benchmark_case())
    for name, reference in (("orbits", ours), ("local", ours["local"])):
        scan = ascot5.orbit_width_limit(results, run=name)
        rows = zip(
            scan["toroidal_field"], scan["current"], scan["current_error"], strict=True
        )
        for value, current, error in rows:
            print(f"{name}, {value:g} T: {current / 1e3:.1f} +- {error / 1e3:.1f} kA")
        print(
            f"{name}, zero orbit width: {scan['limit'] / 1e3:.1f} +- "
            f"{scan['limit_error'] / 1e3:.1f} kA, "
            f"freeofcharge {reference['fast_ion_current'] / 1e3:.1f} kA"
        )


if __name__ == "__main__":
    main()
