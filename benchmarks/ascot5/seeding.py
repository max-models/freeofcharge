"""Run ASCOT5 with a random seed of our choice.

``ascot5_main`` starts its random numbers from the seed 0 in every run and has no
option for it, so two runs share their random numbers unless the threads happen to
mix them. ``srand48.c`` replaces that seed without a change to ASCOT5. It needs
Linux, a C compiler and an ASCOT5 built with its default random numbers (drand48);
elsewhere the run is refused, not left with the seed 0.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent / "srand48.c"


def random_seed(batch: int) -> int:
    """Return the 32-bit seed of batch number ``batch``.

    Hashed, as the streams of consecutive ``srand48`` seeds are not independent
    of each other: of three in a row, one follows from the other two.
    """
    return int(np.random.SeedSequence(batch).generate_state(1)[0])


def build_library(work: Path) -> Path:
    """Compile ``srand48.c`` into ``work`` and return the library."""
    library = work.resolve() / "srand48.so"
    compiler = os.environ.get("CC", "cc")
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-O2", "-o", str(library), str(SOURCE)],
        check=True,
    )
    return library


def run_seeded(command: list[str], seed: int, library: Path) -> float:
    """Run ``command`` with ``seed`` in place of ASCOT5's 0, return the wall time [s].

    Fails on a non-zero exit, and if the program did not take the seed.
    """
    record = library.with_name("seed_used")
    record.unlink(missing_ok=True)
    preload = [str(library), os.environ.get("LD_PRELOAD", "")]
    env = os.environ | {
        "LD_PRELOAD": ":".join(filter(None, preload)),
        "ASCOT5_SEED": str(seed),
        "ASCOT5_SEED_RECORD": str(record),
    }
    start = time.perf_counter()
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, env=env)
    seconds = time.perf_counter() - start
    if not record.exists() or int(record.read_text()) != seed:
        raise RuntimeError(
            f"{command[0]} did not take the random seed {seed}: this needs Linux "
            "and an ASCOT5 built with its default random numbers (no RANDOM=...)"
        )
    return seconds
