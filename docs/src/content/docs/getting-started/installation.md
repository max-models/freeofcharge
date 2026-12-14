---
title: Installation
description: Install freeofcharge and its max-models dependencies.
---

freeofcharge needs Python 3.10 or newer. Install it from GitHub with pip:

```bash
pip install "freeofcharge @ git+https://github.com/max-models/freeofcharge"
```

or, for development, clone the repository and install it with [uv](https://docs.astral.sh/uv/)
(`make install` runs `uv sync --extra dev` and installs the pre-commit hooks) or pip:

```bash
git clone https://github.com/max-models/freeofcharge
cd freeofcharge
pip install -e ".[dev]"
```

## Dependencies

Besides NumPy, SciPy and xarray, freeofcharge is built on the max-models building blocks,
which pip installs with it:

| Package                                                     | Used for                                                       | Installed from        |
| ----------------------------------------------------------- | -------------------------------------------------------------- | --------------------- |
| [cunumpy](https://github.com/max-models/cunumpy)            | arrays on NumPy or CuPy                                        | PyPI                  |
| [maybempi](https://github.com/max-models/maybempi)          | MPI when launched with `mpiexec`, a serial stand-in otherwise | PyPI                  |
| [plasmacoll](https://github.com/max-models/plasmacoll)      | the markers (`ParticleArrays`), random streams and constants  | GitHub, `devel`       |
| [simgeometry](https://github.com/max-models/simgeometry)    | the grid and the boundary and wall polygons                   | GitHub, `devel`       |
| [scope-profiler](https://github.com/max-models/scope-profiler) | the profiling regions (`freeofcharge.*`, off by default)    | PyPI                  |

plasmacoll and simgeometry come from their `devel` branches on GitHub, so pip needs `git`.

The hand-off with a beamline model is optional: `pip install 'freeofcharge[markers]'` adds
[takeout](https://github.com/max-models/takeout), the owner of the beam-marker layout that
`NeutralBeam.from_dataset` reads and of the field maps `stray_field_map` writes;
`'freeofcharge[chain]'` adds beamtracer, carafe and tree-d-3d for the injector chain and the
beamline stage (`freeofcharge.beamline`).

## GPUs and MPI

The arrays live on the cunumpy backend. To run on a GPU, install CuPy and select its
backend before importing freeofcharge:

```bash
export CUNUMPY_BACKEND=cupy
```

With MPI (install `mpi4py`), pass a communicator as `comm=` to `NeutralBeam.gaussian`,
`deposit` and `slow_down`: each rank draws and traces its own markers, and the profiles are
summed over the ranks once.

The marker-heavy stages are the ones that gain: `deposit` (the stopping along every line)
and the torque. The geometry (`flux_surfaces`, cached per equilibrium and shells), the
pitch-angle eigenmodes (cached on the surfaces) and the stopping table stay on the host,
where a few hundred small points are cheaper than as many tiny GPU launches. The neutron
rates' reactivity table is on the host too. `benchmarks/gpu/benchmark.py --compare` times
the stages on both backends; on a laptop with an RTX PRO 4000 the deposition of the
ITER-like case (5000 markers, 2 cm steps) is about 50 times faster, the slowing down about
10 times warm.

## Compiled kernels

The coils' Biot–Savart field and the distance to the filaments (`CoilSet.field_at`,
`CoilSet.distance_at`) are cunumpy kernels with Pyccel, NumPy and CUDA versions. With
[Pyccel](https://github.com/pyccel/pyccel) installed (it is in the `test` extra; it needs a
C compiler, and building it may need gfortran) the Pyccel version is compiled on its first
call and kept in `~/.cache/freeofcharge/kernels` (or `FREEOFCHARGE_KERNEL_CACHE`), built
with OpenMP unless `FREEOFCHARGE_OPENMP=0`; without Pyccel the NumPy version runs, and on
CuPy arrays the CUDA version.

## Optional extras

| Extra  | Installs                                                         |
| ------ | ---------------------------------------------------------------- |
| `test` | `pytest`, `pytest-cov` and Pyccel                                |
| `docs` | the notebook runner, griffe, matplotlib and plasma-plots          |
| `dev`  | ruff, pyright, pre-commit and JupyterLab, plus `test` and `docs` |
| `struphy` | Struphy, for `StruphyEquilibrium`; compile its kernels once with `struphy compile` (needs `gfortran`) |

```bash
pip install -e ".[docs]"   # to run the tutorials and examples
```
