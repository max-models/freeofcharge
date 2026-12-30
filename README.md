# freeofcharge


<!-- README.md is generated from README.qmd: edit the .qmd and run `make readme`. -->

[![Tests](https://github.com/max-models/freeofcharge/actions/workflows/test_pytest.yml/badge.svg)](https://github.com/max-models/freeofcharge/actions/workflows/test_pytest.yml)
[![Static
analysis](https://github.com/max-models/freeofcharge/actions/workflows/static_analysis.yml/badge.svg)](https://github.com/max-models/freeofcharge/actions/workflows/static_analysis.yml)
[![Docs](https://github.com/max-models/freeofcharge/actions/workflows/docs.yml/badge.svg)](https://max-models.github.io/freeofcharge/)
[![codecov](https://codecov.io/gh/max-models/freeofcharge/branch/main/graph/badge.svg)](https://codecov.io/gh/max-models/freeofcharge)
[![PyPI](https://img.shields.io/pypi/v/freeofcharge.png)](https://pypi.org/project/freeofcharge/)
[![Python](https://img.shields.io/pypi/pyversions/freeofcharge.png)](https://pypi.org/project/freeofcharge/)

Neutral beams in tokamak plasmas: where a beam of fast hydrogen atoms is
ionised, how much shines through onto the wall, and where the fast ions
put their power and current as they slow down. Fast enough to sit inside
a design optimisation of the injector, which is what it is for: the last
stage of the max-models chain from the ion source through the
accelerator and the neutralizer (picnic, globalplasma) into the plasma.

- **Equilibrium** (`Equilibrium`): the poloidal flux on an (R, Z) grid,
  from a G-EQDSK file or the Solov’ev solution; the field,
  `rho = sqrt(psi_n)`, flux surfaces, shell volumes and aspect ratios;
  the plasma boundary and the first wall as simgeometry polygons.
- **Beam** (`NeutralBeam`): markers of fast atoms (positions,
  velocities, weights in atoms per second, a plasmacoll
  `ParticleArrays`), from any source or as Gaussian beams with core and
  halo divergence; `tangential_injection` for the beam axis.
- **Stopping** (`SuzukiStopping`): the beam-stopping fit of Suzuki et
  al. (1998) for H, D, T beams in hydrogen plasmas with He, B, C, N, O,
  Fe impurities, as in ASCOT5, whose results the tests reproduce to
  1e-10.
- **Deposition** (`deposit`): every marker a straight line, attenuated
  step by step; the birth profile on flux shells, sampled fast-ion
  births with their pitch, the shine-through and where it meets the
  wall.
- **Slowing down** (`slow_down`): classical (Stix) slowing down on the
  birth surface with a Coulomb logarithm per species: the heating of
  electrons and ions, the fast-ion density, pressure and energy, and the
  current of the orbits (trapped ions carry none, pitch-angle scattering
  averaged over the orbit), shielded by the electrons with Sauter’s
  trapped-electron correction. Checked against ASCOT5 on an ASDEX
  Upgrade-sized case.
- **Orbits** (`follow_orbits`): the births followed as guiding centres
  (a compiled RK4 kernel on the gridded field, in tokamaks and
  stellarators) with Monte Carlo Coulomb collisions that use the slowing
  down’s drags, until they thermalise or cross the wall: the same
  moments with finite orbit width, the losses and the wall loads.
- **Full orbits** (`follow_full_orbits`): fast ions with their gyration
  in the same field, without collisions (Boris steps in C++), to check
  the guiding centres.
- **Injector chain** (`freeofcharge.chain`, the `chain` extra): the
  stages before the plasma, from the other max-models codes: a
  globalplasma global model of the D- source, tree-d-3d slit optics
  (divergence against perveance), the plasmacoll gas neutralizer and the
  duct transmission. `examples/injector_chain.py` scans RF power and
  neutralizer gas against the neutral power, driven current and
  shine-through.
- **Beamline hand-off** (`NeutralBeam.from_dataset`): the neutrals a
  beamline model hands on at the port, beamtracer’s or picnic’s, in
  plasma-data’s beam-marker layout, placed in the machine with a
  `plasma_data.Placement`; they keep their mass and the index of their
  beamlet, so the deposition reports each aperture’s share
  (`Deposition.beamlet_powers`). `stray_field_map` gives the machine’s
  field back to the beamline as a field map in its frame.
- **Beamline** (`freeofcharge.beamline`, the `chain` extra): the beam
  from the grounded grid to the port traced by beamtracer (beamlets, gas
  neutralizer, residual-ion dump, duct with reionization), injected into
  the plasma (`inject`), and both as one design problem for beamtracer’s
  searches (`InjectorDesign`).

Arrays live on the cunumpy backend (NumPy or CuPy); with MPI (maybempi)
every rank traces its own markers and the profiles are summed once.
Results convert to xarray datasets in plasma-data’s output layout
(flux-surface profiles over `rho`, distributions over
`(rho, energy, pitch)`) for plasma-plots and code-to-code comparisons.

Not modelled: charge-exchange losses of fast ions, radial electric
fields, anomalous transport.

Documentation: <https://max-models.github.io/freeofcharge/>

## Example

``` python
import astropy.units as u
import freeofcharge as foc

# or foc.Equilibrium.from_geqdsk(path)
equilibrium = foc.Equilibrium.solovev(6.2 * u.m, 1.8 * u.m, 1.7, 5.3 * u.T)
plasma = foc.Plasma.parabolic(
    1e20 * u.m**-3, 20 * u.keV, ions={"D": (2, 1, 0.96), "He": (4, 2, 0.02)}
)
origin, direction = foc.tangential_injection(5.3 * u.m, 12 * u.m)
beam = foc.NeutralBeam.gaussian(
    origin,
    direction,
    1 * u.MeV,
    16.5 * u.MW,
    width=30 * u.cm,
    divergence=5 * u.mrad,
    markers=1000,
    seed=1,
)

deposition = foc.deposit(
    beam, equilibrium, plasma, step=2 * u.cm, births_per_marker=2, seed=2
)
surfaces = equilibrium.flux_surfaces(deposition.rho_edges)
steady = foc.slow_down(deposition, plasma, surfaces)
# 0.0008 and 0.59 MA
print(deposition.shine_through_fraction, steady.driven_current)
```

The [examples](https://max-models.github.io/freeofcharge/examples/) go
from the equilibrium through the beam, its stopping and the slowing down
to a design scan of the injector’s energy and aiming, checking each step
against closed forms and conservation laws.
`examples/iter_like_injection.py` scans the density and plots the
heating and current profiles.

## Install

With [uv](https://docs.astral.sh/uv/):

``` bash
make install    # uv sync --extra dev, plus the pre-commit hooks
```

Or with uv, in an environment with Python 3.10 or newer:

``` bash
uv sync          # the package
uv sync --extra dev   # with the test runner, docs tooling and linters
```

## Development

Formatting and linting use [ruff](https://docs.astral.sh/ruff/), type
checking [pyright](https://microsoft.github.io/pyright/), run by
[pre-commit](https://pre-commit.com/) and in CI:

``` bash
make lint     # the pre-commit hooks on every file, and pyright
make test     # pytest with coverage
```

Commit messages follow [Conventional
Commits](https://www.conventionalcommits.org/); see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Build docs

The documentation in `docs/` is an Astro + Starlight site: hand-written
pages, the notebooks in `tutorials/` executed and published as pages,
complete Python scripts in `examples/` published with their plots, and
the API reference generated from the docstrings with
[starlight-pydocs](https://ewels.github.io/starlight-pydocs/). It needs
Node 22 or newer.

``` bash
make docs-install     # npm packages and the Python docs extra
make docs-notebooks   # execute tutorials/*.ipynb and convert them to pages
make docs-examples    # run examples/*.py and publish their plots
make docs-dev         # live preview at http://localhost:4321/freeofcharge/
make docs-build       # the static site in docs/dist
```

## Build the README

`README.md` is rendered from `README.qmd` with
[Quarto](https://quarto.org/):

``` bash
make readme
```

## Releases

Before merging a release to `main`, update the version in
`pyproject.toml`, `src/freeofcharge/__init__.py` and `CITATION.cff`
(including its release date), and add the release notes to
`CHANGELOG.md`. The push to `main` creates a GitHub release with a
`vX.Y.Z` tag and publishes the package to PyPI with trusted publishing
(OIDC). The one-time PyPI and GitHub configuration is described in the
[publishing
tutorial](https://max-models.github.io/freeofcharge/development/publishing/).
