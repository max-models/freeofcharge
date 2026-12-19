---
title: Chain test
description: The injector chain run end to end against the releases and the devel branches of the packages it joins.
---

The injector chain (`freeofcharge.chain`, `examples/injector_chain.py`) joins several
max-models packages: the source is a globalplasma global model, the slit beamlet uses
tree-d-3d and simgeometry, the gas neutralizer plasmacoll's charge states, and the plasma
freeofcharge itself. The chain test, `src/freeofcharge/tests/integration`, runs it end to
end at a small size (two RF powers, three perveances, 200 beam markers; a few seconds), so
that a release of one package that no longer fits the others shows up.

## What it checks

- **The stages run**: source, slit optics, gas neutralizer, duct and plasma.
- **The interfaces between them**:
  - species named by formula (`"e"`, `"D2"`, `"D"`, `"D2+"` in fluidplasma) and the
    charge states in plasmacoll's order (`"-"`, `"0"`, `"+"`, the neutral share second);
  - units: temperatures in eV, not K; the chain's Bohm flux from $T_e$ in eV against
    fluidplasma's D2+ wall loss; marker energies in eV and weights in atoms/s that carry
    the beam power;
  - shapes: one divergence and transmitted share per perveance, `(N, 3)` positions and
    velocities and `(N,)` weights of plasmacoll's `ParticleArrays`, one value per shell;
  - the source's perveance inside the range the optics scan covers.
- **The results add up**: positive currents and powers, shares in [0, 1], the electron
  power balance of the source, and the power bookkeeping from the accelerator to the
  heating (delivered below accelerated, absorbed plus shine-through equal to injected,
  heating equal to absorbed, the wall hits carrying the shine-through).

When a stage raises, the test fails with a `StageError` that names the stage, its package
and the installed version, for example
`stage 3 gas neutralizer (plasmacoll 0.3.0) raised TypeError: ...`; every interface
assertion starts with the two stages it joins (`fluidplasma -> source: ...`). The
workflow lists the installed versions and a table of the tests with these messages in the
run's summary.

## The beamline chain

A second module, `test_beamline_chain.py`, runs the stages after the accelerator as
beamtracer traces them (`freeofcharge.beamline`) and checks the hand-off between
beamtracer, plasma-data and freeofcharge, at a small size (12 beamlets of 80 markers; a few
seconds):

- **The stages run**: the beamline (beamlets, neutralizer, residual-ion dump, duct), the
  hand-off of the neutrals at the port, the plasma, and the stray field back into the duct.
- **The interfaces between them**:
  - the markers at the port in plasma-data's beam-marker layout (`validate_beam_markers`): the
    beamline frame, the mass in kg, velocities in m/s, weights in atoms/s that carry the
    power, the neutrals only, each with the index of its beamlet;
  - the placement of the beamline in the machine (`plasma_data.Placement`): the same markers
    whether beamtracer places them or freeofcharge does, the port at its major radius, the
    beam flying into the torus;
  - the stray field as a `plasma_data.FieldMap` in the beamline's frame, in tesla, read by
    beamtracer's `FieldRegion`.
- **The results add up**: the power on the parts of the beamline and at the port equal to
  the accelerated power, the injected power equal to the power at the port to 1e-12
  (the markers keep their mass), absorbed plus shine-through equal to injected, and every
  beamlet's power at the port found again in the deposition.

Its stages continue the numbering (`5 beamline`, `6 hand-off`, `7 plasma`,
`8 stray field`) and raise the same `StageError`.

Run both locally with

```bash
uv run pytest src/freeofcharge/tests/integration -v
```

## The workflow

The `Chain Test` workflow (`.github/workflows/chain_test.yml`) runs the test twice:

- **pypi**: the latest PyPI releases of plasmacoll, fluidplasma, simgeometry, cunumpy and
  the others, unpinned (no `uv.lock`, `UV_NO_SOURCES=true`). tree-d-3d has no PyPI release,
  so the slit optics stage is skipped and the beam line takes a fixed divergence of
  5 mrad. beamtracer has none either, so the beamline chain is skipped.
  Nor has fluidplasma under its new name, fluidplasma: until it has, the injector chain is
  skipped as well, and the job passes with a warning that no stage ran.
  picnic is not part of the chain; its hand-off is tested in picnic
  (`src/picnic/beamline/tests/test_port_markers.py`).
- **devel**: the devel branches from `[tool.uv.sources]` at their latest commits
  (`uv sync --extra test --upgrade`).

It runs every Monday at 05:00 UTC, on pull requests that change `src/freeofcharge`,
`pyproject.toml` or the workflow, by hand (Actions → Chain Test → Run workflow, or
`gh workflow run chain_test.yml --repo max-models/freeofcharge`), and when another package
sends a `package-released` event. Pull requests into `devel` run only the devel flavour: they
may need features of the other packages that are not released yet.

### Triggering it from a release

Each package's release workflow needs one step after "Publish to PyPI", and a token that
may dispatch events to freeofcharge: a fine-grained personal access token with access to
`max-models/freeofcharge` and the **Contents: Read and write** permission, stored as the
secret `CHAIN_TEST_TOKEN` in the package's repository (or once as an organization secret).

```yaml
      - name: Run the freeofcharge chain test
        if: steps.pypi-check.outputs.published != 'true'
        env:
          GH_TOKEN: ${{ secrets.CHAIN_TEST_TOKEN }}
          VERSION: ${{ steps.version.outputs.version }}
        run: |
          gh api repos/max-models/freeofcharge/dispatches \
            -f event_type=package-released \
            -f "client_payload[package]=${{ github.event.repository.name }}" \
            -f "client_payload[version]=$VERSION"
```

The step ids (`version`, `pypi-check`) are those of the max-models release template
(plasmacoll, fluidplasma, simgeometry, mpiarray, maybempi, tree-d-3d); in cunumpy's
`publish.yml` and scope-profiler's `publish-pypi.yml` take the version from their own
steps. The run waits up to ten minutes for the version to appear on PyPI before it
installs the releases.
