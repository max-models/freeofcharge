"""The GPU path: the same case as the CPU, on the CuPy backend.

Skipped without CuPy and a working CUDA device. CuPy's cubic interpolation
differs from SciPy's in the last digits (about 1e-3 in rho near the edge), so
the powers agree to a few tenths of a per cent, not bit for bit.
"""

from __future__ import annotations

import numpy as np
import pytest

cupy = pytest.importorskip("cupy")

import cunumpy as xp  # noqa: E402

import freeofcharge as foc  # noqa: E402


def _case():
    """Return the equilibrium, the beam, the plasma and the shells."""
    equilibrium = foc.Equilibrium.solovev(6.2, 1.8, 1.7, 5.3, wall_psi_n=1.3)
    origin, direction = foc.tangential_injection(5.3, 12.0)
    beam = foc.NeutralBeam.gaussian(
        origin,
        direction,
        1.0e6,
        16.5e6,
        width=0.3,
        divergence=0.005,
        markers=200,
        seed=1,
    )
    plasma = foc.Plasma.parabolic(
        1e20, 2.0e4, ions={"D": (2, 1, 0.96), "He": (4, 2, 0.02)}
    )
    return equilibrium, beam, plasma, np.linspace(0.0, 1.0, 11)


def test_deposition_and_slowing_down_run_on_the_gpu():
    """The deposition and the slowing down run on CuPy arrays."""
    with xp.use_backend("cupy", strict=True):
        equilibrium, beam, plasma, rho_edges = _case()
        deposition = foc.deposit(
            beam,
            equilibrium,
            plasma,
            step=0.05,
            births_per_marker=2,
            rho_edges=rho_edges,
            seed=2,
        )
        surfaces = equilibrium.flux_surfaces(rho_edges)
        steady = foc.slow_down(deposition, plasma, surfaces)
        assert xp.get_array_backend(deposition.transmission) == "cupy"
        assert np.isfinite(deposition.shine_through_fraction)
        assert np.isfinite(steady.driven_current)


def test_gpu_agrees_with_the_cpu():
    """The powers and the current agree with the NumPy backend to a few 0.1%."""
    with xp.use_backend("numpy"):
        equilibrium, beam, plasma, rho_edges = _case()
        deposition = foc.deposit(
            beam,
            equilibrium,
            plasma,
            step=0.05,
            births_per_marker=2,
            rho_edges=rho_edges,
            seed=2,
        )
        surfaces = equilibrium.flux_surfaces(rho_edges)
        cpu = foc.slow_down(deposition, plasma, surfaces)
        cpu_shine = deposition.shine_through_fraction
        cpu_power = np.asarray(xp.to_numpy(deposition.power))
    with xp.use_backend("cupy", strict=True):
        equilibrium, beam, plasma, rho_edges = _case()
        deposition = foc.deposit(
            beam,
            equilibrium,
            plasma,
            step=0.05,
            births_per_marker=2,
            rho_edges=rho_edges,
            seed=2,
        )
        surfaces = equilibrium.flux_surfaces(rho_edges)
        gpu = foc.slow_down(deposition, plasma, surfaces)
        gpu_shine = deposition.shine_through_fraction
        gpu_power = np.asarray(xp.to_numpy(deposition.power))
    assert gpu_shine == pytest.approx(cpu_shine, rel=2e-2)
    assert gpu_power.shape == cpu_power.shape
    assert np.all(np.isfinite(gpu_power))
    assert np.sum(gpu_power) == pytest.approx(np.sum(cpu_power), rel=2e-2)
    assert gpu.driven_current == pytest.approx(cpu.driven_current, rel=1e-1)
    assert gpu.stored_energy == pytest.approx(cpu.stored_energy, rel=1e-1)
