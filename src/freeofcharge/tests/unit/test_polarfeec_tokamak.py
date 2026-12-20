"""PolarFEEC equilibria beyond GVEC/DESC: analytic and G-EQDSK tokamaks."""

import numpy as np
import pytest

from freeofcharge import MagneticEquilibrium

pytest.importorskip("polarfeec")

from freeofcharge.equilibrium import Equilibrium  # noqa: E402
from freeofcharge.polarfeec_equilibrium import PolarFEECEquilibrium  # noqa: E402


@pytest.fixture(scope="module")
def torus():
    """The analytic circular large-aspect-ratio tokamak of PolarFEEC."""
    return PolarFEECEquilibrium.from_circular_torus(
        major=3.0, minor=0.6, B0=1.0, iota=0.8
    )


def test_circular_torus_is_a_magnetic_equilibrium(torus):
    assert isinstance(torus, MagneticEquilibrium)
    assert torus.radial_coordinate == "toroidal"
    assert not torus.has_wall
    assert torus.nfp == 1
    axis = np.array([3.0, 0.0, 0.0])
    np.testing.assert_allclose(
        np.linalg.norm(torus.field_at(axis)), 1.0, rtol=1e-8
    )
    inside = np.array([[3.3, 0.2, 0.1]])
    rho = torus.rho_at(inside)
    assert 0.0 < rho[0] < 1.0
    assert np.all(np.isfinite(torus.field_at(inside)))
    outside = np.array([[4.0, 0.0, 0.0]])
    assert np.isinf(torus.rho_at(outside)[0])
    assert np.all(np.isnan(torus.field_at(outside)))


def test_circular_torus_flux_surfaces(torus):
    edges = np.linspace(0.0, 1.0, 6)
    shells = torus.flux_surfaces(edges)
    major, minor = 3.0, 0.6
    np.testing.assert_allclose(
        np.sum(shells.volume), 2.0 * np.pi**2 * major * minor**2, rtol=1e-6
    )
    np.testing.assert_allclose(
        np.sum(shells.area), np.pi * minor**2, rtol=1e-5
    )
    np.testing.assert_allclose(shells.safety_factor, 1.0 / 0.8, rtol=1e-8)
    dataset = shells.to_dataset()
    assert dataset.attrs["radial_coordinate"] == "toroidal"


def test_from_geqdsk_dispatches(tmp_path):
    equilibrium = Equilibrium.solovev(
        major_radius=3.0,
        minor_radius=0.6,
        elongation=1.2,
        toroidal_field=1.0,
        q_axis=1.0,
    )
    path = tmp_path / "g000001.01000"
    equilibrium.to_geqdsk(path)
    options = {
        "edge": 0.95,
        "poloidal_modes": 8,
        "radial_cells": 8,
        "grading": 1.0,
        "degree": 3,
        "profile_cells": 6,
        "checks": False,
    }
    loaded = PolarFEECEquilibrium.from_geqdsk(path, **options)
    through_file = PolarFEECEquilibrium.from_file(path, **options)
    for candidate in (loaded, through_file):
        assert isinstance(candidate, MagneticEquilibrium)
        assert candidate.radial_coordinate == "toroidal"
        assert candidate.nfp == 1
        point = np.array([[3.2, 0.0, 0.0]])
        assert 0.0 < candidate.rho_at(point)[0] < 1.0
        assert np.all(np.isfinite(candidate.field_at(point)))
    np.testing.assert_allclose(
        loaded.rho_at(np.array([[3.2, 0.0, 0.0]])),
        through_file.rho_at(np.array([[3.2, 0.0, 0.0]])),
        rtol=1e-12,
    )
    edges = np.linspace(0.0, 1.0, 4)
    shells = loaded.flux_surfaces(edges, field_points=(16, 4), radial_points=4)
    assert np.all(shells.volume > 0.0)
    assert np.all(np.isfinite(shells.safety_factor))
