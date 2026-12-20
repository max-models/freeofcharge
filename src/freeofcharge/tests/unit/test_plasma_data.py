"""freeofcharge's profile and distribution datasets in plasma-data's output layout."""

import numpy as np
import plasma_data
import pytest

import freeofcharge as foc
from freeofcharge.distribution import distribution_moments, slowing_down_distribution
from freeofcharge.run import run_nbi


@pytest.fixture(scope="module")
def case():
    equilibrium = foc.Equilibrium.solovev(
        3.0, 0.9, 1.6, 2.5, 1.2, wall_psi_n=1.3, points=65
    )
    plasma = foc.Plasma.parabolic(5e19, 5e3, ions={"D": (2, 1, 1.0)})
    origin, direction = foc.tangential_injection(2.9, 6.0)
    beam = foc.NeutralBeam.gaussian(
        origin,
        direction,
        100e3,
        5e6,
        width=0.1,
        divergence=0.01,
        markers=120,
        seed=1,
    )
    rho_edges = np.linspace(0.0, 1.0, 6)
    surfaces = equilibrium.flux_surfaces(rho_edges)
    deposition = foc.deposit(
        beam,
        equilibrium,
        plasma,
        step=0.03,
        births_per_marker=1,
        rho_edges=rho_edges,
        seed=2,
    )
    return equilibrium, plasma, beam, surfaces, deposition


def _assert_output(dataset):
    assert plasma_data.validate(dataset) == []
    assert dataset.attrs["Conventions"] == plasma_data.FORMAT
    for key in plasma_data.PROVENANCE:
        assert key in dataset.attrs
    assert dataset.rho.attrs["units"] == "1"


def test_profiles_follow_the_output_layout(case, tmp_path):
    _, plasma, _, surfaces, deposition = case
    steady = foc.slow_down(deposition, plasma, surfaces)
    _assert_output(deposition.to_dataset())
    for dataset in (
        deposition.to_dataset(surfaces),
        steady.to_dataset(),
        steady.to_dataset(surfaces),
    ):
        _assert_output(dataset)
    profiles = steady.to_dataset(surfaces)
    assert "volume" in profiles
    assert profiles.volume.attrs["units"] == "m^3"
    assert profiles.fast_ion_density.attrs["units"] == "1/m^3"
    assert profiles.fast_ion_pressure.attrs["units"] == "Pa"
    assert profiles.current_density.attrs["units"] == "A/m^2"
    # the totals check against the shell volumes
    heating = float((profiles.heating_density * profiles.volume).sum())
    assert heating == pytest.approx(
        float(steady.electron_heating.sum() + steady.ion_heating.sum()), rel=1e-12
    )
    path = plasma_data.write(profiles, tmp_path / "profiles.nc")
    back = plasma_data.read(path)
    assert back.attrs["code"] == "freeofcharge"
    assert back.rho.attrs["radial_coordinate"] == "poloidal"


def test_distribution_is_on_rho_energy_pitch(case, tmp_path):
    _, plasma, _, surfaces, deposition = case
    dataset = slowing_down_distribution(
        deposition, plasma, surfaces, energy_bins=24, pitch_bins=8
    )
    assert plasma_data.validate(dataset) == []
    assert dataset.attrs["Conventions"] == plasma_data.FORMAT
    assert dataset.f.dims == ("rho", "energy", "pitch")
    assert dataset.f.attrs["units"] == "1/(m^3 eV)"
    assert dataset.volume.attrs["units"] == "m^3"
    assert dataset.rho_edge.attrs["units"] == "1"
    assert dataset.energy_edge.attrs["units"] == "eV"
    assert dataset.pitch_edge.attrs["units"] == "1"
    assert plasma_data.validate(distribution_moments(dataset)) == []
    path = plasma_data.write(dataset, tmp_path / "distribution.nc")
    assert plasma_data.read(path).f.dims == ("rho", "energy", "pitch")


def test_run_nbi_output_follows_the_layout(case):
    equilibrium, plasma, beam, surfaces, _ = case
    dataset = run_nbi(
        equilibrium,
        plasma,
        beam,
        surfaces=surfaces,
        step=0.03,
        markers=30,
        seed=3,
    )
    _assert_output(dataset)
    assert dataset.attrs["code"] == "freeofcharge"
    assert dataset.attrs["parameters"] == ""
