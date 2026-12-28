import numpy as np
import pytest
from maybempi import SerialComm
from plasmacoll import ParticleArrays

from freeofcharge import (
    ConstantStopping,
    Equilibrium,
    IonSpecies,
    NeutralBeam,
    Plasma,
    deposit,
    slow_down,
    tangential_injection,
)

R0, A = 3.0, 0.9
R_INNER = np.sqrt(2 * R0**2 - (R0 + A) ** 2)


@pytest.fixture(scope="module")
def equilibrium():
    return Equilibrium.solovev(R0, A, 1.6, 2.5, 1.2, wall_psi_n=1.3)


def flat_plasma(ne=5e19, te=5e3):
    rho = np.array([0.0, 1.0])
    return Plasma(
        rho=rho,
        ne=np.full(2, ne),
        te=np.full(2, te),
        ti=np.full(2, te),
        ions={"D": IonSpecies(2, 1, np.full(2, ne))},
    )


def pencil(origin, direction, energy=100e3, rate=1.0e20, mass_number=2):
    direction = np.asarray(direction, float) / np.linalg.norm(direction)
    speed = np.sqrt(2 * energy * 1.602176634e-19 / (mass_number * 1.66053906660e-27))
    markers = ParticleArrays(
        np.array([origin], float), np.array([speed * direction]), np.array([rate])
    )
    return NeutralBeam(markers, mass_number)


def test_radial_pencil_matches_the_slab_attenuation(equilibrium):
    sigma, ne = 2.0e-20, 5e19
    beam = pencil([R0 + A + 0.3, 0.0, 0.0], [-1.0, 0.0, 0.0])
    result = deposit(
        beam, equilibrium, flat_plasma(ne), ConstantStopping(sigma), step=0.05, seed=1
    )
    chord = (R0 + A) - R_INNER  # the line stops at the inboard wall
    tau = ne * sigma * chord
    # the revolved boundary polygon approximates the flux surface (256 vertices)
    assert -np.log(result.shine_through_fraction) == pytest.approx(tau, rel=1e-4)
    assert result.absorbed_power + result.shine_through_power == pytest.approx(
        result.injected_power, rel=1e-12
    )
    coarse = deposit(
        beam, equilibrium, flat_plasma(ne), ConstantStopping(sigma), step=0.5, seed=1
    )
    assert coarse.shine_through_fraction == pytest.approx(
        result.shine_through_fraction, rel=1e-10
    )


def test_radial_pencil_hits_the_inboard_wall(equilibrium):
    beam = pencil([R0 + A + 0.3, 0.0, 0.0], [-1.0, 0.0, 0.0])
    result = deposit(
        beam, equilibrium, flat_plasma(), ConstantStopping(1e-20), step=1e-3
    )
    wall_inner = equilibrium.wall.vertices[:, 0].min()
    hit = np.asarray(result.wall_hits.positions)[0]
    assert np.hypot(hit[0], hit[1]) == pytest.approx(wall_inner, abs=2e-3)
    assert float(
        result.wall_hits.weights[0]
    ) * 100e3 * 1.602176634e-19 == pytest.approx(result.shine_through_power, rel=1e-12)


def test_without_a_wall_the_line_crosses_the_plasma_twice():
    equilibrium = Equilibrium.solovev(R0, A, 1.6, 2.5, 1.2, wall_psi_n=None)
    sigma, ne = 1.0e-20, 5e19
    beam = pencil([R0 + A + 0.3, 0.0, 0.0], [-1.0, 0.0, 0.0])
    result = deposit(
        beam, equilibrium, flat_plasma(ne), ConstantStopping(sigma), step=0.05
    )
    assert result.wall_hits is None
    tau = ne * sigma * 2 * ((R0 + A) - R_INNER)
    assert -np.log(result.shine_through_fraction) == pytest.approx(tau, rel=1e-4)


@pytest.mark.slow
def test_births_sample_the_deposition_profile(equilibrium):
    plasma = Plasma.parabolic(6e19, 4e3, ions={"D": (2, 1, 1.0)})
    origin, direction = tangential_injection(R0 - 0.2, R0 + 3 * A)
    beam = NeutralBeam.gaussian(
        origin, direction, 80e3, 2e6, width=0.1, divergence=0.01, markers=4000, seed=3
    )
    result = deposit(
        beam,
        equilibrium,
        plasma,
        births_per_marker=5,
        step=5e-3,
        seed=4,
        rho_edges=np.linspace(0, 1, 11),
    )
    weights = np.asarray(result.births.weights)
    assert weights.sum() == pytest.approx(result.birth_rate.sum(), rel=1e-10)
    sampled, _ = np.histogram(
        np.asarray(result.birth_rho), bins=result.rho_edges, weights=weights
    )
    share = result.birth_rate / result.birth_rate.sum()
    np.testing.assert_allclose(sampled / weights.sum(), share, atol=0.015)
    # a birth lies at most half a step beyond the boundary
    assert np.all(np.asarray(result.birth_rho) <= 1.01)


def test_power_balance_with_suzuki(equilibrium):
    plasma = Plasma.parabolic(
        5e19, 5e3, ions={"D": (2, 1, 0.9), "C": (12, 6, 1.0 / 60.0)}
    )
    origin, direction = tangential_injection(R0, R0 + 3 * A)
    beam = NeutralBeam.gaussian(
        origin, direction, 100e3, 5e6, width=0.1, divergence=0.01, markers=500, seed=5
    )
    result = deposit(beam, equilibrium, plasma, step=5e-3, seed=6)
    assert result.injected_power == pytest.approx(5e6, rel=1e-12)
    assert result.power.sum() == pytest.approx(result.absorbed_power, rel=1e-10)
    assert result.absorbed_power + result.shine_through_power == pytest.approx(
        5e6, rel=1e-12
    )
    assert 0.0 < result.shine_through_fraction < 0.5


def test_slowing_down_conserves_the_absorbed_power(equilibrium):
    plasma = Plasma.parabolic(5e19, 5e3, ions={"D": (2, 1, 1.0)})
    origin, direction = tangential_injection(R0, R0 + 3 * A)
    beam = NeutralBeam.gaussian(
        origin, direction, 100e3, 5e6, width=0.1, divergence=0.01, markers=1000, seed=7
    )
    result = deposit(
        beam, equilibrium, plasma, step=5e-3, seed=8, rho_edges=np.linspace(0, 1, 21)
    )
    surfaces = equilibrium.flux_surfaces(result.rho_edges)
    steady = slow_down(result, plasma, surfaces)
    heating = steady.electron_heating.sum() + steady.ion_heating.sum()
    assert heating == pytest.approx(result.absorbed_power, rel=1e-10)
    assert steady.driven_current > 0.0  # co-injection, along B
    assert np.all(
        np.abs(steady.current_density) <= np.abs(steady.fast_ion_current_density)
    )
    assert steady.stored_energy > 0.0
    import plasma_data

    assert plasma_data.validate(result.to_dataset(surfaces)) == []
    profiles = steady.to_dataset(surfaces)
    assert plasma_data.validate(profiles) == []
    np.testing.assert_allclose(
        profiles.heating_density.sel(species="ions"),
        steady.ion_heating / surfaces.volume,
    )
    assert profiles.heating_density.attrs["units"] == "W/m^3"
    assert "heating_density" not in steady.to_dataset()


def test_slowing_down_needs_the_same_shells(equilibrium):
    plasma = Plasma.parabolic(5e19, 5e3, ions={"D": (2, 1, 1.0)})
    beam = pencil([R0 + A + 0.3, 0.0, 0.0], [-1.0, 0.0, 0.0])
    result = deposit(beam, equilibrium, plasma, step=5e-3)
    with pytest.raises(ValueError, match="shells"):
        slow_down(result, plasma, equilibrium.flux_surfaces(np.linspace(0, 1, 5)))


def test_deposition_matches_the_ray_casting_reference():
    """Numbers of the ray-casting boundary and wall tests, before the fast path."""
    equilibrium = Equilibrium.solovev(6.2, 1.8, 1.7, 5.3)
    plasma = Plasma.parabolic(1e20, 2e4, ions={"D": (2, 1, 0.96), "He": (4, 2, 0.02)})
    origin, direction = tangential_injection(5.3, 12.0)
    beam = NeutralBeam.gaussian(
        origin, direction, 1e6, 16.5e6, width=0.3, divergence=0.005, markers=200, seed=1
    )
    dep = deposit(beam, equilibrium, plasma, step=0.02, births_per_marker=1, seed=2)
    assert dep.shine_through_power == pytest.approx(13789.559891159373, rel=1e-12)
    assert dep.absorbed_power == pytest.approx(16486210.440108838, rel=1e-12)
    assert float(np.asarray(dep.birth_rate)[10]) == pytest.approx(
        2.692562296442419e18, rel=1e-12
    )


@pytest.mark.slow
def test_births_and_wall_hits_point_back_to_their_markers(equilibrium):
    plasma = Plasma.parabolic(2e19, 5e3, ions={"D": (2, 1, 1.0)})
    origin, direction = tangential_injection(R0, R0 + 3 * A)
    beam = NeutralBeam.gaussian(
        origin, direction, 100e3, 5e6, width=0.1, divergence=0.01, markers=300, seed=5
    )
    beam.beamlet = np.arange(300) % 5
    result = deposit(
        beam,
        equilibrium,
        plasma,
        step=5e-3,
        births_per_marker=2,
        seed=6,
        chunk_points=40_000,
    )
    velocities = np.asarray(beam.markers.velocities)
    weights = np.asarray(beam.markers.weights)
    transmission = np.asarray(result.transmission)
    # a birth and a wall hit fly on with their marker's velocity and share its stream
    assert np.array_equal(
        np.asarray(result.births.velocities), velocities[result.birth_marker]
    )
    assert np.allclose(
        np.asarray(result.births.weights),
        (weights * (1 - transmission))[result.birth_marker] / 2,
    )
    assert np.array_equal(
        np.asarray(result.wall_hits.velocities), velocities[result.wall_hit_marker]
    )
    assert np.allclose(
        np.asarray(result.wall_hits.weights),
        (weights * transmission)[result.wall_hit_marker],
    )
    assert np.asarray(result.marker_power).sum() == pytest.approx(5e6, rel=1e-12)
    # beamlet by beamlet: what each injects, deposits and shines through
    by_beamlet = result.beamlet_powers()
    assert list(by_beamlet.beamlet.values) == [0, 1, 2, 3, 4]
    assert by_beamlet.identical(result.beamlet_powers(SerialComm()))
    assert np.allclose(by_beamlet.injected_power, 1e6)
    assert float(by_beamlet.absorbed_power.sum()) == pytest.approx(
        result.absorbed_power, rel=1e-10
    )
    assert float(by_beamlet.shine_through_power.sum()) == pytest.approx(
        result.shine_through_power, rel=1e-10
    )
    assert np.allclose(
        by_beamlet.shine_through_fraction,
        by_beamlet.shine_through_power / by_beamlet.injected_power,
    )
    # joined depositions keep counting the markers on
    both = type(result).combine([result, result])
    assert np.array_equal(both.beamlet, np.tile(beam.beamlet, 2))
    assert np.array_equal(
        both.birth_marker[len(result.birth_marker) :], result.birth_marker + 300
    )
    assert np.array_equal(
        both.wall_hit_marker[len(result.wall_hit_marker) :],
        result.wall_hit_marker + 300,
    )
    assert np.allclose(both.beamlet_powers().injected_power, 2e6)
    beam.beamlet = None
    with pytest.raises(ValueError, match="no beamlet index"):
        deposit(
            beam, equilibrium, plasma, step=2e-2, births_per_marker=0
        ).beamlet_powers()


def test_the_atom_mass_sets_the_power_not_the_stopping(equilibrium):
    plasma = flat_plasma()
    light = pencil((R0 + 2 * A, 0.0, 0.0), (-1.0, 0.0, 0.0))
    heavy = NeutralBeam(light.markers, 2, 2.014 * 1.66053906660e-27)
    a = deposit(light, equilibrium, plasma, step=5e-3, births_per_marker=0)
    b = deposit(heavy, equilibrium, plasma, step=5e-3, births_per_marker=0)
    # the same speed: the same attenuation; 0.7 % more mass: 0.7 % more power
    assert b.shine_through_fraction == pytest.approx(
        a.shine_through_fraction, rel=1e-12
    )
    assert b.injected_power == pytest.approx(1.007 * a.injected_power, rel=1e-12)
    assert b.mass == heavy.mass and a.mass == pytest.approx(2 * 1.66053906660e-27)
    with pytest.raises(ValueError, match="different atom masses"):
        type(a).combine([a, b])


def test_the_births_are_beam_markers_that_carry_the_absorbed_power(equilibrium):
    import plasma_data

    plasma = Plasma.parabolic(2e19, 5e3, ions={"D": (2, 1, 1.0)})
    origin, direction = tangential_injection(R0, R0 + 3 * A)
    beam = NeutralBeam.gaussian(
        origin, direction, 100e3, 5e6, width=0.1, divergence=0.01, markers=200, seed=5
    )
    beam.beamlet = np.arange(200) % 4
    result = deposit(beam, equilibrium, plasma, step=5e-3, births_per_marker=3, seed=6)
    births = result.births_dataset()
    assert plasma_data.validate_beam_markers(births) == []
    assert births.attrs["frame"] == "machine" and births.attrs["states"] == ["+"]
    assert births.sizes["marker"] == 600
    assert float(births.power.sum()) == pytest.approx(result.absorbed_power, rel=1e-12)
    np.testing.assert_array_equal(births.rho, np.asarray(result.birth_rho))
    np.testing.assert_array_equal(births.pitch, np.asarray(result.birth_pitch))
    np.testing.assert_array_equal(births.beamlet, beam.beamlet[result.birth_marker])
    # without beamlets on the beam, the births carry none
    beam.beamlet = None
    plain = deposit(beam, equilibrium, plasma, step=5e-3, seed=6).births_dataset()
    assert "beamlet" not in plain and plain.attrs["source"].startswith("freeofcharge")
