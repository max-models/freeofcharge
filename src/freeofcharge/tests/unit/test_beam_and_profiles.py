import numpy as np
import pytest
from maybempi import SerialComm
from plasmacoll import ParticleArrays

from freeofcharge import IonSpecies, NeutralBeam, Plasma, tangential_injection


def test_tangential_injection_is_tangent_to_its_radius():
    origin, direction = tangential_injection(5.3, 12.0, height=0.4, toroidal_angle=0.3)
    # distance of the line from the z axis
    closest = (
        origin
        - np.dot(origin[:2], direction[:2])
        / np.dot(direction[:2], direction[:2])
        * direction
    )
    assert np.hypot(closest[0], closest[1]) == pytest.approx(5.3)
    assert np.hypot(origin[0], origin[1]) == pytest.approx(12.0)
    assert origin[2] == 0.4
    phi_hat = np.array([-np.sin(0.3), np.cos(0.3), 0.0])
    assert np.dot(direction, phi_hat) == pytest.approx(1.0)


def test_tangential_injection_rejects_a_start_inside():
    with pytest.raises(ValueError):
        tangential_injection(5.0, 4.0)


def test_gaussian_beam_power_energy_and_divergence():
    beam = NeutralBeam.gaussian(
        [10.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        1e6,
        16.5e6,
        divergence=(0.004, 0.008),
        width=0.2,
        markers=40000,
        seed=1,
    )
    assert beam.power() == pytest.approx(16.5e6, rel=1e-12)
    np.testing.assert_allclose(np.asarray(beam.energies), 1e6, rtol=1e-12)
    d = np.asarray(beam.directions)
    # horizontal plane: y; vertical: z
    assert np.std(np.arctan2(d[:, 1], -d[:, 0])) == pytest.approx(0.004, rel=0.03)
    assert np.std(np.arctan2(d[:, 2], -d[:, 0])) == pytest.approx(0.008, rel=0.03)
    assert np.std(np.asarray(beam.markers.positions)[:, 1]) == pytest.approx(
        0.2, rel=0.03
    )


def test_gaussian_beam_halo():
    beam = NeutralBeam.gaussian(
        [0, 0, 0],
        [0, 0, 1],
        1e5,
        1e6,
        divergence=0.001,
        halo_fraction=0.2,
        halo_divergence=0.03,
        markers=20000,
        seed=2,
    )
    d = np.asarray(beam.directions)
    wide = np.abs(np.arctan2(d[:, 0], d[:, 2])) > 0.006
    assert wide.mean() == pytest.approx(0.2 * 0.84, abs=0.02)


def test_concatenate_needs_one_isotope():
    a = NeutralBeam.gaussian([0, 0, 0], [1, 0, 0], 1e5, 1e6, markers=10, seed=1)
    b = NeutralBeam.gaussian([0, 0, 0], [1, 0, 0], 5e4, 1e6, markers=10, seed=1)
    assert NeutralBeam.concatenate([a, b]).power() == pytest.approx(2e6)
    c = NeutralBeam.gaussian(
        [0, 0, 0], [1, 0, 0], 5e4, 1e6, mass_number=1, markers=10, seed=1
    )
    with pytest.raises(ValueError, match="isotopes"):
        NeutralBeam.concatenate([a, c])


def test_parabolic_plasma_is_quasineutral_with_zeff():
    plasma = Plasma.parabolic(
        1e20, 1e4, ions={"D": (2, 1, 0.9), "C": (12, 6, 1.0 / 60.0)}
    )
    assert float(plasma.zeff(0.3)) == pytest.approx(0.9 + 36 / 60.0)
    assert float(plasma.electron_density(1.2)) == 0.0
    assert float(plasma.electron_density(0.0)) == pytest.approx(1e20)


def test_plasma_rejects_charge_imbalance():
    rho = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="charge"):
        Plasma(
            rho,
            np.ones(2) * 1e19,
            np.ones(2),
            np.ones(2),
            {"D": IonSpecies(2, 1, np.ones(2) * 2e19)},
        )


DEUTERON_ATOM = 2.014 * 1.66053906660e-27


def beamline_dataset(num=6, **kwargs):
    """Markers as a beamline model hands them on (plasma-data's beam-marker layout)."""
    from plasma_data import beam_markers

    rng = np.random.default_rng(0)
    position = rng.normal(size=(3, num))
    velocity = np.vstack([np.full(num, 1e7), rng.normal(0, 1e4, (2, num))])
    return beam_markers(
        position,
        velocity,
        np.arange(1.0, num + 1) * 1e15,
        mass=DEUTERON_ATOM,
        state=["0", "+", "0", "-", "0", "0"][:num],
        **kwargs,
    )


def test_a_positive_ion_beam_hands_on_its_three_energy_components():
    """H0 atoms of the full, half and third energy keep their speeds and power."""
    from plasma_data import beam_markers

    proton, electron, ev = 1.67262192e-27, 9.1093837e-31, 1.602176634e-19
    masses = {"H+": proton, "H2+": 2 * proton + electron, "H0": proton + electron}
    share = np.array([1.0, 0.5, 1.0 / 3.0])
    speed = np.sqrt(2.0 * 55e3 * ev * share / masses["H0"])
    data = beam_markers(
        np.zeros((3, 4)),
        np.vstack([[*speed, speed[0]], np.zeros((2, 4))]),
        [3e18, 2e18, 1e18, 5e17],
        mass=masses,
        state=["H0", "H0", "H0", "H+"],
        states=list(masses),
        energy_component=["full", "half", "third", "full"],
        frame="machine",
    )
    beam = NeutralBeam.from_dataset(data, neutral="H0")
    assert beam.size == 3 and beam.mass_number == 1
    assert beam.mass == pytest.approx(proton + electron)
    power = 0.5 * beam.mass * speed**2 * np.array([3e18, 2e18, 1e18])
    assert beam.power() == pytest.approx(power.sum(), rel=1e-12)
    assert beam.power() == pytest.approx(float(data.power[:3].sum()), rel=1e-12)


def test_a_beam_from_a_beamline_dataset_keeps_the_neutrals():
    from plasma_data import Placement

    placement = Placement([3.0, 1.0, 0.0], [-1.0, 0.0, 0.0])
    data = beamline_dataset(placement=placement, beamlet=[0, 0, 1, 1, 2, 2])
    beam = NeutralBeam.from_dataset(data)
    neutral = np.array([0, 2, 4, 5])
    assert beam.mass_number == 2
    assert beam.size == 4
    assert np.allclose(
        np.asarray(beam.markers.positions), data.position.values[:, neutral].T
    )
    assert np.allclose(
        np.asarray(beam.markers.velocities), data.velocity.values[:, neutral].T
    )
    assert np.array_equal(beam.beamlet, [0, 1, 2, 2])
    # the atoms keep the mass of the dataset, so the beam carries its power
    assert beam.mass == DEUTERON_ATOM
    assert beam.power() == pytest.approx(
        float(data.power.values[neutral].sum()), rel=1e-13
    )
    assert NeutralBeam.from_dataset(data, mass_number=3).mass_number == 3
    # with MPI every rank takes its share of the neutrals
    assert NeutralBeam.from_dataset(data, comm=SerialComm()).size == 4


def test_a_beam_from_a_dataset_is_placed_and_checked():
    from plasma_data import FormatError, Placement

    placement = Placement([3.0, 1.0, 0.2], [-1.0, 1.0, 0.0], axis_point=2.0)
    local = beamline_dataset()
    placed = NeutralBeam.from_dataset(beamline_dataset(placement=placement))
    beam = NeutralBeam.from_dataset(local, placement=placement)
    assert beam.beamlet is None
    assert np.allclose(
        np.asarray(beam.markers.positions), np.asarray(placed.markers.positions)
    )
    assert np.allclose(
        np.asarray(beam.markers.velocities), np.asarray(placed.markers.velocities)
    )
    with pytest.raises(ValueError, match="give the placement"):
        NeutralBeam.from_dataset(local)
    with pytest.raises(ValueError, match="already placed"):
        NeutralBeam.from_dataset(
            beamline_dataset(placement=placement), placement=placement
        )
    # a reader that took the deuteron as two atomic mass units lost 0.7 % of the power
    with pytest.raises(FormatError, match="power: not weight times"):
        NeutralBeam.from_dataset(local.assign_attrs(mass=[2 * 1.66053906660e-27] * 3))
    with pytest.raises(FormatError, match="Conventions"):
        NeutralBeam.from_dataset(local.assign_attrs(Conventions=""))


def test_beams_keep_their_mass_and_beamlets_when_joined():
    position, velocity = np.zeros((3, 3)), np.ones((3, 3))
    arrays = ParticleArrays(position, velocity, np.ones(3))
    light = NeutralBeam(arrays, 2)
    heavy = NeutralBeam(arrays, 2, DEUTERON_ATOM, beamlet=[4, 5, 6])
    assert light.mass == pytest.approx(2 * 1.66053906660e-27)
    assert np.allclose(np.asarray(heavy.energies) / np.asarray(light.energies), 1.007)
    joined = NeutralBeam.concatenate([heavy, heavy])
    assert joined.mass == DEUTERON_ATOM
    assert np.array_equal(joined.beamlet, [4, 5, 6, 4, 5, 6])
    assert NeutralBeam.concatenate([light, light]).beamlet is None
    with pytest.raises(ValueError, match="different atom masses"):
        NeutralBeam.concatenate([light, heavy])
    with pytest.raises(ValueError, match="one index per marker"):
        NeutralBeam(arrays, 2, beamlet=[1, 2])
    gaussian = NeutralBeam.gaussian(
        (0, 0, 0), (1, 0, 0), 1e6, 1e6, mass=DEUTERON_ATOM, markers=10
    )
    assert gaussian.mass == DEUTERON_ATOM
    assert gaussian.power() == pytest.approx(1e6)
    assert np.allclose(np.asarray(gaussian.energies), 1e6)
