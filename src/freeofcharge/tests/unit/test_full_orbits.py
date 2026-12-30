"""Full orbits (`freeofcharge.full_orbits`) against theory, the guiding centres and each other."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from plasmacoll.constants import ATOMIC_MASS, ELEMENTARY_CHARGE

import freeofcharge as foc
from freeofcharge import full_orbits as fo
from freeofcharge import orbits
from freeofcharge.kernels.full_orbit_push import kernel
from freeofcharge.kernels.full_orbit_push.full_orbit_push_numpy import full_orbit_push

E = ELEMENTARY_CHARGE


@pytest.fixture(scope="module")
def tokamak():
    """A Solov'ev tokamak, its gridded field (covering the wall) and the wall."""
    eq = foc.Equilibrium.solovev(3.0, 0.6, 1.5, 3.0, 1.2, wall_psi_n=1.3)
    field = orbits.orbit_field(eq, (96, 8, 96), box=((2.0, 3.9), (-1.25, 1.25)))
    return eq, field, orbits.revolved_wall(eq.wall.vertices, n_phi=96)


def _centres(field, positions, pitch, energy=55e3, charge_number=1):
    """Guiding centres at ``positions`` with ``pitch`` and ``energy`` [eV]."""
    positions = np.atleast_2d(np.asarray(positions, dtype=float))
    n = len(positions)
    pitch = np.broadcast_to(np.asarray(pitch, dtype=float), n)
    b = np.linalg.norm(field.field_at(positions), axis=1)
    speed = np.sqrt(2 * energy * E / ATOMIC_MASS)
    return orbits.GuidingCentres(
        positions,
        speed * pitch,
        speed**2 * (1 - pitch**2) / (2 * b),
        np.ones(n),
        ATOMIC_MASS,
        charge_number,
    )


def test_the_compiled_kernel_runs():
    if shutil.which("c++") is None:
        pytest.skip("no C++ compiler")
    kernel.host_kernel.kernel.get("cpp")
    assert kernel.selected() == "cpp"


def test_kernel_versions_agree(tokamak):
    _, field, wall = tokamak
    rng = np.random.default_rng(0)
    n = 24
    radius, angle = rng.uniform(2.3, 3.75, n), rng.uniform(0, 2 * np.pi, n)
    positions = np.stack(
        [radius * np.cos(angle), radius * np.sin(angle), rng.uniform(-0.9, 0.9, n)]
    )
    velocities = rng.normal(size=(3, n)) * 3e6
    coefficients, grid, shape = field.spline_arrays
    distance = orbits.wall_clearance(wall, field)
    steps = rng.integers(0, 400, n)
    # one ion next to the grid's edge, flying out: a wall far away for it
    positions[:, 0], velocities[:, 0], steps[0] = (3.994, 0, 0), (3e6, 0, 0), 50
    seen = set()
    for wall_values, rho_limit in (
        (np.zeros(1), 0.95),
        (np.zeros(1), np.inf),
        (distance.reshape(-1).copy(), np.inf),
    ):
        results = []
        for push in (kernel, full_orbit_push):
            x, v = positions.copy(order="C"), velocities.copy(order="C")
            elapsed, status = np.zeros(n), np.zeros(n, dtype=np.int64)
            push(
                x,
                v,
                np.full(n, 7e-10),
                steps,
                coefficients.reshape(-1),
                grid,
                shape,
                E / ATOMIC_MASS,
                rho_limit**2,
                wall_values,
                elapsed,
                status,
            )
            results.append((x, v / 3e6, elapsed / 1e-7, status))
        for compiled, reference in zip(*results, strict=True):
            np.testing.assert_allclose(compiled, reference, rtol=0, atol=1e-12)
        seen |= set(results[0][3])
    assert seen == {0, 1, 2, 3}


def test_guiding_centres_and_back(tokamak):
    _, field, _ = tokamak
    errors = []
    for energy in (40e3, 10e3):
        centres = _centres(field, np.tile([3.3, 0.0, 0.1], (8, 1)), 0.4, energy)
        ions = fo.full_orbits(centres, field, 2 * np.pi * np.arange(8) / 8)
        kinetic = 0.5 * ATOMIC_MASS * np.sum(ions.velocities**2, axis=1) / E
        np.testing.assert_allclose(kinetic, energy, rtol=1e-12)
        back = ions.guiding_centres(field)
        larmor = np.linalg.norm(ions.positions - centres.positions, axis=1)
        assert np.all(larmor > 4e-3)
        errors.append(
            np.max(np.linalg.norm(back.positions - centres.positions, axis=1))
        )
    # second order in the Larmor radius: half the radius, a quarter of the error
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.1)
    assert errors[0] < 1e-3


@pytest.mark.convergence
def test_second_order_in_the_time_step(tokamak):
    _, field, _ = tokamak
    ions = fo.full_orbits(_centres(field, [[3.3, 0, 0]] * 2, [0.2, 0.8]), field)
    duration = 1e-7  # about 4 gyrations

    def end(steps_per_gyration):
        run = fo.trace_full_orbits(
            ions, field, duration, samples=2, steps_per_gyration=steps_per_gyration
        )
        return np.stack([run[name].values[-1] for name in ("x_ion", "y_ion", "z_ion")])

    reference = end(8192)
    errors = np.array(
        [np.linalg.norm(end(n) - reference, axis=0) for n in (32, 64, 128)]
    )
    order = np.log2(errors[:-1] / errors[1:])
    np.testing.assert_allclose(order, 2.0, atol=0.05)


def test_canonical_momentum_is_bounded(tokamak):
    eq, field, _ = tokamak
    ions = fo.full_orbits(_centres(field, [[3.3, 0, 0]] * 3, [-0.8, 0.1, 0.8]), field)
    run = fo.trace_full_orbits(ions, field, 2e-4, samples=801)
    x, y, z = (run[f"{name}_ion"].values for name in "xyz")
    p_phi = ATOMIC_MASS * (x * run.vy.values - y * run.vx.values)
    p_phi = p_phi + E * eq.psi(np.hypot(x, y), z)
    error = np.abs(p_phi - p_phi[0]) / (E * abs(eq.psi_boundary - eq.psi_axis))
    # and it does not grow: 0.2 ms are some 9000 gyrations
    assert error.max() < 2e-3
    assert error[600:].max() < 1.5 * error[1:201].max()


def test_drift_across_a_toroidal_field():
    """The vertical drift in B0 R0 / R, the textbook sum of curvature and grad B."""

    class Toroidal:
        nfp, stellarator_symmetric, has_wall = 1, False, False
        radial_coordinate = "unspecified"
        bounds = (np.array([-4.0, -4.0, -1.0]), np.array([4.0, 4.0, 1.0]))

        def rho_at(self, points):
            return np.zeros(np.shape(points)[:-1])

        def field_at(self, points):
            x, y, z = np.moveaxis(np.asarray(points, dtype=float), -1, 0)
            r2 = np.maximum(x**2 + y**2, 1e-6)
            return 9.0 * np.stack([-y / r2, x / r2, 0 * z], -1)

    field = foc.GriddedEquilibrium(
        Toroidal(), (96, 4, 16), r_range=(2.0, 4.0), z_range=(-1.0, 1.0), order=3
    )
    duration = 2e-6
    speed2 = 2 * 1e3 * E / ATOMIC_MASS
    for charge_number in (1, -1):
        centres = _centres(field, [[3.0, 0, 0]] * 2, [0.9, 0.3], 1e3, charge_number)
        run = fo.trace_full_orbits(
            fo.full_orbits(centres, field), field, duration, samples=2
        )
        omega = charge_number * E * 3.0 / ATOMIC_MASS
        pitch = np.array([0.9, 0.3])
        expected = speed2 * (pitch**2 + 0.5 * (1 - pitch**2)) / (omega * 3.0) * duration
        np.testing.assert_allclose(run.z.values[-1], expected, rtol=0.02)


def test_full_orbits_approach_the_guiding_centres(tokamak):
    """Their distance in rho is second order in the Larmor radius, here halved twice."""
    _, field, _ = tokamak
    pitch = np.array([-0.9, -0.4, 0.1, 0.6])
    phases = 2 * np.pi * np.arange(8) / 8
    difference = []
    for energy in (55e3, 55e3 / 4, 55e3 / 16):
        centres = _centres(field, [[3.3, 0, 0]] * 4, pitch, energy)
        duration = 2e-5 * np.sqrt(55e3 / energy)  # the same path length
        many = _centres(field, [[3.3, 0, 0]] * 32, np.repeat(pitch, 8), energy)
        ions = fo.full_orbits(many, field, np.tile(phases, 4))
        full = fo.trace_full_orbits(ions, field, duration, samples=101)
        guiding = orbits.trace_orbits(centres, field, duration, samples=101, step=0.02)
        mean = full.rho.values.reshape(101, 4, 8).mean(axis=2)
        difference.append(np.abs(mean - guiding.rho.values).max(axis=0))
        assert np.all(difference[-1] < 0.02 * np.ptp(guiding.rho.values, axis=0))
    ratio = np.array(difference[:-1]) / np.array(difference[1:])
    np.testing.assert_allclose(ratio, 4.0, rtol=0.25)


def test_losses_at_the_wall_and_at_rho_limit(tokamak):
    _, field, wall = tokamak
    # barely passing and trapped ions near the edge, and one near the axis
    start = [[3.6, 0, 0]] * 4 + [[3.05, 0, 0]]
    centres = _centres(field, start, [0.2, 0.35, 0.5, 0.8, 0.9], 1e6)
    ions = fo.full_orbits(centres, field)
    births = ions.positions.copy()
    run = fo.follow_full_orbits(ions, field, 3e-5, wall=wall)
    fate = np.array(orbits.FATES)[run.fate.values]
    assert "wall" in fate and fate[-1] == "max_time"
    lost = fate == "wall"
    end = np.stack([run[f"end_{name}"].values for name in "xyz"], -1)
    assert np.abs(orbits.wall_distance(wall, end[lost])).max() < 0.01
    assert np.all(run.time.values[lost] < 3e-5)
    np.testing.assert_allclose(run.time.values[~lost], 3e-5)
    np.testing.assert_allclose(run.energy, 1e6, rtol=1e-10)
    np.testing.assert_array_equal(ions.positions, births)  # the input is kept

    limited = fo.follow_full_orbits(ions, field, 3e-5, rho_limit=1.1)
    at_limit = limited.fate.values == orbits.FATES.index("rho_limit")
    assert at_limit.any()
    # to a step of the orbit
    assert np.all(np.abs(limited.end_rho.values[at_limit] - 1.1) < 0.02)
    # rho = 1.1 is inside the wall, so it is reached first
    assert np.all(limited.time.values <= run.time.values * (1 + 1e-6))


def test_off_the_grid(tokamak):
    _, field, _ = tokamak
    centres = _centres(field, [[3.93, 0, 0], [3.3, 0, 0]], [0.1, 0.9], 2e6)
    ions = fo.full_orbits(centres, field, np.pi / 2)
    run = fo.trace_full_orbits(ions, field, 2e-6, samples=21)
    lost = np.isnan(run.x_ion.values)
    assert lost[-1, 0] and not lost[:, 1].any()
    assert np.isnan(run.rho.values[-1, 0])
    fate = fo.follow_full_orbits(ions, field, 2e-6, rho_limit=np.inf).fate.values
    assert orbits.FATES[fate[0]] == "grid"


def test_edges(tokamak):
    _, field, wall = tokamak
    ions = fo.full_orbits(_centres(field, [[3.3, 0, 0]], 0.5), field)
    still = fo.follow_full_orbits(ions, field, 0.0)
    assert still.time.item() == 0.0 and still.end_x.item() == still.birth_x.item()

    none = fo.FullOrbits(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), ATOMIC_MASS)
    assert fo.follow_full_orbits(none, field, 1e-6, wall=wall).sizes["marker"] == 0
    assert fo.trace_full_orbits(none, field, 1e-6, samples=3).rho.shape == (3, 0)

    def at(x):
        return fo.FullOrbits(
            np.array([[x, 0.0, 0.0]]), np.ones((1, 3)), np.ones(1), ATOMIC_MASS
        )

    with pytest.raises(ValueError, match="off the field's grid"):
        fo.trace_full_orbits(at(9.0), field, 1e-6)
    with pytest.raises(ValueError, match="outside rho_limit"):
        fo.follow_full_orbits(at(3.7), field, 1e-6)
    with pytest.raises(ValueError, match="outside the wall"):
        fo.follow_full_orbits(at(3.88), field, 1e-6, wall=wall)
    with pytest.raises(ValueError, match="steps_per_gyration"):
        fo.trace_full_orbits(ions, field, 1e-6, steps_per_gyration=0)
    off = _centres(field, [[3.3, 0, 0]], 0.5)
    off.positions = np.array([[9.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="guiding centres off"):
        fo.full_orbits(off, field)
