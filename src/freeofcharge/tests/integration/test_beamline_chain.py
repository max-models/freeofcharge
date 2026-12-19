"""The beamline end to end: beamtracer's tracing, the hand-off at the port, the plasma.

A small run of the stages after the accelerator (`freeofcharge.beamline`) that checks
what crosses between beamtracer, plasma-data and freeofcharge: the beam-marker layout
(frames, SI units, the mass, the beamlet index), the placement of the beamline in
the machine in both directions (the markers out, the stray field back) and the
power bookkeeping from the accelerated beam to the heating. The stages continue the
numbering of ``test_injector_chain``, and each names its stage, package and version
when it raises.

beamtracer has no PyPI release: without it or plasma-data the module is skipped.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("beamtracer", reason="the beamline needs freeofcharge[chain]")
pytest.importorskip("plasma_data", reason="the hand-off needs freeofcharge[markers]")

from beamtracer import beamline as tracer
from plasma_data import BEAM_MARKERS_FORMAT, FieldMap, Placement, validate_beam_markers

import freeofcharge as foc
from freeofcharge.beamline import Beamline, inject
from freeofcharge.tests.integration.stages import stage

ROWS, COLUMNS, MARKERS = 4, 3, 80
PORT_RADIUS, TANGENCY_RADIUS = 9.0, 5.3  # m
ELEMENTARY_CHARGE = 1.602176634e-19  # C


@pytest.fixture(scope="module")
def line():
    return Beamline(rows=ROWS, columns=COLUMNS, markers=MARKERS)


@pytest.fixture(scope="module")
def traced(line):
    with stage("5 beamline", "beamtracer"):
        return line.trace()


@pytest.fixture(scope="module")
def placement(line):
    origin, direction = foc.tangential_injection(TANGENCY_RADIUS, PORT_RADIUS)
    with stage("6 hand-off", "plasma-data"):
        return Placement(origin, direction, axis_point=line.port)


@pytest.fixture(scope="module")
def markers(traced):
    with stage("6 hand-off", "plasma-data"):
        return traced.markers()


@pytest.fixture(scope="module")
def tokamak():
    equilibrium = foc.Equilibrium.solovev(6.2, 1.8, 1.7, 5.3, wall_psi_n=1.3)
    plasma = foc.Plasma.parabolic(8e19, 15e3, ions={"D": (2, 1, 1.0)})
    return equilibrium, plasma


@pytest.fixture(scope="module")
def injection(traced, placement, tokamak):
    with stage("7 plasma", "freeofcharge"):
        return inject(traced, placement, *tokamak, rho_edges=np.linspace(0, 1, 11))


def test_the_beamline_accounts_for_the_accelerated_power(line, traced):
    summary = traced.summary
    ends = float(summary.power_port + summary.power_on.sum())
    assert ends == pytest.approx(
        float(summary.power_in + summary.power_work), rel=1e-9
    ), (
        "beamtracer -> beamline: the power on the parts and at the port is not the beam's"
    )
    assert float(summary.power_in) == pytest.approx(line.power, rel=1e-12)
    assert 0.0 < traced.transmission < traced.charge_fractions[1] <= 1.0


def test_the_markers_at_the_port_follow_the_layout(line, traced, markers):
    assert validate_beam_markers(markers) == [], "beamtracer -> plasma-data: the layout"
    assert markers.attrs["Conventions"] == BEAM_MARKERS_FORMAT
    assert markers.attrs["frame"] == "beamline"
    # SI units: the mass in kg, velocities in m/s, weights in atoms/s, powers in W
    assert markers.attrs["mass"] == pytest.approx([line.mass] * 3, rel=1e-12)
    speed = np.linalg.norm(markers.velocity.values, axis=0)
    assert speed == pytest.approx(line.speed, rel=1e-9), (
        "beamtracer -> plasma-data: m/s"
    )
    energy = 0.5 * line.mass * speed**2 / ELEMENTARY_CHARGE
    assert energy == pytest.approx(line.energy, rel=1e-9)
    assert markers.power.values == pytest.approx(
        markers.weight.values * energy * ELEMENTARY_CHARGE, rel=1e-9
    ), "beamtracer -> plasma-data: the weights in atoms/s do not carry the power"
    # the neutrals only, on the port's plane, each with its aperture
    assert set(markers.state.values) == {"0"}
    assert markers.position.sel(component="x").values == pytest.approx(line.port)
    assert set(markers.beamlet.values) == set(range(ROWS * COLUMNS))
    assert float(markers.power.sum()) == pytest.approx(traced.port_power, rel=1e-12)


def test_the_plasma_takes_the_power_at_the_port(traced, placement, injection):
    beam, deposition = injection.beam, injection.deposition
    # shapes and frames: (N, 3) in the machine, the port at its major radius
    positions = np.asarray(beam.markers.positions)
    assert positions.shape == (len(traced.port), 3)
    radius = np.hypot(positions[:, 0], positions[:, 1])
    assert radius == pytest.approx(PORT_RADIUS, abs=0.5), (
        "plasma-data -> plasma: the frame"
    )
    along = np.asarray(beam.markers.velocities) @ placement.direction
    assert np.all(along > 0.0), (
        "plasma-data -> plasma: the beam flies away from the port"
    )
    # not a watt lost at the hand-off, and none after it
    assert deposition.injected_power == pytest.approx(traced.port_power, rel=1e-12), (
        "beamtracer -> plasma: the injected power is not the power at the port"
    )
    assert deposition.absorbed_power + deposition.shine_through_power == pytest.approx(
        deposition.injected_power, rel=1e-10
    )
    summary = injection.summary()
    heating = float(summary.electron_heating + summary.ion_heating)
    assert heating == pytest.approx(deposition.absorbed_power, rel=0.05)
    assert injection.driven_current > 0.0


def test_every_beamlet_is_followed_into_the_plasma(traced, injection):
    by_beamlet = injection.beamlet_powers()
    assert by_beamlet.sizes["beamlet"] == ROWS * COLUMNS
    at_port = np.bincount(traced.port.beamlet, weights=traced.port.power)
    assert by_beamlet.injected_power.values == pytest.approx(at_port, rel=1e-12), (
        "beamtracer -> plasma: the beamlets do not keep their power"
    )
    fraction = by_beamlet.shine_through_fraction.values
    assert np.all((fraction >= 0.0) & (fraction <= 1.0))


def test_beamtracers_own_markers_enter_the_same_way(line, placement, tokamak):
    equilibrium, plasma = tokamak
    with stage("5 beamline", "beamtracer"):
        beam = tracer.gaussian_beam(
            400, power=1.0e6, speed=line.speed, width=0.05, divergence=5e-3
        ).drift_to(line.port)
    with stage("6 hand-off", "plasma-data"):
        local = beam.to_dataset(line.mass)
        placed = beam.to_dataset(line.mass, placement)
    assert local.attrs["frame"] == "beamline" and placed.attrs["frame"] == "machine"
    with stage("7 plasma", "freeofcharge"):
        from_local = foc.NeutralBeam.from_dataset(local, placement=placement)
        from_placed = foc.NeutralBeam.from_dataset(placed)
    assert np.asarray(from_local.markers.positions) == pytest.approx(
        np.asarray(from_placed.markers.positions), abs=1e-12
    ), "plasma-data -> plasma: placing on either side gives different markers"
    assert from_placed.power() == pytest.approx(1.0e6, rel=1e-12)
    with stage("7 plasma", "freeofcharge"):
        deposition = foc.deposit(
            from_placed, equilibrium, plasma, step=0.05, births_per_marker=0
        )
    assert deposition.injected_power == pytest.approx(1.0e6, rel=1e-12)


def test_the_stray_field_goes_back_into_the_beamline(line, traced, placement):
    coils = foc.CoilSet.horizontal_loops(
        [8.0, 8.0, 3.0], [4.0, -4.0, 0.0], [3e6, 3e6, 15e6]
    )
    with stage("8 stray field", "freeofcharge"):
        stray = foc.stray_field_map(
            coils,
            placement,
            np.linspace(0.0, line.port, 13),
            np.linspace(-0.2, 0.2, 3),
            np.linspace(-0.4, 0.4, 3),
        )
    assert isinstance(stray, FieldMap), "plasma -> plasma-data: not a field map"
    # tesla, in the beamline's frame: the field at the port is the coils' there
    port = np.array([[line.port, 0.0, 0.0]])
    machine = np.asarray(coils.field_at(placement.points_to_machine(port.T).T))
    assert stray.magnetic_field(port) == pytest.approx(
        placement.vectors_to_beamline(machine.T).T, rel=1e-9
    ), "plasma -> plasma-data: the field is not in the beamline frame"
    assert 1e-4 < np.linalg.norm(machine) < 1.0
    with stage("5 beamline", "beamtracer"):
        bent = replace(line, stray_field=stray).trace()
    assert bent.port_power == pytest.approx(traced.port_power, rel=1e-12), (
        "plasma-data -> beamtracer: the stray field moved the neutrals"
    )
    assert bent.power_on("duct, reionized") != traced.power_on("duct, reionized")
