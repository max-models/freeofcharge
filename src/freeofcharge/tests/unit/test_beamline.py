"""The beamline traced by beamtracer, its beam in the plasma and the design problem."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("beamtracer")

from plasma_data import Placement, read_beam_markers, write_beam_markers

from freeofcharge import (
    CoilSet,
    Equilibrium,
    Plasma,
    chain,
    stray_field_map,
    tangential_injection,
)
from freeofcharge.beamline import (
    PARAMETERS,
    Beamline,
    InjectorDesign,
    inject,
    inject_markers,
)

SMALL = {"rows": 3, "columns": 2, "markers": 60}


@pytest.fixture(scope="module")
def tokamak():
    equilibrium = Equilibrium.solovev(6.2, 1.8, 1.7, 5.3, wall_psi_n=1.3)
    plasma = Plasma.parabolic(8e19, 15e3, ions={"D": (2, 1, 1.0)})
    return equilibrium, plasma


@pytest.fixture(scope="module")
def traced():
    return Beamline(**SMALL).trace()


@pytest.mark.slow
def test_the_power_of_the_beamline_adds_up(traced):
    line, summary = traced.beamline, traced.summary
    assert line.power == pytest.approx(40e6)
    # the neutralizer: plasmacoll's fractions, the neutral share that of the chain
    assert traced.charge_fractions.sum() == pytest.approx(1.0)
    assert traced.charge_fractions[1] == pytest.approx(
        chain.neutral_fraction(line.line_density)[0], rel=1e-12
    )
    total = float(summary.power_port + summary.power_on.sum())
    assert total == pytest.approx(
        float(summary.power_in + summary.power_work), rel=1e-9
    )
    assert float(summary.power_in) == pytest.approx(line.power, rel=1e-12)
    assert list(summary.part.values) == [
        "neutralizer",
        "dump",
        "duct",
        "duct, reionized",
        "ions passing",
    ]
    assert traced.power_on("neutralizer") == pytest.approx(0.0, abs=1e-6 * line.power)
    assert traced.beamlet_divergence == pytest.approx(line.divergence, rel=0.2)
    # the dump takes nearly all the ions, the port gets most of the neutrals
    ions = (1.0 - traced.charge_fractions[1]) * line.power
    assert traced.power_on("dump") > 0.95 * ions
    assert 0.8 < traced.port_power / (traced.charge_fractions[1] * line.power) < 1.0
    assert traced.transmission == pytest.approx(traced.port_power / line.power)
    assert np.all(traced.port.state == 1)
    assert set(traced.port.beamlet) == set(range(6))


def test_quantities_and_checks():
    line = Beamline(energy="0.5 MeV", current="20 A", divergence="3 mrad", **SMALL)
    assert line.energy == 0.5e6 and line.divergence == 3e-3
    assert line.power == pytest.approx(10e6)
    assert line.speed == pytest.approx(
        np.sqrt(2 * 0.5e6 * 1.602176634e-19 / chain.DEUTERIUM_MASS)
    )
    assert len(line.beam()) == 3 * 6 * 60
    assert line.beam().total_power == pytest.approx(10e6, rel=1e-12)
    assert "tangency_radius" not in Beamline.parameter_names()
    with pytest.raises(ValueError, match="dump_start < dump_end < port"):
        Beamline(port=1.0)
    with pytest.raises(ValueError, match="at least 1"):
        Beamline(rows=0)


def test_without_gas_and_walls_in_reach_the_neutrals_all_arrive():
    line = Beamline(
        rows=1,
        columns=1,
        markers=200,
        duct_gas=0.0,
        dump_gap=1.0,
        duct_half_width=1.0,
        duct_half_height=1.0,
    )
    result = line.trace()
    assert result.port_power == pytest.approx(
        result.charge_fractions[1] * line.power, rel=1e-12
    )
    assert result.power_on("duct") == 0.0 and result.power_on("duct, reionized") == 0.0
    # the footprint at the port is the beamlet's, spread by its divergence
    width = np.sqrt(line.beamlet_width**2 + (line.port * line.divergence) ** 2)
    assert result.port.position[1].std() == pytest.approx(width, rel=0.15)


def test_the_plasma_gets_the_power_through_the_port(traced, tokamak, tmp_path):
    equilibrium, plasma = tokamak
    origin, direction = tangential_injection(5.3, 9.0)
    placement = Placement(origin, direction, axis_point=traced.beamline.port)
    injection = inject(
        traced, placement, equilibrium, plasma, rho_edges=np.linspace(0, 1, 11)
    )
    deposition = injection.deposition
    # the atoms keep the beamline's mass: not a watt is lost at the hand-off
    assert injection.beam.mass == chain.DEUTERIUM_MASS
    assert deposition.injected_power == pytest.approx(traced.port_power, rel=1e-12)
    assert injection.port_power == deposition.injected_power
    assert deposition.absorbed_power + deposition.shine_through_power == pytest.approx(
        traced.port_power, rel=1e-10
    )
    summary = injection.summary()
    assert float(summary.driven_current) == injection.driven_current > 0.0
    heating = float(summary.electron_heating + summary.ion_heating)
    assert heating == pytest.approx(deposition.absorbed_power, rel=0.05)
    # beamlet by beamlet
    by_beamlet = injection.beamlet_powers()
    assert by_beamlet.sizes["beamlet"] == 6
    assert float(by_beamlet.injected_power.sum()) == pytest.approx(
        traced.port_power, rel=1e-12
    )
    assert float(by_beamlet.shine_through_power.sum()) == pytest.approx(
        deposition.shine_through_power, rel=1e-10
    )
    # the same from a file, in the beamline frame; and without the slowing down
    path = write_beam_markers(traced.markers(), tmp_path / "port.nc")
    again = inject_markers(
        read_beam_markers(path),
        equilibrium,
        plasma,
        placement=placement,
        slowing_down=False,
        rho_edges=np.linspace(0, 1, 11),
    )
    assert again.slowing_down is None and np.isnan(again.driven_current)
    assert "electron_heating" not in again.summary()
    assert again.deposition.absorbed_power == pytest.approx(
        deposition.absorbed_power, rel=1e-9
    )


def test_a_stray_field_bends_the_reionized_ions(traced):
    line = traced.beamline
    coils = CoilSet.horizontal_loops(
        [8.0, 8.0, 3.0], [4.0, -4.0, 0.0], [3e6, 3e6, 15e6]
    )
    origin, direction = tangential_injection(5.3, 9.0)
    placement = Placement(origin, direction, axis_point=line.port)
    stray = stray_field_map(
        coils,
        placement,
        np.linspace(0.0, line.port, 13),
        np.linspace(-0.2, 0.2, 3),
        np.linspace(-0.4, 0.4, 3),
    )
    bent = replace(line, stray_field=stray).trace()
    # the neutrals do not feel it
    assert bent.port_power == pytest.approx(traced.port_power, rel=1e-12)
    assert bent.power_on("duct") == pytest.approx(traced.power_on("duct"), rel=1e-12)
    # the reionized ions end on the duct walls or pass the port, none is lost
    reionized = traced.power_on("duct, reionized")
    assert reionized > 0.0
    passing = bent.power_on("ions passing") - traced.power_on("ions passing")
    assert bent.power_on("duct, reionized") + passing == pytest.approx(
        reionized, rel=1e-6
    )
    assert 0.0 < bent.power_on("duct, reionized") < reionized


@pytest.mark.slow
def test_the_design_problem_runs_in_beamtracers_search(tokamak):
    from beamtracer.optimization import scan

    equilibrium, plasma = tokamak
    design = InjectorDesign(
        Beamline(**SMALL),
        equilibrium,
        plasma,
        port_radius=9.0,
        tangency_radius=5.3,
        rho_edges=np.linspace(0, 1, 11),
        step=0.05,
    )
    assert np.allclose(design.placement.origin, tangential_injection(5.3, 9.0)[0])
    assert design.placement.axis_point == design.beamline.port
    changed = design.at({"line_density": 0.5e20, "tangency_radius": 4.0})
    assert changed.beamline.line_density == 0.5e20 and changed.tangency_radius == 4.0
    assert design.at().beamline == design.beamline
    with pytest.raises(ValueError, match="not parameters"):
        design.at({"rows": 2})
    with pytest.raises(ValueError, match="not parameters"):
        design.design({"rows": (1, 2)})
    assert set(Beamline.parameter_names()) | {"tangency_radius"} == set(PARAMETERS)

    problem = design.problem({"line_density": (0.3e20, 3e20)})
    assert problem.objective == "current_drive"
    result = scan(problem, {"line_density": [0.4e20, 1.4e20, 2.8e20]})
    assert all(e.ok for e in result.evaluations)
    currents = [e.diagnostics["driven_current"] for e in result.evaluations]
    fractions = [e.diagnostics["neutral_fraction"] for e in result.evaluations]
    # the neutralizer's optimum is the current's: thin and thick targets drive less
    assert np.argmax(currents) == np.argmax(fractions) == 1
    best = result.best
    assert best.parameters["line_density"] == 1.4e20
    assert best.objectives["current_drive"] == pytest.approx(
        -best.diagnostics["driven_current"] / design.beamline.power
    )
    assert best.constraints["duct"] == pytest.approx(
        best.diagnostics["duct_power"] / design.duct_power_limit - 1.0
    )
    # a duct that may take nothing: infeasible, ranked behind
    strict = replace(design, duct_power_limit=1.0).problem(
        {"tangency_radius": (3.0, 6.0)}, constraints=("duct",)
    )
    assert not strict.evaluate({"tangency_radius": 5.0}).feasible


@pytest.fixture(scope="module")
def optics():
    from beamtracer.optimization.beamlet import COARSE, NegativeIonBeamlet

    return NegativeIonBeamlet(**COARSE)


@pytest.mark.slow
def test_a_traced_beamlet_is_accelerated_to_the_beamlines_energy(optics):
    line = Beamline(**SMALL, optics=optics)
    beamlet = line.beamlet()
    assert len(beamlet) >= line.markers
    assert np.all(beamlet.state == 0) and np.all(beamlet.position[0] == 0.0)
    speed = np.linalg.norm(beamlet.velocity, axis=0)
    assert speed == pytest.approx(line.speed, rel=1e-12)
    assert beamlet.total_power == pytest.approx(line.power / 6, rel=1e-12)
    # the slopes of the trace, shrunk by the acceleration from its energy to 1 MeV
    model = optics.solve()
    moments = model.beam_moments(optics.exit_plane, "H-")
    shrink = np.sqrt(moments.mean_energy / line.energy)

    def rms(markers):
        slope = markers.velocity[1] / markers.velocity[0]
        return np.sqrt(np.average(slope**2, weights=markers.power))

    # 1e5 markers: the rms scatters by 0.25 % between seeds (2.5 % with 4000)
    many = replace(line, markers=100_000).beamlet()
    assert rms(many) == pytest.approx(moments.rms_angle * shrink, rel=0.02)
    # the divergence is the spread about the mean slope, which a few markers leave off zero
    slope = beamlet.velocity[1] / beamlet.velocity[0]
    mean = np.average(slope, weights=beamlet.power)
    spread = np.sqrt(np.average((slope - mean) ** 2, weights=beamlet.power))
    assert line.trace().beamlet_divergence == pytest.approx(spread, rel=1e-3)
    with pytest.raises(ValueError, match="is not traced"):
        Beamline(**SMALL, optics=optics, optics_species="D-").beamlet()


def test_a_traced_neutralizer_sets_the_charge_states():
    from beamtracer.neutralizer import TracedNeutralizer

    exits = {"-": 0.2, "0": 0.55, "+": 0.15}
    channel = TracedNeutralizer(
        exit_fractions=exits,
        transmission=0.9,
        path_fractions=np.zeros(3),
        neutral_divergence=0.0,
        plasma=None,
        model=None,
        axis=None,
        iterations=1,
        converged=True,
    )
    line = Beamline(**SMALL, neutralizer=channel)
    assert line.charge_fractions == pytest.approx([0.2, 0.55, 0.15])
    traced = line.trace()
    summary = traced.summary
    assert float(summary.power_in) == pytest.approx(line.power, rel=1e-12)
    assert traced.power_on("neutralizer") == pytest.approx(0.1 * line.power)
    total = float(summary.power_port + summary.power_on.sum())
    assert total == pytest.approx(
        float(summary.power_in + summary.power_work), rel=1e-9
    )
    assert line.beam().total_power == pytest.approx(0.9 * line.power)
    with pytest.raises(ValueError, match="not in"):
        Beamline(**SMALL, neutralizer=replace(channel, exit_fractions={"H": 1.0}))


def test_the_accelerator_is_part_of_the_design(optics, tokamak):
    from beamtracer.optimization.beamlet import PARAMETERS as ACCELERATOR

    equilibrium, plasma = tokamak
    design = InjectorDesign(
        Beamline(**SMALL, optics=optics),
        equilibrium,
        plasma,
        port_radius=9.0,
        tangency_radius=5.3,
        rho_edges=np.linspace(0, 1, 11),
        step=0.05,
    )
    assert set(design.parameters) == set(PARAMETERS) | set(ACCELERATOR)
    changed = design.at({"extraction_voltage": 6e3, "energy": 0.8e6})
    assert changed.beamline.optics.extraction_voltage == 6e3
    assert changed.beamline.energy == 0.8e6
    with pytest.raises(ValueError, match="not parameters"):
        replace(design, beamline=Beamline(**SMALL)).at({"extraction_voltage": 6e3})
    # from the extraction to the driven current in one call
    problem = design.problem({"extraction_voltage": (4e3, 9e3)})
    evaluation = problem.evaluate({"extraction_voltage": 8e3})
    assert evaluation.ok
    assert evaluation.diagnostics["driven_current"] > 0.0
    assert 0.0 < evaluation.diagnostics["beamlet_divergence"] < 5e-3
