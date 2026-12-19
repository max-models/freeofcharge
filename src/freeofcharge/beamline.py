r"""The beamline of a negative-ion injector, traced by beamtracer, and its beam in the plasma.

The last stages of the injector chain (`freeofcharge.chain` has the source, the
extraction optics and closed forms of the neutralizer and the duct), with the
beamline as beamtracer traces it (``pip install 'freeofcharge[chain]'``):

1. `Beamline.trace`: the beam leaves the grounded grid as beamlets, one per aperture
   and aimed at a focus (``beamtracer.beamline.ApertureGrid``): Gaussian ones, or
   the negative ions of a beamlet beamtracer traces through the extraction and the
   first acceleration gap (``beamtracer.optimization.beamlet.NegativeIonBeamlet``,
   `Beamline.optics`); a gas neutralizer splits each marker into its charge states
   (`plasmacoll.charge_state_fractions`, without sampling noise), or in the shares
   a traced channel lets through (``beamtracer.neutralizer.TracedNeutralizer``,
   `Beamline.neutralizer`); the plates of an electrostatic residual-ion dump deflect
   the ions out of the beam (a Boris push, ``FieldRegion``); the neutrals fly on
   straight lines through the duct to the port, scraped by its walls and reionized
   by its gas (``Duct``); with a stray field (`freeofcharge.stray_field_map`) the
   reionized ions are bent onto the duct walls. The result is the power on every
   part and the neutrals at the port, each with the index of its beamlet.
2. `inject`: the neutrals at the port, placed in the machine (`plasma_data.Placement`),
   deposited and slowed down: the heating, the driven current, the shine-through,
   and beamlet by beamlet what each aperture deposits and shines through.
3. `InjectorDesign`: 1 and 2 as one evaluation of a design for beamtracer's searches
   (``beamtracer.optimization.optimize`` and ``scan``): the current driven per
   watt of accelerated beam, under limits on the shine-through and on the power
   the duct takes. With a traced beamlet the accelerator's settings are parameters
   too, so one search runs from the extraction to the driven current, every
   hand-off in memory.

The beam's marker handoff is plasma-data's beam-marker layout, the one beamtracer's own
tracing and picnic's tracked markers write, so a beamline traced by either, or
tracked in more detail, enters `inject` the same way (`inject_markers`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from maybempi import MPI
from methodcard import method
from plasma_params.units import convert_units, unit_field
from plasmacoll.constants import ELEMENTARY_CHARGE

from freeofcharge.beam import NeutralBeam, plasma_data_module, tangential_injection
from freeofcharge.chain import DEUTERIUM_MASS, GAS_NEUTRALIZER
from freeofcharge.deposition import Deposition, deposit
from freeofcharge.equilibrium import MagneticEquilibrium
from freeofcharge.profiles import Plasma
from freeofcharge.slowing_down import SlowingDown, slow_down

if TYPE_CHECKING:
    from beamtracer.beamline import Markers
    from beamtracer.neutralizer import TracedNeutralizer
    from beamtracer.optimization import Design, Evaluation, Problem
    from beamtracer.optimization.beamlet import NegativeIonBeamlet
    from plasma_data import FieldMap, Placement

__all__ = [
    "Beamline",
    "BeamlineResult",
    "Injection",
    "InjectorDesign",
    "inject",
    "inject_markers",
]

#: The charge states of the beam, in the order of `Beamline.charge_fractions`.
STATES = ("-", "0", "+")

#: The units of the parameters an `InjectorDesign` can vary.
PARAMETERS = {
    "energy": "eV",
    "current": "A",
    "divergence": "rad",
    "beamlet_width": "m",
    "focal_length": "m",
    "line_density": "m^-2",
    "dump_voltage": "V",
    "duct_half_width": "m",
    "duct_half_height": "m",
    "duct_gas": "m^-3",
    "tangency_radius": "m",
}


def _shared(markers: Markers, share: float, state: int) -> Markers:
    """The markers with a share of their power, all in one charge state."""
    from beamtracer.beamline import Markers

    return Markers(
        markers.position,
        markers.velocity,
        markers.power * share,
        np.full(len(markers), state),
        markers.states,
        markers.beamlet,
    )


def _divergence(beam: Markers) -> float:
    """The power-weighted rms slope in y about each beamlet's mean [rad]."""
    slope = beam.velocity[1] / beam.velocity[0]
    index = np.zeros(len(beam), dtype=int) if beam.beamlet is None else beam.beamlet
    weight = np.bincount(index, beam.power)
    mean = np.bincount(index, beam.power * slope) / weight
    spread = beam.power * (slope - mean[index]) ** 2
    return float(np.sqrt(spread.sum() / beam.power.sum()))


@dataclass(frozen=True)
@method(
    equations={
        "beamlet": r"P_\mathrm{beamlet} = \frac{I E}{N_\mathrm{rows} N_\mathrm{columns}}, \qquad v = \sqrt{\frac{2 e E}{m}}",
        "accelerated": r"y' = y'_\mathrm{traced} \sqrt{\frac{E_\mathrm{traced}}{E}}, \quad z' = z'_\mathrm{traced} \sqrt{\frac{E_\mathrm{traced}}{E}}",
        "states": r"P_s = F_s(\pi)\, P, \qquad \frac{dF_i}{d\pi} = \sum_{j \ne i} \left(\sigma_{ji} F_j - \sigma_{ij} F_i\right), \quad F_-(0) = 1",
        "traced_states": r"P_s = F_s^\mathrm{exit} P, \qquad P_\mathrm{neutralizer} = \Bigl(1 - \sum_s F_s^\mathrm{exit}\Bigr) P",
        "dump": r"\mathbf{E} = \frac{V_\mathrm{dump}}{g}\, \hat{\mathbf{y}} \quad \text{between the plates at } y = \pm g/2",
        "balance": r"P_\mathrm{port} + P_\mathrm{neutralizer} + P_\mathrm{dump} + P_\mathrm{duct} + P_\mathrm{reionized} = I E + W_\mathrm{dump}",
    },
    assumptions=(
        r"Gaussian beamlets of one divergence and width, copied to every aperture of a regular grid and aimed at the focus (`beamtracer.beamline.ApertureGrid`); no beamlet-beamlet space charge",
        r"a traced beamlet (`optics`): the negative ions at the exit plane of beamtracer's 2D trace, rings copied to random azimuths, then accelerated along the axis to $E$ without lenses, so their transverse energy is kept and the slopes shrink as $\sqrt{E_\mathrm{traced}/E}$; its shape only: the current and the energy are the beamline's",
        r"a thin neutralizer at the grid: every marker is split into its three charge states with the fractions at the line density $\pi$, without sampling noise; the placeholder cross sections of `freeofcharge.chain.GAS_NEUTRALIZER` by default",
        r"a traced neutralizer (`neutralizer`): its exit fractions per incoming particle in place of $F_s(\pi)$, the rest on its walls; the divergence it adds to the neutrals is left out",
        r"the neutrals fly on straight lines; the dump plates and the four duct walls stop what reaches them; the duct gas reionizes with $\sigma(0 \to +)$ of the same cross sections",
        r"reionized ions stop where they are born without a stray field; with one they are pushed through it to the duct walls or the port, where they are lost to the plasma",
    ),
)
class Beamline:
    r"""An injector's beamline from the grounded grid to the port.

    The beamline frame has $x$ along the beam and $z$ up; the grid is at $x = 0$.
    The physical settings take quantities (``"1 MeV"``, ``40 * u.A``, ``"5 mrad"``)
    as well as numbers in SI units, eV for the energy and rad for the divergence.
    """

    energy: float = unit_field("eV", 1.0e6)
    current: float = unit_field("A", 40.0)
    mass: float = unit_field("kg", DEUTERIUM_MASS)
    divergence: float = unit_field("rad", 5.0e-3)
    beamlet_width: float = unit_field("m", 3.0e-3)
    rows: int = 16
    columns: int = 5
    pitch: tuple[float, float] = (0.020, 0.022)
    focal_length: float = unit_field("m", 7.0)
    line_density: float = unit_field("m^-2", 1.4e20)
    cross_sections: Mapping[tuple[str, str], float] = field(
        default_factory=lambda: dict(GAS_NEUTRALIZER)
    )
    dump_start: float = unit_field("m", 0.5)
    dump_end: float = unit_field("m", 2.3)
    dump_gap: float = unit_field("m", 0.16)
    dump_voltage: float = unit_field("V", 25.0e3)
    port: float = unit_field("m", 6.0)
    duct_half_width: float = unit_field("m", 0.08)
    duct_half_height: float = unit_field("m", 0.20)
    duct_gas: float = unit_field("m^-3", 1.0e18)
    stray_field: FieldMap | None = None
    markers: int = 200
    step: float = unit_field("m", 5.0e-3)
    seed: int = 0
    optics: NegativeIonBeamlet | None = None
    optics_species: str = "H-"
    neutralizer: TracedNeutralizer | None = None
    """Energy of the beam particles [eV]."""
    r"""$\mathrm{D^-}$ current leaving the accelerator [A]."""
    """Mass of a beam particle [kg]."""
    """Divergence of a beamlet (standard deviation of its slopes) [rad]."""
    """Width of a beamlet at the grid (standard deviation) [m]."""
    """Rows of apertures (along $z$)."""
    """Columns of apertures (along $y$)."""
    """Spacing of the apertures in $y$ and $z$ [m]."""
    """Distance from the grid at which the beamlets are aimed at the axis [m]."""
    r"""Line density of the neutralizer gas [$\mathrm{m^{-2}}$]."""
    r"""Charge-changing cross sections [$\mathrm{m^2}$], as `freeofcharge.chain.GAS_NEUTRALIZER`."""
    """Where the plates of the residual-ion dump start [m]."""
    """Where they end and the duct starts [m]."""
    """Gap between the dump plates (in $y$) [m]."""
    """Voltage across the dump plates [V]."""
    """Where the duct ends: the port [m]."""
    """Half-width of the duct (in $y$) [m]."""
    """Half-height of the duct (in $z$) [m]."""
    r"""Gas density in the duct [$\mathrm{m^{-3}}$]; 0 for no reionization."""
    """The machine's field along the beamline (`freeofcharge.stray_field_map`)."""
    """Markers per beamlet (before the split into charge states)."""
    """Path length per step of the pushes through the dump and the stray field [m]."""
    """Seed of the beamlet's markers and of the reionization."""
    """A beamlet beamtracer traces from the source plasma through the extraction
    (``beamtracer.optimization.beamlet.NegativeIonBeamlet``): its negative ions in
    place of the Gaussian beamlet, which ``divergence`` and ``beamlet_width`` set."""
    """The species of ``optics`` that makes the beamlet."""
    """A traced neutralizer channel (``beamtracer.neutralizer.TracedNeutralizer``): its
    exit fractions in place of ``line_density`` and ``cross_sections``."""

    def __post_init__(self) -> None:
        """Convert the units and check the geometry."""
        convert_units(self)
        object.__setattr__(self, "pitch", (float(self.pitch[0]), float(self.pitch[1])))
        if not 0.0 < self.dump_start < self.dump_end < self.port:
            raise ValueError("need 0 < dump_start < dump_end < port")
        if self.rows < 1 or self.columns < 1 or self.markers < 1:
            raise ValueError("rows, columns and markers must be at least 1")
        if self.neutralizer is not None:
            unknown = set(self.neutralizer.exit_fractions) - set(STATES)
            if unknown:
                raise ValueError(
                    f"neutralizer: states {sorted(unknown)} not in {STATES}"
                )

    @property
    def power(self) -> float:
        """Return the power of the beam leaving the accelerator [W]."""
        return self.current * self.energy

    @property
    def speed(self) -> float:
        """Return the speed of the beam particles [m/s]."""
        return float(np.sqrt(2.0 * self.energy * ELEMENTARY_CHARGE / self.mass))

    @property
    def charge_fractions(self) -> np.ndarray:
        r"""Return the shares of $\mathrm{D^-}$, $\mathrm{D^0}$ and $\mathrm{D^+}$ after the neutralizer.

        Per incoming particle: with a traced ``neutralizer`` they add up to its
        transmission, the rest is lost on its walls.
        """
        if self.neutralizer is not None:
            exit = self.neutralizer.exit_fractions
            return np.array([float(exit.get(state, 0.0)) for state in STATES])
        from plasmacoll import ChargeStateTransitions, charge_state_fractions

        transitions = ChargeStateTransitions({"gas": dict(self.cross_sections)})
        path = np.array([0.0, self.line_density])
        return np.asarray(charge_state_fractions(transitions, {"gas": path})[1])

    def beamlet(self) -> Markers:
        """Return the beamlet of one aperture at the grid: negative ions of the beamline's energy.

        A Gaussian beamlet, or with ``optics`` the traced one: its negative ions at
        the exit plane, about ``markers`` of them, accelerated to ``energy`` (the
        slopes shrink as the square root of the energies). beamtracer's ``Markers``
        at ``x = 0``, carrying the power of one aperture.
        """
        from beamtracer.beamline import Markers, beamlet_markers, gaussian_beam

        power = self.power / (self.rows * self.columns)
        if self.optics is None:
            return gaussian_beam(
                self.markers,
                power=power,
                speed=self.speed,
                width=self.beamlet_width,
                divergence=self.divergence,
                state="-",
                seed=self.seed,
            )
        model = self.optics.solve()
        if self.optics_species not in model.species_names:
            raise ValueError(
                f"optics_species {self.optics_species!r} is not traced: "
                f"{list(model.species_names)}"
            )
        species = model.species_names.index(self.optics_species)
        mass = float(model.species_mass[species])
        hits = model.plane(self.optics.exit_plane)

        def traced(copies: int) -> Markers:
            return beamlet_markers(
                hits,
                mass=mass,
                cylindrical=True,
                copies=copies,
                species=species,
                state="-",
                seed=self.seed,
            )

        rings = len(traced(1))
        if rings == 0:
            raise ValueError("no traced negative ions cross the exit plane")
        markers = traced(-(-self.markers // rings))
        velocity = markers.velocity
        energy = 0.5 * mass * np.sum(velocity**2, axis=0)
        slopes = velocity[1:] / velocity[0]
        slopes = slopes * np.sqrt(energy / (self.energy * ELEMENTARY_CHARGE))
        along = self.speed / np.sqrt(1.0 + np.sum(slopes**2, axis=0))
        position = markers.position.copy()
        position[0] = 0.0
        return Markers(
            position,
            np.vstack([along, slopes * along]),
            markers.power * (power / markers.total_power),
            markers.state,
            markers.states,
        )

    def _neutralized(self) -> tuple[Markers, Markers]:
        """The beam after the neutralizer, and what its walls stopped."""
        from beamtracer.beamline import Markers

        whole = self.beamlets()
        fractions = self.charge_fractions
        parts = [
            _shared(whole, share, state)
            for state, share in enumerate(fractions)
            if share > 0.0
        ]
        lost = _shared(whole, max(0.0, 1.0 - float(fractions.sum())), 0)
        return Markers.concatenate(parts), lost

    def beam(self) -> Markers:
        """Return the beam leaving the neutralizer: every beamlet, in three charge states.

        beamtracer's ``Markers`` at the grid, each with the index of its beamlet (the
        aperture, row by row).
        """
        return self._neutralized()[0]

    def beamlets(self) -> Markers:
        """Return every beamlet at the grid, as negative ions before the neutralizer.

        beamtracer's ``Markers``, each with the index of its beamlet (the aperture,
        row by row).
        """
        from beamtracer.beamline import ApertureGrid

        grid = ApertureGrid.regular(
            self.rows,
            self.columns,
            self.pitch,
            focal_length=(self.focal_length, self.focal_length),
        )
        return grid.markers(self.beamlet())

    def _walls(self) -> tuple[list, list]:
        """The dump plates and the duct walls, as simgeometry cuboids."""
        from simgeometry import Cuboid

        thickness = 0.02
        dump_length = self.dump_end - self.dump_start
        dump_middle = 0.5 * (self.dump_start + self.dump_end)
        height = 2.0 * (self.duct_half_height + self.rows * self.pitch[1])
        plates = [
            Cuboid(
                (dump_middle, side * 0.5 * (self.dump_gap + thickness), 0.0),
                (dump_length, thickness, height),
            )
            for side in (1, -1)
        ]
        length = self.port - self.dump_end
        middle = 0.5 * (self.dump_end + self.port)
        wall = 0.05
        duct = [
            Cuboid(
                (middle, side * (self.duct_half_width + 0.5 * wall), 0.0),
                (length, wall, 2.0 * (self.duct_half_height + wall)),
            )
            for side in (1, -1)
        ] + [
            Cuboid(
                (middle, 0.0, side * (self.duct_half_height + 0.5 * wall)),
                (length, 2.0 * self.duct_half_width, wall),
            )
            for side in (1, -1)
        ]
        return plates, duct

    def trace(self) -> BeamlineResult:
        """Trace the beam from the grid to the port and return where its power goes."""
        from beamtracer.beamline import (
            Duct,
            FieldRegion,
            Markers,
            beamline_summary,
            box_field,
        )
        from plasmacoll import ChargeStateTransitions

        beam, lost = self._neutralized()
        plates, duct_walls = self._walls()
        reach = self.duct_half_height + self.rows * self.pitch[1]
        neutral = beam.states.index("0")
        atoms = beam.subset(beam.state == neutral)
        # the ions through the dump field, the atoms straight past its plates
        dump = FieldRegion(
            plates,
            exit=self.dump_end,
            mass=self.mass,
            electric=box_field(
                (0.0, self.dump_voltage / self.dump_gap, 0.0),
                (self.dump_start, -0.5 * self.dump_gap, -reach),
                (self.dump_end, 0.5 * self.dump_gap, reach),
            ),
            step=self.step,
        ).trace(beam.subset(beam.state != neutral))
        scraped = Duct(plates, port=self.dump_end).trace(atoms)
        gas = {"gas": self.duct_gas} if self.duct_gas > 0.0 else None
        reionization = {("0", "+"): self.cross_sections[("0", "+")]}
        duct = Duct(
            duct_walls,
            port=self.port,
            transitions=ChargeStateTransitions({"gas": reionization}) if gas else None,
            gas=gas,
            seed=self.seed,
        ).trace(scraped.port)
        walls = {
            "neutralizer": lost,
            "dump": Markers.concatenate([dump.wall, scraped.wall]),
            "duct": duct.wall,
        }
        work = dump.work
        charged = [dump.exit, dump.lost]
        if self.stray_field is not None and len(duct.reionized):
            bent = FieldRegion(
                duct_walls,
                exit=self.port,
                mass=self.mass,
                magnetic=self.stray_field,
                step=self.step,
            ).trace(duct.reionized)
            walls["duct, reionized"] = bent.wall
            charged += [bent.exit, bent.lost]
            work += bent.work
        else:
            walls["duct, reionized"] = duct.reionized
        # ions that pass the dump or the port leave the beam: lost to the plasma
        walls["ions passing"] = Markers.concatenate(charged)
        summary = beamline_summary(
            duct.port, walls, power=beam.total_power + lost.total_power, work=work
        )
        return BeamlineResult(
            self, duct.port, summary, self.charge_fractions, _divergence(beam)
        )

    @classmethod
    def parameter_names(cls) -> tuple[str, ...]:
        """Return the settings an `InjectorDesign` can vary."""
        return tuple(name for name in PARAMETERS if name != "tangency_radius")


@dataclass(frozen=True)
class BeamlineResult:
    """Where the power of a `Beamline` goes, and the neutrals at its port."""

    beamline: Beamline
    port: Markers
    summary: xr.Dataset
    charge_fractions: np.ndarray
    beamlet_divergence: float
    """The neutrals through the port (beamtracer's ``Markers``, the beamline frame),
    each with the index of its beamlet."""
    """The power balance (``beamtracer.beamline.beamline_summary``): ``power_in``,
    ``power_port`` and ``power_on`` over ``part`` (the neutralizer, the dump, the duct,
    the reionized share on the duct, the ions passing) [W]."""
    r"""Shares of $\mathrm{D^-}$, $\mathrm{D^0}$, $\mathrm{D^+}$ after the neutralizer."""
    """rms slope of a beamlet about its axis, in $y$, at the grid [rad]."""

    @property
    def port_power(self) -> float:
        """Return the neutral power through the port [W]."""
        return float(self.summary["power_port"])

    @property
    def transmission(self) -> float:
        """Return the neutral power through the port over the accelerated power."""
        return self.port_power / self.beamline.power

    def power_on(self, part: str) -> float:
        """Return the power a part of the beamline takes [W] (``"dump"``, ``"duct"``, ...)."""
        return float(self.summary["power_on"].sel(part=part))

    def markers(self, placement: Placement | None = None) -> xr.Dataset:
        """Return the neutrals at the port in plasma-data's beam-marker layout.

        In the beamline frame, or with a ``placement`` in the machine's.
        """
        return self.port.to_dataset(self.beamline.mass, placement)


@dataclass
class Injection:
    """A beam's markers in the plasma: deposition, slowing down and their totals."""

    beam: NeutralBeam
    deposition: Deposition
    slowing_down: SlowingDown | None
    """The steady state of the fast ions; None if the beam was not slowed down."""

    @property
    def port_power(self) -> float:
        """Return the neutral power entering [W]."""
        return self.deposition.injected_power

    @property
    def driven_current(self) -> float:
        """Return the current the beam drives [A] (NaN without the slowing down)."""
        return np.nan if self.slowing_down is None else self.slowing_down.driven_current

    def beamlet_powers(self, comm: MPI.Comm | None = None) -> xr.Dataset:
        """Return what each beamlet injects, deposits and shines through [W]."""
        return self.deposition.beamlet_powers(comm)

    def summary(self) -> xr.Dataset:
        """Return the totals: the powers [W], the shine-through share and the current [A]."""
        d = self.deposition
        watts = {"units": "W"}
        values: dict[str, Any] = {
            "port_power": ((), d.injected_power, watts),
            "absorbed_power": ((), d.absorbed_power, watts),
            "shine_through_power": ((), d.shine_through_power, watts),
            "shine_through_fraction": ((), d.shine_through_fraction, {"units": "1"}),
            "driven_current": ((), self.driven_current, {"units": "A"}),
        }
        if self.slowing_down is not None:
            s = self.slowing_down
            values["electron_heating"] = ((), float(np.sum(s.electron_heating)), watts)
            values["ion_heating"] = ((), float(np.sum(s.ion_heating)), watts)
        return xr.Dataset(values)


def inject_markers(
    markers: xr.Dataset,
    equilibrium: MagneticEquilibrium,
    plasma: Plasma,
    *,
    placement: Placement | None = None,
    slowing_down: bool = True,
    step: float = 0.02,
    rho_edges=None,
    births_per_marker: int = 1,
    seed: int | None = 0,
    neutral: str = "0",
    comm: MPI.Comm | None = None,
) -> Injection:
    """Deposit and slow down the neutrals a beamline hands on.

    ``markers`` follow plasma-data's beam-marker layout (`plasma_data.beam_markers`), from
    beamtracer (``Markers.to_dataset``), picnic (``WholeBeamResult.port_markers``)
    or a file (`plasma_data.read_beam_markers`); in the beamline frame they need the
    ``placement``. ``neutral`` names the neutral state (`NeutralBeam.from_dataset`).
    The other arguments are those of `freeofcharge.deposit`.
    """
    beam = NeutralBeam.from_dataset(
        markers, placement=placement, neutral=neutral, comm=comm
    )
    deposition = deposit(
        beam,
        equilibrium,
        plasma,
        step=step,
        rho_edges=rho_edges,
        births_per_marker=births_per_marker if slowing_down else 0,
        seed=seed,
        comm=comm,
    )
    steady = None
    if slowing_down:
        surfaces = equilibrium.flux_surfaces(deposition.rho_edges)
        steady = slow_down(deposition, plasma, surfaces, comm=comm)
    return Injection(beam, deposition, steady)


def inject(
    result: BeamlineResult,
    placement: Placement,
    equilibrium: MagneticEquilibrium,
    plasma: Plasma,
    **kwargs: Any,
) -> Injection:
    """Deposit and slow down the neutrals at the port of a traced `Beamline`.

    ``placement`` puts the beamline in the machine; ``kwargs`` go to `inject_markers`.
    """
    return inject_markers(result.markers(placement), equilibrium, plasma, **kwargs)


@dataclass(frozen=True)
@method(
    equations={
        "objective": r"f = -\frac{I_\mathrm{CD}}{I E} \quad [\mathrm{A/W}]",
        "shine_through": r"g_1 = \frac{P_\mathrm{shine} / P_\mathrm{port}}{f_\mathrm{max}} - 1 \le 0",
        "duct": r"g_2 = \frac{P_\mathrm{duct} + P_\mathrm{reionized}}{P_\mathrm{max}} - 1 \le 0",
    },
    assumptions=(
        r"one evaluation traces the beamline (`Beamline.trace`), places its port on the midplane at $R_\mathrm{port}$ with the axis tangent to $R_\mathrm{tan}$ (`freeofcharge.tangential_injection`), deposits the neutrals and slows them down",
        r"the same seeds for every design (common random numbers), so the objective is a smooth function of the parameters up to the reionization's sampling",
    ),
)
class InjectorDesign:
    """A beamline and its beam in a plasma, as a design for beamtracer's searches.

    The parameters are settings of the `Beamline` (`PARAMETERS`) and the
    ``tangency_radius`` of the beam axis; with a traced beamlet (`Beamline.optics`)
    also the accelerator's, those of its ``NegativeIonBeamlet``
    (``beamtracer.optimization.beamlet.PARAMETERS``: the extraction voltage, the
    aperture radii, the gaps, ...). ``problem(bounds)`` is the problem of driving
    the most current per watt of accelerated beam, for
    ``beamtracer.optimization.optimize`` or ``scan``.
    """

    beamline: Beamline
    equilibrium: MagneticEquilibrium
    plasma: Plasma
    port_radius: float
    tangency_radius: float
    shine_through_limit: float = 0.05
    duct_power_limit: float = 2.0e6
    step: float = 0.02
    rho_edges: Any = None
    births_per_marker: int = 1
    """Major radius of the port [m]."""
    """Tangency radius of the beam axis [m]."""
    """Largest share of the port power that may shine through."""
    """Largest power the duct walls may take [W]."""
    """Step of the deposition along the lines [m]."""
    """Shells of the profiles; 50 equal ones if None."""
    """Births sampled per marker for the slowing down."""

    @property
    def placement(self) -> Placement:
        """Return where the beamline is: its port on the midplane, the axis tangential."""
        origin, direction = tangential_injection(self.tangency_radius, self.port_radius)
        return plasma_data_module().Placement(
            origin, direction, axis_point=self.beamline.port
        )

    @property
    def parameters(self) -> dict[str, str]:
        """Return the parameters this design can vary, with their units."""
        if self.beamline.optics is None:
            return dict(PARAMETERS)
        from beamtracer.optimization.beamlet import PARAMETERS as ACCELERATOR

        return {**PARAMETERS, **ACCELERATOR}

    def at(self, values: Mapping[str, float] | None = None) -> InjectorDesign:
        """Return this design with the parameters in ``values`` changed.

        Raises `ValueError` for an accelerator that cannot be built.
        """
        values = dict(values or {})
        unknown = set(values) - set(self.parameters)
        if unknown:
            raise ValueError(f"not parameters of the design: {sorted(unknown)}")
        tangency = values.pop("tangency_radius", self.tangency_radius)
        accelerator = {name: values.pop(name) for name in set(values) - set(PARAMETERS)}
        beamline = replace(self.beamline, **values)
        if accelerator:
            assert beamline.optics is not None  # the names come from its parameters
            beamline = replace(beamline, optics=beamline.optics.at(accelerator))
        return replace(self, beamline=beamline, tangency_radius=float(tangency))

    def run(self) -> tuple[BeamlineResult, Injection]:
        """Trace the beamline and inject its neutrals."""
        result = self.beamline.trace()
        injection = inject(
            result,
            self.placement,
            self.equilibrium,
            self.plasma,
            step=self.step,
            rho_edges=self.rho_edges,
            births_per_marker=self.births_per_marker,
            seed=self.beamline.seed,
        )
        return result, injection

    def evaluate(self, case: InjectorDesign) -> Evaluation:
        """Run a design (this one at some parameters, see `at`) and measure it."""
        from beamtracer.optimization import Evaluation

        result, injection = case.run()
        power = case.beamline.power
        deposition = injection.deposition
        duct = result.power_on("duct") + result.power_on("duct, reionized")
        return Evaluation(
            objectives={"current_drive": -injection.driven_current / power},
            constraints={
                "shine_through": deposition.shine_through_fraction
                / case.shine_through_limit
                - 1.0,
                "duct": duct / case.duct_power_limit - 1.0,
            },
            converged=bool(np.isfinite(injection.driven_current)),
            diagnostics={
                "driven_current": injection.driven_current,
                "port_power": result.port_power,
                "transmission": result.transmission,
                "neutral_fraction": float(result.charge_fractions[1]),
                "beamlet_divergence": result.beamlet_divergence,
                "neutralizer_power": result.power_on("neutralizer"),
                "dump_power": result.power_on("dump"),
                "duct_power": duct,
                "absorbed_power": deposition.absorbed_power,
                "shine_through_power": deposition.shine_through_power,
                "shine_through_fraction": deposition.shine_through_fraction,
            },
        )

    def design(self, bounds: Mapping[str, tuple[float, float]]) -> Design:
        """Return the design of the parameters in ``bounds`` (``{name: (lower, upper)}``)."""
        from beamtracer.optimization import Design, Parameter

        units = self.parameters
        unknown = set(bounds) - set(units)
        if unknown:
            raise ValueError(f"not parameters of the design: {sorted(unknown)}")
        return Design(
            tuple(
                Parameter(name, lower, upper, units[name])
                for name, (lower, upper) in bounds.items()
            ),
            build=self.at,
        )

    def problem(
        self,
        bounds: Mapping[str, tuple[float, float]],
        constraints: tuple[str, ...] = ("shine_through", "duct"),
    ) -> Problem:
        """Return the problem of driving the most current per accelerated watt.

        ``constraints`` are some of ``"shine_through"`` and ``"duct"``; the others
        are kept as diagnostics.
        """
        from beamtracer.optimization import Problem

        return Problem(
            self.design(bounds),
            self.evaluate,
            objectives=("current_drive",),
            constraints=constraints,
        )
