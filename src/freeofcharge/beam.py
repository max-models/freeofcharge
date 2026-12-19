"""Neutral beam markers: fast hydrogen atoms on straight lines.

A marker is a stream of atoms: a position and a velocity (Cartesian, $z$
vertical) and a weight in atoms per second, held in a
`plasmacoll.ParticleArrays`. With MPI every rank holds its own share of
the markers. `NeutralBeam.from_dataset` takes the markers a beamline
model hands on in plasma-data's beam-marker layout (`plasma_data.beam_markers`):
beamtracer's rays or picnic's tracked markers at the port, with the mass of
their particles, so that the beam here carries the power handed over, and
the beamlet each marker comes from.

The physical settings of `tangential_injection` and `NeutralBeam.gaussian`
take astropy Quantities (``60 * u.keV``), strings such as ``"60 keV"`` or
plain numbers in SI units, eV for the energy and rad for the angles.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
from maybempi import MPI
from methodcard import method
from plasma_params.units import to_array, to_unit
from plasmacoll import ParticleArrays, make_rng
from plasmacoll.constants import ATOMIC_MASS, ELEMENTARY_CHARGE

if TYPE_CHECKING:
    from plasma_data import Placement


def plasma_data_module() -> Any:
    """Return plasma-data, the owner of the beam-marker layout and the field maps.

    Loaded on first use: the hand-off with a beamline model is the optional extra
    ``markers``.
    """
    try:
        import plasma_data
    except ImportError as error:  # pragma: no cover - depends on the extra
        raise ImportError(
            "beam markers and field maps need plasma-data: uv pip install plasma-data"
        ) from error
    return plasma_data


__all__ = ["NeutralBeam", "tangential_injection"]


@method(
    equations={
        "start": r"\mathbf{x}_\mathrm{start} = \mathbf{x}_\mathrm{tan} - \sqrt{R_\mathrm{start}^2 - R_\mathrm{tan}^2}\;\hat d",
    },
    assumptions=(
        r"a horizontal axis tangent to $R = R_\mathrm{tan}$, starting at $R = R_\mathrm{start} > R_\mathrm{tan}$",
    ),
)
def tangential_injection(
    tangency_radius: float,
    start_radius: float,
    *,
    height: float = 0.0,
    toroidal_angle: float = 0.0,
    sense: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the start point [m] and direction of a horizontal beam axis.

    The axis is tangent to the circle $R$ = ``tangency_radius`` [m] at the
    toroidal angle ``toroidal_angle`` [rad] and starts at $R$ = ``start_radius``
    [m], at $Z$ = ``height`` [m]; ``sense = +1`` points along $+\varphi$ at the
    tangency point. The lengths and the angle take quantities (``"5.3 m"``,
    ``30 * u.deg``).
    """
    tangency_radius = to_unit(tangency_radius, "m", "tangency_radius")
    start_radius = to_unit(start_radius, "m", "start_radius")
    height = to_unit(height, "m", "height")
    toroidal_angle = to_unit(toroidal_angle, "rad", "toroidal_angle")
    if start_radius <= tangency_radius:
        raise ValueError("the start radius must exceed the tangency radius")
    if sense not in (1, -1):
        raise ValueError("sense must be +1 or -1")
    cos_p, sin_p = np.cos(toroidal_angle), np.sin(toroidal_angle)
    tangent_point = np.array([tangency_radius * cos_p, tangency_radius * sin_p, height])
    direction = sense * np.array([-sin_p, cos_p, 0.0])
    length = np.sqrt(start_radius**2 - tangency_radius**2)
    return tangent_point - length * direction, direction


@dataclass
class NeutralBeam:
    """Neutral markers of one isotope (positions ``(N, 3)``, weights in atoms/s)."""

    markers: ParticleArrays
    mass_number: int
    mass: float = 0.0
    beamlet: np.ndarray | None = None
    """Atomic mass number of the beam atoms (1 H, 2 D, 3 T)."""
    """Atom mass [kg]; the mass number in atomic mass units if 0. Markers from a
    beamline model bring their own (2.014 u for D), which sets their energy."""
    """Index of the beamlet (the aperture of the injector's grid) each of this
    rank's markers comes from, ``(N,)``; None if the beam does not know."""

    def __post_init__(self) -> None:
        """Fill in the mass and check the beamlet indices."""
        if not self.mass:
            self.mass = self.mass_number * ATOMIC_MASS
        self.mass = float(self.mass)
        if self.beamlet is not None:
            self.beamlet = np.asarray(self.beamlet, dtype=np.int64).reshape(-1)
            if self.beamlet.shape[0] != self.size:
                raise ValueError("beamlet needs one index per marker")

    @property
    def size(self) -> int:
        """Return the number of local markers."""
        return int(self.markers.weights.shape[0])

    @property
    def speeds(self):
        """Return the marker speeds [m/s]."""
        return xp.sqrt(xp.sum(self.markers.velocities**2, axis=1))

    @property
    def energies(self):
        """Return the marker energies [eV]."""
        return 0.5 * self.mass * self.speeds**2 / ELEMENTARY_CHARGE

    @property
    def directions(self):
        """Return the unit directions ``(N, 3)``."""
        return self.markers.velocities / self.speeds[:, None]

    def power(self, comm: MPI.Comm | None = None) -> float:
        """Return the beam power over all ranks [W]."""
        local = float(xp.sum(self.markers.weights * self.energies)) * ELEMENTARY_CHARGE
        return local if comm is None else comm.allreduce(local)

    @classmethod
    def concatenate(cls, beams: Sequence[NeutralBeam]) -> NeutralBeam:
        """Join beams of one isotope (e.g. energy components).

        The beamlet indices are kept when every beam has them.
        """
        mass_numbers = {beam.mass_number for beam in beams}
        if len(mass_numbers) != 1:
            raise ValueError(f"beams of different isotopes: {sorted(mass_numbers)}")
        masses = [beam.mass for beam in beams]
        if not np.allclose(masses, masses[0], rtol=1.0e-9, atol=0.0):
            raise ValueError(f"beams of different atom masses: {sorted(masses)}")
        beamlets = [beam.beamlet for beam in beams]
        return cls(
            ParticleArrays(
                xp.concatenate([b.markers.positions for b in beams]),
                xp.concatenate([b.markers.velocities for b in beams]),
                xp.concatenate([b.markers.weights for b in beams]),
            ),
            mass_numbers.pop(),
            masses[0],
            None if any(b is None for b in beamlets) else np.concatenate(beamlets),  # type: ignore[arg-type]
        )

    @classmethod
    @method(
        equations={
            "positions": r"\mathbf{x} = \mathbf{x}_0 + w_h N_1 \hat h + w_v N_2 \hat v",
            "directions": r"\hat d \propto \hat a + \tan\theta_h \hat h + \tan\theta_v \hat v, \qquad \hat h = \hat a\times\hat z, \quad \hat v = \hat h\times\hat a",
            "weight": r"w = \frac{P}{E e N}",
        },
        assumptions=(
            r"mono-energetic, atoms of `mass` (the mass number in atomic mass units by default); $N_{1,2}$ standard normal, $\theta_{h,v}$ Gaussian with the core or (for `halo_fraction`) the halo divergence",
            r"the weights sum to the power $P$ over all ranks",
        ),
    )
    def gaussian(
        cls,
        origin,
        direction,
        energy: float,
        power: float,
        *,
        mass_number: int = 2,
        mass: float | None = None,
        width: float | tuple[float, float] = 0.0,
        divergence: float | tuple[float, float] = 0.0,
        halo_fraction: float = 0.0,
        halo_divergence: float | tuple[float, float] = 0.0,
        markers: int = 10000,
        seed: int | None = None,
        comm: MPI.Comm | None = None,
    ) -> NeutralBeam:
        """Return a mono-energetic beam with Gaussian width and divergence.

        The marker positions spread about ``origin`` with standard deviation
        ``width`` [m] across the axis, and their directions with standard
        deviations ``divergence`` [rad] in the two planes containing the axis:
        each a scalar or ``(horizontal, vertical)``, horizontal being the
        plane of the axis and $z$-normal. A share ``halo_fraction`` of the
        markers has the ``halo_divergence`` instead (core and halo, as BBNBI
        describes a beamlet). The markers are split between the ranks of
        ``comm``; the weights give ``power`` [W] over all of them.

        ``origin``, ``energy``, ``power``, ``width`` and the divergences take
        astropy Quantities or strings (``"1 MeV"``, ``"16.5 MW"``, ``"5 mrad"``)
        as well as numbers in the units below.

        Args:
            origin: Centre of the source plane [m].
            direction: Beam axis (any length).
            energy: Atom energy [eV].
            power: Beam power [W].
            mass_number: Isotope.
            mass: Atom mass [kg] (or a quantity); ``mass_number`` atomic mass
                units if None.
            width: Source half-width (standard deviation) [m].
            divergence: Core divergence (standard deviation) [rad].
            halo_fraction: Share of markers in the halo.
            halo_divergence: Halo divergence [rad].
            markers: Number of markers over all ranks.
            seed: Seed of the random streams (per rank).
            comm: Communicator; serial if None.
        """
        origin = to_array(origin, "m", "origin")
        energy = to_unit(energy, "eV", "energy")
        power = to_unit(power, "W", "power")
        width = to_unit(width, "m", "width")
        divergence = to_unit(divergence, "rad", "divergence")
        halo_divergence = to_unit(halo_divergence, "rad", "halo_divergence")
        mass = to_unit(mass, "kg", "mass")
        mass = mass_number * ATOMIC_MASS if mass is None else float(mass)
        rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
        local = markers // size + (1 if rank < markers % size else 0)
        rng = make_rng(seed, rank)

        axis = np.asarray(direction, dtype=float)
        axis = axis / np.linalg.norm(axis)
        horizontal = np.cross(axis, [0.0, 0.0, 1.0])
        if np.linalg.norm(horizontal) < 1.0e-12:
            horizontal = np.array([1.0, 0.0, 0.0])
        horizontal /= np.linalg.norm(horizontal)
        vertical = np.cross(horizontal, axis)

        def pair(value: float | tuple[float, float]) -> tuple[float, float]:
            values = np.broadcast_to(np.asarray(value, dtype=float), (2,))
            return float(values[0]), float(values[1])

        width_h, width_v = pair(width)
        core_h, core_v = pair(divergence)
        halo_h, halo_v = pair(halo_divergence)
        normal = xp.asarray(rng.standard_normal((local, 4)))
        halo = xp.asarray(rng.random(local)) < halo_fraction
        angle_h = normal[:, 0] * xp.where(halo, halo_h, core_h)
        angle_v = normal[:, 1] * xp.where(halo, halo_v, core_v)

        axis_x = xp.asarray(axis)
        horizontal_x = xp.asarray(horizontal)
        vertical_x = xp.asarray(vertical)
        directions = (
            axis_x[None, :]
            + xp.tan(angle_h)[:, None] * horizontal_x[None, :]
            + xp.tan(angle_v)[:, None] * vertical_x[None, :]
        )
        directions /= xp.sqrt(xp.sum(directions**2, axis=1))[:, None]
        positions = (
            xp.asarray(np.asarray(origin, dtype=float))[None, :]
            + (width_h * normal[:, 2])[:, None] * horizontal_x[None, :]
            + (width_v * normal[:, 3])[:, None] * vertical_x[None, :]
        )
        speed = np.sqrt(2.0 * energy * ELEMENTARY_CHARGE / mass)
        rate = power / (energy * ELEMENTARY_CHARGE) / markers
        return cls(
            ParticleArrays(positions, speed * directions, xp.full(local, rate)),
            mass_number,
            mass,
        )

    @classmethod
    @method(
        equations={
            "power": r"P = \sum_p w_p\, \tfrac12 m |\mathbf{v}_p|^2, \qquad m \text{ the dataset's } \texttt{mass} \text{ of the neutral state}",
            "placed": r"\mathbf{x}' = \mathbf{o} + R\,(\mathbf{x} - x_0\hat{\mathbf{e}}_x), \qquad \mathbf{v}' = R\,\mathbf{v} \quad \text{(`plasma\_data.Placement`)}",
        },
        assumptions=(
            r"only the neutrals (state `neutral`, `0` by default) are taken; the atoms keep the dataset's mass of that state, so the beam carries the power handed over",
            r"energies are classical; markers written with the relativistic energy lose $\tfrac34 v^2/c^2$ of their power (0.08 % for 1 MeV D)",
        ),
    )
    def from_dataset(
        cls,
        dataset,
        *,
        placement: Placement | None = None,
        mass_number: int | None = None,
        neutral: str = "0",
        comm: MPI.Comm | None = None,
    ) -> NeutralBeam:
        """Return the neutral markers of a dataset, e.g. a beamline's at its port.

        The dataset follows plasma-data's beam-marker layout (`plasma_data.beam_markers`,
        checked here): ``position`` and ``velocity`` over ``(component, marker)``,
        ``weight`` [atoms/s] and ``state`` over ``marker``, and the particle
        ``mass`` [kg] of each state as an attribute, as beamtracer
        (``beamtracer.beamline.Markers.to_dataset``) and picnic
        (``WholeBeamResult.port_markers``) write them. Only the neutrals (the
        state ``neutral``: ``"0"``, or ``"H0"`` for the atoms of a positive-ion
        beam, whose full-, half- and third-energy components differ only in speed)
        are taken; they keep the dataset's mass of that state and, if it has them,
        the ``beamlet`` indices. Markers in the frame of the machine are taken as they
        are; markers in the beamline frame need the ``placement`` of the beamline
        in the machine. ``mass_number`` defaults to the mass in atomic masses,
        rounded. The markers are split between the ranks of ``comm``.
        """
        plasma_data_module().check_beam_markers(dataset)
        frame = dataset.attrs["frame"]
        if frame == "beamline" and placement is None:
            raise ValueError(
                "the markers are in the beamline frame: give the placement of the "
                "beamline in the machine"
            )
        if frame == "machine" and placement is not None:
            raise ValueError("the markers are already placed in the machine frame")
        mass = plasma_data_module().state_mass(dataset, neutral)
        if mass_number is None:
            mass_number = round(mass / ATOMIC_MASS)
        state = np.asarray(dataset["state"].values).astype(str)
        index = np.flatnonzero(state == neutral)
        if comm is not None:
            index = index[comm.Get_rank() :: comm.Get_size()]
        positions = dataset["position"].values[:, index]
        velocities = dataset["velocity"].values[:, index]
        if placement is not None:
            positions = placement.points_to_machine(positions)
            velocities = placement.vectors_to_machine(velocities)
        return cls(
            ParticleArrays(
                xp.asarray(positions.T, dtype=float),
                xp.asarray(velocities.T, dtype=float),
                xp.asarray(dataset["weight"].values[index], dtype=float),
            ),
            int(mass_number),
            mass,
            dataset["beamlet"].values[index] if "beamlet" in dataset else None,
        )
