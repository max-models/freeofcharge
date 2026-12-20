r"""Deposition of a neutral beam in the plasma: births and shine-through.

Every marker flies on a straight line from its position. Along it the line is
cut into steps of length $\Delta s$; at each step's midpoint inside the last closed
flux surface the optical depth grows by $n_e \sigma_s \Delta s$, so the stream left
after step $k$ is $w\,e^{-\tau_k}$ and step $k$ ionises
$w\,(e^{-\tau_{k-1}} - e^{-\tau_k})$ atoms per second. Those are tallied on
shells of $\rho$ (the birth profile, without sampling noise). Births are then
sampled: for each of ``births_per_marker`` draws, the depth $\tau^*$ where the
cumulative ionised share reaches a uniform random fraction, the birth point by
linear interpolation of $\tau$ within its step, and the weight
$w\,(1 - e^{-\tau_\mathrm{total}})$ / ``births_per_marker``. A fast ion starts with the atom's
velocity.

With a first wall, a line enters the vessel at the first step inside the wall
and ends at the first step after that outside it: the shine-through hits the
wall there (to within $\Delta s$). Without a wall the line runs to its end.

Charge exchange is part of $\sigma_s$: an ion that becomes a fast neutral
again counts as stopped, not followed.

Every birth and every wall hit keeps the index of the marker it comes from
(`Deposition.birth_marker`, `Deposition.wall_hit_marker`), and the markers
keep the beamlet of the injector's grid they come from, when the beam knows
it: `Deposition.beamlet_powers` then says how much each beamlet deposits and
how much of it shines through.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cunumpy as xp
import numpy as np
import xarray as xr
from maybempi import MPI
from methodcard import method
from plasma_data import beam_markers
from plasma_params.units import to_unit
from plasmacoll import ParticleArrays, make_rng
from plasmacoll.constants import ATOMIC_MASS, ELEMENTARY_CHARGE

try:
    from simgeometry import RevolvedPolygon
except ImportError:  # simgeometry before the polygon's analytic crossings
    RevolvedPolygon = None  # type: ignore[assignment, misc]

from freeofcharge._output import output_dataset
from freeofcharge.beam import NeutralBeam
from freeofcharge.equilibrium import (
    FluxSurfaces,
    MagneticEquilibrium,
    radial_coordinate_of,
    rho_coordinate,
)
from freeofcharge.profiles import Plasma
from freeofcharge.stopping import StoppingModel, SuzukiStopping

__all__ = ["Deposition", "deposit"]


@dataclass
class Deposition:
    """The fast ions born in the plasma and the beam that shines through.

    The profiles and powers are sums over all ranks; the births, the wall hits
    and the per-marker arrays are this rank's.
    """

    births: ParticleArrays
    birth_rho: object
    birth_pitch: object
    birth_field: object
    mass_number: int
    rho_edges: np.ndarray
    birth_rate: np.ndarray
    power: np.ndarray
    injected_power: float
    absorbed_power: float
    shine_through_power: float
    wall_hits: ParticleArrays | None
    radial_coordinate: str = "poloidal"
    transmission: object = None
    mass: float = 0.0
    birth_marker: object = None
    wall_hit_marker: object = None
    marker_power: object = None
    beamlet: np.ndarray | None = None
    """Birth positions ``(N, 3)``, velocities and weights [ions/s]."""
    r"""$\rho$ of each birth."""
    r"""$v_\parallel / v$ of each birth (positive along $\mathbf{B}$)."""
    """$|B|$ at each birth [T]."""
    """Ions born per second in each shell."""
    """Beam power deposited in each shell [W]."""
    """Where the shine-through meets the wall: positions, velocities, weights
    [atoms/s]; None without a wall."""
    r"""The flux $\rho$ is the root of, the equilibrium's (`freeofcharge.rho_coordinate`)."""
    r"""$e^{-\tau_\mathrm{total}}$ of each of this rank's markers, in the beam's order:
    the share of its stream that shines through (`freeofcharge.shine_through`)."""
    """Atom mass [kg], the beam's; the mass number in atomic mass units if 0."""
    """Index (into this rank's markers, the beam's order) of the marker each birth
    comes from."""
    """Index of the marker of each wall hit; None without a wall."""
    """Injected power of each of this rank's markers [W], in the beam's order."""
    """Beamlet index of each of this rank's markers; None if the beam has none."""

    def __post_init__(self) -> None:
        """Fill in the atom mass."""
        if not self.mass:
            self.mass = self.mass_number * ATOMIC_MASS

    @classmethod
    def combine(cls, depositions: Sequence[Deposition]) -> Deposition:
        """Return the sum of depositions on the same shells, of one isotope.

        For example the energy components and sources of an injector, to be
        slowed down together: profiles and powers add up, births and wall hits
        are joined.
        """
        if not depositions:
            raise ValueError("nothing to combine")
        first = depositions[0]
        for other in depositions[1:]:
            if not np.array_equal(other.rho_edges, first.rho_edges):
                raise ValueError("the depositions have different shells")
            if other.mass_number != first.mass_number:
                raise ValueError("the depositions are of different isotopes")
            if not np.isclose(other.mass, first.mass, rtol=1.0e-9, atol=0.0):
                raise ValueError("the depositions are of different atom masses")
            if other.radial_coordinate != first.radial_coordinate:
                raise ValueError("the depositions have different radial coordinates")

        def join(parts: list[ParticleArrays]) -> ParticleArrays:
            return ParticleArrays(
                xp.concatenate([p.positions for p in parts]),
                xp.concatenate([p.velocities for p in parts]),
                xp.concatenate([p.weights for p in parts]),
            )

        hits = [d.wall_hits for d in depositions if d.wall_hits is not None]
        transmissions = [d.transmission for d in depositions]

        def per_marker(name: str, offsets: np.ndarray | None = None):
            """Join a per-marker array; None unless every deposition has it."""
            parts = [getattr(d, name) for d in depositions]
            if any(part is None for part in parts):
                return None
            parts = [np.asarray(xp.to_numpy(part)) for part in parts]
            if offsets is not None:
                parts = [
                    part + shift for part, shift in zip(parts, offsets, strict=True)
                ]
            return np.concatenate(parts)

        # the marker indices of each deposition follow those of the ones before it
        if any(t is None for t in transmissions):
            offsets = None
        else:
            counts = [int(xp.asarray(t).shape[0]) for t in transmissions]
            offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        return cls(
            births=join([d.births for d in depositions]),
            birth_rho=xp.concatenate([xp.asarray(d.birth_rho) for d in depositions]),
            birth_pitch=xp.concatenate(
                [xp.asarray(d.birth_pitch) for d in depositions]
            ),
            birth_field=xp.concatenate(
                [xp.asarray(d.birth_field) for d in depositions]
            ),
            mass_number=first.mass_number,
            rho_edges=first.rho_edges,
            birth_rate=np.sum([d.birth_rate for d in depositions], axis=0),
            power=np.sum([d.power for d in depositions], axis=0),
            injected_power=sum(d.injected_power for d in depositions),
            absorbed_power=sum(d.absorbed_power for d in depositions),
            shine_through_power=sum(d.shine_through_power for d in depositions),
            wall_hits=join(hits) if hits else None,
            radial_coordinate=first.radial_coordinate,
            transmission=None
            if any(t is None for t in transmissions)
            else xp.concatenate([xp.asarray(t) for t in transmissions]),
            mass=first.mass,
            birth_marker=None
            if offsets is None
            else per_marker("birth_marker", offsets),
            wall_hit_marker=None
            if offsets is None or len(hits) != len(depositions)
            else per_marker("wall_hit_marker", offsets),
            marker_power=per_marker("marker_power"),
            beamlet=per_marker("beamlet"),
        )

    @method(
        equations={
            "injected": r"P_b = \sum_{p \in b} w_p E_p",
            "shine_through": r"P_b^\mathrm{shine} = \sum_{p \in b} w_p E_p\, e^{-\tau_p}, \qquad P_b^\mathrm{abs} = P_b - P_b^\mathrm{shine}",
        },
        assumptions=(
            r"$b$ the beamlet index the beamline gave each marker $p$; summed over the ranks of `comm`",
        ),
    )
    def beamlet_powers(self, comm: MPI.Comm | None = None) -> xr.Dataset:
        """Return the power each beamlet injects, deposits and shines through.

        Over ``beamlet`` (the indices the beam's markers carry, e.g. the apertures
        of beamtracer's ``ApertureGrid``): ``injected_power``, ``absorbed_power``
        and ``shine_through_power`` [W] and the ``shine_through_fraction``, summed
        over the ranks of ``comm``. Raises if the beam had no beamlet indices.
        """
        if self.beamlet is None or self.marker_power is None:
            raise ValueError("the beam's markers carry no beamlet index")
        beamlet = np.asarray(self.beamlet, dtype=np.int64)
        power = np.asarray(xp.to_numpy(self.marker_power), dtype=float)
        shine = power * np.asarray(xp.to_numpy(self.transmission), dtype=float)
        count = int(beamlet.max()) + 1 if beamlet.size else 0
        if comm is not None:
            count = comm.allreduce(count, op=MPI.MAX)
        sums = np.stack(
            [
                np.bincount(beamlet, weights=power, minlength=count),
                np.bincount(beamlet, weights=shine, minlength=count),
            ]
        )
        if comm is not None:
            sums = comm.allreduce(sums)
        injected, through = sums
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = np.where(injected > 0.0, through / injected, 0.0)
        watts = {"units": "W"}
        return xr.Dataset(
            {
                "injected_power": ("beamlet", injected, watts),
                "absorbed_power": ("beamlet", injected - through, watts),
                "shine_through_power": ("beamlet", through, watts),
                "shine_through_fraction": ("beamlet", fraction, {"units": "1"}),
            },
            coords={"beamlet": np.arange(count)},
        )

    @property
    def shine_through_fraction(self) -> float:
        """Return the share of the injected power that is not absorbed."""
        return self.shine_through_power / self.injected_power

    def power_density(self, surfaces: FluxSurfaces) -> np.ndarray:
        r"""Return the deposited power per volume of each shell [$\mathrm{W/m^3}$]."""
        return self.power / surfaces.volume

    @method(
        equations={
            "power": r"P_i = w_i\, \tfrac12 m |\mathbf{v}_i|^2, \qquad \sum_i P_i = P_\mathrm{abs}",
        },
        assumptions=(
            r"the fast ions carry the atom's mass and velocity (the electron lost at the ionisation is not counted), as the deposited power does",
            r"a single state `+`; the frame of the machine, without a placement",
        ),
    )
    def births_dataset(self, source: str = "freeofcharge") -> xr.Dataset:
        r"""Return this rank's fast ions in plasma-data's beam-marker layout.

        The births in the machine frame as markers of state ``"+"``: positions,
        velocities and ions per second, with their ``rho`` and ``pitch``
        ($v_\parallel / v$, positive along $\mathbf{B}$), and the ``beamlet`` of the
        marker each comes from if the beam had them. The hand-off to an orbit or
        hybrid code (PolarPIC's markers); summed over the ranks, the power equals the
        absorbed power.
        """
        births = self.births
        beamlet = None
        if self.beamlet is not None and self.birth_marker is not None:
            beamlet = np.asarray(self.beamlet)[np.asarray(self.birth_marker, int)]
        return beam_markers(
            np.asarray(xp.to_numpy(births.positions), dtype=float).T,
            np.asarray(xp.to_numpy(births.velocities), dtype=float).T,
            np.asarray(xp.to_numpy(births.weights), dtype=float),
            mass=self.mass,
            state="+",
            states=("+",),
            beamlet=beamlet,
            rho=np.asarray(xp.to_numpy(self.birth_rho), dtype=float),
            pitch=np.asarray(xp.to_numpy(self.birth_pitch), dtype=float),
            frame="machine",
            source=f"{source}: births of the deposition ({self.radial_coordinate} rho)",
        )

    def to_dataset(self, surfaces: FluxSurfaces | None = None) -> xr.Dataset:
        """Return the profiles on the shell centres, with densities if ``surfaces``."""
        rho = 0.5 * (self.rho_edges[1:] + self.rho_edges[:-1])
        variables = {
            "birth_rate": (
                "rho",
                self.birth_rate,
                {"long_name": "birth rate", "units": "1/s"},
            ),
            "power": (
                "rho",
                self.power,
                {"long_name": "deposited power", "units": "W"},
            ),
        }
        if surfaces is not None:
            variables["power_density"] = (
                "rho",
                self.power_density(surfaces),
                {"long_name": "deposited power density", "units": "W/m^3"},
            )
            variables["birth_density"] = (
                "rho",
                self.birth_rate / surfaces.volume,
                {"long_name": "birth rate density", "units": "1/(m^3 s)"},
            )
            variables["volume"] = (
                "rho",
                surfaces.volume,
                {"long_name": "shell volume", "units": "m^3"},
            )
        dataset = xr.Dataset(
            variables,
            coords={"rho": ("rho", rho, rho_coordinate(self.radial_coordinate))},
            attrs={
                "radial_coordinate": self.radial_coordinate,
                "injected_power": self.injected_power,
                "absorbed_power": self.absorbed_power,
                "shine_through_power": self.shine_through_power,
                "shine_through_fraction": self.shine_through_fraction,
            },
        )
        return output_dataset(dataset)


def allreduce(values, comm: MPI.Comm | None):
    """Sum an array over the ranks of ``comm`` in place and return it."""
    if comm is not None and comm.Get_size() > 1:
        with xp.mpi.mpi_buffer(values, send=True, recv=True) as buffer:
            comm.Allreduce(MPI.IN_PLACE, buffer, op=MPI.SUM)
    return values


def _path_length(beam: NeutralBeam, equilibrium: MagneticEquilibrium) -> float:
    """Return a length every line needs to cross the whole equilibrium box."""
    positions = xp.to_numpy(beam.markers.positions)
    lower, upper = equilibrium.bounds
    if positions.shape[0] > 0:
        lower = np.minimum(lower, positions.min(axis=0))
        upper = np.maximum(upper, positions.max(axis=0))
    return float(np.linalg.norm(upper - lower))


def _step_window(positions, directions, equilibrium, step: float, n_steps: int):
    r"""Return per line the first and the end step that can be in the plasma.

    The steps whose midpoints lie in the cylinder $R \le R_\max$,
    $Z_\min \le Z \le Z_\max$ around the equilibrium's box, padded by 2 % of its
    size and one step; a line that misses it gets an empty window.
    """
    lower, upper = (np.asarray(b, dtype=float) for b in equilibrium.bounds)
    pad = 0.02 * float(np.max(upper - lower)) + step
    r_max = float(max(np.abs(lower[:2]).max(), np.abs(upper[:2]).max())) + pad
    z_lo, z_hi = lower[2] - pad, upper[2] + pad
    p, d = xp.asarray(positions), xp.asarray(directions)
    # R(s)^2 <= r_max^2: a s^2 + b s + c <= 0
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = 2.0 * (p[:, 0] * d[:, 0] + p[:, 1] * d[:, 1])
    c = p[:, 0] ** 2 + p[:, 1] ** 2 - r_max**2
    root = xp.sqrt(xp.maximum(b**2 - 4.0 * a * c, 0.0))
    vertical = a < 1.0e-12
    safe_a = xp.where(vertical, 1.0, a)
    s_in = xp.where(
        vertical, xp.where(c <= 0.0, -xp.inf, xp.inf), (-b - root) / (2.0 * safe_a)
    )
    s_out = xp.where(
        vertical, xp.where(c <= 0.0, xp.inf, -xp.inf), (-b + root) / (2.0 * safe_a)
    )
    s_out = xp.where(b**2 - 4.0 * a * c < 0.0, -xp.inf, s_out)
    # Z_min <= Z(s) <= Z_max
    flat = xp.abs(d[:, 2]) < 1.0e-12
    safe_dz = xp.where(flat, 1.0, d[:, 2])
    t1, t2 = (z_lo - p[:, 2]) / safe_dz, (z_hi - p[:, 2]) / safe_dz
    within = (p[:, 2] >= z_lo) & (p[:, 2] <= z_hi)
    z_in = xp.where(flat, xp.where(within, -xp.inf, xp.inf), xp.minimum(t1, t2))
    z_out = xp.where(flat, xp.where(within, xp.inf, -xp.inf), xp.maximum(t1, t2))
    s_in, s_out = xp.maximum(s_in, z_in), xp.minimum(s_out, z_out)
    first = xp.clip(
        xp.floor(xp.where(xp.isfinite(s_in), s_in, -1.0) / step), 0, n_steps
    )
    last = xp.clip(
        xp.ceil(xp.where(xp.isfinite(s_out), s_out, n_steps * step) / step), 0, n_steps
    )
    empty = s_out <= s_in
    first = xp.where(empty, n_steps, first).astype(int)
    last = xp.where(empty, 0, last).astype(int)
    return first, last


def _surface_intervals(surface, origin, direction, length, max_crossings=8):
    """The inside intervals of straight lines through a revolved surface.

    Returns a list of ``(entry, exit)`` pairs, each arrays over the lines [m]; an
    interval is absent (``nan``) where the line is not inside. The crossings are
    analytic (`RevolvedPolygon.crossings`) and the search is restarted just past
    each hit, so every interval along a line is found.
    """
    n = origin.shape[1]
    inside = xp.asarray(surface.contains_points(origin), dtype=bool)
    entry = xp.where(inside, 0.0, xp.nan)
    base = xp.zeros(n)
    active = xp.ones(n, dtype=bool)
    intervals: list[tuple[Any, Any]] = []
    end = origin + length * direction
    for _ in range(max_crossings):
        if not bool(xp.any(active)):
            break
        start = origin + base[None, :] * direction
        result = surface.crossings(start, end)
        hit = xp.asarray(result.hit, dtype=bool) & active
        if not bool(xp.any(hit)):
            break
        fraction = xp.asarray(result.fraction, dtype=float)
        s_hit = base + fraction * (length - base)
        closing = hit & inside
        if bool(xp.any(closing)):
            intervals.append((entry, xp.where(closing, s_hit, xp.nan)))
        opening = hit & ~inside
        entry = xp.where(opening, s_hit, entry)
        inside = xp.where(hit, ~inside, inside)
        base = xp.where(hit, s_hit + 1.0e-9 * length, base)
        active = hit & (s_hit < (1.0 - 1.0e-8) * length)
    if bool(xp.any(inside)):
        intervals.append((entry, xp.where(inside, length, xp.nan)))
    return intervals


def _revolved_surface(equilibrium, name: str):
    """A `RevolvedPolygon` of the equilibrium's boundary or wall, or None."""
    polygon = getattr(equilibrium, name, None)
    vertices = getattr(polygon, "vertices", None)
    if vertices is None or RevolvedPolygon is None:
        return None
    try:
        return RevolvedPolygon(xp.to_numpy(vertices))
    except ValueError:
        return None


@method(
    equations={
        "attenuation": r"\frac{dI}{ds} = -n_e\,\sigma_s\, I \quad\Rightarrow\quad I = w\, e^{-\tau}, \qquad \tau(s) = \int_0^s n_e \sigma_s\, ds'",
        "optical_depth": r"\tau_k = \sum_{i \le k} n_e(s_i) \sigma_s(s_i)\, \Delta s, \qquad s_i = \left(i + \tfrac{1}{2}\right) \Delta s",
        "births": r"\dot N_k = w \left( e^{-\tau_{k-1}} - e^{-\tau_k} \right)",
        "powers": r"P_\mathrm{abs} = w \left(1 - e^{-\tau_\mathrm{total}}\right) E, \qquad P_\mathrm{shine} = w\, e^{-\tau_\mathrm{total}} E",
        "sampling": r"\tau^* = -\ln\!\left(1 - u\,(1 - e^{-\tau_\mathrm{total}})\right), \qquad w_\mathrm{birth} = \frac{w (1 - e^{-\tau_\mathrm{total}})}{n_b}",
        "pitch": r"\xi = \frac{\mathbf{v}\cdot\mathbf{B}}{v B}",
    },
    assumptions=(
        r"straight lines from the markers; midpoints outside the last closed surface do not attenuate",
        r"charge exchange counts as stopped (part of $\sigma_s$)",
        r"the wall crossing and the boundary are resolved to one step; a birth may lie half a step outside",
        r"$u$ uniform; the birth point by linear interpolation of $\tau$ within its step",
    ),
    components=(SuzukiStopping,),
)
def deposit(
    beam: NeutralBeam,
    equilibrium: MagneticEquilibrium,
    plasma: Plasma,
    stopping: StoppingModel | None = None,
    *,
    step: float = 0.01,
    rho_edges=None,
    births_per_marker: int = 1,
    max_length: float | None = None,
    seed: int | None = None,
    comm: MPI.Comm | None = None,
    chunk_points: int = 2_000_000,
) -> Deposition:
    r"""Return the deposition of ``beam`` in the plasma.

    Args:
        beam: This rank's markers.
        equilibrium: Flux, boundary and (optional) wall.
        plasma: Profiles.
        stopping: Stopping model; `SuzukiStopping` if None.
        step: Step $\Delta s$ along the lines [m]; a quantity such as ``"2 cm"``.
        rho_edges: Shells of the profiles; 50 equal ones if None.
        births_per_marker: Births sampled per marker (0 for profiles only).
        max_length: Length of the lines [m] (or a quantity); long enough to cross
            the grid if None.
        seed: Seed of the birth sampling (per rank).
        comm: Communicator over which the markers are split; serial if None.
        chunk_points: Line points held at once (memory).
    """
    radial_coordinate = radial_coordinate_of(equilibrium)
    plasma.check_radial_coordinate(radial_coordinate)
    step = to_unit(step, "m", "step")
    max_length = to_unit(max_length, "m", "max_length")
    stopping = SuzukiStopping() if stopping is None else stopping
    rho_edges = (
        np.linspace(0.0, 1.0, 51) if rho_edges is None else np.asarray(rho_edges, float)
    )
    n_shells = len(rho_edges) - 1
    shells = FluxSurfaces(rho_edges, np.zeros(0), np.zeros(0), np.zeros(0))
    length = _path_length(beam, equilibrium) if max_length is None else max_length
    n_steps = int(np.ceil(length / step))
    directions = beam.directions
    # only the steps that can lie in the equilibrium's box matter, with or
    # without a wall: the wall is inside the box, so a line outside it neither
    # attenuates nor hits anything
    window = _step_window(
        beam.markers.positions, directions, equilibrium, step, n_steps
    )
    longest = max(1, int(xp.max(window[1] - window[0])))
    chunk = max(1, chunk_points // longest)
    rank = 0 if comm is None else comm.Get_rank()
    rng = make_rng(seed, rank)

    energies = beam.energies
    # the energy of one atomic mass unit at the atoms' speed, whatever their mass
    energy_per_amu = energies * (ATOMIC_MASS / beam.mass)
    boundary_surface = _revolved_surface(equilibrium, "boundary")
    wall_surface = (
        _revolved_surface(equilibrium, "wall") if equilibrium.has_wall else None
    )
    exact = boundary_surface is not None

    tallies = xp.zeros((n_shells, 2))
    totals = xp.zeros(2)  # absorbed and shine-through power [W]
    birth_parts: list[tuple] = []
    hit_parts: list[tuple] = []
    transmission_parts: list = []
    birth_markers: list = []
    hit_markers: list = []

    for start in range(0, beam.size, chunk):
        sl = slice(start, min(start + chunk, beam.size))
        origin = beam.markers.positions[sl]
        direction = directions[sl]
        weight = beam.markers.weights[sl]
        first = int(xp.min(window[0][sl]))
        last = max(int(xp.max(window[1][sl])), first + 1)
        s_mid = (xp.arange(first, last) + 0.5) * step
        points = origin[:, None, :] + s_mid[None, :, None] * direction[:, None, :]
        shape = points.shape[:2]
        hit_s = xp.full(origin.shape[0], xp.inf)
        if exact:
            if wall_surface is not None:
                wall_intervals = _surface_intervals(
                    wall_surface, xp.transpose(origin), xp.transpose(direction), length
                )
                if wall_intervals:
                    _, exit = wall_intervals[0]
                    hit_s = xp.where(
                        xp.isfinite(exit) & (exit < (1.0 - 1.0e-12) * length),
                        exit,
                        xp.inf,
                    )
            has_hit = xp.isfinite(hit_s)
            boundary_intervals = _surface_intervals(
                boundary_surface,
                xp.transpose(origin),
                xp.transpose(direction),
                length,
            )
            total_overlap = xp.zeros(shape)
            offset_weighted = xp.zeros(shape)
            step_start = (first + xp.arange(shape[1])) * step
            for entry_s, exit_s in boundary_intervals:
                entry_s = xp.where(has_hit, xp.minimum(entry_s, hit_s), entry_s)
                exit_s = xp.where(has_hit, xp.minimum(exit_s, hit_s), exit_s)
                active_interval = xp.isfinite(entry_s) & (exit_s > entry_s)
                if not bool(xp.any(active_interval)):
                    continue
                left = xp.maximum(step_start[None, :], entry_s[:, None])
                right = xp.minimum((step_start + step)[None, :], exit_s[:, None])
                overlap = xp.where(
                    active_interval[:, None], xp.maximum(right - left, 0.0), 0.0
                )
                total_overlap += overlap
                offset_weighted += overlap * xp.where(
                    active_interval[:, None],
                    0.5 * (left + right) - step_start[None, :],
                    0.0,
                )
            offset = xp.where(
                total_overlap > 0.0,
                offset_weighted / xp.where(total_overlap > 0.0, total_overlap, 1.0),
                0.0,
            )
            inside = total_overlap > 0.0
            row, col = xp.nonzero(inside)
            clipped = (
                origin[:, None, :]
                + (step_start[None, :] + offset)[..., None] * direction[:, None, :]
            )
            rho = xp.minimum(equilibrium.rho_at(clipped[row, col]), 1.0)
            ne = plasma.electron_density(rho)
            sigma = stopping(
                energy_per_amu[sl][row],
                ne,
                plasma.electron_temperature(rho),
                plasma.ion_densities(rho),
                plasma.ion_mass_numbers,
                plasma.ion_charges,
            )
            dtau = xp.zeros(shape)
            dtau[row, col] = ne * sigma * total_overlap[row, col]
            tau = xp.cumsum(dtau, axis=1)
            alive = xp.ones(shape, dtype=bool)
            hit_step = xp.zeros(shape[0], dtype=int)
        else:
            if equilibrium.has_wall:
                in_wall = equilibrium.inside_wall_at(points)
                entered = xp.cumsum(in_wall, axis=1) > 0
                leaving = entered & ~in_wall
                alive = xp.cumsum(leaving, axis=1) == 0
                has_hit = xp.any(leaving, axis=1)
                hit_step = xp.argmax(leaving, axis=1)
            else:
                alive = xp.ones(shape, dtype=bool)
                has_hit = xp.zeros(shape[0], dtype=bool)
                hit_step = xp.zeros(shape[0], dtype=int)

            both = getattr(equilibrium, "rho_and_inside_at", None)
            if both is None:
                row, col = xp.nonzero(equilibrium.inside_at(points) & alive)
                rho = equilibrium.rho_at(points[row, col])
            else:
                # one evaluation for both where the equilibrium offers it
                rho_all, inside = both(points)
                row, col = xp.nonzero(inside & alive)
                rho = rho_all[row, col]
            ne = plasma.electron_density(rho)
            sigma = stopping(
                energy_per_amu[sl][row],
                ne,
                plasma.electron_temperature(rho),
                plasma.ion_densities(rho),
                plasma.ion_mass_numbers,
                plasma.ion_charges,
            )
            dtau = xp.zeros(shape)
            dtau[row, col] = ne * sigma * step
            tau = xp.cumsum(dtau, axis=1)
            total_overlap = xp.full(shape, step)
            offset = xp.zeros(shape)
        tau_before = tau - dtau
        absorbed = weight[:, None] * (xp.exp(-tau_before) - xp.exp(-tau))
        shell = xp.clip(
            shells.shell_index(xp.minimum(rho, 0.999999 * rho_edges[-1])),
            0,
            n_shells - 1,
        )
        rate = absorbed[row, col]
        tallies += xp.algorithms.segment_sum(
            xp.stack([rate, rate * energies[sl][row] * ELEMENTARY_CHARGE], axis=-1),
            shell,
            n_shells,
        )
        tau_total = tau[:, -1]
        stopped = 1.0 - xp.exp(-tau_total)
        transmission_parts.append(1.0 - stopped)
        totals += (
            xp.stack(
                [
                    xp.sum(weight * stopped * energies[sl]),
                    xp.sum(weight * (1.0 - stopped) * energies[sl]),
                ]
            )
            * ELEMENTARY_CHARGE
        )

        if equilibrium.has_wall:
            hits = xp.nonzero(has_hit)[0]
            if exact:
                hit_positions = origin[hits] + hit_s[hits][:, None] * direction[hits]
            else:
                hit_positions = points[hits, hit_step[hits]]
            hit_parts.append(
                (
                    hit_positions,
                    beam.markers.velocities[sl][hits],
                    (weight * (1.0 - stopped))[hits],
                )
            )
            hit_markers.append(start + xp.to_numpy(hits))

        absorbing = xp.nonzero(tau_total > 0.0)[0]
        if births_per_marker > 0 and int(absorbing.shape[0]) > 0:
            tau_a, dtau_a, before_a = (
                tau[absorbing],
                dtau[absorbing],
                tau_before[absorbing],
            )
            overlap_a = total_overlap[absorbing]
            offset_a = offset[absorbing]
            for _ in range(births_per_marker):
                u = xp.asarray(rng.random(int(absorbing.shape[0])))
                target = -xp.log1p(-u * stopped[absorbing])
                k = xp.argmax(tau_a >= target[:, None], axis=1)
                rows = xp.arange(int(absorbing.shape[0]))
                fraction = (target - before_a[rows, k]) / dtau_a[rows, k]
                distance = (
                    (first + k) * step
                    + offset_a[rows, k]
                    + fraction * overlap_a[rows, k]
                )
                birth_parts.append(
                    (
                        origin[absorbing] + distance[:, None] * direction[absorbing],
                        beam.markers.velocities[sl][absorbing],
                        weight[absorbing] * stopped[absorbing] / births_per_marker,
                    )
                )
                birth_markers.append(start + xp.to_numpy(absorbing))

    allreduce(tallies, comm)
    allreduce(totals, comm)
    tallies, totals = xp.to_numpy(tallies), xp.to_numpy(totals)

    def join(parts: list[tuple]) -> ParticleArrays:
        if not parts:
            return ParticleArrays(xp.zeros((0, 3)), xp.zeros((0, 3)), xp.zeros(0))
        return ParticleArrays(
            *(xp.concatenate([p[i] for p in parts]) for i in range(3))
        )

    def marker_index(parts: list) -> np.ndarray:
        if not parts:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate([np.asarray(p, dtype=np.int64) for p in parts])

    births = join(birth_parts)
    positions = births.positions
    birth_rho = equilibrium.rho_at(positions)
    if births.weights.shape[0] > 0:
        field = equilibrium.field_at(positions)
        speed = xp.sqrt(xp.sum(births.velocities**2, axis=1))
        b_norm = xp.sqrt(xp.sum(field**2, axis=1))
        birth_pitch = xp.sum(births.velocities * field, axis=1) / (speed * b_norm)
    else:
        birth_pitch = xp.zeros(0)
        b_norm = xp.zeros(0)

    return Deposition(
        births=births,
        birth_rho=birth_rho,
        birth_pitch=birth_pitch,
        birth_field=b_norm,
        mass_number=beam.mass_number,
        rho_edges=rho_edges,
        birth_rate=tallies[:, 0],
        power=tallies[:, 1],
        injected_power=beam.power(comm),
        absorbed_power=float(totals[0]),
        shine_through_power=float(totals[1]),
        wall_hits=join(hit_parts) if equilibrium.has_wall else None,
        radial_coordinate=radial_coordinate,
        transmission=xp.concatenate(transmission_parts)
        if transmission_parts
        else xp.zeros(0),
        mass=beam.mass,
        birth_marker=marker_index(birth_markers),
        wall_hit_marker=marker_index(hit_markers) if equilibrium.has_wall else None,
        marker_power=beam.markers.weights * energies * ELEMENTARY_CHARGE,
        beamlet=beam.beamlet,
    )
