r"""Full orbits of fast ions, with their gyration: the check of the guiding centres.

`freeofcharge.orbits` follows guiding centres, which leave out the gyration. Here the
ions themselves are followed in the same field, the cubic-spline interpolant of a
`freeofcharge.GriddedEquilibrium` (tokamaks, or stellarators from GVEC, DESC and VMEC),

$$
\dot{\mathbf{x}} = \mathbf{v}, \qquad
\dot{\mathbf{v}} = \frac{q}{m}\,\mathbf{v}\times\mathbf{B}(\mathbf{x}),
$$

without collisions, by Boris steps of a fraction of a gyration in a compiled kernel
(``freeofcharge.kernels.full_orbit_push``). That shows what the guiding centres miss:
drifts of higher order in the Larmor radius, and the ion that reaches the wall up to a
Larmor radius before its guiding centre does. It takes a few tens of steps per gyration
(millimetres), where a guiding centre takes centimetres per step.

`full_orbits` puts ions on the Larmor circles of guiding centres, `trace_full_orbits`
samples their orbits, and `follow_full_orbits` follows them until they are lost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cunumpy as xp
import numpy as np
import scope_profiler as sp
import xarray as xr
from methodcard import method
from plasmacoll.constants import ELEMENTARY_CHARGE

from freeofcharge._profiling import PROFILE_TAGS
from freeofcharge.equilibrium import rho_coordinate
from freeofcharge.gridded_equilibrium import GriddedEquilibrium
from freeofcharge.kernels.full_orbit_push import kernel as _push
from freeofcharge.orbits import (
    FATES,
    GuidingCentres,
    _c_order,
    _perpendicular_basis,
    _strength,
    guiding_centres,
    wall_clearance,
)

__all__ = ["FullOrbits", "follow_full_orbits", "full_orbits", "trace_full_orbits"]

_E = ELEMENTARY_CHARGE

#: The fate of each status of the kernel: 0 pushed to the end, 1 rho, 2 off the grid, 3 wall.
_FATE_OF_STATUS = np.array(
    [FATES.index(name) for name in ("max_time", "rho_limit", "grid", "wall")]
)


@dataclass
class FullOrbits:
    r"""Ions with their gyration.

    ``positions`` ``(n, 3)`` [m], ``velocities`` ``(n, 3)`` [m/s], ``weights`` ``(n,)``
    [ions/s], ``mass`` [kg]: the births of `freeofcharge.deposit`, or `full_orbits` of
    guiding centres.
    """

    positions: np.ndarray
    velocities: np.ndarray
    weights: np.ndarray
    mass: float
    charge_number: int = 1

    @property
    def charge_over_mass(self) -> float:
        """Return $q/m$ [C/kg]."""
        return self.charge_number * _E / self.mass

    def guiding_centres(self, field: GriddedEquilibrium) -> GuidingCentres:
        """Return the guiding centres of the ions (`freeofcharge.orbits.guiding_centres`)."""
        return guiding_centres(
            self.positions,
            self.velocities,
            self.weights,
            field,
            self.mass,
            self.charge_number,
        )


def full_orbits(
    markers: GuidingCentres, field: GriddedEquilibrium, gyrophase=0.0
) -> FullOrbits:
    r"""Return ions on the Larmor circles of the guiding centres ``markers``.

    $\mathbf{v} = v_\parallel \hat b + \sqrt{2\mu B}\,(\cos\alpha\,\mathbf{e}_1 +
    \sin\alpha\,\mathbf{e}_2)$ and $\mathbf{x} = \mathbf{X} + \hat b \times \mathbf{v} /
    \Omega$, with the field at the guiding centre: the inverse of
    `freeofcharge.orbits.guiding_centres` to first order in the Larmor radius, with the
    same energy.

    Args:
        markers: The guiding centres.
        field: The gridded field.
        gyrophase: $\alpha$ [rad], one for all or ``(n,)``.
    """
    positions = np.reshape(np.asarray(markers.positions, dtype=float), (-1, 3))
    b = np.asarray(xp.to_numpy(field.field_at(positions)), dtype=float)
    strength = np.linalg.norm(b, axis=-1)
    if not np.all(np.isfinite(strength)):
        raise ValueError("guiding centres off the field's grid")
    unit = b / strength[:, None]
    e1, e2 = _perpendicular_basis(unit)
    alpha = np.broadcast_to(np.asarray(gyrophase, dtype=float), strength.shape)[:, None]
    across = np.sqrt(2.0 * np.asarray(markers.mu) * strength)[:, None] * (
        np.cos(alpha) * e1 + np.sin(alpha) * e2
    )
    omega = markers.charge_over_mass * strength
    return FullOrbits(
        positions=positions + np.cross(unit, across) / omega[:, None],
        velocities=np.asarray(markers.v_parallel)[:, None] * unit + across,
        weights=np.array(markers.weights, dtype=float),
        mass=markers.mass,
        charge_number=markers.charge_number,
    )


class _Pusher:
    """The kernel's arrays of one field and one set of ions, and pushes of the ions."""

    def __init__(
        self,
        markers: FullOrbits,
        field: GriddedEquilibrium,
        steps_per_gyration: float,
        rho_limit: float = np.inf,
        wall=None,
    ) -> None:
        if not steps_per_gyration > 0:
            raise ValueError(
                f"steps_per_gyration must be positive, got {steps_per_gyration}"
            )
        self.positions = _c_order(np.reshape(markers.positions, (-1, 3)).T)
        self.velocities = _c_order(np.reshape(markers.velocities, (-1, 3)).T)
        strength = _strength(field, self.positions.T)
        self.birth_rho = np.asarray(xp.to_numpy(field.rho_at(self.positions.T)))
        if not np.all(np.isfinite(strength)):
            raise ValueError("ions start off the field's grid")
        outside = int(np.sum(self.birth_rho >= rho_limit))
        if outside:
            raise ValueError(f"{outside} ions start outside rho_limit = {rho_limit}")
        coefficients, self.grid, self.shape = field.spline_arrays
        self.coefficients = coefficients.reshape(-1)
        self.qm = float(markers.charge_over_mass)
        self.rho2_stop = float(rho_limit) ** 2
        self.wall = np.zeros(1) if wall is None else _c_order(wall.reshape(-1))
        # one time step per ion for its whole orbit: Boris keeps its long-time accuracy
        self.max_step = 2.0 * np.pi / (abs(self.qm) * strength * steps_per_gyration)

    @sp.profile("freeofcharge.full_orbit_push", tags=PROFILE_TAGS)
    def push(self, duration: float, alive) -> tuple[np.ndarray, np.ndarray]:
        """Push the ions ``alive`` for ``duration``; return the time pushed and the status."""
        n = self.positions.shape[1]
        elapsed, status = np.zeros(n), np.zeros(n, dtype=np.int64)
        if n == 0 or duration <= 0.0:
            return elapsed, status
        # the factor: no extra step for a duration of whole steps
        steps = np.ceil(duration / self.max_step * (1.0 - 1e-12)).astype(np.int64)
        steps = np.maximum(steps, 1)
        _push(
            self.positions,
            self.velocities,
            duration / steps,
            np.where(alive, steps, 0),
            self.coefficients,
            self.grid,
            self.shape,
            self.qm,
            self.rho2_stop,
            self.wall,
            elapsed,
            status,
        )
        return elapsed, status


def trace_full_orbits(
    markers: FullOrbits,
    field: GriddedEquilibrium,
    duration: float,
    *,
    samples: int = 200,
    steps_per_gyration: float = 32,
) -> xr.Dataset:
    r"""Return collisionless full orbits sampled at ``samples`` times.

    The variables of `freeofcharge.orbits.trace_orbits` are here those of the ion's
    guiding centre at each time, so the two compare directly; ``x_ion``, ``y_ion``,
    ``z_ion`` [m] and ``vx``, ``vy``, ``vz`` [m/s] are the ion's own, and ``mu``
    [$\mathrm{m^2\,s^{-2}\,T^{-1}}$] its magnetic moment. NaN after an ion leaves the grid.
    The method is that of `follow_full_orbits`.

    Args:
        markers: The ions.
        field: The gridded field (`freeofcharge.orbits.orbit_field`).
        duration: Time to follow [s].
        samples: Output times (equally spaced, the first at 0).
        steps_per_gyration: Least number of steps per gyration, in the field at the start.
    """
    pusher = _Pusher(markers, field, steps_per_gyration)
    n = pusher.positions.shape[1]
    interval = duration / max(samples - 1, 1)
    out = np.full((samples, 6, n), np.nan)
    alive = np.ones(n, dtype=bool)
    for k in range(samples):
        if k:
            _, status = pusher.push(interval, alive)
            alive &= status == 0
        out[k, :3] = np.where(alive, pusher.positions, np.nan)
        out[k, 3:] = np.where(alive, pusher.velocities, np.nan)
    x, v = (np.moveaxis(part, 1, -1) for part in (out[:, :3], out[:, 3:]))
    centres = guiding_centres(
        x.reshape(-1, 3),
        v.reshape(-1, 3),
        np.ones(samples * n),
        field,
        markers.mass,
        markers.charge_number,
    )
    positions = centres.positions.reshape(samples, n, 3)

    def table(values, **attrs):
        return ("t", "marker"), np.asarray(values).reshape(samples, n), attrs

    data = {
        "R": table(np.hypot(positions[..., 0], positions[..., 1]), units="m"),
        "rho": table(
            xp.to_numpy(field.rho_at(positions)),
            **rho_coordinate(field.radial_coordinate),
        ),
        "v_parallel": table(
            centres.v_parallel, long_name=r"$v_\parallel$", units="m/s"
        ),
        "energy": table(
            0.5 * markers.mass * np.sum(v**2, axis=-1) / _E,
            long_name="energy",
            units="eV",
        ),
        "B": table(_strength(field, positions), long_name=r"$|B|$", units="T"),
        "mu": table(centres.mu, long_name=r"$\mu$", units="m^2/s^2/T"),
    }
    for axis, name in enumerate("xyz"):
        data[name] = table(positions[..., axis], units="m")
        data[f"{name}_ion"] = table(x[..., axis], units="m")
        data[f"v{name}"] = table(v[..., axis], units="m/s")
    return xr.Dataset(
        data,
        coords={
            "t": ("t", interval * np.arange(samples), {"units": "s"}),
            "marker": np.arange(n),
        },
    )


@method(
    equations={
        "motion": r"\dot{\mathbf{x}} = \mathbf{v}, \qquad \dot{\mathbf{v}} = \frac{q}{m}\,\mathbf{v}\times\mathbf{B}(\mathbf{x})",
        "drift": r"\mathbf{x}^{n+1/2} = \mathbf{x}^n + \tfrac{\Delta t}{2}\mathbf{v}^n, \qquad \mathbf{x}^{n+1} = \mathbf{x}^{n+1/2} + \tfrac{\Delta t}{2}\mathbf{v}^{n+1}",
        "rotation": r"\mathbf{v}^{n+1} = \mathbf{v}^n + \left(\mathbf{v}^n + \mathbf{v}^n\times\mathbf{t}\right)\times\frac{2\mathbf{t}}{1 + t^2}, \qquad \mathbf{t} = \frac{q\,\Delta t}{2m}\,\mathbf{B}(\mathbf{x}^{n+1/2})",
        "step": r"\Delta t \le \frac{2\pi}{N\,|\Omega(\mathbf{x}^0)|}",
    },
    assumptions=(
        r"no collisions and no electric field, not relativistic; the speed is kept to roundoff whatever the field, so the energy does not test the orbit",
        r"one time step per ion for the whole orbit, from the field at its start; second order in $\Delta t$",
        r"the field is the cubic-spline interpolant of the `GriddedEquilibrium`, as for the guiding centres",
        r"the ion, not its guiding centre, is lost where it is first beyond the wall by the interpolated signed distance (`wall_clearance`), or at $\rho \ge$ `rho_limit` without a wall; tested in the middle of every step, so the place and time of a loss are exact to a step and to the error of the interpolated distance",
    ),
    references=(
        "[Qin et al., Phys. Plasmas 20, 084503 (2013)](https://doi.org/10.1063/1.4818428)",
    ),
    components=(guiding_centres,),
)
def follow_full_orbits(
    markers: FullOrbits,
    field: GriddedEquilibrium,
    max_time: float,
    *,
    wall=None,
    rho_limit: float = 1.0,
    steps_per_gyration: float = 32,
) -> xr.Dataset:
    r"""Follow ions on their full orbits without collisions until lost: the prompt losses.

    The counterpart of `freeofcharge.follow_orbits` with ``plasma=None``, as a Dataset over
    ``marker`` with the names of its ``markers``: ``weight`` [1/s], the birth and end
    positions (``birth_x`` ..., ``end_x`` ..., [m]) and ``birth_rho``, ``end_rho``, the
    ``energy`` [eV] (constant), the ``fate`` (index into `freeofcharge.orbits.FATES`) and
    the ``time`` [s] of the loss, or ``max_time``. An ion reaches the wall up to a Larmor
    radius before its guiding centre does: compare with ``larmor_points`` of
    `freeofcharge.follow_orbits`.

    Args:
        markers: The ions.
        field: The gridded field, covering the wall (`freeofcharge.orbits.orbit_field`).
        max_time: Longest time an ion is followed [s].
        wall: A closed simgeometry surface that repeats with the field's period; None
            ends the orbits at $\rho$ = ``rho_limit``.
        rho_limit: Loss radius without a wall.
        steps_per_gyration: Least number of steps per gyration, in the field at the start.
    """
    distance = None
    if wall is not None:
        rho_limit = np.inf
        starts = np.reshape(markers.positions, (-1, 3))
        inside = np.asarray(xp.to_numpy(wall.inside_at(starts)), dtype=bool)
        if not np.all(inside):
            raise ValueError(f"{np.sum(~inside)} ions start outside the wall")
        distance = wall_clearance(wall, field)
    pusher = _Pusher(markers, field, steps_per_gyration, rho_limit, distance)
    birth = pusher.positions.copy()
    n = birth.shape[1]
    elapsed, status = pusher.push(max_time, np.ones(n, dtype=bool))
    end = pusher.positions
    rho_attrs = rho_coordinate(field.radial_coordinate)
    data: dict[str, Any] = {
        "weight": (np.array(markers.weights, dtype=float), {"units": "1/s"}),
        "birth_rho": (pusher.birth_rho, rho_attrs),
        "end_rho": (np.asarray(xp.to_numpy(field.rho_at(end.T))), rho_attrs),
        "energy": (
            0.5 * markers.mass * np.sum(pusher.velocities**2, axis=0) / _E,
            {"long_name": "energy", "units": "eV"},
        ),
        "fate": (
            _FATE_OF_STATUS[status],
            {"long_name": "fate", "flag_meanings": " ".join(FATES)},
        ),
        "time": (elapsed, {"long_name": "time", "units": "s"}),
    }
    for axis, name in enumerate("xyz"):
        data[f"birth_{name}"] = (birth[axis], {"units": "m"})
        data[f"end_{name}"] = (end[axis], {"units": "m"})
    return xr.Dataset(
        {name: ("marker", values, attrs) for name, (values, attrs) in data.items()},
        coords={"marker": np.arange(n)},
    )
