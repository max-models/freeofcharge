r"""Equilibria: the protocol the beam codes use, and the axisymmetric one.

`MagneticEquilibrium` is what deposition and slowing down need from an
equilibrium, at Cartesian points ``(..., 3)``: the radius $\rho$, the field,
inside the plasma and the wall, a bounding box, and the shells between radii.
`Equilibrium` is the axisymmetric implementation; 3D ones (GVEC, DESC)
are adapters in their own modules.

The axisymmetric field is

$$
B_R = -\frac{1}{R}\frac{\partial\psi}{\partial Z}, \qquad
B_Z = \frac{1}{R}\frac{\partial\psi}{\partial R}, \qquad
B_\varphi = \frac{F(\psi)}{R},
$$

with $\psi$ the poloidal flux per radian [Wb/rad] and $(R, \varphi, Z)$
right-handed. G-EQDSK files from different codes differ in these signs (the
COCOS convention); `Equilibrium.from_geqdsk` takes the file as it is.
Radii are $\rho = \sqrt{\psi_n}$ with
$\psi_n = (\psi - \psi_\mathrm{axis}) / (\psi_\mathrm{boundary} - \psi_\mathrm{axis})$.

Which flux $\rho$ is the root of differs between equilibria: the axisymmetric
class uses the poloidal flux, the 3D adapters (GVEC, DESC, PolarFEEC) the
toroidal flux. An equilibrium says which in ``radial_coordinate``
(``"poloidal"`` or ``"toroidal"``), and the shells, depositions and slowing-down
profiles carry it into their datasets (`rho_coordinate`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import cunumpy as xp
import numpy as np
import xarray as xr
from methodcard import method
from mpiarray.grid import Grid
from plasma_params.units import to_array, to_unit
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator
from simgeometry.objects.polygon import Polygon

from freeofcharge import geqdsk
from freeofcharge._output import output_dataset

__all__ = [
    "Equilibrium",
    "FluxSurfaces",
    "MagneticEquilibrium",
    "monte_carlo_volumes",
    "rho_coordinate",
]

_RADIAL_COORDINATES = {
    "poloidal": (
        r"$\rho_\mathrm{pol}$",
        "square root of the normalised poloidal flux",
    ),
    "toroidal": (
        r"$\rho_\mathrm{tor}$",
        "square root of the normalised toroidal flux",
    ),
}


def radial_coordinate_of(equilibrium) -> str:
    """Return the ``radial_coordinate`` of an equilibrium, "unspecified" without one."""
    return str(getattr(equilibrium, "radial_coordinate", "unspecified"))


def rho_coordinate(radial_coordinate: str) -> dict[str, str]:
    r"""Return the attributes of a $\rho$ coordinate: label and definition.

    ``radial_coordinate`` is ``"poloidal"`` ($\rho = \sqrt{\psi_n}$),
    ``"toroidal"`` ($\rho = \sqrt{\Phi_n}$) or anything else (unspecified).
    """
    label, definition = _RADIAL_COORDINATES.get(
        radial_coordinate, (r"$\rho$", "unspecified flux label")
    )
    return {
        "units": "1",
        "long_name": label,
        "definition": definition,
        "radial_coordinate": radial_coordinate,
    }


class _StarShapedPolygon:
    """Point-in-polygon for a polygon that is star-shaped about ``centre``.

    Every ray from the centre crosses the boundary once, so a point is inside
    exactly when it is on the centre's side of the one edge its angle falls on:
    a binary search over the vertex angles instead of a ray-casting loop over
    all edges, with the same answer away from the boundary itself.
    """

    def __init__(self, vertices: np.ndarray, centre: tuple[float, float]) -> None:
        cx, cy = centre
        vertices = np.asarray(vertices, dtype=float)
        x, y = vertices[:, 0], vertices[:, 1]
        if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0.0:
            vertices = vertices[::-1]  # counter-clockwise
        theta = np.mod(np.arctan2(vertices[:, 1] - cy, vertices[:, 0] - cx), 2 * np.pi)
        start = int(np.argmin(theta))
        vertices = np.roll(vertices, -start, axis=0)
        theta = np.roll(theta, -start)
        if not np.all(np.diff(theta) > 0.0):
            raise ValueError("the polygon is not star-shaped about the centre")
        self.centre = (float(cx), float(cy))
        self._theta = np.asarray(theta, dtype=float)
        edge = np.roll(vertices, -1, axis=0) - vertices
        self._ax, self._ay = np.asarray(vertices[:, 0]), np.asarray(vertices[:, 1])
        self._ex, self._ey = np.asarray(edge[:, 0]), np.asarray(edge[:, 1])

    @classmethod
    def try_build(cls, vertices, centre) -> _StarShapedPolygon | None:
        """Return the fast test, or None when the polygon is not star-shaped."""
        try:
            return cls(np.asarray(vertices, dtype=float), centre)
        except ValueError:
            return None

    def contains(self, r, z):
        """Return whether the points are strictly inside (same shape as ``r``)."""
        cx, cy = self.centre
        # NumPy points stay on the host (the flux surfaces are geometry, cheaper
        # there than in hundreds of tiny launches); CuPy points run on the GPU.
        a = np if isinstance(r, np.ndarray) or isinstance(z, np.ndarray) else xp
        theta_v = a.asarray(self._theta)
        ax, ay = a.asarray(self._ax), a.asarray(self._ay)
        ex, ey = a.asarray(self._ex), a.asarray(self._ey)
        theta = a.mod(a.arctan2(z - cy, r - cx), 2.0 * np.pi)
        # edge k runs from vertex k to k + 1; angles below vertex 0 belong to the
        # closing edge from the last vertex
        k = a.searchsorted(theta_v, theta, side="right") - 1
        k = a.where(k < 0, theta_v.shape[0] - 1, k)
        return ex[k] * (z - ay[k]) - ey[k] * (r - ax[k]) > 0.0


def effective_trapped_fraction(field_strength, weights) -> np.ndarray:
    r"""Return the effective trapped fraction of surfaces given by points on them.

    ``field_strength`` holds $|B|$ at points on each surface, shape
    ``(surfaces, points)``, and ``weights`` their weights in the flux-surface
    average (summing to one per surface). See `FluxSurfaces.trapped_fraction`
    for the formula (Lin-Liu and Miller, Phys. Plasmas 2, 1666, 1995).
    """
    field_strength = np.asarray(field_strength, dtype=float)
    weights = np.asarray(weights, dtype=float)
    b = field_strength / field_strength.max(axis=1, keepdims=True)
    nodes, quadrature = np.polynomial.legendre.leggauss(64)
    # lambda B_max = 1 - s^2 resolves the square-root end point
    s = 0.5 * (nodes + 1.0)
    lam = 1.0 - s**2
    root = np.sqrt(np.maximum(1.0 - lam[None, :, None] * b[:, None, :], 0.0))
    average = np.sum(weights[:, None, :] * root, axis=-1)
    integral = np.sum(0.5 * quadrature * lam * 2.0 * s / average, axis=-1)
    return 1.0 - 0.75 * np.sum(weights * b**2, axis=-1) * integral


@dataclass(frozen=True)
class FluxSurfaces:
    """Volumes and shapes of the shells between the radii ``rho_edges``."""

    rho_edges: np.ndarray
    volume: np.ndarray
    area: np.ndarray
    inverse_aspect_ratio: np.ndarray
    field_strength: np.ndarray | None = field(default=None, repr=False)
    surface_weight: np.ndarray | None = field(default=None, repr=False)
    safety_factor: np.ndarray | None = None
    major_radius: np.ndarray | None = None
    radial_coordinate: str = "poloidal"
    axisymmetric: bool = True
    r"""Shell edges in $\rho$, increasing from 0 to 1."""
    r"""Volume of each shell [$\mathrm{m^3}$]."""
    r"""Poloidal cross-section area of each shell [$\mathrm{m^2}$]."""
    r"""$(R_\mathrm{max} - R_\mathrm{min}) / (R_\mathrm{max} + R_\mathrm{min})$ of the surface
    at each shell centre (averaged over the toroidal angle in 3D)."""
    r"""$|B|$ [T] at points on the surface at each shell centre, shape
    ``(shells, points)``: around it in 2D, on a $(\theta, \zeta)$ grid in 3D."""
    """Weights of those points in the flux-surface average, normalised to a sum
    of one: $dl_p / B_p$ in 2D ($dl_p$ the poloidal arc length), the
    Jacobian in 3D."""
    r"""$q = 1 / \iota$ at each shell centre; in 2D
    $q = \frac{F}{2\pi} \oint \frac{dl_p}{R^2 B_p}$."""
    r"""$(R_\mathrm{max} + R_\mathrm{min}) / 2$ of the surface at each shell centre [m]."""
    r"""The flux $\rho$ is the root of: ``"poloidal"`` or ``"toroidal"`` (`rho_coordinate`)."""
    """Whether the shells are axisymmetric; False for those of a 3D equilibrium, where
    the orbit average of the slowing down does not hold and its trapped-electron
    correction is an approximation (`freeofcharge.slowing_down`)."""

    @property
    def rho(self) -> np.ndarray:
        """Return the shell centres."""
        return 0.5 * (self.rho_edges[1:] + self.rho_edges[:-1])

    @classmethod
    @method(
        equations={
            "volume_element": r"dV = R\,dR\,dZ\,d\phi = R\,|R_\rho Z_\theta - R_\theta Z_\rho|\,d\rho\,d\theta\,d\zeta",
            "volume": r"V_k = N_\mathrm{fp}\int_{\rho_k}^{\rho_{k+1}}\!\!\int_0^{2\pi}\!\!\int_0^{2\pi/N_\mathrm{fp}} R\,|R_\rho Z_\theta - R_\theta Z_\rho|\, d\zeta\, d\theta\, d\rho",
            "area": r"A_k = \frac{N_\mathrm{fp}}{2\pi}\int\!\!\int\!\!\int |R_\rho Z_\theta - R_\theta Z_\rho|\, d\zeta\, d\theta\, d\rho",
        },
        assumptions=(
            r"$\zeta = \pm\phi$: poloidal sections at fixed $\zeta$ in a cylindrical $(R, Z)$ plane",
            r"Gauss-Legendre in $\rho$ per shell, the periodic trapezoidal rule in $(\theta, \zeta)$ over one field period",
            r"averaging weights the Jacobian $R\,|R_\rho Z_\theta - R_\theta Z_\rho|$ on the centre surface; $q = 1/\langle\iota\rangle$",
        ),
    )
    def from_flux_coordinates(
        cls,
        shape,
        nfp: int,
        rho_edges,
        field_points: tuple[int, int] = (32, 32),
        radial_points: int = 8,
        radial_coordinate: str = "toroidal",
    ) -> FluxSurfaces:
        r"""Return the shells of a 3D equilibrium in flux coordinates.

        ``shape(rho, theta, zeta)`` returns, at flat arrays of flux coordinates,
        $R$, $\partial_\rho R$, $\partial_\theta R$, $\partial_\rho Z$,
        $\partial_\theta Z$, $|B|$ and $\iota$ ($\zeta$ the toroidal angle up to sign).
        Volumes and the toroidally averaged cross-section areas come from Gauss-Legendre
        quadrature in $\rho$ within each shell and the trapezoidal rule on a
        ``field_points`` $(\theta, \zeta)$ grid over one of the ``nfp`` field
        periods; the field strength and the averaging weights (the Jacobian
        $R\,dA$) from that grid on the surface through each shell centre.
        $\rho$ is the root of the toroidal flux unless ``radial_coordinate``
        says otherwise.
        """
        rho_edges = np.asarray(rho_edges, dtype=float)
        n_theta, n_zeta = field_points
        period = 2.0 * np.pi / nfp
        theta, zeta = np.meshgrid(
            np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False),
            np.linspace(0.0, period, n_zeta, endpoint=False),
            indexing="ij",
        )
        theta, zeta = theta.ravel(), zeta.ravel()
        cell = (2.0 * np.pi / n_theta) * (period / n_zeta)
        nodes, weights = np.polynomial.legendre.leggauss(radial_points)
        n_shells = len(rho_edges) - 1
        n_points = theta.size
        # all quadrature surfaces in one call, then the shell centres in another
        lo, hi = rho_edges[:-1, None], rho_edges[1:, None]
        radii = (0.5 * (lo + hi) + 0.5 * (hi - lo) * nodes).ravel()
        rho = np.repeat(radii, n_points)
        r, r_r, r_t, z_r, z_t, *_ = shape(
            rho, np.tile(theta, radii.size), np.tile(zeta, radii.size)
        )
        jac_rz = np.abs(r_r * z_t - r_t * z_r).reshape(n_shells, len(nodes), n_points)
        factor = 0.5 * (hi - lo) * weights * cell
        volume = np.sum(factor * np.sum(r.reshape(jac_rz.shape) * jac_rz, -1), -1) * nfp
        area = np.sum(factor * np.sum(jac_rz, -1), -1) / period

        centres = 0.5 * (rho_edges[1:] + rho_edges[:-1])
        r, r_r, r_t, z_r, z_t, strength, iotas = (
            np.asarray(q).reshape(n_shells, n_points)
            for q in shape(
                np.repeat(centres, n_points),
                np.tile(theta, n_shells),
                np.tile(zeta, n_shells),
            )
        )
        jacobian = np.abs(r * (r_r * z_t - r_t * z_r))
        surface_weight = jacobian / jacobian.sum(axis=1, keepdims=True)
        slices = r.reshape(n_shells, n_theta, n_zeta)
        r_min, r_max = slices.min(axis=1), slices.max(axis=1)
        epsilon = np.mean((r_max - r_min) / (r_max + r_min), axis=1)
        major = np.mean(0.5 * (r_max + r_min), axis=1)
        iota = np.mean(iotas, axis=1)
        return cls(
            rho_edges,
            volume,
            area,
            epsilon,
            field_strength=strength,
            surface_weight=surface_weight,
            safety_factor=1.0 / iota,
            major_radius=major,
            radial_coordinate=radial_coordinate,
            axisymmetric=False,
        )

    @property
    def rotational_transform(self) -> np.ndarray | None:
        r"""Return $\iota = 1 / q$ at each shell centre."""
        return None if self.safety_factor is None else 1.0 / self.safety_factor

    def to_dataset(self) -> xr.Dataset:
        """Return the shells' volumes and shapes on the shell centres as an xarray dataset.

        The variables are ``volume``, ``area`` and ``inverse_aspect_ratio``, and where the
        surfaces have them ``safety_factor``, ``rotational_transform``, ``major_radius`` and
        ``trapped_fraction``, over the coordinate ``rho``, with ``rho_edges`` in the attributes.
        """
        variables = {
            "volume": (
                "rho",
                self.volume,
                {"long_name": "shell volume", "units": "m^3"},
            ),
            "area": (
                "rho",
                self.area,
                {"long_name": "poloidal cross-section area", "units": "m^2"},
            ),
            "inverse_aspect_ratio": (
                "rho",
                self.inverse_aspect_ratio,
                {"long_name": "inverse aspect ratio", "units": "1"},
            ),
        }
        if self.safety_factor is not None:
            variables["safety_factor"] = (
                "rho",
                self.safety_factor,
                {"long_name": "safety factor $q$", "units": "1"},
            )
            variables["rotational_transform"] = (
                "rho",
                1.0 / self.safety_factor,
                {"long_name": r"rotational transform $\iota$", "units": "1"},
            )
        if self.major_radius is not None:
            variables["major_radius"] = (
                "rho",
                self.major_radius,
                {"long_name": "major radius", "units": "m"},
            )
        if self.field_strength is not None and self.surface_weight is not None:
            variables["trapped_fraction"] = (
                "rho",
                self.trapped_fraction,
                {"long_name": "trapped fraction", "units": "1"},
            )
        dataset = xr.Dataset(
            variables,
            coords={"rho": ("rho", self.rho, rho_coordinate(self.radial_coordinate))},
            attrs={
                "rho_edges": self.rho_edges,
                "radial_coordinate": self.radial_coordinate,
                "axisymmetric": int(self.axisymmetric),
            },
        )
        return output_dataset(dataset)

    def surface_average(self, values) -> np.ndarray:
        """Return the flux-surface average of ``values`` given at the field points."""
        if self.surface_weight is None:
            raise ValueError("these surfaces have no field points")
        return np.sum(self.surface_weight * values, axis=-1)

    @property
    @method(
        equations={
            "trapped": r"f_t = 1 - \frac{3}{4}\langle B^2\rangle \int_0^{1/B_\mathrm{max}} \frac{\lambda\, d\lambda}{\langle\sqrt{1 - \lambda B}\rangle}",
            "quadrature": r"\lambda B_{\max} = 1 - s^2, \quad d\lambda = 2s\,ds, \quad s \in [0, 1]",
        },
        assumptions=(
            r"64-point Gauss-Legendre in $s$, which resolves the square-root end point",
            r"$B_{\max}$ the largest $|B|$ of the field points; on 3D surfaces the averages over the $(\theta, \zeta)$ grid with the Jacobian weights: the effective trapped fraction",
        ),
        references=(
            "[Lin-Liu and Miller, Phys. Plasmas 2, 1666 (1995)](https://doi.org/10.1063/1.871315)",
            "[Landreman, Buller and Drevlak, Phys. Plasmas (2022)](https://doi.org/10.1063/5.0098166), the same definition on stellarator surfaces",
        ),
    )
    def trapped_fraction(self) -> np.ndarray:
        r"""Return the trapped-particle fraction of each surface centre.

        $$
        f_t = 1 - \frac{3}{4} \langle B^2 \rangle \int_0^{1/B_{\max}}
              \frac{\lambda\, d\lambda}{\langle\sqrt{1 - \lambda B}\rangle}
        $$

        (Lin-Liu and Miller, Phys. Plasmas 2, 1666, 1995), by Gauss-Legendre
        quadrature in $\lambda$. The flux-surface averages make it hold on the
        surfaces of a 3D equilibrium too, as the effective trapped fraction
        (DESC's ``"trapped fraction"``; Landreman, Buller and Drevlak, Phys.
        Plasmas, 2022), which the tests check against DESC for W7-X and against
        the axisymmetric path for a Solov'ev equilibrium.
        """
        if self.field_strength is None or self.surface_weight is None:
            raise ValueError("these surfaces have no field points")
        return effective_trapped_fraction(self.field_strength, self.surface_weight)

    @property
    def field_epsilon(self) -> np.ndarray:
        r"""Return $(B_{\max} - B_{\min}) / (B_{\max} + B_{\min})$ on each surface centre.

        The inverse aspect ratio $\epsilon$ where $|B| \propto 1/R$, and the
        $\epsilon$ that Landreman, Buller and Drevlak (Phys. Plasmas, 2022,
        doi:10.1063/5.0098166) put into the tokamak bootstrap formulas on
        stellarator surfaces, where the geometric $\epsilon$ says little about
        the trapped particles.
        """
        if self.field_strength is None:
            raise ValueError("these surfaces have no field points")
        b_max = self.field_strength.max(axis=1)
        b_min = self.field_strength.min(axis=1)
        return (b_max - b_min) / (b_max + b_min)

    def shell_index(self, rho):
        r"""Return the shell of each $\rho$, -1 outside $[0, 1)$."""
        edges = xp.asarray(self.rho_edges)
        index = xp.searchsorted(edges, xp.asarray(rho), side="right") - 1
        return xp.where((index >= 0) & (index < len(self.rho_edges) - 1), index, -1)


@runtime_checkable
class MagneticEquilibrium(Protocol):
    r"""What the beam codes need from an equilibrium, at Cartesian ``points``.

    ``points`` has shape ``(..., 3)`` [m]; the results have its leading shape
    (``(..., 3)`` for the field). An equilibrium should also say which flux
    $\rho$ is the root of, in an attribute ``radial_coordinate``
    (``"poloidal"`` or ``"toroidal"``); it is optional, "unspecified" without it.
    """

    @property
    def has_wall(self) -> bool:
        """Return whether there is a first wall (otherwise all points are inside)."""
        ...

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the lower and upper corners of a box holding the plasma [m]."""
        ...

    def rho_at(self, points) -> Any:
        r"""Return the radius $\rho$, 0 on the axis and 1 on the boundary."""
        ...

    def field_at(self, points) -> Any:
        r"""Return $\mathbf{B}$ [T]."""
        ...

    def inside_at(self, points) -> Any:
        """Return whether the points are inside the last closed flux surface."""
        ...

    def inside_wall_at(self, points) -> Any:
        """Return whether the points are inside the first wall."""
        ...

    def flux_surfaces(self, rho_edges) -> FluxSurfaces:
        """Return the shells between the radii ``rho_edges``."""
        ...


def _cylindrical(points):
    """Return $(R, Z)$ of Cartesian ``points`` ``(..., 3)``."""
    points = xp.asarray(points, dtype=float)
    return xp.hypot(points[..., 0], points[..., 1]), points[..., 2]


class Equilibrium:
    r"""The flux $\psi(R, Z)$ on a rectilinear grid, $F(\psi_n)$, boundary and wall.

    Args:
        r: Increasing major radii of the grid [m].
        z: Increasing heights of the grid [m].
        psi: Flux on the grid, shape ``(len(r), len(z))`` [Wb/rad].
        psi_axis: Flux on the magnetic axis [Wb/rad].
        psi_boundary: Flux on the last closed flux surface [Wb/rad].
        f: $F = R B_\varphi$ on a uniform grid of $\psi_n$ from 0 to 1 [T m];
            the last value holds outside.
        axis: $(R, Z)$ of the magnetic axis [m].
        boundary: Last closed flux surface, vertices ``(n, 2)`` in $(R, Z)$
            [m].
        wall: First wall, vertices ``(n, 2)`` [m], or None.
        method: Interpolation of $\psi$ and its derivatives
            (``RegularGridInterpolator`` methods: "linear", "cubic", ...).

    Every argument with a unit also takes an astropy Quantity or a string
    (``"[1.0, 1.5, 2.0] m"``); the flux is per radian, so a flux in Wb is
    rejected.
    """

    radial_coordinate = "poloidal"

    def __init__(
        self,
        r,
        z,
        psi,
        psi_axis: float,
        psi_boundary: float,
        f,
        *,
        axis: tuple[float, float],
        boundary,
        wall=None,
        method: str = "cubic",
    ) -> None:
        r"""Set up the interpolation of $\psi$ and its gradient."""
        r = np.asarray(to_array(r, "m", "r"), dtype=float)
        z = np.asarray(to_array(z, "m", "z"), dtype=float)
        psi = np.asarray(to_array(psi, "Wb/rad", "psi"), dtype=float)
        psi_axis = to_unit(psi_axis, "Wb/rad", "psi_axis")
        psi_boundary = to_unit(psi_boundary, "Wb/rad", "psi_boundary")
        f = to_array(f, "T m", "f")
        axis = to_unit(axis, "m", "axis")
        boundary = np.asarray(to_array(boundary, "m", "boundary"), dtype=float)
        wall = None if wall is None else np.asarray(to_array(wall, "m", "wall"), float)
        if psi.shape != (len(r), len(z)):
            raise ValueError(f"psi has shape {psi.shape}, expected {(len(r), len(z))}")
        self.grid = Grid(2, (r[0], z[0]), (r[-1], z[-1]), (len(r), len(z)))
        self.r = r
        self.z = z
        self.psi_grid = psi
        self.psi_axis = float(psi_axis)
        self.psi_boundary = float(psi_boundary)
        self.f = np.asarray(f, dtype=float)
        self.axis = (float(axis[0]), float(axis[1]))
        self.boundary = Polygon(vertices=np.asarray(boundary, dtype=float))
        self.wall = (
            None if wall is None else Polygon(vertices=np.asarray(wall, dtype=float))
        )
        # The boundary (and usually the wall) is star-shaped about the magnetic
        # axis: test points against the one edge in their direction.
        self._fast_boundary = _StarShapedPolygon.try_build(boundary, self.axis)
        self._fast_wall = (
            None if wall is None else _StarShapedPolygon.try_build(wall, self.axis)
        )
        # The gradient at the nodes from a cubic spline (fourth-order accurate),
        # then interpolated like psi.
        spline = RectBivariateSpline(r, z, psi, kx=3, ky=3)
        dpsi_dr = spline(r, z, dx=1)
        dpsi_dz = spline(r, z, dy=1)
        values = np.stack([psi, dpsi_dr, dpsi_dz], axis=-1)
        self._interpolator = xp.scipy.interpolate.RegularGridInterpolator(
            (xp.asarray(r), xp.asarray(z)),
            xp.asarray(values),
            method=method,
            bounds_error=False,
            fill_value=np.nan,
        )
        # the deposition only needs psi: a second interpolator of the flux alone
        # moves a third of the values
        self._psi_interpolator = xp.scipy.interpolate.RegularGridInterpolator(
            (xp.asarray(r), xp.asarray(z)),
            xp.asarray(psi),
            method=method,
            bounds_error=False,
            fill_value=np.nan,
        )
        # The same interpolation on the host: the flux surfaces are geometry, a few
        # hundred small points each, and are much faster on the host than in
        # hundreds of tiny GPU launches.
        self._host_interpolator = RegularGridInterpolator(
            (r, z),
            values,
            method=method,
            bounds_error=False,
            fill_value=np.nan,
        )
        self._psi_host_interpolator = RegularGridInterpolator(
            (r, z),
            psi,
            method=method,
            bounds_error=False,
            fill_value=np.nan,
        )
        self._f_psi_n = xp.linspace(0.0, 1.0, len(self.f))
        # the shells are geometry: cached per (rho_edges, resolution, field_points)
        # so a scan that reuses an equilibrium computes them once
        self._surface_cache: dict = {}

    r"""$\rho = \sqrt{\psi_n}$, the root of the normalised poloidal flux."""

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    @method(
        equations={
            "flux": r"\psi = c \left( R^2 Z^2 + \frac{\kappa^2}{4} (R^2 - R_0^2)^2 \right), \qquad c = \frac{B_0}{2 R_0^2 \kappa q_0}",
            "profiles": r"F = B_0 R_0, \qquad \mu_0 p' = -2c(1 + \kappa^2)",
            "inboard": r"R_\mathrm{in} = \sqrt{2R_0^2 - (R_0 + a)^2}",
        },
        assumptions=(
            r"magnetic axis at $(R_0, 0)$ with $\psi_\mathrm{axis} = 0$",
            r"the shape (triangular, wider inboard than $R_0 - a$) is fixed by $a/R_0$; $R_\mathrm{in}$ must be real",
            r"boundary and wall traced as $\psi_n = 1$ and $\psi_n =$ `wall_psi_n`",
        ),
    )
    def solovev(
        cls,
        major_radius: float,
        minor_radius: float,
        elongation: float = 1.0,
        toroidal_field: float = 1.0,
        q_axis: float = 1.0,
        *,
        wall_psi_n: float | None = 1.2,
        points: int = 129,
        surface_points: int = 256,
    ) -> Equilibrium:
        r"""Return the Solov'ev equilibrium $\psi = c\,[R^2 Z^2 + \kappa^2 (R^2 - R_0^2)^2 / 4]$.

        It solves the Grad-Shafranov equation with $F = B_0 R_0$ constant and
        $\mu_0 p' = -2c\,(1 + \kappa^2)$; $c = B_0 / (2 R_0^2 \kappa q_0)$ sets
        the safety factor on the axis. The last closed surface passes through
        $R_0 + a$ on the outboard midplane and through $\sqrt{2 R_0^2 - (R_0 + a)^2}$
        on the inboard one, so the shape (triangular, wider inboard than $R_0 - a$)
        is fixed by $a / R_0$; the wall is the surface $\psi_n$ = ``wall_psi_n``
        (none if None). The radii and the field take
        quantities (``"6.2 m"``, ``5.3 * u.T``).

        Args:
            major_radius: $R_0$ [m].
            minor_radius: Outboard minor radius $a$ [m].
            elongation: $\kappa$.
            toroidal_field: $B_0$ on the axis [T].
            q_axis: Safety factor on the axis.
            wall_psi_n: $\psi_n$ of the wall; no wall if None.
            points: Grid points each way.
            surface_points: Vertices of the boundary and the wall.
        """
        r0 = to_unit(major_radius, "m", "major_radius")
        a = to_unit(minor_radius, "m", "minor_radius")
        toroidal_field = to_unit(toroidal_field, "T", "toroidal_field")
        kappa = elongation
        r_inner_sq = 2.0 * r0**2 - (r0 + a) ** 2
        if r_inner_sq <= 0.0:
            raise ValueError("minor radius too large: the boundary would reach R = 0")
        c = toroidal_field / (2.0 * r0**2 * kappa * q_axis)

        def flux(rr, zz):
            return c * (rr**2 * zz**2 + 0.25 * kappa**2 * (rr**2 - r0**2) ** 2)

        psi_boundary = flux(r0 + a, 0.0)
        # The outermost surface reaches R^2 = R_0^2 -+ sqrt(4 psi / (c kappa^2))
        # on the midplane.
        psi_max = psi_boundary * max(1.0, wall_psi_n or 1.0)
        half_width = np.sqrt(4.0 * psi_max / (c * kappa**2))
        if half_width >= r0**2:
            raise ValueError("the wall surface would reach R = 0")
        r_in, r_out = np.sqrt(r0**2 - half_width), np.sqrt(r0**2 + half_width)
        # On the surface Z^2 = (psi / c - kappa^2 / 4 (R^2 - R_0^2)^2) / R^2.
        r_fine = np.linspace(r_in, r_out, 2001)
        z_sq = (psi_max / c - 0.25 * kappa**2 * (r_fine**2 - r0**2) ** 2) / r_fine**2
        z_max = np.sqrt(np.maximum(z_sq, 0.0).max())
        margin = 0.05 * (r_out - r_in)
        r = np.linspace(max(r_in - margin, 0.5 * r_in), r_out + margin, points)
        z = np.linspace(-z_max - margin, z_max + margin, points)
        rr, zz = np.meshgrid(r, z, indexing="ij")
        circle = np.stack([np.full(4, r0), np.zeros(4)], axis=1) + np.array(
            [[-1, -1], [1, -1], [1, 1], [-1, 1]]
        ) * np.array([0.5 * a, 0.5 * a * kappa])
        provisional = cls(
            r,
            z,
            flux(rr, zz),
            0.0,
            psi_boundary,
            np.full(2, toroidal_field * r0),
            axis=(r0, 0.0),
            boundary=circle,
        )
        boundary = provisional.flux_surface(1.0, surface_points)
        wall = (
            None
            if wall_psi_n is None
            else provisional.flux_surface(wall_psi_n, surface_points)
        )
        return cls(
            r,
            z,
            flux(rr, zz),
            0.0,
            psi_boundary,
            np.full(2, toroidal_field * r0),
            axis=(r0, 0.0),
            boundary=boundary,
            wall=wall,
        )

    @classmethod
    def from_geqdsk(cls, path: str | Path, **kwargs) -> Equilibrium:
        """Read a G-EQDSK file; ``kwargs`` go to the constructor."""
        data = geqdsk.read(path)
        wall = data.limiter if len(data.limiter) > 2 else None
        return cls(
            data.r,
            data.z,
            data.psi,
            data.psi_axis,
            data.psi_boundary,
            data.fpol,
            axis=data.axis,
            boundary=data.boundary,
            wall=wall,
            **kwargs,
        )

    def plasma_current(self) -> float:
        r"""Return the toroidal plasma current [A] from Ampère's law around the boundary.

        $\mu_0 I_p = \oint \mathbf{B}_p \cdot d\mathbf{l}$ along the last closed
        surface, by the midpoint rule on its vertices; the sign follows $\psi$.
        """
        vertices = np.asarray(xp.to_numpy(self.boundary.vertices), dtype=float)
        closed = np.vstack([vertices, vertices[:1]])
        middle = 0.5 * (closed[1:] + closed[:-1])
        step = np.diff(closed, axis=0)
        b_r, b_z, _ = (
            np.asarray(b) for b in self.magnetic_field(middle[:, 0], middle[:, 1])
        )
        circulation = float(np.sum(b_r * step[:, 0] + b_z * step[:, 1]))
        return circulation / (4.0e-7 * np.pi)

    def to_geqdsk(self, path: str | Path, *, description: str = "freeofcharge") -> None:
        """Write the equilibrium as a G-EQDSK file (pressure left zero).

        $q$ comes from `flux_surfaces` on 64 shells, extended linearly to the
        axis and the boundary; the reference radius and field are those on the
        axis, and the plasma current is `plasma_current`. Codes that check the
        COCOS convention from the signs (e.g. TORAX) need $q$ and the current.
        """
        n_r = len(self.r)
        psi_n = np.linspace(0.0, 1.0, n_r)
        shells = self.flux_surfaces(np.linspace(0.0, 1.0, 65))
        centres = shells.rho**2
        q = np.asarray(shells.safety_factor, dtype=float)
        slope_in = (q[1] - q[0]) / (centres[1] - centres[0])
        slope_out = (q[-1] - q[-2]) / (centres[-1] - centres[-2])
        q_grid = np.interp(psi_n, centres, q)
        q_grid = np.where(
            psi_n < centres[0], q[0] + slope_in * (psi_n - centres[0]), q_grid
        )
        q_grid = np.where(
            psi_n > centres[-1], q[-1] + slope_out * (psi_n - centres[-1]), q_grid
        )
        r_axis = float(self.axis[0])
        f_axis = float(self.f[0])
        geqdsk.write(
            path,
            geqdsk.GEqdsk(
                r=self.r,
                z=self.z,
                psi=self.psi_grid,
                psi_axis=self.psi_axis,
                psi_boundary=self.psi_boundary,
                fpol=np.interp(psi_n, np.linspace(0.0, 1.0, len(self.f)), self.f),
                axis=self.axis,
                boundary=self.boundary.vertices,
                limiter=np.zeros((0, 2)) if self.wall is None else self.wall.vertices,
                description=description,
                b_centre=f_axis / r_axis,
                r_centre=r_axis,
                current=self.plasma_current(),
                q=q_grid,
            ),
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate(self, r, z):
        r = xp.asarray(r, dtype=float)
        z = xp.asarray(z, dtype=float)
        values = self._interpolator(xp.stack([r.ravel(), z.ravel()], axis=-1))
        return [values[:, k].reshape(r.shape) for k in range(3)]

    def _evaluate_host(self, r, z):
        """Return ``(psi, dpsi_dr, dpsi_dz)`` on the host (NumPy)."""
        r = np.asarray(r, dtype=float)
        z = np.asarray(z, dtype=float)
        values = self._host_interpolator(np.stack([r.ravel(), z.ravel()], axis=-1))
        return [values[:, k].reshape(r.shape) for k in range(3)]

    def _psi_at(self, r, z):
        """Return psi at ``(r, z)`` on the array backend."""
        r = xp.asarray(r, dtype=float)
        z = xp.asarray(z, dtype=float)
        values = self._psi_interpolator(xp.stack([r.ravel(), z.ravel()], axis=-1))
        return values.reshape(r.shape)

    def _psi_host_at(self, r, z):
        """Return psi at ``(r, z)`` on the host."""
        r = np.asarray(r, dtype=float)
        z = np.asarray(z, dtype=float)
        values = self._psi_host_interpolator(np.stack([r.ravel(), z.ravel()], axis=-1))
        return values.reshape(r.shape)

    def psi_normalized_host(self, r, z):
        r"""Return $\psi_n$ at ``(r, z)`` on the host."""
        psi = self._psi_host_at(r, z)
        return (psi - self.psi_axis) / (self.psi_boundary - self.psi_axis)

    def rho_host(self, r, z):
        r"""Return $\rho$ at ``(r, z)`` on the host."""
        return np.sqrt(np.maximum(self.psi_normalized_host(r, z), 0.0))

    def inside_host(self, r, z):
        """Return whether the points are inside the last closed surface, on the host."""
        r = np.asarray(r, dtype=float)
        z = np.asarray(z, dtype=float)
        if self._fast_boundary is not None:
            return self._fast_boundary.contains(r, z)
        return self.boundary.contains_points(np.stack([r.ravel(), z.ravel()])).reshape(
            r.shape
        )

    def inside_wall_host(self, r, z):
        """Return whether the points are inside the first wall, on the host."""
        r = np.asarray(r, dtype=float)
        z = np.asarray(z, dtype=float)
        if self.wall is None:
            return np.ones(r.shape, dtype=bool)
        if self._fast_wall is not None:
            return self._fast_wall.contains(r, z)
        return self.wall.contains_points(np.stack([r.ravel(), z.ravel()])).reshape(
            r.shape
        )

    def magnetic_field_host(self, r, z):
        r"""Return $(B_R, B_Z, B_\varphi)$ at ``(r, z)`` on the host [T]."""
        psi, dpsi_dr, dpsi_dz = self._evaluate_host(r, z)
        r = np.asarray(r, dtype=float)
        psi_n = (psi - self.psi_axis) / (self.psi_boundary - self.psi_axis)
        f = np.interp(np.clip(psi_n, 0.0, 1.0), np.linspace(0, 1, len(self.f)), self.f)
        return -dpsi_dz / r, dpsi_dr / r, f / r

    def psi(self, r, z):
        r"""Return $\psi$ at ``(r, z)`` (NaN outside the grid)."""
        return self._psi_at(r, z)

    def psi_normalized(self, r, z):
        r"""Return $\psi_n$ at ``(r, z)``."""
        return (self._psi_at(r, z) - self.psi_axis) / (
            self.psi_boundary - self.psi_axis
        )

    @method(
        equations={
            "radius": r"\rho = \sqrt{\psi_n}, \qquad \psi_n = \frac{\psi - \psi_\mathrm{axis}}{\psi_\mathrm{boundary} - \psi_\mathrm{axis}}",
        },
        assumptions=(r"negative $\psi_n$ clipped to 0",),
    )
    def rho(self, r, z):
        r"""Return $\rho = \sqrt{\psi_n}$ at ``(r, z)``."""
        return xp.sqrt(xp.maximum(self.psi_normalized(r, z), 0.0))

    def inside(self, r, z):
        """Return whether the points are inside the last closed flux surface."""
        r = xp.asarray(r, dtype=float)
        z = xp.asarray(z, dtype=float)
        if self._fast_boundary is not None:
            return self._fast_boundary.contains(r, z)
        return self.boundary.contains_points(xp.stack([r.ravel(), z.ravel()])).reshape(
            r.shape
        )

    def inside_wall(self, r, z):
        """Return whether the points are inside the first wall (all if none)."""
        r = xp.asarray(r, dtype=float)
        z = xp.asarray(z, dtype=float)
        if self.wall is None:
            return xp.ones(r.shape, dtype=bool)
        if self._fast_wall is not None:
            return self._fast_wall.contains(r, z)
        return self.wall.contains_points(xp.stack([r.ravel(), z.ravel()])).reshape(
            r.shape
        )

    @method(
        equations={
            "field": r"B_R = -\frac{1}{R}\frac{\partial\psi}{\partial Z}, \qquad B_Z = \frac{1}{R}\frac{\partial\psi}{\partial R}, \qquad B_\phi = \frac{F(\psi)}{R}",
        },
        assumptions=(
            r"axisymmetric; $\psi(R, Z)$ the poloidal flux per radian [Wb/rad], $F = R B_\phi$",
            r"$(R, \phi, Z)$ right-handed; the COCOS signs are those of the G-EQDSK file",
            r"$F$ linear in $\psi_n$ clipped to $[0, 1]$, so outside the last closed surface it keeps its boundary value",
        ),
    )
    def magnetic_field(self, r, z):
        r"""Return $(B_R, B_Z, B_\varphi)$ at ``(r, z)`` [T]."""
        psi, dpsi_dr, dpsi_dz = self._evaluate(r, z)
        r = xp.asarray(r, dtype=float)
        psi_n = (psi - self.psi_axis) / (self.psi_boundary - self.psi_axis)
        f = xp.interp(xp.clip(psi_n, 0.0, 1.0), self._f_psi_n, xp.asarray(self.f))
        return -dpsi_dz / r, dpsi_dr / r, f / r

    # ------------------------------------------------------------------
    # MagneticEquilibrium, at Cartesian points
    # ------------------------------------------------------------------

    @property
    def has_wall(self) -> bool:
        """Return whether there is a first wall."""
        return self.wall is not None

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the box swept by the $(R, Z)$ grid about the axis [m]."""
        lower, upper = self.grid.lower_bound, self.grid.upper_bound
        r_max = float(upper[0])
        return (
            np.array([-r_max, -r_max, float(lower[1])]),
            np.array([r_max, r_max, float(upper[1])]),
        )

    def rho_at(self, points):
        r"""Return $\rho$ at Cartesian ``points`` ``(..., 3)``."""
        return self.rho(*_cylindrical(points))

    def inside_at(self, points):
        """Return whether Cartesian ``points`` are inside the last closed surface."""
        return self.inside(*_cylindrical(points))

    def inside_wall_at(self, points):
        """Return whether Cartesian ``points`` are inside the first wall."""
        return self.inside_wall(*_cylindrical(points))

    def field_at(self, points):
        r"""Return $\mathbf{B}$ [T] at Cartesian ``points`` ``(..., 3)``, shape ``(..., 3)``."""
        points = xp.asarray(points, dtype=float)
        x, y = points[..., 0], points[..., 1]
        r, zc = _cylindrical(points)
        b_r, b_z, b_phi = self.magnetic_field(r, zc)
        cos_phi, sin_phi = x / r, y / r
        return xp.stack(
            [b_r * cos_phi - b_phi * sin_phi, b_r * sin_phi + b_phi * cos_phi, b_z],
            axis=-1,
        )

    # ------------------------------------------------------------------
    # Flux surfaces
    # ------------------------------------------------------------------

    def _surface_vertices(self, psi_n, points: int = 256, iterations: int = 30):
        r"""Return the surfaces of ``psi_n`` at once, shape ``(len(psi_n), points, 2)``.

        The bisection runs for all surfaces together on the host: one
        interpolation per iteration instead of one launch per surface.
        """
        psi_n = np.atleast_1d(np.asarray(psi_n, dtype=float))[:, None]
        theta = np.linspace(0.0, 2.0 * np.pi, points, endpoint=False)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        r0, z0 = self.axis
        lower, upper = self.grid.lower_bound, self.grid.upper_bound
        big = 1.0e30
        reach_r = np.where(
            cos_t > 0, (upper[0] - r0) / np.where(cos_t > 0, cos_t, 1), big
        )
        reach_r = np.minimum(
            reach_r,
            np.where(cos_t < 0, (lower[0] - r0) / np.where(cos_t < 0, cos_t, 1), big),
        )
        reach_z = np.where(
            sin_t > 0, (upper[1] - z0) / np.where(sin_t > 0, sin_t, 1), big
        )
        reach_z = np.minimum(
            reach_z,
            np.where(sin_t < 0, (lower[1] - z0) / np.where(sin_t < 0, sin_t, 1), big),
        )
        high = np.ones_like(psi_n) * (0.999999 * np.minimum(reach_r, reach_z))
        probe = self.psi_normalized_host(r0 + high * cos_t, z0 + high * sin_t)
        if np.any(probe < psi_n):
            raise ValueError(
                f"the surface psi_n = {float(np.max(psi_n[probe < psi_n]))} "
                "leaves the grid"
            )
        low = np.zeros_like(high)
        for _ in range(iterations):
            mid = 0.5 * (low + high)
            above = (
                self.psi_normalized_host(r0 + mid * cos_t, z0 + mid * sin_t) >= psi_n
            )
            high = np.where(above, mid, high)
            low = np.where(above, low, mid)
        distance = 0.5 * (low + high)
        return np.stack([r0 + distance * cos_t, z0 + distance * sin_t], axis=-1)

    def flux_surface(
        self, psi_n: float, points: int = 256, iterations: int = 30
    ) -> np.ndarray:
        r"""Return the surface $\psi_n$ = ``psi_n`` as vertices ``(points, 2)`` in $(R, Z)$.

        Bisection along rays from the axis to the edge of the grid, so the
        surface must be star-shaped about the axis and $\psi_n$ must increase
        along every ray up to it.
        """
        return self._surface_vertices([psi_n], points, iterations)[0]

    @method(
        equations={
            "average": r"\langle A\rangle = \frac{\oint A\, dl_p/B_p}{\oint dl_p/B_p}",
            "safety_factor": r"q = \frac{1}{2\pi}\oint \frac{F}{R^2 B_p}\, dl_p = \frac{1}{2\pi}\sum_i \frac{|B_{\phi,i}|\, \Delta l_i}{R_i B_{p,i}}",
            "shells": r"V = \sum 2\pi R\,\Delta R\,\Delta Z, \qquad A = \sum \Delta R\,\Delta Z, \qquad \epsilon = \frac{R_{\max} - R_{\min}}{R_{\max} + R_{\min}}",
        },
        assumptions=(
            r"surfaces star-shaped about the magnetic axis, found by bisection along rays",
            r"volumes and areas over the cell centres of a `resolution`² grid inside the boundary",
            r"the arc length of a point is half the distance between its neighbours",
        ),
    )
    def flux_surfaces(
        self, rho_edges, resolution: int = 400, field_points: int = 256
    ) -> FluxSurfaces:
        """Return the volumes, areas, shapes and fields of the shells.

        The volumes and areas are sums over a ``resolution``-squared grid of
        cells covering the last closed surface; the field strength, the
        flux-surface average weights and the safety factor come from
        ``field_points`` points on the surface through each shell centre.
        """
        rho_edges = np.asarray(rho_edges, dtype=float)
        key = (rho_edges.tobytes(), resolution, field_points)
        cached = self._surface_cache.get(key)
        if cached is not None:
            return cached
        vertices = np.asarray(xp.to_numpy(self.boundary.vertices), dtype=float)
        r_lo, z_lo = vertices.min(axis=0)
        r_hi, z_hi = vertices.max(axis=0)
        dr = (r_hi - r_lo) / resolution
        dz = (z_hi - z_lo) / resolution
        rc = r_lo + dr * (np.arange(resolution) + 0.5)
        zc = z_lo + dz * (np.arange(resolution) + 0.5)
        rr, zz = np.meshgrid(rc, zc, indexing="ij")
        rr, zz = rr.ravel(), zz.ravel()
        n_shells = len(rho_edges) - 1
        # the whole geometry stays on the host: it is small, and on a GPU the
        # per-surface bisection would be hundreds of tiny launches
        rho = self.rho_host(rr, zz)
        shell = np.searchsorted(rho_edges, rho, side="right") - 1
        valid = self.inside_host(rr, zz) & (shell >= 0) & (shell < n_shells)
        index = np.where(valid, shell, 0)
        sums = np.stack(
            [
                np.bincount(
                    index[valid],
                    weights=(2.0 * np.pi * rr * dr * dz)[valid],
                    minlength=n_shells,
                ),
                np.bincount(
                    index[valid],
                    weights=np.full(int(valid.sum()), dr * dz),
                    minlength=n_shells,
                ),
            ],
            axis=-1,
        )
        centres = 0.5 * (rho_edges[1:] + rho_edges[:-1])
        surfaces = self._surface_vertices(centres**2, field_points)
        r, z = surfaces[..., 0], surfaces[..., 1]
        b_r, b_z, b_phi = self.magnetic_field_host(r, z)
        b_pol = np.hypot(b_r, b_z)
        # arc length of each point: half the distance between its neighbours
        edge = np.roll(surfaces, -1, axis=1) - np.roll(surfaces, 1, axis=1)
        arc = 0.5 * np.hypot(edge[..., 0], edge[..., 1])
        r_min, r_max = r.min(axis=1), r.max(axis=1)
        epsilon = (r_max - r_min) / (r_max + r_min)
        major = 0.5 * (r_max + r_min)
        strength = np.hypot(b_pol, b_phi)
        weight = arc / b_pol
        weight /= weight.sum(axis=1, keepdims=True)
        q = np.sum(arc * np.abs(b_phi) / (r * b_pol), axis=1) / (2.0 * np.pi)
        result = FluxSurfaces(
            rho_edges,
            sums[:, 0],
            sums[:, 1],
            epsilon,
            field_strength=strength,
            surface_weight=weight,
            safety_factor=q,
            major_radius=major,
        )
        if len(self._surface_cache) >= 8:
            self._surface_cache.clear()
        self._surface_cache[key] = result
        return result


@method(
    equations={
        "volume": r"V_k \approx V_\mathrm{box} \frac{N_k}{N}, \qquad \sigma_k = V_\mathrm{box} \sqrt{\frac{p_k (1 - p_k)}{N}}, \quad p_k = \frac{N_k}{N}",
    },
    assumptions=(
        r"$N$ points uniform in the equilibrium's box; $N_k$ of them inside with $\rho$ in shell $k$",
        r"independent of flux coordinates: a check of the shell volumes from the Jacobian in physical space",
    ),
)
def monte_carlo_volumes(
    equilibrium: MagneticEquilibrium,
    rho_edges,
    *,
    samples: int = 1_000_000,
    seed: int | None = None,
    chunk: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the shell volumes [$\mathrm{m^3}$] by Monte Carlo, and their standard errors.

    Random points in the equilibrium's box, counted by shell of `rho_at` where
    `inside_at`: a check of `FluxSurfaces.volume` (in 3D from the Jacobian of
    the flux coordinates) and of volume integrals of profiles, in physical
    space. Use a fast equilibrium (`GriddedEquilibrium`).
    """
    rho_edges = np.asarray(rho_edges, dtype=float)
    lower, upper = (np.asarray(b, dtype=float) for b in equilibrium.bounds)
    rng = np.random.default_rng(seed)
    shells = FluxSurfaces(rho_edges, np.zeros(0), np.zeros(0), np.zeros(0))
    n_shells = len(rho_edges) - 1
    counts = np.zeros(n_shells)
    both = getattr(equilibrium, "rho_and_inside_at", None)
    for start in range(0, samples, chunk):
        n = min(chunk, samples - start)
        points = lower + (upper - lower) * rng.random((n, 3))
        if both is None:
            inside = xp.to_numpy(equilibrium.inside_at(points)).astype(bool)
            rho = xp.to_numpy(equilibrium.rho_at(points[inside]))
        else:
            rho_all, inside = (xp.to_numpy(a) for a in both(points))
            inside = inside.astype(bool)
            rho = rho_all[inside]
        index = xp.to_numpy(shells.shell_index(rho))
        counts += np.bincount(index[index >= 0], minlength=n_shells)
    box = float(np.prod(upper - lower))
    share = counts / samples
    return box * share, box * np.sqrt(share * (1.0 - share) / samples)
