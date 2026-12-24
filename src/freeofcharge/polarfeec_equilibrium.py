r"""3D equilibria through PolarFEEC.jl (the Python package ``polarfeec``).

PolarFEEC.jl reads GVEC and DESC equilibria in Julia and inverts their maps
robustly, across the magnetic axis included; ``polarfeec`` is its Python
wrapper (``python/`` of PolarFEEC.jl, installed from a checkout:
``uv pip install -e <PolarFEEC.jl>/python``). Its logical coordinates are
$(\rho, y, z)$ in $[0, 1]^3$: the flux label $\rho$, the poloidal angle
$\theta = 2\pi y$ and the toroidal angle $\zeta = 2\pi z$ over the whole
torus. The flux surfaces need poloidal sections at fixed $\zeta$ in a
cylindrical $(R, Z)$ plane (GVEC with ``which_hmap = 1``, DESC); the
derivatives of $R$ and $Z$ are central differences of the map.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import cunumpy as xp
import numpy as np

from freeofcharge.equilibrium import FluxSurfaces

__all__ = ["PolarFEECEquilibrium"]

# Arguments of ``polarfeec.Equilibrium`` and of its tokamak importers.
_EQUILIBRIUM_OPTIONS = ("representation", "regularity")
_TOKAMAK_OPTIONS = (
    "cocos",
    "time",
    "edge",
    "poloidal_modes",
    "radial_cells",
    "grading",
    "degree",
    "profile_cells",
    "checks",
)


def _require_polarfeec():
    try:
        import polarfeec  # pyright: ignore[reportMissingImports]
    except ImportError as error:  # pragma: no cover - depends on the install
        raise ImportError(
            "PolarFEEC equilibria need the polarfeec package: uv pip install -e "
            "<a checkout of PolarFEEC.jl>/python"
        ) from error
    return polarfeec


class PolarFEECEquilibrium:
    r"""A PolarFEEC.jl equilibrium as a `freeofcharge.MagneticEquilibrium`.

    Points outside the last closed surface, and points PolarFEEC.jl could not
    invert, have $\rho$ = ``inf`` and the field ``NaN``.

    Args:
        equilibrium: A ``polarfeec.Equilibrium`` (GVEC, DESC, a G-EQDSK or IMAS
            tokamak, or an analytic equilibrium).
        boundary_grid: Points $(\theta, \zeta)$ on the last closed surface over the
            whole torus for the bounding box.
        step: Step of the central differences of $R$ and $Z$ in $\rho$ and
            $\theta$. The shell volumes and enclosed volumes come from PolarFEEC's
            flux-surface integration when the installed ``polarfeec`` exposes it;
            the derivatives here sample the surface shape, cross-section area and
            field-strength averages.
    """

    has_wall = False
    radial_coordinate = "toroidal"
    r"""$\rho = \sqrt{\Phi_n}$, the root of the normalised toroidal flux."""

    def __init__(
        self,
        equilibrium,
        *,
        boundary_grid: tuple[int, int] = (64, 128),
        step: float = 1.0e-6,
    ) -> None:
        """Cache the bounding box of the last closed surface."""
        self.equilibrium = equilibrium
        self.nfp = int(equilibrium.nfp)
        self.step = step
        n_theta, n_zeta = boundary_grid
        y, z = np.meshgrid(
            np.linspace(0.0, 1.0, n_theta, endpoint=False),
            np.linspace(0.0, 1.0, n_zeta, endpoint=False),
            indexing="ij",
        )
        edge = equilibrium.to_cartesian(
            np.stack([np.ones(y.size), y.ravel(), z.ravel()], axis=-1)
        )
        r_max = float(np.hypot(edge[:, 0], edge[:, 1]).max())
        self._bounds = (
            np.array([-r_max, -r_max, float(edge[:, 2].min())]),
            np.array([r_max, r_max, float(edge[:, 2].max())]),
        )

    @staticmethod
    def _is_geqdsk_path(path: str | Path) -> bool:
        """Return whether ``path`` has a G-EQDSK file name."""
        name = Path(path).name
        suffix = Path(path).suffix.lower()
        return suffix in (".geqdsk", ".eqdsk", ".gfile") or bool(
            re.fullmatch(r"g\d+\.\d+", name)
        )

    @staticmethod
    def _is_imas_path(path: str | Path) -> bool:
        """Return whether ``path`` is an IMAS HDF5 pulse directory or equilibrium file."""
        path = Path(path)
        return (
            path.is_dir() and (path / "equilibrium.h5").is_file()
        ) or path.name == "equilibrium.h5"

    @staticmethod
    def _take(kwargs: dict, names: tuple[str, ...]) -> dict:
        """Remove ``names`` from ``kwargs`` and return them."""
        return {name: kwargs.pop(name) for name in names if name in kwargs}

    @classmethod
    def from_file(cls, path: str | Path, **kwargs) -> PolarFEECEquilibrium:
        """Return the equilibrium of a GVEC, DESC, G-EQDSK or IMAS file.

        ``representation`` and ``regularity`` go to ``polarfeec.Equilibrium``, and
        for a G-EQDSK file or IMAS pulse the tokamak options (``cocos``, ``time``,
        ``edge``, ``poloidal_modes``, ``radial_cells``, ``grading``, ``degree``,
        ``profile_cells``, ``checks``) to ``from_geqdsk`` or ``from_imas``
        respectively; the rest go to `PolarFEECEquilibrium`.
        """
        polarfeec = _require_polarfeec()
        options = cls._take(kwargs, _EQUILIBRIUM_OPTIONS)
        if cls._is_geqdsk_path(path):
            load = cls._take(kwargs, _TOKAMAK_OPTIONS)
            if "time" in load:
                raise TypeError("time is an IMAS option, not a G-EQDSK option")
            cocos = load.pop("cocos", 1)
            equilibrium = polarfeec.Equilibrium.from_geqdsk(
                str(path), cocos=cocos, **options, **load
            )
        elif cls._is_imas_path(path) or "time" in kwargs:
            load = cls._take(kwargs, _TOKAMAK_OPTIONS)
            equilibrium = polarfeec.Equilibrium.from_imas(str(path), **options, **load)
        else:
            load = cls._take(kwargs, _TOKAMAK_OPTIONS)
            if load:
                raise TypeError(
                    f"tokamak import options {sorted(load)} need a G-EQDSK or IMAS "
                    "equilibrium; use from_geqdsk or from_imas"
                )
            equilibrium = polarfeec.Equilibrium(str(path), **options)
        return cls(equilibrium, **kwargs)

    @classmethod
    def from_geqdsk(cls, path: str | Path, **kwargs) -> PolarFEECEquilibrium:
        """Return the equilibrium of a G-EQDSK file.

        ``cocos`` (default 1) and the tokamak import options ``edge``,
        ``poloidal_modes``, ``radial_cells``, ``grading``, ``degree``,
        ``profile_cells`` and ``checks`` go to
        ``polarfeec.Equilibrium.from_geqdsk``, ``representation`` and
        ``regularity`` too; the rest go to `PolarFEECEquilibrium`.
        """
        polarfeec = _require_polarfeec()
        options = cls._take(kwargs, _EQUILIBRIUM_OPTIONS)
        load = cls._take(kwargs, tuple(k for k in _TOKAMAK_OPTIONS if k != "time"))
        equilibrium = polarfeec.Equilibrium.from_geqdsk(str(path), **options, **load)
        return cls(equilibrium, **kwargs)

    @classmethod
    def from_imas(cls, path: str | Path, **kwargs) -> PolarFEECEquilibrium:
        """Return a time slice of an IMAS ``equilibrium`` IDS in HDF5 files.

        ``time`` selects the slice, ``cocos`` reads the COCOS convention from the
        data dictionary when omitted, and the remaining tokamak options go to
        ``polarfeec.Equilibrium.from_imas`` as in :meth:`from_geqdsk`; the rest go
        to `PolarFEECEquilibrium`.
        """
        polarfeec = _require_polarfeec()
        options = cls._take(kwargs, _EQUILIBRIUM_OPTIONS)
        load = cls._take(kwargs, _TOKAMAK_OPTIONS)
        equilibrium = polarfeec.Equilibrium.from_imas(str(path), **options, **load)
        return cls(equilibrium, **kwargs)

    @classmethod
    def from_circular_torus(cls, **kwargs) -> PolarFEECEquilibrium:
        """Return PolarFEEC's analytic circular large-aspect-ratio tokamak.

        ``representation`` and ``regularity`` and the analytic equilibrium's
        arguments (``major``, ``minor``, ``B0``, ``iota``, ``q``, ``pitch``,
        ``pressure``, ``radial_cells``) go to
        ``polarfeec.Equilibrium.circular_torus``; the rest go to
        `PolarFEECEquilibrium`.
        """
        polarfeec = _require_polarfeec()
        options = cls._take(
            kwargs,
            _EQUILIBRIUM_OPTIONS
            + (
                "major",
                "minor",
                "B0",
                "iota",
                "q",
                "pitch",
                "pressure",
                "radial_cells",
            ),
        )
        equilibrium = polarfeec.Equilibrium.circular_torus(**options)
        return cls(equilibrium, **kwargs)

    @classmethod
    def from_screw_pinch(cls, **kwargs) -> PolarFEECEquilibrium:
        """Return PolarFEEC's analytic screw-pinch equilibrium on a cylinder.

        ``representation`` and ``regularity`` and the equilibrium's arguments
        (``radius``, ``major``, ``B0``, ``iota``, ``q``, ``Bz``, ``pressure``,
        ``p_edge``, ``radial_cells``) go to
        ``polarfeec.Equilibrium.screw_pinch``; the rest go to
        `PolarFEECEquilibrium`.
        """
        polarfeec = _require_polarfeec()
        options = cls._take(
            kwargs,
            _EQUILIBRIUM_OPTIONS
            + (
                "radius",
                "major",
                "B0",
                "iota",
                "q",
                "Bz",
                "pressure",
                "p_edge",
                "radial_cells",
            ),
        )
        equilibrium = polarfeec.Equilibrium.screw_pinch(**options)
        return cls(equilibrium, **kwargs)

    @classmethod
    def from_gvec_files(
        cls, parameterfile: str | Path, statefile: str | Path, **kwargs
    ) -> PolarFEECEquilibrium:
        """Return the equilibrium of a GVEC parameter file and state file."""
        polarfeec = _require_polarfeec()
        options = cls._take(kwargs, _EQUILIBRIUM_OPTIONS)
        equilibrium = polarfeec.Equilibrium(
            (str(parameterfile), str(statefile)), **options
        )
        return cls(equilibrium, **kwargs)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return a box holding the last closed surface [m]."""
        return self._bounds

    # ------------------------------------------------------------------
    # MagneticEquilibrium
    # ------------------------------------------------------------------

    def logical_at(self, points):
        r"""Return the logical points $(\rho, y, z)$ of Cartesian ``points`` ``(..., 3)``.

        ``NaN`` outside the last closed surface and where the inversion failed.
        """
        points = xp.to_numpy(xp.asarray(points, dtype=float))
        flat = points.reshape(-1, 3)
        logical = self.equilibrium.to_logical(flat) if flat.shape[0] else flat.copy()
        return logical.reshape(points.shape)

    def rho_at(self, points):
        r"""Return $\rho$ at Cartesian ``points`` ``(..., 3)``, ``inf`` outside."""
        rho = self.logical_at(points)[..., 0]
        return xp.asarray(np.where(np.isnan(rho), np.inf, rho))

    def inside_at(self, points):
        """Return whether Cartesian ``points`` are inside the last closed surface."""
        return self.rho_at(points) < 1.0

    def inside_wall_at(self, points):
        """Return True everywhere: these equilibria carry no wall."""
        return xp.ones(xp.asarray(points).shape[:-1], dtype=bool)

    def field_at(self, points):
        r"""Return $\mathbf{B}$ [T] at Cartesian ``points`` ``(..., 3)``, ``NaN`` outside."""
        return self.rho_and_field_at(points)[1]

    def rho_and_field_at(self, points):
        r"""Return $\rho$ and $\mathbf{B}$ [T] at Cartesian ``points``, one inversion for both."""
        logical = self.logical_at(points)
        flat = logical.reshape(-1, 3)
        field = self.equilibrium.field(flat) if flat.shape[0] else flat.copy()
        rho = logical[..., 0]
        return (
            xp.asarray(np.where(np.isnan(rho), np.inf, rho)),
            xp.asarray(field.reshape(logical.shape)),
        )

    def _shape(self, rho, theta, zeta):
        r"""Return the surface shape and the field at flux coordinates.

        $R$, $\partial_\rho R$, $\partial_\theta R$, $\partial_\rho Z$, $\partial_\theta Z$,
        $|B|$ and $\iota$.
        """
        rho, theta, zeta = (np.asarray(c, dtype=float) for c in (rho, theta, zeta))
        y, z = theta / (2.0 * np.pi), zeta / (2.0 * np.pi)
        h = self.step
        # central differences, one-sided at rho = 0 and 1
        upper, lower = np.minimum(rho + h, 1.0), np.maximum(rho - h, 0.0)
        dy = h / (2.0 * np.pi)
        logical = np.concatenate(
            [
                np.stack([rho, y, z], -1),
                np.stack([upper, y, z], -1),
                np.stack([lower, y, z], -1),
                np.stack([rho, y + dy, z], -1),
                np.stack([rho, y - dy, z], -1),
            ]
        )
        x = self.equilibrium.to_cartesian(logical).reshape(5, rho.size, 3)
        r, z_coord = np.hypot(x[..., 0], x[..., 1]), x[..., 2]
        width = upper - lower
        r_r = (r[1] - r[2]) / width
        z_r = (z_coord[1] - z_coord[2]) / width
        r_t = (r[3] - r[4]) / (2.0 * h)
        z_t = (z_coord[3] - z_coord[4]) / (2.0 * h)
        strength = np.linalg.norm(self.equilibrium.field(logical[: rho.size]), axis=-1)
        iota = self.equilibrium.rotational_transform(rho)
        return r[0], r_r, r_t, z_r, z_t, strength, iota

    def flux_surfaces(self, rho_edges, **kwargs) -> FluxSurfaces:
        """Return the shells, see `FluxSurfaces.from_flux_coordinates`.

        When the installed ``polarfeec`` exposes its flux-surface integration
        (PolarFEEC.jl's PF2 API), the shell volumes are taken from it instead of
        the radial quadrature of the finite-difference shape; the other shell
        quantities come from the surface samples.
        """
        surfaces = FluxSurfaces.from_flux_coordinates(
            self._shape, self.nfp, rho_edges, **kwargs
        )
        flux_surfaces = getattr(self.equilibrium, "flux_surfaces", None)
        if flux_surfaces is not None:
            volumes = np.asarray(flux_surfaces(rho_edges).volume, dtype=float)
            surfaces = replace(surfaces, volume=volumes)
        return surfaces
