r"""The machine's field along a beamline: the stray field as a field map.

The beamline of an injector ends at the port, but the field of the tokamak does
not: its poloidal-field coils, the central solenoid and the plasma current leave
some tens of millitesla in the duct, which bend the ions reionized there onto
its walls. `stray_field_map` samples the field of a source in the machine frame
(a `freeofcharge.CoilSet`, e.g. `CoilSet.horizontal_loops`, an equilibrium, or
any function of points) on a grid along the beamline, in the beamline's frame,
as a `plasma_data.FieldMap`: the map beamtracer's ``FieldRegion`` and picnic read.

The `plasma_data.Placement` is the one that places the beamline's markers in the
machine (`freeofcharge.NeutralBeam.from_dataset`), so the field and the beam
share one description of where the beamline is.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
from methodcard import method
from plasma_params.units import to_array

from freeofcharge.beam import plasma_data_module

if TYPE_CHECKING:
    from plasma_data import FieldMap, Placement

__all__ = ["stray_field_map"]


@method(
    equations={
        "field": r"\mathbf{B}_\mathrm{beamline}(\mathbf{x}) = R^\mathsf{T}\, \mathbf{B}\!\left(\mathbf{o} + R\,(\mathbf{x} - x_0 \hat{\mathbf{e}}_x)\right)",
    },
    assumptions=(
        r"$R$, $\mathbf{o}$ and $x_0$ the rotation, origin and axis point of the `plasma_data.Placement`; $\mathbf{B}$ the source's field in the machine frame",
        r"sampled on the nodes and interpolated multilinearly by the map (second order in the spacing); the source must give the field at every node (coils do anywhere, an equilibrium only on its grid)",
    ),
)
def stray_field_map(
    source: Any,
    placement: Placement,
    x,
    y=None,
    z=None,
    *,
    outside: str = "clip",
    name: str = "",
) -> FieldMap:
    r"""Return the field of ``source`` along a beamline as a `plasma_data.FieldMap`.

    Args:
        source: The field in the machine frame: an object with ``field_at(points)``
            (`freeofcharge.CoilSet`, `freeofcharge.CoilField`, an equilibrium), or a
            function of Cartesian points ``(N, 3)`` [m] returning ``(N, 3)`` [T].
        placement: Where the beamline is in the machine.
        x: Nodes along the beam [m] (or a quantity), increasing.
        y: Nodes across the beam, horizontal [m]; the map is uniform across if None.
        z: Nodes across the beam, vertical [m]; uniform along it if None.
        outside: The field outside the map: ``"clip"`` (the nearest node),
            ``"zero"`` or ``"error"``.
        name: What produced the field, for the map's ``source`` attribute.

    Returns:
        The magnetic field in the beamline frame ($x$ along the beam, $z$ up) on the
        nodes; ``FieldMap.write`` stores it as netCDF.
    """
    field: Callable[[np.ndarray], Any] = getattr(source, "field_at", source)

    def machine_field(points: np.ndarray) -> np.ndarray:
        return np.asarray(xp.to_numpy(field(xp.asarray(points))), dtype=float)

    coordinates = {"x": to_array(x, "m", "x")}
    if y is not None:
        coordinates["y"] = to_array(y, "m", "y")
    if z is not None:
        coordinates["z"] = to_array(z, "m", "z")
    return plasma_data_module().FieldMap.from_function(
        placement.field_in_beamline(machine_field),
        coordinates,
        kind="magnetic",
        source=name or f"freeofcharge.stray_field_map of {type(source).__name__}",
        outside=outside,
    )
