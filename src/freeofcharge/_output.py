"""The output-format attributes every freeofcharge dataset carries.

freeofcharge's datasets over the flux shells are in plasma-data's output layout
(`plasma_data.output`): ``Conventions``, the run's provenance and the coordinates and
units of the flux radius, energy and pitch bins. :func:`output_dataset` stamps a dataset
with them without discarding the attributes it already has.
"""

from __future__ import annotations

from typing import Any

import plasma_data
import xarray as xr

__all__ = ["output_dataset"]


def output_dataset(
    dataset: xr.Dataset, *, parameters: Any = None, **attrs: Any
) -> xr.Dataset:
    """Return ``dataset`` stamped as plasma-data's output layout.

    Args:
        dataset: The dataset to stamp in place and return.
        parameters: The run's configuration for the provenance; the dataset's
            existing ``parameters`` attribute if it has one, else ``""``.
        **attrs: Extra global attributes to set before the provenance.

    Returns:
        ``dataset`` with ``Conventions`` and the provenance attributes set.
    """
    if parameters is None:
        parameters = dataset.attrs.get("parameters")
    dataset.attrs.update(attrs)
    dataset.attrs.update(plasma_data.provenance("freeofcharge", parameters=parameters))
    dataset.attrs["Conventions"] = plasma_data.FORMAT
    return dataset
