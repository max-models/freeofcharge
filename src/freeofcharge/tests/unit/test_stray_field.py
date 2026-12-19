"""The machine's field along a beamline, as a field map."""

import astropy.units as u
import numpy as np
import pytest
from plasma_data import FieldMap, Placement, validate_field_map

from freeofcharge import CoilSet, Equilibrium, stray_field_map
from freeofcharge.coils import MU_0


def test_a_horizontal_loop_has_the_field_of_a_current_ring():
    radius, height, current = 4.0, 0.5, 2.0e6
    coils = CoilSet.horizontal_loops(radius, height, current, n_points=720)
    z = np.array([-1.0, 0.5, 3.0])
    on_axis = np.asarray(coils.field_at(np.stack([0 * z, 0 * z, z], axis=1)))
    exact = MU_0 * current * radius**2 / (2 * (radius**2 + (z - height) ** 2) ** 1.5)
    assert np.allclose(on_axis[:, 2], exact, rtol=1e-4)
    assert np.allclose(on_axis[:, :2], 0.0, atol=1e-12)
    # far away, in its plane: the dipole m = I pi a^2, B_z = -mu0 m / (4 pi R^3)
    far = np.asarray(coils.field_at(np.array([[40.0, 0.0, height]])))[0]
    dipole = -MU_0 * current * np.pi * radius**2 / (4 * np.pi * 40.0**3)
    assert far[2] == pytest.approx(dipole, rel=2e-2)
    # quantities, and one current per coil
    pair = CoilSet.horizontal_loops([3, 5] * u.m, [1, -1] * u.m, [1, 2] * u.MA)
    assert pair.n_coils == 2 and np.allclose(np.asarray(pair.currents), [1e6, 2e6])
    with pytest.raises(ValueError, match="one radius, height and current"):
        CoilSet.horizontal_loops([3.0, 5.0], [0.0], [1e6, 1e6])


def test_the_stray_field_map_is_the_machine_field_in_the_beamline_frame(tmp_path):
    coils = CoilSet.horizontal_loops(
        [8.0, 8.0, 3.0], [4.0, -4.0, 0.0], [3e6, 3e6, 15e6]
    )
    # the port at R = 9 m, 7 m along the beamline; the beam points inwards and aside
    placement = Placement([9.0, 0.0, 0.3], [-0.8, 0.6, 0.0], axis_point=7.0)
    x = np.linspace(0.0, 7.0, 15)
    y, z = np.linspace(-0.2, 0.2, 3), np.linspace(-0.3, 0.3, 3)
    stray = stray_field_map(coils, placement, x, y, z)
    assert isinstance(stray, FieldMap) and validate_field_map(stray.dataset) == []
    assert "CoilSet" in stray.dataset.attrs["source"]
    # at the nodes the map is the coils' field, turned into the beamline frame
    nodes = np.array([[7.0, 0.0, 0.0], [3.5, 0.2, -0.3], [0.0, -0.2, 0.3]])
    machine = placement.points_to_machine(nodes.T).T
    expected = placement.vectors_to_beamline(np.asarray(coils.field_at(machine)).T).T
    assert np.allclose(stray.magnetic_field(nodes), expected, rtol=1e-12, atol=1e-15)
    # the beam axis is horizontal: the vertical component is the machine's
    assert np.allclose(
        stray.magnetic_field(nodes)[:, 2], np.asarray(coils.field_at(machine))[:, 2]
    )
    # some tens of mT along the duct
    on_axis = np.linalg.norm(
        stray.magnetic_field(np.stack([x, 0 * x, 0 * x], axis=1)), axis=1
    )
    assert 1e-3 < on_axis.min() and on_axis.max() < 0.1
    # a 1D map along the axis, from a function, with quantities; and a file
    along = stray_field_map(
        lambda points: np.asarray(coils.field_at(points)),
        placement,
        x * u.m,
        outside="zero",
        name="PF coils",
    )
    assert along.dataset.attrs["source"] == "PF coils"
    assert np.allclose(
        along.magnetic_field(nodes[:1]), stray.magnetic_field(nodes[:1]), rtol=1e-12
    )
    assert np.all(along.magnetic_field(np.array([[8.0, 0.0, 0.0]])) == 0.0)
    back = FieldMap.read(stray.write(tmp_path / "stray.nc"))
    assert np.allclose(back.magnetic_field(nodes), expected)


def test_an_equilibrium_gives_its_field_on_its_grid():
    equilibrium = Equilibrium.solovev(3.0, 0.9, 1.6, 2.5, 1.2)
    placement = Placement([3.9, 0.0, 0.0], [-1.0, 0.0, 0.0])
    stray = stray_field_map(equilibrium, placement, np.linspace(0.0, 0.5, 6))
    point = np.array([[0.2, 0.0, 0.0]])
    machine = np.asarray(equilibrium.field_at(np.array([[3.7, 0.0, 0.0]])))[0]
    # the beam flies along -x of the machine: x and y flip, z stays
    assert np.allclose(
        stray.magnetic_field(point)[0], [-machine[0], -machine[1], machine[2]]
    )
