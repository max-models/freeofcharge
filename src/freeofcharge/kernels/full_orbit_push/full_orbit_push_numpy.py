# the arrays are annotated in Pyccel's dialect ("float[:]"), which the C++ wrapper reads
# pyright: reportIndexIssue=false, reportAttributeAccessIssue=false, reportInvalidTypeArguments=false
"""The NumPy version of the ``full_orbit_push`` kernel, run without a C++ compiler.

The reference of the C++ version (same arguments and results, to roundoff), vectorized over
the markers, step by step, and much slower.
"""

import numpy as np
from mpiparticles.kernels.boris import boris_update

from freeofcharge.kernels.guiding_centre_push.guiding_centre_push_numpy import (
    _blocks,
    _locate,
    scalar_at,
    spline_weights,
)


def field_and_rho2(c, grid, shape, x, y, z):
    """Return the Cartesian field ``(3, n)``, rho^2 and whether the points are on the grid."""
    r, _, fi, fj, fk, ok = _locate(grid, shape, x, y, z)
    r = np.where(ok, r, 1.0)
    block, ti, tj, tk = _blocks(c, grid, shape, fi, fj, fk, [0, 1, 2, 3])
    wi, wj, wk = (spline_weights(t)[0] for t in (ti, tj, tk))
    rho2, br, bp, bz = np.einsum("na,nb,nc,nqabc->qn", wi, wj, wk, block)
    cos_p, sin_p = x / r, y / r
    return np.stack([cos_p * br - sin_p * bp, sin_p * br + cos_p * bp, bz]), rho2, ok


def full_orbit_push(
    positions: "float[:,:]",
    velocities: "float[:,:]",
    dt: "float[:]",
    steps: "int[:]",
    c: "float[:]",
    grid: "float[:]",
    shape: "int[:]",
    qm: float,
    rho2_stop: float,
    wall: "float[:]",
    elapsed: "float[:]",
    status: "int[:]",
) -> None:
    """Push ions by ``steps`` Boris steps of ``dt`` without electric field, in place.

    A step is half a drift, the rotation in the field there and half a drift, so
    ``positions`` and ``velocities`` ``(3, n)`` [m, m/s] are at the same time before and
    after the call. ``dt`` [s] and ``steps`` ``(n,)`` per marker; ``c``, ``grid`` and
    ``shape`` as in ``guiding_centre_push`` (the padded B-spline coefficients of ``rho^2,
    B_R, B_phi, B_Z``); ``qm`` = q/m, negative for a negative charge.

    The point of the rotation is tested in each step. The marker stops there with
    ``status`` 1 if ``rho^2 >= rho2_stop``, 3 if it is beyond the wall (``wall``: the
    flattened padded coefficients of the signed wall distance on the same grid; one entry:
    no wall), or 2 off the grid; else ``status`` is 0. ``elapsed`` gets the time pushed.
    """
    n = positions.shape[1]
    elapsed[:] = 0.0
    status[:] = 0
    active = np.arange(n)
    active = active[steps > 0]
    done = 0
    while len(active):
        x = positions[:, active] + 0.5 * dt[active] * velocities[:, active]
        b, rho2, ok = field_and_rho2(c, grid, shape, *x)
        code = np.where(ok, np.where(rho2 >= rho2_stop, 1, 0), 2)
        if wall.shape[0] > 1:
            distance, _ = scalar_at(wall, 1, 0, grid, shape, *x)
            code = np.where((code == 0) & (distance < 0.0), 3, code)
        stop = code != 0
        lost, go = active[stop], active[~stop]
        positions[:, lost] = x[:, stop]
        status[lost] = code[stop]
        elapsed[lost] = (done + 0.5) * dt[lost]
        half = 0.5 * dt[go]
        velocities[:, go] = boris_update(
            velocities[:, go], np.zeros((3, 1)), qm * half * b[:, ~stop]
        )
        positions[:, go] = x[:, ~stop] + half * velocities[:, go]
        done += 1
        elapsed[go] = done * dt[go]
        active = go[steps[go] > done]
