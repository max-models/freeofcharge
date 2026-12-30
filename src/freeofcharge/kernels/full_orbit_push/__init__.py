"""The full_orbit_push kernel: Boris full orbits on a gridded field, without collisions.

C++ and NumPy versions with the same arguments (no CUDA version yet: on CuPy arrays the call
falls back to the host). ``kernel(...)`` runs the C++ version, or the NumPy version without a
C++ compiler. `freeofcharge.orbits` calls it.
"""

import cunumpy as xp

from freeofcharge.kernels import KERNEL_PACKAGE

# no Pyccel version: without a C++ compiler the NumPy one runs
kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    missing_cuda="fallback",
    # mpiparticles/kernels/boris.hpp
    include_dirs=xp.kernels.source_roots("mpiparticles"),
)
