r"""Classical slowing down of fast ions (Stix), local to their flux surface.

A fast ion of speed $v$ with $v_{Ti} \ll v \ll v_{Te}$ loses energy to the
electrons and to the ions at the rate

$$
\frac{dv}{dt} = -\frac{v^3 + v_c^3}{\tau_s v^2},
$$

with the Spitzer slowing-down time on the electrons

$$
\tau_s = \frac{3 (2\pi)^{3/2} \varepsilon_0^2 m_b T_e^{3/2}}
              {n_e Z_b^2 e^4 m_e^{1/2} \ln\Lambda_e}
$$

and the critical velocity, where the electron and ion drags are equal,

$$
v_c^3 = \frac{3\sqrt{\pi}}{4} m_e v_{Te}^3
        \sum_j \frac{n_j Z_j^2}{n_e m_j}
        \frac{\ln\Lambda_j}{\ln\Lambda_e}, \qquad v_{Te} = \sqrt{2 T_e / m_e}
$$

(Stix, Plasma Phys. 14, 367, 1972). Its pitch $\xi = v_\parallel / v$ relaxes by
pitch-angle scattering on the ions, $d\langle\xi\rangle/dt = -\nu_D \langle\xi\rangle$,
with the deflection rate of a fast particle on cold targets
$\nu_D = \sum_j \Gamma_j / v^3$,
$\Gamma_j = n_j Z_j^2 Z_b^2 e^4 \ln\Lambda_j / (4\pi\varepsilon_0^2 m_b^2)$ (Helander
and Sigmar, *Collisional Transport in Magnetized Plasmas*, 2002), while the
ions' energy drag is $\sum_j (m_b / m_j) \Gamma_j / v^2$. Their ratio,

$$
\beta = \frac{\sum_j n_j Z_j^2 \ln\Lambda_j}
             {\sum_j n_j Z_j^2 \ln\Lambda_j\, m_b / m_j},
$$

equal to $Z_\mathrm{eff} / [Z]$ for equal logarithms, gives
$\nu_D = \beta v_c^3 / (\tau_s v^3)$ and, dividing by $dv/dt$,

$$
\langle\xi\rangle(v) = \xi_0 \left[\frac{v^3 (v_0^3 + v_c^3)}
                                     {v_0^3 (v^3 + v_c^3)}\right]^{\beta/3},
$$

the first Legendre term of the form of Gaffey (J. Plasma Phys. 16, 149, 1976),
the $l$-th term decaying with the exponent $l (l + 1) \beta / 6$ from the
eigenvalues $l (l + 1) / 2$ of the Lorentz operator. The exponent is derived
here and checked against the equations of motion and a Monte Carlo of the
scattering (tests), not symbol by symbol against Gaffey's paper. These closed
forms hold for constant Coulomb logarithms.

Each species has its own Coulomb logarithm (`coulomb_logarithms`, as
ASCOT5 evaluates it); the ion ones grow with the speed of the fast ion, so
`slow_down` integrates the slowing down numerically
(`slowing_down_moments`), with the drags and the deflection rate at
each speed.

The ions slow down on the flux surface where they are born (no orbit width,
no losses, no charge exchange) until their energy falls to the larger of
``thermal_factor`` $\times\, T_i$ and ``minimum_energy``, where they join the
thermal ions with what is left (zero by default: to rest). Their current is that
of their orbits: trapped ions carry none, and pitch-angle scattering is averaged over
the orbit (`freeofcharge.trapping`). The beam-driven current is the
fast-ion current shielded by the electrons,
$j = j_f\,[1 - Z_b / Z_\mathrm{eff}\,(1 - G)]$, with the trapped-electron correction $G$.

On the shells of a 3D equilibrium (`FluxSurfaces.axisymmetric` False) the local
part carries over unchanged: heating, fast-ion density and pressure per shell,
the shell volumes from the 3D Jacobian. Two parts assume axisymmetry and are
guarded: the orbit average (the bounce averages of `freeofcharge.trapping`,
an error in 3D; use ``orbit_average=False``, the local pitch) and the
trapped-electron correction of the current (Sauter's and Start and Cordey's fits
are tokamak results; without an explicit correction the driven current is NaN
in 3D, with a warning). The power balance $P_e + P_i + P_\mathrm{th} = P_\mathrm{birth}$
holds in any geometry (`SlowingDown.power_balance`).

For the current in 3D, ``trapped_electron_correction="sauter"`` takes Sauter's
$L_{31}$ with the effective trapped fraction of the 3D surface,
$f_t = 1 - \frac{3}{4}\langle B^2\rangle \int_0^{1/B_{\max}}
\lambda\,d\lambda / \langle\sqrt{1 - \lambda B}\rangle$ with the 3D flux-surface
averages (`FluxSurfaces.trapped_fraction`, the definition DESC computes and
Landreman, Buller and Drevlak, Phys. Plasmas, 2022, doi:10.1063/5.0098166,
use for the bootstrap current of quasisymmetric stellarators),
and in the collisionality $q = 1/|\iota|$, $R$ toroidally averaged and
$\epsilon = (B_{\max} - B_{\min})/(B_{\max} + B_{\min})$ (`FluxSurfaces.field_epsilon`).
This is an approximation: $L_{31}(f_t)$ is the axisymmetric coefficient. In a
stellarator the collisionless response of the trapped electrons, like the
bootstrap current, carries a further geometric factor that depends on the
variation of $|B|$ on the surface, not only on $f_t$ (Shaing and Callen,
Phys. Fluids 26, 3315, 1983); it is not included. The same shielding with
$G = L_{31}$ is used for W7-X by BEAMS3D (Lazerson et al., Nucl. Fusion 61,
2021, doi:10.1088/1741-4326/ac0771).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cunumpy as xp
import numpy as np
import xarray as xr
from maybempi import MPI
from methodcard import ConvergenceProblem, Rule, method
from plasma_params.units import to_unit
from plasmacoll.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from scipy import constants

from freeofcharge._output import output_dataset
from freeofcharge.deposition import allreduce
from freeofcharge.equilibrium import rho_coordinate
from freeofcharge.trapping import pitch_modes

if TYPE_CHECKING:
    from freeofcharge.deposition import Deposition
    from freeofcharge.equilibrium import FluxSurfaces
    from freeofcharge.profiles import Plasma

__all__ = [
    "SlowingDown",
    "collision_coefficients",
    "coulomb_logarithm",
    "coulomb_logarithms",
    "critical_velocity",
    "electron_collisionality",
    "ion_heating_fraction",
    "no_trapped_electron_correction",
    "l31_coefficient",
    "pitch_angle_exponent",
    "pitch_at_speed",
    "sauter_trapped_electron_correction",
    "slowing_down_integrals",
    "slowing_down_moments",
    "slowing_down_time",
    "slow_down",
    "start_cordey_fit",
    "start_cordey_trapped_electron_correction",
    "TRAPPED_ELECTRON_CORRECTIONS",
]

_E = ELEMENTARY_CHARGE
_ME = ELECTRON_MASS
_EPS0 = constants.epsilon_0
_HBAR = constants.hbar

#: Gauss-Legendre nodes and weights on [0, 1], for the speed integrals.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)
_NODES = 0.5 * (_NODES + 1.0)
_WEIGHTS = 0.5 * _WEIGHTS


def _coulomb_logarithm_rules() -> dict:
    """The SymPy rule of `coulomb_logarithm` (for the tests)."""
    import sympy

    ne, te = sympy.symbols("ne te", positive=True)
    rule = 24 - sympy.log(sympy.sqrt(ne * sympy.Float("1e-6")) / te)
    return {
        "electrons": Rule(rule, ranges={"ne": (1.0e18, 1.0e21), "te": (10.0, 1.0e4)})
    }


@method(
    equations={
        "electrons": r"\ln\Lambda_e = 24 - \ln\frac{\sqrt{n_e\,[\mathrm{cm^{-3}}]}}{T_e\,[\mathrm{eV}]}",
    },
    assumptions=(r"$T_e > 10$ eV",),
    references=(
        "[NRL Plasma Formulary](https://www.nrl.navy.mil/ppd/content/nrl-plasma-formulary)",
    ),
    symbolic=_coulomb_logarithm_rules,
)
def coulomb_logarithm(ne, te):
    r"""Return the electron Coulomb logarithm (NRL formulary, $T_e > 10$ eV).

    Args:
        ne: Electron density [$\mathrm{m^{-3}}$].
        te: Electron temperature [eV].
    """
    ne_cm3 = xp.asarray(ne, dtype=float) * 1.0e-6
    return 24.0 - xp.log(xp.sqrt(ne_cm3) / xp.asarray(te, dtype=float))


@method(
    equations={
        "logarithm": r"\ln\Lambda_b = \ln\frac{\lambda_D}{\max(b_\mathrm{cl}, b_\mathrm{qm})}, \quad b_\mathrm{cl} = \frac{|Z_b Z| e^2}{4\pi\varepsilon_0 m_r \bar u^2}, \quad b_\mathrm{qm} = \frac{\hbar}{2 m_r \bar u}, \quad \bar u^2 = v^2 + \frac{2T}{m}",
        "debye": r"\lambda_D^{-2} = \frac{e^2}{\varepsilon_0}\left(\frac{n_e}{T_e} + \sum_j \frac{n_j Z_j^2}{T_i}\right)",
    },
    assumptions=(
        r"$m_r$ the reduced mass; $T$, $m$ those of the target",
        r"the ion logarithms grow with the fast ion's speed; the electron one is about NRL's",
    ),
    references=(
        "[Hirvijoki et al., Comput. Phys. Commun. 185, 1310 (2014)](https://www.sciencedirect.com/science/article/abs/pii/S0010465514000277); ASCOT5 `mccc_coefs_clog`",
    ),
)
def coulomb_logarithms(
    speed, mass, charge_number, ne, te, ion_densities, ion_masses, ion_charges, ti
):
    r"""Return the Coulomb logarithms of a fast ion on the electrons and each ion.

    $$
    \ln\Lambda_{b} = \ln\frac{\lambda_D}{\max(b_\mathrm{cl}, b_\mathrm{qm})},
    \quad b_\mathrm{cl} = \frac{|Z_b Z| e^2}{4\pi\varepsilon_0 m_r \bar u^2},
    \quad b_\mathrm{qm} = \frac{\hbar}{2 m_r \bar u},
    \quad \bar u^2 = v^2 + \frac{2T}{m},
    $$

    with the Debye length of electrons and ions together and the reduced mass
    $m_r$ (Hirvijoki et al., Comput. Phys. Commun. 185, 1310, 2014; ASCOT5's
    ``mccc_coefs_clog``). For the electrons $\bar u$ is their thermal speed and
    the logarithm is about the NRL one; for the ions it grows with $v$.

    Args:
        speed: Speed of the fast ion [m/s].
        mass: Its mass [kg].
        charge_number: Its charge number.
        ne: Electron density [$\mathrm{m^{-3}}$].
        te: Electron temperature [eV].
        ion_densities: Density of each ion species [$\mathrm{m^{-3}}$].
        ion_masses: Their masses [kg].
        ion_charges: Their charge numbers.
        ti: Ion temperature [eV].

    Returns:
        $(\ln\Lambda_e, [\ln\Lambda_j, \dots])$ broadcast over the arguments.
    """
    te_j = xp.asarray(te, dtype=float) * _E
    ti_j = xp.asarray(ti, dtype=float) * _E
    ne = xp.asarray(ne, dtype=float)
    v2 = xp.asarray(speed, dtype=float) ** 2
    inverse_square = ne / te_j + sum(
        xp.asarray(n, dtype=float) * z**2 / ti_j
        for n, z in zip(ion_densities, ion_charges, strict=True)
    )
    debye = xp.sqrt(_EPS0 / (_E**2 * inverse_square))

    def log(target_mass, target_charge, temperature):
        u2 = v2 + 2.0 * temperature / target_mass
        reduced = mass * target_mass / (mass + target_mass)
        classical = (
            abs(charge_number * target_charge)
            * _E**2
            / (4.0 * np.pi * _EPS0 * reduced * u2)
        )
        quantum = _HBAR / (2.0 * reduced * xp.sqrt(u2))
        return xp.log(debye / xp.maximum(classical, quantum))

    electrons = log(_ME, 1, te_j)
    ions = [log(m, z, ti_j) for m, z in zip(ion_masses, ion_charges, strict=True)]
    return electrons, ions


def _slowing_down_time_rules() -> dict:
    """The SymPy rule of `slowing_down_time` (for the tests)."""
    import sympy

    m, z, ne, te, ln = sympy.symbols(
        "mass charge_number ne te ln_lambda", positive=True
    )
    e, me, eps0 = (sympy.Float(c) for c in (_E, _ME, _EPS0))
    rule = (
        3
        * (2 * sympy.pi) ** sympy.Rational(3, 2)
        * eps0**2
        * m
        * (te * e) ** sympy.Rational(3, 2)
    ) / (ne * z**2 * e**4 * sympy.sqrt(me) * ln)
    ranges = {
        "mass": (1.6e-27, 5.1e-27),
        "charge_number": (1.0, 2.0),
        "ne": (1.0e19, 1.0e20),
        "te": (1.0e2, 1.0e4),
        "ln_lambda": (10.0, 20.0),
    }
    return {"spitzer": Rule(rule, ranges=ranges, rtol=1e-9)}


@method(
    equations={
        "spitzer": r"\tau_s = \frac{3 (2\pi)^{3/2} \varepsilon_0^2 m_b T_e^{3/2}}{n_e Z_b^2 e^4 m_e^{1/2} \ln\Lambda_e}",
    },
    assumptions=(r"$v_{Ti} \ll v \ll v_{Te}$",),
    references=(
        "[Stix, Plasma Phys. 14, 367 (1972)](https://doi.org/10.1088/0032-1028/14/4/002)",
    ),
    symbolic=_slowing_down_time_rules,
)
def slowing_down_time(mass, charge_number, ne, te, ln_lambda=None):
    r"""Return the Spitzer slowing-down time on the electrons [s].

    Args:
        mass: Fast-ion mass [kg].
        charge_number: Fast-ion charge number.
        ne: Electron density [$\mathrm{m^{-3}}$].
        te: Electron temperature [eV].
        ln_lambda: Coulomb logarithm; from `coulomb_logarithm` if None.
    """
    if ln_lambda is None:
        ln_lambda = coulomb_logarithm(ne, te)
    te_joule = xp.asarray(te, dtype=float) * _E
    return (
        3.0
        * (2.0 * xp.pi) ** 1.5
        * _EPS0**2
        * mass
        * te_joule**1.5
        / (xp.asarray(ne) * charge_number**2 * _E**4 * xp.sqrt(_ME) * ln_lambda)
    )


def _z_over_mass(ne, ion_densities, ion_masses, ion_charges):
    r"""Return $\sum_j n_j Z_j^2 / (n_e m_j)$ [1/kg]."""
    return sum(
        xp.asarray(n) * z**2 / m
        for n, m, z in zip(ion_densities, ion_masses, ion_charges, strict=True)
    ) / xp.asarray(ne)


@method(
    equations={
        "critical": r"v_c^3 = \frac{3\sqrt{\pi}}{4}\, m_e v_{Te}^3 \sum_j \frac{n_j Z_j^2}{n_e m_j}, \qquad v_{Te} = \sqrt{2 T_e / m_e}",
    },
    assumptions=(
        r"equal Coulomb logarithms (in general each term has the factor $\ln\Lambda_j / \ln\Lambda_e$)",
    ),
    references=(
        "[Stix, Plasma Phys. 14, 367 (1972)](https://doi.org/10.1088/0032-1028/14/4/002)",
    ),
)
def critical_velocity(ne, te, ion_densities, ion_masses, ion_charges):
    r"""Return the critical velocity $v_c$ [m/s] for equal Coulomb logarithms.

    Args:
        ne: Electron density [$\mathrm{m^{-3}}$].
        te: Electron temperature [eV].
        ion_densities: Density of each thermal ion species [$\mathrm{m^{-3}}$].
        ion_masses: Their masses [kg].
        ion_charges: Their charge numbers.
    """
    v_te = xp.sqrt(2.0 * xp.asarray(te, dtype=float) * _E / _ME)
    z_over_m = _z_over_mass(ne, ion_densities, ion_masses, ion_charges)
    return (0.75 * xp.sqrt(xp.pi) * _ME * v_te**3 * z_over_m) ** (1.0 / 3.0)


@method(
    equations={
        "beta": r"\beta = \frac{Z_\mathrm{eff}}{[Z]}, \qquad [Z] = \sum_j \frac{n_j Z_j^2 m_b}{n_e m_j}",
    },
    assumptions=(
        r"equal Coulomb logarithms; $\beta = 1$ for a beam in a plasma of its own isotope",
    ),
)
def pitch_angle_exponent(mass, ne, ion_densities, ion_masses, ion_charges):
    r"""Return $\beta = Z_\mathrm{eff} / [Z]$, the pitch-angle scattering of the ions.

    $[Z] = \sum_j n_j Z_j^2 m_b / (n_e m_j)$, so $\beta = 1$ for a beam in a
    plasma of its own isotope (equal Coulomb logarithms).
    """
    zeff_ne = sum(
        xp.asarray(n) * z**2 for n, z in zip(ion_densities, ion_charges, strict=True)
    )
    z_bracket = mass * _z_over_mass(ne, ion_densities, ion_masses, ion_charges)
    return zeff_ne / xp.asarray(ne) / z_bracket


def _log_integral(w):
    r"""Return $\int_0^w \frac{2u}{1 + u^3}\,du$."""
    w = xp.asarray(w, dtype=float)
    sqrt3 = xp.sqrt(3.0)
    antiderivative = (
        -2.0 / 3.0 * xp.log1p(w)
        + xp.log(w * w - w + 1.0) / 3.0
        + 2.0 / sqrt3 * xp.arctan((2.0 * w - 1.0) / sqrt3)
    )
    return antiderivative + 2.0 / sqrt3 * xp.pi / 6.0


@method(
    equations={
        "fraction": r"G_i(x) = \frac{1}{x}\int_0^x \frac{dy}{1 + y^{3/2}}, \qquad x = \frac{E_0}{E_c}",
        "closed_form": r"\int_0^w \frac{2u\,du}{1 + u^3} = -\frac{2}{3}\ln(1 + w) + \frac{1}{3}\ln(w^2 - w + 1) + \frac{2}{\sqrt 3}\arctan\frac{2w - 1}{\sqrt 3} + \frac{\pi}{3\sqrt 3}, \qquad u = \sqrt y",
    },
    assumptions=(r"constant Coulomb logarithms",),
)
def ion_heating_fraction(energy_ratio):
    r"""Return the share of a fast ion's energy that goes to the ions.

    $\frac{1}{x}\int_0^x \frac{dy}{1 + y^{3/2}}$ with $x = E_0 / E_c$.
    """
    x = xp.asarray(energy_ratio, dtype=float)
    return _log_integral(xp.sqrt(x)) / x


def _pitch_at_speed_rules() -> dict:
    """The SymPy rule of `pitch_at_speed` (for the tests)."""
    import sympy

    u, u0, xi0, beta = sympy.symbols(
        "speed_ratio birth_speed_ratio birth_pitch beta", positive=True
    )
    rule = xi0 * (u**3 * (u0**3 + 1) / (u0**3 * (u**3 + 1))) ** (beta / 3)
    return {"mean_pitch": rule}


@method(
    equations={
        "mean_pitch": r"\langle\xi\rangle(v) = \xi_0 \left[\frac{v^3 (v_0^3 + v_c^3)}{v_0^3 (v^3 + v_c^3)}\right]^{\beta/3}",
        "from": r"\frac{d\ln\langle\xi\rangle}{d\ln v} = \frac{\beta v_c^3}{v^3 + v_c^3}, \qquad \nu_D = \frac{\beta v_c^3}{\tau_s v^3}",
        "legendre": r"\text{the } l\text{-th Legendre term decays with } \frac{l(l+1)\beta}{6}",
    },
    assumptions=(
        r"constant Coulomb logarithms",
        r"uniform field (no trapping): the `orbit_average=False` path",
    ),
    references=(
        "[Gaffey, J. Plasma Phys. 16, 149 (1976)](https://doi.org/10.1017/S0022377800020134)",
        "Helander and Sigmar, Collisional Transport in Magnetized Plasmas (2002), ch. 11",
    ),
    symbolic=_pitch_at_speed_rules,
)
def pitch_at_speed(speed_ratio, birth_speed_ratio, birth_pitch, beta):
    """Return the mean pitch at $v / v_c$ of ions born at $v_0 / v_c$."""
    u3 = xp.asarray(speed_ratio, dtype=float) ** 3
    u03 = xp.asarray(birth_speed_ratio, dtype=float) ** 3
    return birth_pitch * (u3 * (u03 + 1.0) / (u03 * (u3 + 1.0))) ** (beta / 3.0)


@method(
    equations={
        "time": r"t = \frac{\tau_s}{3}\ln(1 + x^3), \qquad x = \frac{v_0}{v_c}",
        "kinetic": r"\int v^2 dt = \tau_s v_c^2 \left[\frac{x^2}{2} - \int_0^x \frac{u\,du}{1 + u^3}\right]",
        "trajectory": r"dt = \frac{\tau_s v^2\, dv}{v^3 + v_c^3}",
    },
    assumptions=(
        r"constant $v_c$, $\tau_s$ and $\beta$; the parallel integral by 64-point Gauss-Legendre in $v/v_c$",
    ),
    references=(
        "[Stix, Plasma Phys. 14, 367 (1972)](https://doi.org/10.1088/0032-1028/14/4/002)",
    ),
)
def slowing_down_integrals(birth_speed, birth_pitch, v_c, tau_s, beta):
    r"""Return the time integrals of one fast ion from birth to rest, closed forms.

    Over the slowing-down trajectory $dt = \tau_s v^2\,dv / (v^3 + v_c^3)$,
    with constant $v_c$, $\tau_s$ and $\beta$.

    Returns:
        ``(time, kinetic, parallel)``: the time to slow down to rest [s], the
        time integral of $v^2$ [$\mathrm{m^2/s}$] ($m/2$ times it is the energy
        content per unit birth rate) and of the parallel velocity
        $v \langle\xi\rangle(v)$ [m].
    """
    v0 = xp.asarray(birth_speed, dtype=float)
    vc = xp.asarray(v_c, dtype=float)
    x = v0 / vc
    time = tau_s / 3.0 * xp.log1p(x**3)
    # int_0^x u^4 / (1 + u^3) du = x^2 / 2 - int_0^x u / (1 + u^3) du
    kinetic = tau_s * vc**2 * (0.5 * x**2 - 0.5 * _log_integral(x))
    u = x[..., None] * xp.asarray(_NODES)
    pitch = pitch_at_speed(
        u, x[..., None], xp.asarray(birth_pitch)[..., None], xp.asarray(beta)[..., None]
    )
    parallel = (
        tau_s
        * vc
        * x
        * xp.sum(xp.asarray(_WEIGHTS) * u**3 * pitch / (u**3 + 1.0), axis=-1)
    )
    return time, kinetic, parallel


@method(
    equations={
        "drag": r"\frac{dv}{dt} = -a_e v - \frac{a_i}{v^2}, \qquad a_e = \frac{1}{\tau_s}, \qquad a_i = \sum_j \frac{m_b}{m_j}\,\Gamma_j",
        "gamma": r"\Gamma_j = \frac{n_j Z_j^2 Z_b^2 e^4 \ln\Lambda_j}{4\pi \varepsilon_0^2 m_b^2}, \qquad \nu_D = \frac{\sum_j \Gamma_j}{v^3}",
    },
    assumptions=(
        r"each species with its own Coulomb logarithm; with one logarithm $a_i \tau_s = v_c^3$",
    ),
    references=(
        "[Stix, Plasma Phys. 14, 367 (1972)](https://doi.org/10.1088/0032-1028/14/4/002)",
        "Helander and Sigmar, Collisional Transport in Magnetized Plasmas (2002)",
    ),
)
def collision_coefficients(
    speed,
    mass,
    charge_number,
    ne,
    te,
    ion_densities,
    ion_masses,
    ion_charges,
    ti,
    ln_lambda=None,
):
    r"""Return the drags and the deflection of a fast ion at ``speed``.

    $dv/dt = -a_e v - a_i / v^2$ and $\nu_D = \sum_j \Gamma_j / v^3$:
    ``electron_drag`` $a_e = 1 / \tau_s$ [1/s], ``ion_drag``
    $a_i = \sum_j (m_b / m_j)\,\Gamma_j$ and ``deflection`` $\sum_j \Gamma_j$
    [$\mathrm{m^3/s^3}$], each with its own Coulomb logarithm (`coulomb_logarithms`),
    or all with ``ln_lambda`` if given. With equal logarithms $a_i \tau_s = v_c^3$.
    """
    if ln_lambda is None:
        ln_e, ln_ions = coulomb_logarithms(
            speed,
            mass,
            charge_number,
            ne,
            te,
            ion_densities,
            ion_masses,
            ion_charges,
            ti,
        )
    else:
        ln_e = xp.asarray(ln_lambda, dtype=float)
        ln_ions = [ln_e] * len(ion_masses)
    electron_drag = 1.0 / slowing_down_time(mass, charge_number, ne, te, ln_e)
    gamma = [
        xp.asarray(n)
        * (z * charge_number) ** 2
        * _E**4
        * ln_j
        / (4.0 * np.pi * _EPS0**2 * mass**2)
        for n, z, ln_j in zip(ion_densities, ion_charges, ln_ions, strict=True)
    ]
    ion_drag = sum(mass / m * g for m, g in zip(ion_masses, gamma, strict=True))
    deflection = sum(gamma)
    return electron_drag, ion_drag, deflection


def _moments_problem() -> ConvergenceProblem:
    """The slowing-down time with constant drags, against its closed form."""
    a_e, a_i, v0, v1 = 1.0, 2.0, 3.0, 0.5
    exact = np.log((a_e * v0**3 + a_i) / (a_e * v1**3 + a_i)) / (3.0 * a_e)
    span = np.log(v0 / v1)

    def error(log_step: float) -> float:
        points = round(span / log_step) + 1
        speed = np.exp(np.linspace(np.log(v0), np.log(v1), points))[None, :]
        time = slowing_down_moments(speed, a_e, a_i, 0.0, np.zeros((1, 1)))[0]
        return float(abs(time[0] - exact))

    return ConvergenceProblem(error, steps=[span / 16, span / 32, span / 64])


@method(
    equations={
        "trajectory": r"dt = \frac{dv}{a_e v + a_i / v^2}, \qquad \frac{dt}{d\ln v} = \frac{v}{a_e v + a_i/v^2}",
        "moments": r"t, \quad \int v^2\,dt, \quad \int \frac{a_i}{v}\,dt, \quad \int v\, e^{-\kappa_k \int \nu_D\,dt'}\,dt",
        "simpson": r"\int_a^b f\,dx \approx \frac{h}{3}\left(f_0 + 4 f_1 + 2 f_2 + \dots + 4 f_{G-2} + f_{G-1}\right)",
        "scattering": r"\int \nu_D\,dt \approx \frac{h}{2} \sum_k \left(\nu_{D,k} \dot t_k + \nu_{D,k+1} \dot t_{k+1}\right)",
    },
    order=4,
    assumptions=(
        r"speeds equally spaced in $\ln v$, an odd number of them",
        r"the order is that of the time; the cumulative scattering is second order",
        r"the energy to the electrons is the rest of $E_0 - E_\mathrm{end}$, so the balance is exact",
    ),
    problem=_moments_problem,
)
def slowing_down_moments(speed, electron_drag, ion_drag, deflection, rates):
    r"""Return the time integrals over slowing-down trajectories sampled in speed.

    Each row of ``speed`` runs from the birth speed down to the end speed,
    equally spaced in $\ln v$ (an odd number of points); ``electron_drag``,
    ``ion_drag`` and ``deflection`` (see `collision_coefficients`) are
    given on it. Simpson's rule in $\ln v$ integrates $dt = dv / (a_e v + a_i / v^2)$,
    the trapezoidal rule the cumulative $\int \nu_D\,dt$.

    Args:
        speed: Speeds ``(N, G)``, decreasing along each row [m/s].
        electron_drag: $a_e$ [1/s], broadcast to ``speed``.
        ion_drag: $a_i$ [$\mathrm{m^3/s^3}$], broadcast to ``speed``.
        deflection: $\nu_D v^3$ [$\mathrm{m^3/s^3}$], broadcast to ``speed``.
        rates: Decay rates $\kappa$ of the pitch modes in units of $\nu_D$,
            ``(N, M)``.

    Returns:
        ``(time, kinetic, ion_loss, parallel)``: the time to slow down [s], the
        time integral of $v^2$ [$\mathrm{m^2/s}$], the energy lost to the ions per
        unit mass [$\mathrm{m^2/s^2}$], and $\int v\, e^{-\kappa_k \int \nu_D\,dt'}\,dt$
        [m] for each rate, ``(N, M)``.
    """
    v = xp.asarray(speed, dtype=float)
    points = v.shape[1]
    if points % 2 == 0:
        raise ValueError("Simpson's rule needs an odd number of speeds")
    log_step = xp.log(v[:, 0] / v[:, -1]) / (points - 1)
    simpson = np.full(points, 2.0)
    simpson[1::2] = 4.0
    simpson[0] = simpson[-1] = 1.0
    weights = log_step[:, None] * xp.asarray(simpson / 3.0)
    # dt / d(ln v)
    dt = v / (electron_drag * v + ion_drag / v**2)
    time = xp.sum(weights * dt, axis=-1)
    kinetic = xp.sum(weights * v**2 * dt, axis=-1)
    ion_loss = xp.sum(weights * ion_drag / v * dt, axis=-1)
    # int nu_D dt from the birth speed down to each speed
    rate = deflection / v**3 * dt
    half = 0.5 * log_step[:, None] * (rate[:, 1:] + rate[:, :-1])
    exponent = xp.concatenate(
        [xp.zeros((v.shape[0], 1)), xp.cumsum(half, axis=-1)], axis=-1
    )
    rates = xp.asarray(rates, dtype=float)
    parallel = xp.stack(
        [
            xp.sum(weights * v * dt * xp.exp(-rates[:, k, None] * exponent), axis=-1)
            for k in range(rates.shape[1])
        ],
        axis=-1,
    )
    return time, kinetic, ion_loss, parallel


def _start_cordey_rules() -> dict:
    """The SymPy rule of :func:`start_cordey_fit` (for the tests)."""
    import sympy

    z, eps = sympy.symbols("zeff epsilon", positive=True)
    rule = (sympy.Rational(155, 100) + sympy.Rational(85, 100) / z) * sympy.sqrt(eps)
    rule -= (sympy.Rational(20, 100) + sympy.Rational(155, 100) / z) * eps
    return {
        "correction": Rule(rule, ranges={"zeff": (1.0, 3.0), "epsilon": (0.01, 0.4)})
    }


# ----------------------------------------------------------------------
# Trapped-electron correction of the shielding
# ----------------------------------------------------------------------


@method(
    equations={
        "correction": r"G = \left(1.55 + \frac{0.85}{Z}\right)\sqrt\epsilon - \left(0.20 + \frac{1.55}{Z}\right)\epsilon",
    },
    assumptions=(r"collisionless; circular surfaces at large aspect ratio",),
    references=(
        "[Mikkelsen and Singer, Nucl. Technol./Fusion 4, 237 (1983)](https://doi.org/10.13182/FST83-A22816)",
        "Start and Cordey, Phys. Fluids 23, 1477 (1980)",
    ),
    symbolic=lambda: _start_cordey_rules(),
)
def start_cordey_fit(zeff, epsilon):
    r"""Return $G = (1.55 + 0.85/Z)\sqrt{\epsilon} - (0.20 + 1.55/Z)\,\epsilon$.

    Mikkelsen and Singer's fit (Nucl. Technol./Fusion 4, 237, 1983) to the
    collisionless values of Start and Cordey (Phys. Fluids 23, 1477, 1980) for
    circular surfaces at large aspect ratio. Within 6% of
    `l31_coefficient` without collisions and $f_t = 1.46\sqrt{\epsilon} - 0.46\,\epsilon^{3/2}$
    up to $\epsilon = 0.3$ (Honda et al., Nucl. Fusion 52,
    023021, 2012, compare the models).
    """
    z = xp.asarray(zeff, dtype=float)
    eps = xp.asarray(epsilon, dtype=float)
    return (1.55 + 0.85 / z) * xp.sqrt(eps) - (0.20 + 1.55 / z) * eps


def _l31_rules() -> dict:
    """The SymPy rule of :func:`l31_coefficient` (for the tests)."""
    import sympy

    z, ft, nu = sympy.symbols("zeff trapped_fraction collisionality", positive=True)
    x = ft / (1 + (1 - ft / 10) * sympy.sqrt(nu) + (1 - ft) * nu / (2 * z))
    z1 = z + 1
    rule = (1 + sympy.Rational(14, 10) / z1) * x - sympy.Rational(19, 10) / z1 * x**2
    rule += sympy.Rational(3, 10) / z1 * x**3 + sympy.Rational(2, 10) / z1 * x**4
    ranges = {
        "zeff": (1.0, 3.0),
        "trapped_fraction": (0.05, 0.7),
        "collisionality": (1.0e-3, 10.0),
    }
    return {"l31": Rule(rule, ranges=ranges)}


@method(
    equations={
        "l31": r"L_{31} = \left(1 + \frac{1.4}{Z+1}\right) X - \frac{1.9}{Z+1} X^2 + \frac{0.3}{Z+1} X^3 + \frac{0.2}{Z+1} X^4",
        "x": r"X = \frac{f_t}{1 + (1 - 0.1 f_t)\sqrt{\nu_e^*} + 0.5 (1 - f_t)\, \nu_e^* / Z}",
    },
    assumptions=(r"$Z = Z_\mathrm{eff}$; no collisions when `collisionality` is None",),
    references=(
        "[Sauter, Angioni and Lin-Liu, Phys. Plasmas 6, 2834 (1999)](https://doi.org/10.1063/1.873240), eqs. 14 and 18",
    ),
    symbolic=lambda: _l31_rules(),
)
def l31_coefficient(zeff, trapped_fraction, collisionality=None):
    r"""Return Sauter's bootstrap coefficient $L_{31}$, equal to $G$.

    $L_{31} = (1 + 1.4/(Z+1))\,X - 1.9/(Z+1)\,X^2 + 0.3/(Z+1)\,X^3 + 0.2/(Z+1)\,X^4$
    with $X = f_t / [1 + (1 - 0.1 f_t)\sqrt{\nu_e^*} + 0.5\,(1 - f_t)\,\nu_e^* / Z]$
    (Sauter, Angioni and Lin-Liu, Phys. Plasmas 6, 2834, 1999, eqs. 14).
    The trapped-electron correction of the beam-driven current is $G = L_{31}$
    (Lin-Liu and Hinton, Phys. Plasmas 4, 4179, 1997; Honda et al., Nucl.
    Fusion 52, 023021, 2012); collisions reduce it. No collisions if
    ``collisionality`` is None.
    """
    z = xp.asarray(zeff, dtype=float)
    ft = xp.asarray(trapped_fraction, dtype=float)
    nu = xp.asarray(0.0 if collisionality is None else collisionality, dtype=float)
    x = ft / (1.0 + (1.0 - 0.1 * ft) * xp.sqrt(nu) + 0.5 * (1.0 - ft) * nu / z)
    z1 = z + 1.0
    return (1.0 + 1.4 / z1) * x - 1.9 / z1 * x**2 + 0.3 / z1 * x**3 + 0.2 / z1 * x**4


def _collisionality_rules() -> dict:
    """The SymPy rule of :func:`electron_collisionality` (for the tests)."""
    import sympy

    ne, te, z, q, r, eps = sympy.symbols(
        "ne te zeff safety_factor major_radius epsilon", positive=True
    )
    ln_e = sympy.Float("31.3") - sympy.log(sympy.sqrt(ne) / te)
    rule = (
        sympy.Float("6.921e-18")
        * q
        * r
        * ne
        * z
        * ln_e
        / (te**2 * eps ** sympy.Rational(3, 2))
    )
    ranges = {
        "ne": (1.0e19, 1.0e20),
        "te": (1.0e2, 1.0e4),
        "zeff": (1.0, 3.0),
        "safety_factor": (1.0, 5.0),
        "major_radius": (1.0, 6.0),
        "epsilon": (0.05, 0.4),
    }
    return {"collisionality": Rule(rule, ranges=ranges, rtol=1e-9)}


@method(
    equations={
        "collisionality": r"\nu_e^* = 6.921\times10^{-18}\, \frac{q R n_e Z \ln\Lambda_e}{T_e^2 \epsilon^{3/2}}, \qquad \ln\Lambda_e = 31.3 - \ln\frac{\sqrt{n_e}}{T_e}",
    },
    assumptions=(r"SI units, $T_e$ in eV",),
    references=(
        "[Sauter, Angioni and Lin-Liu, Phys. Plasmas 6, 2834 (1999)](https://doi.org/10.1063/1.873240), eqs. 14 and 18",
    ),
    symbolic=lambda: _collisionality_rules(),
)
def electron_collisionality(ne, te, zeff, safety_factor, major_radius, epsilon):
    r"""Return Sauter's electron collisionality $\nu_e^*$.

    $\nu_e^* = 6.921 \cdot 10^{-18}\, q R n_e Z \ln\Lambda_e / (T_e^2 \epsilon^{3/2})$
    with $\ln\Lambda_e = 31.3 - \ln(\sqrt{n_e} / T_e)$ (Sauter et al. 1999,
    eqs. 18); SI units and $T_e$ in eV.
    """
    ne = xp.asarray(ne, dtype=float)
    te = xp.asarray(te, dtype=float)
    ln_e = 31.3 - xp.log(xp.sqrt(ne) / te)
    return (
        6.921e-18
        * xp.asarray(safety_factor)
        * xp.asarray(major_radius)
        * ne
        * xp.asarray(zeff)
        * ln_e
        / (te**2 * xp.asarray(epsilon) ** 1.5)
    )


@method(
    equations={
        "correction": r"G = L_{31}(Z_\mathrm{eff}, f_t, \nu_e^*), \qquad q = 1 / |\iota|",
    },
    assumptions=(
        r"$f_t$, $q$, $R$, $\epsilon$ of the shell's centre surface",
        r"on 3D shells: $f_t$ the effective trapped fraction of the 3D surface, $R$ averaged over the toroidal angle and $\epsilon = (B_{\max} - B_{\min})/(B_{\max} + B_{\min})$ in $\nu_e^*$; the axisymmetric $L_{31}(f_t)$ without the stellarator geometric factor of the trapped-electron response",
    ),
    references=(
        "[Lin-Liu and Hinton, Phys. Plasmas 4, 4179 (1997)](https://doi.org/10.1063/1.872543)",
        "[Honda et al., Nucl. Fusion 52, 023021 (2012)](https://doi.org/10.1088/0029-5515/52/2/023021)",
        "[Sauter, Angioni and Lin-Liu, Phys. Plasmas 6, 2834 (1999)](https://doi.org/10.1063/1.873240), eqs. 14 and 18",
        "[Shaing and Callen, Phys. Fluids 26, 3315 (1983)](https://doi.org/10.1063/1.864108), the stellarator geometric factor left out",
        "[Lazerson et al., Nucl. Fusion 61 (2021)](https://doi.org/10.1088/1741-4326/ac0771), the same correction for W7-X in BEAMS3D",
        r"[Landreman, Buller and Drevlak, Phys. Plasmas (2022)](https://doi.org/10.1063/5.0098166), $f_t$ and $\epsilon$ from $|B|$ on stellarator surfaces",
    ),
    components=(l31_coefficient, electron_collisionality),
)
def sauter_trapped_electron_correction(surfaces: FluxSurfaces, plasma: Plasma):
    r"""Return $G$ of each shell: `l31_coefficient` with collisions.

    The trapped fraction, safety factor and major radius of the surfaces, the
    plasma at the shell centres. On the shells of a 3D equilibrium the trapped
    fraction is the effective one of the 3D surface (`FluxSurfaces.trapped_fraction`),
    $q = 1 / |\iota|$ (the sign of $\iota$ is a convention) and the collisionality
    takes $\epsilon = (B_{\max} - B_{\min})/(B_{\max} + B_{\min})$
    (`FluxSurfaces.field_epsilon`, as Landreman, Buller and Drevlak, 2022) instead of
    the geometric inverse aspect ratio, which vanishes on the axis while the
    mirror field still traps electrons there; $L_{31}(f_t)$ is then an
    approximation, see the module docstring.
    """
    if surfaces.safety_factor is None or surfaces.major_radius is None:
        raise ValueError("these surfaces have no safety factor or major radius")
    rho = surfaces.rho
    zeff = xp.to_numpy(plasma.zeff(rho))
    ne = xp.to_numpy(plasma.electron_density(rho))
    te = xp.to_numpy(plasma.electron_temperature(rho))
    nu = electron_collisionality(
        ne,
        te,
        zeff,
        np.abs(surfaces.safety_factor),
        surfaces.major_radius,
        surfaces.inverse_aspect_ratio
        if surfaces.axisymmetric
        else surfaces.field_epsilon,
    )
    return np.asarray(xp.to_numpy(l31_coefficient(zeff, surfaces.trapped_fraction, nu)))


def start_cordey_trapped_electron_correction(surfaces: FluxSurfaces, plasma: Plasma):
    """Return $G$ of each shell from `start_cordey_fit` (no collisions).

    The fit depends on the inverse aspect ratio of circular tokamak surfaces only;
    on 3D shells it warns and `sauter_trapped_electron_correction` (the effective
    trapped fraction of the 3D surface) is the better choice.
    """
    if not surfaces.axisymmetric:
        warnings.warn(
            "3D surfaces: the Start-Cordey fit uses the inverse aspect ratio of "
            "circular tokamak surfaces; trapped_electron_correction='sauter' uses "
            "the effective trapped fraction of the 3D surfaces",
            stacklevel=2,
        )
    zeff = xp.to_numpy(plasma.zeff(surfaces.rho))
    return np.asarray(
        xp.to_numpy(start_cordey_fit(zeff, surfaces.inverse_aspect_ratio))
    )


def no_trapped_electron_correction(surfaces: FluxSurfaces, plasma: Plasma):
    r"""Return $G = 0$ for each shell: the shielding of a uniform field, $j = j_f (1 - Z_b / Z_\mathrm{eff})$."""
    return np.zeros(len(surfaces.rho_edges) - 1)


#: The signature of a trapped-electron correction: ``G`` per shell.
TrappedElectronCorrection = Callable[["FluxSurfaces", "Plasma"], np.ndarray]

#: The corrections `slow_down` takes by name.
TRAPPED_ELECTRON_CORRECTIONS: dict[str, TrappedElectronCorrection] = {
    "sauter": sauter_trapped_electron_correction,
    "start_cordey": start_cordey_trapped_electron_correction,
    "none": no_trapped_electron_correction,
}


@dataclass(frozen=True)
class SlowingDown:
    """Steady-state fast ions per shell, summed over all ranks."""

    rho_edges: np.ndarray
    electron_heating: np.ndarray
    ion_heating: np.ndarray
    fast_ion_density: np.ndarray
    fast_ion_pressure: np.ndarray
    fast_ion_current_density: np.ndarray
    current_density: np.ndarray
    driven_current: float
    stored_energy: float
    thermalised_power: float = 0.0
    trapped_births: float = 0.0
    radial_coordinate: str = "poloidal"
    birth_power: float = 0.0
    """Power to the electrons in each shell [W]."""
    """Power to the ions in each shell, while the ions are fast [W]."""
    r"""[$\mathrm{m^{-3}}$]."""
    """Isotropic estimate, two thirds of the energy density [Pa]."""
    r"""Parallel current density of the fast ions [$\mathrm{A/m^2}$] (positive
    along $\mathbf{B}$)."""
    r"""Net beam-driven parallel current density, with the electron shielding
    [$\mathrm{A/m^2}$]."""
    """Sum of the current density times the shell areas [A]."""
    """Fast-ion energy content [J]."""
    """Energy rate the ions still have when they join the thermal ions [W]."""
    """Share of the births on trapped orbits (zero orbit width)."""
    r"""The flux $\rho$ is the root of, the surfaces' (`freeofcharge.rho_coordinate`)."""
    """Energy rate of the births [W], all ranks: what the heating and the
    thermalised power share out."""

    @property
    def power_balance(self) -> float:
        r"""Return $(P_e + P_i + P_\mathrm{th}) / P_\mathrm{birth} - 1$: zero but for roundoff."""
        heating = float(np.sum(self.electron_heating) + np.sum(self.ion_heating))
        return (heating + self.thermalised_power) / self.birth_power - 1.0

    def to_dataset(self, surfaces: FluxSurfaces | None = None) -> xr.Dataset:
        """Return the profiles on the shell centres, with the heating density if ``surfaces``."""
        rho = 0.5 * (self.rho_edges[1:] + self.rho_edges[:-1])
        heating = np.stack([self.electron_heating, self.ion_heating])
        densities = {}
        if surfaces is not None:
            densities["heating_density"] = (
                ("species", "rho"),
                heating / surfaces.volume,
                {"long_name": "heating", "units": "W/m^3"},
            )
        if surfaces is not None:
            densities["volume"] = (
                "rho",
                surfaces.volume,
                {"long_name": "shell volume", "units": "m^3"},
            )
        dataset = xr.Dataset(
            {
                "heating": (
                    ("species", "rho"),
                    heating,
                    {"long_name": "heating", "units": "W"},
                ),
                **densities,
                "fast_ion_density": (
                    "rho",
                    self.fast_ion_density,
                    {"long_name": "fast-ion density", "units": "1/m^3"},
                ),
                "fast_ion_pressure": (
                    "rho",
                    self.fast_ion_pressure,
                    {"long_name": "fast-ion pressure", "units": "Pa"},
                ),
                "fast_ion_current_density": (
                    "rho",
                    self.fast_ion_current_density,
                    {"long_name": "fast-ion current density", "units": "A/m^2"},
                ),
                "current_density": (
                    "rho",
                    self.current_density,
                    {"long_name": "driven current density", "units": "A/m^2"},
                ),
            },
            coords={
                "rho": ("rho", rho, rho_coordinate(self.radial_coordinate)),
                "species": ["electrons", "ions"],
            },
            attrs={
                "radial_coordinate": self.radial_coordinate,
                "driven_current": self.driven_current,
                "stored_energy": self.stored_energy,
                "thermalised_power": self.thermalised_power,
                "trapped_births": self.trapped_births,
                "birth_power": self.birth_power,
                "mass": [ELECTRON_MASS, 0.0],
                "charge": [-ELEMENTARY_CHARGE, 0.0],
            },
        )
        return output_dataset(dataset)


@method(
    equations={
        "drag": r"\frac{dv}{dt} = -\frac{v^3 + v_c^3}{\tau_s v^2}",
        "scattering": r"\frac{d\langle\xi\rangle}{dt} = -\nu_D \langle\xi\rangle",
        "moments": r"\begin{aligned} n_f &= \frac{\sum_b w_b t_b}{V}, \qquad p_f = \frac{2}{3}\frac{\sum_b w_b \tfrac{m_b}{2}\int v^2 dt}{V}, \\ j_f &= \frac{e \sum_b w_b \int v\langle\xi\rangle dt}{V} \end{aligned}",
        "end_energy": r"E_\mathrm{end} = \min\!\left(\max(f_\mathrm{th}\, T_i,\ E_\mathrm{min}),\ E_0\right), \qquad f_\mathrm{th} = \texttt{thermal\_factor}, \quad E_\mathrm{min} = \texttt{minimum\_energy}",
        "speed_grid": r"v_i = v_0\, r^{i/(G-1)}, \qquad r = \max\!\left(\sqrt{E_\mathrm{end}/E_0},\ 10^{-4}\right)",
        "current": r"j = j_f \left(1 - \frac{Z_b}{Z_\mathrm{eff}}(1 - G)\right), \qquad I = \sum_k j_k A_k",
        "balance": r"\sum_k \left(P_{e,k} + P_{i,k}\right) + P_\mathrm{th} = \sum_b w_b E_b",
    },
    assumptions=(
        r"$v_{Ti} \ll v \ll v_{Te}$ (not checked)",
        r"zero orbit width: slowing down on the birth surface; no losses, no charge exchange, no energy diffusion",
        r"$Z_b = 1$; $p_f$ an isotropic estimate; births with $\rho > 1$ take the plasma at $\rho = 1$",
        r"on 3D shells: the local pitch only (no orbit average), and no trapped-electron correction unless one is given; ``\"sauter\"`` there takes $L_{31}$ with the effective trapped fraction of the 3D surface",
    ),
    references=(
        "[Stix, Plasma Phys. 14, 367 (1972)](https://doi.org/10.1088/0032-1028/14/4/002)",
        "[Gaffey, J. Plasma Phys. 16, 149 (1976)](https://doi.org/10.1017/S0022377800020134)",
        "Helander and Sigmar, Collisional Transport in Magnetized Plasmas (2002), ch. 11",
    ),
    components=(
        slowing_down_time,
        critical_velocity,
        collision_coefficients,
        slowing_down_moments,
        pitch_modes,
    ),
)
def slow_down(
    deposition: Deposition,
    plasma: Plasma,
    surfaces: FluxSurfaces,
    *,
    ln_lambda=None,
    orbit_average: bool = True,
    thermal_factor: float = 0.0,
    minimum_energy: float = 0.0,
    trapped_electron_correction: TrappedElectronCorrection | str | None = None,
    modes: int = 8,
    speed_points: int = 201,
    comm: MPI.Comm | None = None,
) -> SlowingDown:
    r"""Return the steady state of the births of ``deposition``, shell by shell.

    Every birth slows down on its own shell with the local electron and ion
    drags and pitch-angle scattering; ``surfaces`` must have the shells of the
    deposition.

    Args:
        deposition: Births (this rank's) and their shells.
        plasma: Profiles.
        surfaces: Volumes, areas and fields of the shells.
        ln_lambda: One Coulomb logarithm for all species (a number or one
            per birth); each its own (`coulomb_logarithms`) if None.
        orbit_average: Carry the current of the orbits, trapped ions none and
            scattering averaged over the orbit (`freeofcharge.trapping`,
            axisymmetric surfaces only: a ValueError in 3D); if False, the
            local pitch with Gaffey's decay, as if the field were uniform.
        thermal_factor: The ions are thermal below ``thermal_factor`` $\times\, T_i$ ...
        minimum_energy: ... or below this energy [eV], whichever is higher; a
            quantity such as ``"1 keV"``.
        trapped_electron_correction: $G$ per shell, a function of the surfaces
            and the plasma or one of the names of `TRAPPED_ELECTRON_CORRECTIONS`:
            ``"sauter"`` (`sauter_trapped_electron_correction`), ``"start_cordey"``
            or ``"none"`` ($G = 0$). If None, ``"sauter"`` on axisymmetric
            surfaces, and in 3D none: the driven current is NaN, with a
            warning. In 3D, ``"sauter"`` takes $L_{31}$ with the effective trapped
            fraction of the 3D surfaces, an approximation (module docstring).
        modes: Pitch modes of the orbit average.
        speed_points: Points of the speed integrals (equal steps in $\ln v$),
            odd.
        comm: Communicator over which the births are split; serial if None.
    """
    minimum_energy = to_unit(minimum_energy, "eV", "minimum_energy")
    if isinstance(trapped_electron_correction, str):
        if trapped_electron_correction not in TRAPPED_ELECTRON_CORRECTIONS:
            raise ValueError(
                f"unknown trapped_electron_correction {trapped_electron_correction!r}; "
                f"one of {sorted(TRAPPED_ELECTRON_CORRECTIONS)} or a function"
            )
        trapped_electron_correction = TRAPPED_ELECTRON_CORRECTIONS[
            trapped_electron_correction
        ]
    if orbit_average and not surfaces.axisymmetric:
        raise ValueError(
            "the orbit average uses the bounce averages of axisymmetric surfaces "
            "(freeofcharge.trapping); on 3D surfaces pass orbit_average=False for the "
            "local pitch"
        )
    if not np.array_equal(surfaces.rho_edges, deposition.rho_edges):
        raise ValueError("the surfaces and the deposition have different shells")
    if "unspecified" not in (
        surfaces.radial_coordinate,
        deposition.radial_coordinate,
    ) and (surfaces.radial_coordinate != deposition.radial_coordinate):
        raise ValueError(
            f"the surfaces' rho is {surfaces.radial_coordinate}, "
            f"the deposition's {deposition.radial_coordinate}"
        )
    plasma.check_radial_coordinate(surfaces.radial_coordinate)
    n_shells = len(surfaces.rho_edges) - 1
    mass = deposition.mass
    births = deposition.births
    # births within half a step outside the last closed surface see its values
    rho = xp.minimum(xp.asarray(deposition.birth_rho), 1.0)
    ne = plasma.electron_density(rho)
    te = plasma.electron_temperature(rho)
    ti = plasma.ion_temperature(rho)
    ions = plasma.ion_densities(rho)
    speed = xp.sqrt(xp.sum(births.velocities**2, axis=1))
    energy = 0.5 * mass * speed**2  # J
    end_energy = xp.minimum(
        xp.maximum(thermal_factor * ti, minimum_energy) * _E, energy
    )
    # to rest: the time below 1e-4 v_0 and the current carried there vanish
    ratio = xp.maximum(xp.sqrt(end_energy / energy), 1.0e-4)
    grid = xp.linspace(0.0, 1.0, speed_points)
    speeds = speed[:, None] * ratio[:, None] ** grid

    def column(values):
        return xp.asarray(values)[:, None]

    electron_drag, ion_drag, deflection = collision_coefficients(
        speeds,
        mass,
        1,
        column(ne),
        column(te),
        [column(n) for n in ions],
        plasma.ion_masses,
        plasma.ion_charges,
        column(ti),
        None if ln_lambda is None else xp.reshape(xp.asarray(ln_lambda), (-1, 1)),
    )
    shell = xp.clip(
        surfaces.shell_index(xp.minimum(rho, 0.999999 * surfaces.rho_edges[-1])),
        0,
        n_shells - 1,
    )
    if orbit_average:
        pitch = pitch_modes(surfaces, modes=modes)
        shell_np = xp.to_numpy(shell)
        mode_amplitudes = pitch.amplitudes(
            shell_np,
            xp.to_numpy(deposition.birth_pitch),
            xp.to_numpy(deposition.birth_field),
        )
        amplitudes = xp.asarray(mode_amplitudes)
        rates = xp.asarray(pitch.rates[shell_np])
        trapped = xp.asarray(np.all(mode_amplitudes == 0.0, axis=-1))
    else:
        amplitudes = xp.asarray(deposition.birth_pitch)[:, None]
        rates = xp.ones((speed.shape[0], 1))
        trapped = xp.zeros(speed.shape[0], dtype=bool)
    time, kinetic, ion_loss, parallel_modes = slowing_down_moments(
        speeds, electron_drag, ion_drag, deflection, rates
    )
    parallel = xp.sum(amplitudes * parallel_modes, axis=-1)
    to_ions = mass * ion_loss
    to_electrons = energy - end_energy - to_ions
    w = births.weights
    sums = xp.algorithms.segment_sum(
        xp.stack(
            [
                w * to_electrons,
                w * to_ions,
                w * time,
                w * 0.5 * mass * kinetic,
                w * parallel,
                w * end_energy,
                w * trapped,
                w,
                w * energy,
            ],
            axis=-1,
        ),
        shell,
        n_shells,
    )
    sums = xp.to_numpy(allreduce(sums, comm))
    volume = surfaces.volume
    zeff = xp.to_numpy(plasma.zeff(surfaces.rho))
    j_fast = _E * sums[:, 4] / volume
    if trapped_electron_correction is None and not surfaces.axisymmetric:
        warnings.warn(
            "3D surfaces: the trapped-electron correction of the driven current "
            "(Sauter, Start-Cordey) assumes axisymmetry, so current_density and "
            "driven_current are NaN; pass trapped_electron_correction='sauter' for "
            "L31 with the effective trapped fraction of the 3D surfaces (an "
            "approximation) or 'none' for G = 0",
            stacklevel=2,
        )
        g = np.full(n_shells, np.nan)
    else:
        correction = (
            sauter_trapped_electron_correction
            if trapped_electron_correction is None
            else trapped_electron_correction
        )
        g = np.asarray(xp.to_numpy(correction(surfaces, plasma)))
    j_net = j_fast * (1.0 - (1.0 - g) / zeff)
    total_births = float(np.sum(sums[:, 7]))
    return SlowingDown(
        rho_edges=surfaces.rho_edges,
        electron_heating=sums[:, 0],
        ion_heating=sums[:, 1],
        fast_ion_density=sums[:, 2] / volume,
        fast_ion_pressure=2.0 / 3.0 * sums[:, 3] / volume,
        fast_ion_current_density=j_fast,
        current_density=j_net,
        driven_current=float(np.sum(j_net * surfaces.area)),
        stored_energy=float(np.sum(sums[:, 3])),
        thermalised_power=float(np.sum(sums[:, 5])),
        trapped_births=float(np.sum(sums[:, 6])) / total_births
        if total_births > 0.0
        else 0.0,
        radial_coordinate=surfaces.radial_coordinate,
        birth_power=float(np.sum(sums[:, 8])),
    )
