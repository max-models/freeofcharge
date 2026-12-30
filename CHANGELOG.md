# Changelog

All notable changes to this project are documented in this file and maintained manually. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- CI: a pull request into `devel` runs the tests not marked `slow` on Python 3.13, those of DESC and
  Struphy if their adapters change, and only the notebooks it changes. Everything runs every night on
  `devel` and on pull requests into `main`. A failure of the nightly run opens an issue.
- takeout is renamed plasma-data (`import plasma_data`), from PyPI; it is a direct
  dependency and `plasma_data_module` is gone.
- The profile and distribution datasets follow plasma-data's output layout
  (`max-models-output-1.0`): `Conventions` and provenance, `rho` in [0, 1] and the shell
  volumes, the fast-ion distribution on `(rho, energy, pitch)` and the fixed profile units, so
  `plasma_data.validate` and `plasma_data.write` accept them; the `run` command writes with
  `plasma_data.write`.
- The equilibrium grid is mpiarray's `Grid` (moved there from simgeometry); mpiarray is a
  direct dependency.
- The chain test runs only its devel flavour on pull requests into `devel`; the PyPI flavour
  runs on pull requests into `main`, weekly, by hand and after releases.

### Added

- Full orbits (`freeofcharge.full_orbits`): `follow_full_orbits` and `trace_full_orbits` follow
  fast ions with their gyration in the field of a `GriddedEquilibrium`, without collisions, by
  Boris steps in a compiled C++ kernel; `full_orbits` puts ions on the Larmor circles of guiding
  centres. They check the guiding centres of `freeofcharge.orbits`. mpiparticles is a direct
  dependency (its Boris step). Docs example "Full orbits".
- `benchmarks/ascot5/field_scan.py` scans the toroidal field in ASCOT5, in batches with a random
  seed each, and `ascot5.orbit_width_limit` gives the fast-ion current for zero orbit width with
  its error.
- Source to plasma in one process: `Beamline(optics=...)` makes every beamlet of the grid
  from the negative ions of a beamlet beamtracer traces through the extraction
  (`NegativeIonBeamlet`), accelerated to the beamline's energy; `Beamline(neutralizer=...)`
  splits the beam in the exit fractions of a traced neutralizer channel
  (`TracedNeutralizer`), its wall losses a new `"neutralizer"` part of the power balance;
  `Beamline.beamlet` and `beamlets`, `BeamlineResult.beamlet_divergence`; with a traced
  beamlet the accelerator's settings are parameters of `InjectorDesign`
  (`InjectorDesign.parameters`). Docs example "Source to plasma".
- `Deposition.births_dataset`: the fast ions in plasma-data's beam-marker layout (machine
  frame, state `+`, with their `rho`, `pitch` and beamlet), the hand-off to an orbit or
  hybrid code such as PolarPIC; their power is the absorbed power. In the "Beamline to
  plasma" example.
- `NeutralBeam.from_dataset(neutral=...)` and `inject_markers(neutral=...)`: the neutral
  state to take, e.g. `"H0"` for the full-, half- and third-energy atoms of a positive-ion
  beam, with that state's mass from plasma-data's beam markers 2.0 (one mass per state).
- The beamline stage (`freeofcharge.beamline`, the `chain` extra): `Beamline` traces a
  negative-ion beam from the grounded grid to the port with beamtracer (beamlets aimed at a
  focus, gas neutralizer, electrostatic residual-ion dump, duct with scraping and
  reionization), `inject` and `inject_markers` deposit and slow down the neutrals at the port,
  and `InjectorDesign` is both as one problem for beamtracer's searches (current drive per
  accelerated watt, limits on the shine-through and the duct power). Docs example "Beamline
  to plasma"; a second chain test joins beamtracer, plasma-data and freeofcharge.
- `stray_field_map`: the field of the machine (a `CoilSet`, an equilibrium or any function)
  on a grid in the beamline's frame, as a `plasma_data.FieldMap` for beamtracer and picnic;
  `CoilSet.horizontal_loops` for poloidal-field coils.
- Beamlets through the deposition: `NeutralBeam.beamlet`, `Deposition.birth_marker`,
  `wall_hit_marker`, `marker_power` and `beamlet_powers` (what each aperture injects,
  deposits and shines through).
- A live demo in the docs (Getting started, "Live demo"): the quickstart's beam deposited and
  slowed down in the reader's browser with Pyodide, with sliders for the beam energy, the
  density, the temperature and the tangency radius; a Pyodide workflow checks that every
  module imports and the demo runs in Pyodide.
- `Equilibrium.plasma_current` (Ampère's law around the boundary), and `Equilibrium.to_geqdsk`
  now writes $q$, the axis field and radius and the plasma current, so that codes that check the
  COCOS convention from the signs (TORAX) read the files; used by slowcooker's tokamak geometry.
- Transport geometry (`freeofcharge.transport_geometry`, `surface_geometry`,
  `GVECEquilibrium.transport_geometry`): the flux-surface averages a 1.5D transport code needs
  ($V'$, $\langle|\nabla\rho|\rangle$, $\langle|\nabla\rho|^2\rangle$, $\langle|\nabla\rho|^2/R^2\rangle$,
  $\langle 1/R\rangle$, $\langle 1/R^2\rangle$, $\langle B^2\rangle$, $\langle 1/B^2\rangle$, the effective
  trapped fraction, shape), from GVEC's metric; `effective_trapped_fraction` shared with
  `FluxSurfaces`. Used by slowcooker.
- Beam torque (`freeofcharge.torque`, `beam_torque`): collisional torque on electrons and
  ions from the parallel momentum of the slowing down, and J×B torque from the guiding-centre
  jump at birth (axisymmetric equilibria), with the angular-momentum balance. Docs example
  "Beam torque".
- Neutron rates (`freeofcharge.neutrons`, `neutron_rates`, `NeutronRates`): beam–target rates
  along the classical slowing down with Maxwellian-averaged reactivities, and thermonuclear
  rates, from plasmacoll's Bosch–Hale fits. Docs example "Neutron rates".
- Fast-ion distribution (`freeofcharge.distribution`, `slowing_down_distribution`,
  `distribution_moments`): f(ρ, E, ξ) from the local slowing down (Legendre modes of the
  pitch-angle scattering) and, with `follow_orbits(..., histogram=...)`, from the orbits.
  Docs example "Fast-ion distribution".
- Time-dependent slowing down (`freeofcharge.time_dependent`, `slowing_down_response`,
  `SlowingDownResponse`, `time_dependent_slow_down`): the response of heating, fast-ion
  density, energy and current to any source power P(t), and its transfer function. Docs
  example "Beam modulation".
- Shine-through loads (`freeofcharge.shine_through`, `shine_through_loads`): the unabsorbed
  beam followed to the first wall, heat flux per face and footprint maps;
  `Deposition.transmission`; the face tally of the orbits' wall loads shared as
  `orbits.face_loads` and `orbits.load_map`. Docs example "Shine-through loads".
- Current drive on 3D shells: `slow_down(..., trapped_electron_correction="sauter" |
  "start_cordey" | "none")`, Sauter's correction with the effective trapped fraction and
  `FluxSurfaces.field_epsilon` of 3D surfaces. Docs example "Stellarator current drive".
- Stopping tables (`freeofcharge.stopping_tables`, `TabulatedStopping`): tabulated stopping
  cross sections from any stopping model or from ADAS adf21 files, with the composite rule
  of mixed plasmas. Docs example "Stopping tables".
- Charge-exchange losses (`freeofcharge.charge_exchange`, `slow_down_with_charge_exchange`):
  the slowing down with losses on background neutrals (plasmacoll's Janev–Smith cross
  section), the lost power and the fast-neutral spectrum. Docs example "Charge-exchange
  losses".
- First-orbit correction (`freeofcharge.orbit_width`, `orbit_average_births`,
  `FirstOrbitDeposition`): births averaged over their collisionless orbit, with prompt
  losses. Docs example "Orbit width".
- One-call runs (`freeofcharge.run`, `run_nbi`): deposition, slowing down, torque and neutron
  rates in one Dataset; TOML parameter files and the `freeofcharge run` / `freeofcharge
  summary` command. Docs example "One-call run".
- Guiding-centre orbits of the fast ions with Monte Carlo Coulomb collisions
  (`freeofcharge.orbits`, `follow_orbits`, `OrbitFollowing`): confinement, losses and wall
  loads. The guiding-centre equations with $\mathbf{B}^*$ (parallel motion, mirror force,
  $\nabla B$ and curvature drifts; $\mu$ invariant, energy conserved by the flow) pushed by RK4
  in physical space on the cubic-spline field of a `GriddedEquilibrium` (any other
  equilibrium, `CoilField` included, is sampled first: `orbit_field`), in a compiled Pyccel
  kernel (`kernels/guiding_centre_push`, about 1.1 µs per step on one core, 0.35 µs on four;
  a NumPy version without Pyccel). Collisions (`collide`) with the drags, Coulomb
  logarithms and deflection of `slow_down` (`collision_coefficients`): the drag exactly over
  the step, energy diffusion (an Ornstein-Uhlenbeck kick for the electrons, keeping a
  Maxwellian stationary) and Lorentz pitch-angle scattering; markers thermalise at
  `slow_down`'s end energy. Losses when a step crosses the wall (`first_hit` of a simgeometry
  triangle mesh or Fourier surface, optionally with the Larmor circle; `revolved_wall` for a
  tokamak) or $\rho$ = `rho_limit` without a wall; the kernel steps without wall tests while
  the wall's distance, interpolated on the field's grid (`wall_distance`, `wall_clearance`),
  exceeds `clearance`. Moments as time integrals along the orbits (`to_dataset`, as
  `SlowingDown`'s), the power balance $P_e + P_i + P_\mathrm{th} + P_\mathrm{lost} =
  P_\mathrm{birth} + P_\mathrm{num}$ to roundoff, the lost markers (`losses`) and the wall
  loads per face and on a $(\theta, \varphi)$ map (`wall_loads`); `trace_orbits` returns
  collisionless orbits in plasma-plots' layout. Checks: energy to $4\times10^{-7}$ over 2 ms
  at 20 cm steps and $p_\varphi$ to $10^{-7}$ in a Solov'ev tokamak; the width of a passing
  orbit equal to the $p_\varphi$ prediction to $10^{-4}$ and to $2q\rho_\parallel$ within 11%;
  against `slow_down` at 10 T (narrow orbits, no energy diffusion): heating split and
  thermalised power within 0.3% of the birth power, fast-ion energy within 1.3%.
- `GriddedEquilibrium.spline_arrays` (the spline coefficients for kernels),
  `field_jacobian_at` (exact derivatives of the interpolated field) and
  `spline_coefficients` (other values on the same grid).
- Docs example "Fast-ion orbits": orbits and invariants in a tokamak, the width of a passing
  orbit, the orbits against the local slowing down, and the stand-in W7-X births followed to
  a W7-X-like wall (prompt losses, slowing down with losses, wall-load map).

- The local slowing down on 3D shells as a supported path. `FluxSurfaces.axisymmetric` (False
  for `from_flux_coordinates`) marks 3D shells; on them `slow_down` refuses the orbit
  average (the axisymmetric bounce averages of `freeofcharge.trapping`; use
  `orbit_average=False`) and, without an explicit `trapped_electron_correction` (now None
  by default: Sauter's on axisymmetric shells), leaves the driven current NaN with a
  warning, since the Sauter and Start-Cordey fits are tokamak results. Heating of electrons
  and ions, fast-ion density and pressure carry over unchanged, with the shell volumes from
  the 3D Jacobian. `SlowingDown.birth_power` and `power_balance`
  ($P_e + P_i + P_\mathrm{th} = P_\mathrm{birth}$, to roundoff); `monte_carlo_volumes`, shell
  volumes from random points in physical space, a check of the Jacobian volumes and of
  volume integrals (W7-X: 27.96 ± 0.04 m³ against 27.85 m³; the deposited power density
  integrated over them gives the absorbed power to 0.4 %). The 3D flux-surface average
  matches DESC's $\langle B^2\rangle$ to $10^{-4}$ and its trapped fraction to 2 %. The
  helical test field of `GriddedEquilibrium` gets closed-form flux surfaces.
- Docs example "W7-X deposition": a section on the slowing down of the OP1.2b births on the
  3D shells (heating, fast-ion density and pressure, power balance, volume integrals).
- Deposition in 3D at production size. `deposit` evaluates only the steps of each line that
  can lie in the plasma (a window from the equilibrium's box, when there is no wall) and
  takes $\rho$ and `inside_at` from one evaluation where the equilibrium offers
  `rho_and_inside_at`; `GriddedEquilibrium` interpolates only the points on its grid. The
  results are unchanged (bit for bit with the same chunks); on DESC's W7-X grid,
  $10^4$ markers at 1 cm steps take about 4 s (11 s before), about 0.4 ms per marker.
- `DESCEquilibrium.rho_and_field_in_planes`: $\rho$ and $\mathbf{B}$ at many points in a few
  toroidal planes, from one DESC evaluation on a $(\rho, \theta)$ table per plane and Newton
  on its splines (to about $5 \times 10^{-7}$ in $\rho$), about a thousand times faster than
  `map_coordinates`. `GriddedEquilibrium` samples through it, so DESC's W7-X at
  $128 \times 64 \times 128$ nodes takes about 30 s; `GriddedEquilibrium.cached` keeps the
  samples in a netCDF file. DESC's evaluations on scattered nodes go in chunks, and on
  tensor nodes (flux shells) through one `LinearGrid`, which keeps `flux_surfaces` within
  memory.
- Injectors (`freeofcharge.injectors`): `BeamSource` (position, aim, full energy, neutral
  power, power shares of the full, half and third energy, width, divergence, isotope) with a
  `NeutralBeam` per energy component; `InjectorBox.converging` (sources aimed through a
  crossover point); `deposit_sources` and `SourceDepositions` (shine-through, wall hits and
  birth profiles per source and component, `total` for the slowing down);
  `Deposition.combine`. `w7x_injectors` and `W7XInjectors`: W7-X-like boxes NI20 and NI21
  with the published energy (55 keV, H), power per source (1.8 MW) and layout, and a
  stand-in geometry, power shares and divergence (not W7-X data).
- The radial coordinate: equilibria say in `radial_coordinate` which flux $\rho$ is the root
  of (`"poloidal"` for `Equilibrium`, `"toroidal"` for the GVEC, DESC, VMEC, PolarFEEC and Struphy (DESC, GVEC)
  adapters, kept by `GriddedEquilibrium`), and `FluxSurfaces`, `Deposition` and `SlowingDown`
  carry it into their datasets (`rho_coordinate`: label and definition). `Plasma` takes an
  optional `radial_coordinate`, checked against the equilibrium's by `deposit` and
  `slow_down`.
- Docs example "W7-X deposition": DESC's W7-X on a cached grid against DESC, the stand-in
  injectors, shine-through against density per energy component, birth profiles per source
  and component, and a beam on the grid against DESC directly (shine-through equal to
  $10^{-4}$, births within a millimetre).
- Fast evaluation of 3D equilibria: `GriddedEquilibrium` wraps any `MagneticEquilibrium`,
  samples $\rho^2$ and the cylindrical components of $\mathbf{B}$ once on a grid in
  $(R, \varphi, Z)$ over one field period (half of one with stellarator symmetry, from the
  equilibrium's `nfp` and `stellarator_symmetric`) and answers `rho_at`, `field_at` and
  `inside_at` by cubic B-spline interpolation (`scipy.ndimage` through cunumpy), about 1 µs
  per point for $\rho$ and $\mathbf{B}$ against 30 µs (GVEC) and 8–13 ms (DESC); the wall
  and the flux shells stay the equilibrium's. Fourth order inside the plasma, first order
  within about two cells of $\rho = 1$; NaN outside the grid; `save` and `load` keep the
  samples in a netCDF file. The DESC, GVEC and PolarFEEC adapters get `rho_and_field_at`
  (one inversion for both, used when sampling) and DESC `stellarator_symmetric`.
- VMEC equilibria (`freeofcharge.vmec_equilibrium`, the new extra `vmec` with VMEC++):
  `VMECEquilibrium` is a `MagneticEquilibrium` from a `vmecpp` run, its `wout` or any
  `wout_*.nc` file (`from_wout`; also DESC's export), and runs VMEC++ itself from an input
  (`from_input`) or, with zero pressure and current, from a ConStellaration boundary
  (`from_boundary`, `vacuum_input`). $\rho = \sqrt{s}$ as for GVEC and DESC; the inverse map
  is a Newton iteration per point on the Fourier series of $R$, $Z$ (radial cubic splines,
  odd $m$ divided by $\rho$), $\mathbf{B}$ is VMEC's $B^u$, $B^v$ from the half mesh. Checked
  against DESC's W7-X (its wout export read back: $\rho$ to $3\cdot10^{-6}$, $\mathbf{B}$ to
  0.03 %; a VMEC++ run of its input: $\rho$ within $2\cdot10^{-3}$ on average, $\mathbf{B}$
  0.05 %, the difference of the two equilibria) and a Solov'ev tokamak ($\mathbf{B}$ 0.04 %).
  At $\beta = 0$ inside the CoilStellaration sample's boundary, the coils' Biot–Savart field
  (currents scaled to the equilibrium) matches VMEC's to 0.2 % on average, the level of the
  coils' field error; the tutorial "Stellarator coils" shows the comparison.
- `StruphyEquilibrium` (`freeofcharge.struphy_equilibrium`, the new extra `struphy`): a
  Struphy MHD equilibrium on its mapped domain as a `MagneticEquilibrium`, Struphy's DESC
  and GVEC stellarator equilibria as well as its analytic ones. `rho_at` inverts Struphy's
  map by a damped Newton iteration with its Jacobian (compiled kernels, 0.02–0.07 ms per
  point), seeded from a cached grid, across the field periods and into the hole around the
  axis; `field_at` pushes Struphy's contravariant field forward. Against DESC on its W7-X
  example the spline map of Struphy's default resolution is good to 3.0e-3 in $\rho$ and
  0.8 % in $|B|$ (1.5e-4 and 0.03 % at twice the resolution), against the GVEC adapter to
  8.1e-5 in $\rho$; Struphy 3.6.1 evaluates GVEC's field at the wrong toroidal angle for
  more than one field period. A CI job compiles Struphy and runs its tests.
- Stellarator coils (`freeofcharge.coils`): `CoilSet` holds closed filaments with their
  currents, read from a CoilStellaration coilset (`CoilSet.from_coilset`, through
  plasma-plots, the new extra `coils`), from plasma-plots' coil Dataset or built as planar
  circular coils. `CoilSet.field_at` is their Biot–Savart field (exact per straight
  segment); `CoilField` is an equilibrium inside its last closed surface and the coils'
  vacuum field outside, as one `MagneticEquilibrium`, with `jump` for the difference on the
  boundary; `normal_field_error` is CoilStellaration's $|B_n|/|B|$ on a surface (0.290 % on
  the sample in the tests, the dataset's 0.274 %). The coils as obstacles: `first_hit`
  (lines into tubes around the filaments), `clearance` (segments to the filaments),
  `blocked_fraction` (the share of a beam hitting a coil before the plasma) and
  `injection_access` (a scan of tangential injection lines over tangency radius, toroidal
  position and vertical angle).
- The physical settings of the setup take astropy Quantities (`60 * u.keV`), strings
  (`"2.5 MW"`) or plain numbers in their documented units (SI, eV for energies and
  temperatures, rad for angles, Wb/rad for the flux), converted once with
  `plasmacoll.units`: `tangential_injection`, `NeutralBeam.gaussian`, `Plasma`,
  `IonSpecies`, `Plasma.parabolic`, `Equilibrium`, `Equilibrium.solovev`, `deposit`,
  `slow_down`, `ConstantStopping`, `ElectronCRStopping`, the injector-chain stages and the
  ASCOT5 benchmark setup. A value of the wrong dimension raises.
- A Numerics section in the docs (header and sidebar): an overview of the model's equations
  (`docs/src/content/docs/numerics/index.mdx`, with the main cards) and one page per module
  in the order of the pipeline (starlight-theme's `methodcard: { pages: true }`).
- Method cards (methodcard) on the equations of the model: the equilibrium (field, $\rho$,
  Solov'ev, flux surfaces and $q$, trapped fraction, 3D shells, GVEC), the profiles, the beam
  markers, the stopping (Suzuki with the blend, electron CR), the deposition and its birth
  sampling, the slowing down (Coulomb logarithms, drags, closed forms, moments, ion heating,
  $L_{31}$, collisionality, Start-Cordey, the shielded current), the orbit-averaged pitch
  (transit pitch, finite volumes in $\lambda$, amplitudes) and the injector chain, with
  their assumptions and references. `test_method_cards.py` checks them: SymPy rules for nine
  closed forms, the observed order of `slowing_down_moments` and `pitch_modes`, and the cards
  of the docs against those of the code. Adds the `methodcard` dependency.
- The docs show the cards: a "Numerics" page and a section on each method's API page
  (`methodcard: true`).

### Fixed

- The GVEC tests skip, with the reason, when GVEC's compiled library dies on the CPU of the
  machine (an illegal instruction from a build for a newer CPU), instead of crashing pytest.

- The math in the docstrings renders on the API pages: `$$` blocks instead of reST
  `.. math::` (shown as code), and code spans instead of `:func:` roles.

### Changed

- The units helpers now come from the plasma-params package (`plasma_params.units`).
- The injector chain's source is a globalplasma global model; the `chain` extra installs globalplasma instead of carafe.
- The GPU path is used end to end: `slow_down` no longer converts CuPy results with
  `np.asarray` in the trapped-electron corrections, and the wall in `deposit` no longer
  turns off the step window, so only the steps that can lie in the equilibrium's box are
  traced (with and without a wall; the results are unchanged). `Equilibrium.psi` and
  `rho` interpolate the flux alone instead of the flux and both gradients. The flux
  surfaces are computed on the host, all shells at once, and cached per
  `(rho_edges, resolution, field_points)`; the pitch modes are batched over shells and
  cached on the surfaces. On the ITER-like case (5000 markers, 2 cm steps) the deposition
  is about 50 times faster on the GPU than with NumPy, the slowing down about 10 times
  (warm); `benchmarks/gpu/benchmark.py --compare` prints the stages.
- `NeutralBeam.from_dataset` reads plasma-data's beam-marker layout (`plasma_data.beam_markers`),
  checked on reading; markers in the beamline frame are placed with a
  `plasma_data.Placement` (`placement=`, in a parameter file `origin`, `direction`, `up` and
  `axis_point` of a `markers` beam). The old layout without `Conventions` is no longer read.
- Beams and depositions carry the mass of their atoms (`NeutralBeam.mass`, `Deposition.mass`,
  default `mass_number` atomic masses): markers from a beamline model keep the mass they
  were traced with, so the power at the port is the injected power (0.7 % more for deuterium
  than with 2 u).
- `CoilSet.field_at` and `CoilSet.distance_at` run as compiled kernels
  (`freeofcharge.kernels`: `biot_savart_polylines` and `segment_distance`, each with a Pyccel,
  a NumPy and a CUDA version, built with cunumpy's `KernelPackage`). The Pyccel version is
  compiled on its first call and cached in `~/.cache/freeofcharge/kernels`
  (`FREEOFCHARGE_KERNEL_CACHE`); without Pyccel the NumPy version runs, on CuPy arrays the
  CUDA version. The same equations and results (to 1e-13 of the largest value); on the
  CoilStellaration sample (3840 segments, one core) the field takes about 21 µs per point
  instead of 840 µs and the distance 15 µs instead of 400 µs; the field kernel computes the
  distance to each node once, as the end of one segment is the start of the next. Pyccel
  joins the `test` extra.
- Profiling regions `freeofcharge.coil_field` and `freeofcharge.coil_distance` with
  scope-profiler (the opt-in tag `freeofcharge`, off by default: `scope-profiler run
  --enable-tag freeofcharge`); adds the `scope-profiler` dependency.
- `slow_down`: each species has its own Coulomb logarithm (`coulomb_logarithms`, as ASCOT5
  evaluates it), so the ion drag and the pitch-angle scattering grow by about a third
  against the shared electron logarithm; the slowing down is integrated numerically in speed
  (`slowing_down_moments`, Simpson's rule in `ln v`). On the ASCOT5 benchmark the fast-ion
  content goes from 14% above ASCOT5 (without orbits) to 4% below, within the 4% by which
  ASCOT5's moments overshoot its birth power.
- `slow_down`: the current is that of the orbits (`orbit_average=True`, new module
  `freeofcharge.trapping`): trapped ions carry none, passing ones their transit-averaged
  pitch, and pitch-angle scattering is averaged over the orbit, its odd eigenmodes decaying
  faster than Gaffey's single exponential. The ASCOT5 benchmark's fast-ion current goes from
  2.66 to 1.18 times ASCOT5's. The rest is most likely the orbit width
  (not yet shown).
- `slow_down`: the fast ions can end at `max(thermal_factor T_i, minimum_energy)`, the rest
  of their energy reported as `SlowingDown.thermalised_power`; the ASCOT5 benchmark uses
  ASCOT5's end conditions (2 T_i, 1 keV).
- The trapped-electron correction `G` is Sauter's `L31` with collisions from the surfaces'
  trapped fraction, safety factor and collisionality (`sauter_trapped_electron_correction`,
  Lin-Liu and Hinton 1997, Honda et al. 2012). The old fit is
  `start_cordey_trapped_electron_correction`, now attributed to Mikkelsen and Singer's fit
  of Start and Cordey's values; the hook takes `(surfaces, plasma)`.
- `FluxSurfaces`: the field strength and flux-surface average weights on each shell centre,
  the safety factor, the major radius and the trapped fraction; `Deposition.birth_field`.
- The ITER-sized quickstart drives 0.59 MA instead of 0.97 MA.

### Added

- `PolarFEECEquilibrium` (`freeofcharge.polarfeec_equilibrium`): GVEC and DESC equilibria
  through PolarFEEC.jl and its Python wrapper `polarfeec` (installed from a PolarFEEC.jl
  checkout, not yet an extra), which inverts the maps robustly across the axis; `rho_at`,
  `field_at` and the flux surfaces agree with the GVEC adapter on its test equilibrium.
- `ElectronCRStopping` (the `cr` extra): the electron-impact share of the beam stopping from
  OpenCR's collisional-radiative ionization coefficient, a check of Suzuki's fit.
- `freeofcharge.ascot5` and `benchmarks/ascot5`: the ASCOT5 benchmark. The equilibrium,
  plasma, wall and beam in a5py's input format (`B_2DS`, `plasma_1D`, `wall_2D`, one BBNBI5
  beamlet per marker), a benchmark case of ASDEX Upgrade's size with a 60 keV deuterium beam,
  a script that runs BBNBI5 and ASCOT5 on it, their results, and the comparison as the
  example `ascot5_benchmark.py` and the documentation page "ASCOT5 benchmark".
- `freeofcharge.chain` and the `chain` extra (wellbalanced, tree-d-3d): a D- source from a
  global model, slit extraction optics with a divergence V-curve, the gas neutralizer
  (checked against its closed form) and the duct transmission; the example
  `injector_chain.py` scans RF power and neutralizer line density end to end.
- simgeometry comes from PyPI (`simgeometry>=0.1.0`).
- The chain test (`tests/integration`): the injector chain end to end at a small size,
  checking the units, shapes and species names between the stages and the power
  bookkeeping, with errors that name the stage and package. The `Chain Test` workflow runs
  it weekly, by hand, on `package-released` events from the other packages' releases, and
  against both the latest PyPI releases and the devel branches.
- `Source.state`: the wellbalanced steady state behind `deuterium_source`.

- `Equilibrium`: flux on an (R, Z) grid from G-EQDSK files or the Solov'ev solution, field,
  flux surfaces and shells, boundary and wall as simgeometry polygons; G-EQDSK reader and writer.
- `NeutralBeam`: beam markers in a plasmacoll `ParticleArrays`, Gaussian beams with core and
  halo divergence, `tangential_injection`.
- `SuzukiStopping`: Suzuki et al. (1998) beam-stopping cross sections, checked against ASCOT5.
- `deposit`: straight-line attenuation, birth profiles, sampled births, shine-through and wall hits.
- `slow_down`: Stix slowing down per flux surface, heating, fast-ion pressure, pitch relaxation
  and beam-driven current.
- Documentation: a landing page with the max-models injector chain, installation with the
  max-models dependencies, a quickstart with its output, and five tutorials (equilibria and
  flux coordinates, beam markers, stopping and shine-through, slowing down and current
  drive, an injector design scan) that assert closed forms, conservation laws, symmetries
  and trends, so the tutorial CI catches regressions.

### Changed

- The max-models dependencies come from their devel branches (`[tool.uv.sources]`) on
  `devel`, and from PyPI (`UV_NO_SOURCES`) for pull requests to and pushes on `main`.
- `deposit` is about 5 times faster: the boundary and wall tests of `Equilibrium` use the
  star shape of the polygons about the magnetic axis (one edge per point instead of all of
  them), with ray casting kept for polygons that are not star-shaped. Results are identical.
- simgeometry comes from PyPI (`simgeometry>=0.1.0`).

### Fixed

- CI: simgeometry is installed from GitHub (`devel`), as it was not on PyPI, and `uv.lock`
  is up to date.
- The docs workflow smoke-tests pages that exist, not the template's.
- `SuzukiStopping` is continuous at 100 keV/amu: the published low- and high-energy fits
  differ there by a few per cent (their coefficients agree with ASCOT5 and STELLOPT), and are
  now blended in `log sigma` over 100/1.1 to 110 keV/amu; `blend=1.0` gives the fits as
  published.
- Docstrings no longer refer to a planning file that is not in the repository.

## [0.1.0] - 2026-10-05

### Added

- Package layout with a console entry point and pytest tests.
- Astro + Starlight documentation site with executed tutorials and a generated API reference.
- GitHub Actions for tests, ruff, pyright, tutorials, documentation and PyPI publishing.
