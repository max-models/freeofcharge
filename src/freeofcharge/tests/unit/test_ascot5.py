import ast
import importlib
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from freeofcharge import Equilibrium, NeutralBeam, Plasma, ascot5

ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "benchmarks" / "ascot5" / "ascot5_results.json"


@pytest.fixture(scope="module")
def case():
    return ascot5.benchmark_case(markers=40, grid_points=65)


def test_bfield_has_the_flux_and_the_toroidal_field(case):
    eq = case.equilibrium
    b = ascot5.bfield_2ds(eq)
    assert b["psi"].shape == b["bphi"].shape == (b["nr"], b["nz"]) == eq.psi_grid.shape
    assert not b["br"].any() and not b["bz"].any()
    assert b["psi0"] < eq.psi_axis < b["psi1"] == eq.psi_boundary
    # B_phi = F / R with F = B0 R0 for the Solov'ev solution
    p = case.parameters
    expected = p["toroidal_field"] * p["major_radius"] / eq.r[:, None]
    assert b["bphi"] == pytest.approx(np.broadcast_to(expected, b["bphi"].shape))


def test_plasma_is_extended_outside_the_boundary(case):
    plasma = case.plasma
    p = ascot5.plasma_1d(plasma, rho_max=5.0)
    n = len(plasma.rho)
    assert p["nrho"] == n + 2
    assert p["rho"].shape == (n + 2, 1) and p["idensity"].shape == (n + 2, 2)
    assert p["rho"][n:, 0] == pytest.approx([1.0, 5.0], abs=1e-5)
    assert p["edensity"][:n, 0] == pytest.approx(plasma.ne)
    assert p["edensity"][n:, 0] == pytest.approx([1.0, 1.0])
    # quasi-neutral everywhere, also outside
    charge = p["idensity"] @ p["charge"]
    assert charge == pytest.approx(p["edensity"][:, 0], rel=1e-12)
    assert list(p["anum"]) == [2, 12] and list(p["znum"]) == [1, 6]


def test_wall_is_an_open_polygon(case):
    w = ascot5.wall_2d(case.equilibrium)
    assert w["nelements"] == len(w["r"]) == len(w["z"])
    assert not np.allclose([w["r"][0], w["z"][0]], [w["r"][-1], w["z"][-1]])
    with pytest.raises(ValueError, match="no wall"):
        ascot5.wall_2d(Equilibrium.solovev(1.65, 0.5, 1.6, 2.5, wall_psi_n=None))


def test_injector_has_one_beamlet_per_marker(case):
    beam = case.beam
    inj = ascot5.injector(beam)
    positions = np.asarray(beam.markers.positions)
    assert inj["nbeamlet"] == beam.size
    assert inj["beamletx"] == pytest.approx(positions[:, 0])
    assert inj["beamletdz"] == pytest.approx(np.asarray(beam.directions)[:, 2])
    norm = np.hypot(np.hypot(inj["beamletdx"], inj["beamletdy"]), inj["beamletdz"])
    assert norm == pytest.approx(1.0)
    assert inj["power"] == pytest.approx(case.parameters["power"])
    assert inj["energy"] == pytest.approx(case.parameters["energy"])


def test_injector_rejects_beams_bbnbi_cannot_draw(case):
    beam = case.beam
    two = NeutralBeam.concatenate(
        [beam, NeutralBeam.gaussian([3.5, 0, 0], [-1, 0, 0], 30e3, 1e6, markers=5)]
    )
    with pytest.raises(ValueError, match="one energy"):
        ascot5.injector(two)
    beam.markers.weights[0] *= 2.0
    try:
        with pytest.raises(ValueError, match="equal probability"):
            ascot5.injector(beam)
    finally:
        beam.markers.weights[0] /= 2.0


def test_shell_sums_and_their_errors():
    total, error = ascot5.shell_sums(
        [0.1, 0.15, 0.6, 1.2], [1.0, 2.0, 3.0, 4.0], [0.0, 0.5, 1.0]
    )
    assert total == pytest.approx([3.0, 3.0])
    assert error == pytest.approx([np.sqrt(5.0), 3.0])


def test_case_plasma_scales_with_the_density(case):
    low = case.plasma_at(1e19)
    assert isinstance(low, Plasma)
    assert low.ne[0] == pytest.approx(1e19)
    assert case.plasma.ne / low.ne == pytest.approx(5.0)


@pytest.fixture(scope="module")
def ours(case):
    return ascot5.run_freeofcharge(case, step=0.01, births_per_marker=2)


def test_freeofcharge_side_conserves_power(ours):
    absorbed = np.sum(ours["deposited_power"])
    assert absorbed + ours["shine_through_fraction"] * ours[
        "injected_power"
    ] == pytest.approx(ours["injected_power"], rel=1e-9)
    heating = np.sum(ours["electron_heating"]) + np.sum(ours["ion_heating"])
    # the energy below max(2 T_i, 1 keV) goes to the thermal ions
    assert 0.0 < ours["thermalised_power"] < 0.1 * absorbed
    assert heating + ours["thermalised_power"] == pytest.approx(absorbed, rel=1e-9)
    local = ascot5.without_orbits(ours)
    assert local["fast_ions"] == ours["fast_ions"]
    # trapped ions carry no current: the orbits carry less than the local pitch
    assert 0.0 < ours["fast_ion_current"] < local["fast_ion_current"]
    assert 0.0 < ours["trapped_births"] < 1.0
    shine = ours["scan_shine_through_fraction"]
    assert shine[0] > shine[1] > shine[2]


def test_comparison_with_itself_is_exact(ours):
    comparison = ascot5.compare(ours, ours)
    for row in comparison["profiles"].values():
        assert row["ratio"] == pytest.approx(1.0)
        assert row["shape_difference"] == pytest.approx(0.0)
    for row in comparison["totals"].values():
        assert row["ratio"] is None or row["ratio"] == pytest.approx(1.0)
    assert "freeofcharge" in ascot5.format_comparison(comparison)


def test_comparison_with_the_stored_ascot5_results(ours, tmp_path):
    reference = ascot5.load_results(RESULTS)
    assert reference["parameters"]["energy"] == pytest.approx(60e3)
    comparison = ascot5.compare(ours, reference)
    text = ascot5.format_comparison(comparison)
    assert "deposited_power" in text and "shine-through" in text
    # 40 markers: the deposition already agrees to a few percent in total
    assert comparison["profiles"]["birth_rate"]["ratio"] == pytest.approx(1.0, abs=0.05)
    for ours_shine, row in zip(
        ours["scan_shine_through_fraction"], comparison["scan"], strict=True
    ):
        assert row["ours"] == ours_shine
    # the results round-trip through a file
    ascot5.save_results(tmp_path / "ours.json", ours)
    assert ascot5.load_results(tmp_path / "ours.json") == ours


def test_comparison_needs_the_same_shells(ours):
    other = dict(ours, rho_edges=list(np.linspace(0, 1, 5)))
    with pytest.raises(ValueError, match="different shells"):
        ascot5.compare(ours, other)


@pytest.mark.slow
def test_the_field_changes_only_the_orbit_widths():
    # the field scan of the benchmark: freeofcharge's answer must not move
    cases = [
        ascot5.benchmark_case(markers=20, grid_points=65, toroidal_field=b)
        for b in (2.5, 10.0)
    ]
    assert cases[1].parameters["toroidal_field"] == 10.0
    weak, strong = (ascot5.run_freeofcharge(case) for case in cases)
    for name in ("fast_ion_current", "driven_current", "fast_ions", "stored_energy"):
        assert strong[name] == pytest.approx(weak[name], rel=1e-12)


def scan_batch(seed, toroidal_field, current, ends=None):
    run = {"fast_ion_current": current, "end_conditions": ends or {"THERMAL": 100}}
    return {"seed": seed, "toroidal_field": toroidal_field, "orbits": run}


def made_up_scan(limits=(68.0, 72.0), slopes=(-20.0, -30.0)):
    # every batch lies on its own line in 1/B
    return [
        scan_batch(seed, b, limit + slope / b)
        for b in (10.0, 2.5, 5.0)
        for seed, (limit, slope) in enumerate(zip(limits, slopes, strict=True))
    ]


def test_orbit_width_limit_finds_the_line():
    scan = ascot5.orbit_width_limit(made_up_scan())
    assert scan["toroidal_field"] == [2.5, 5.0, 10.0]
    assert scan["current"] == pytest.approx([60.0, 65.0, 67.5])
    # two values a and b: the error of their mean is |a - b| / 2
    assert scan["current_error"] == pytest.approx([0.0, 1.0, 1.5], abs=1e-12)
    assert (scan["limit"], scan["limit_error"]) == pytest.approx((70.0, 2.0))
    assert (scan["slope"], scan["slope_error"]) == pytest.approx((-25.0, 5.0))


def test_orbit_width_limit_does_not_blame_the_births_on_the_field():
    # births that raise a batch at every field move the limit, not the slope
    scan = ascot5.orbit_width_limit(made_up_scan((60.0, 80.0), (-25.0, -25.0)))
    assert scan["slope_error"] == pytest.approx(0.0, abs=1e-10)
    assert scan["limit_error"] == pytest.approx(10.0)


def test_orbit_width_limit_refuses_what_it_cannot_judge():
    batches = made_up_scan()
    with pytest.raises(ValueError, match="two fields"):
        ascot5.orbit_width_limit([b for b in batches if b["toroidal_field"] == 5.0])
    with pytest.raises(ValueError, match="one batch only"):
        ascot5.orbit_width_limit([b for b in batches if b["seed"] == 0])
    with pytest.raises(ValueError, match="batch 0 has no run at 10 T"):
        ascot5.orbit_width_limit(batches[1:])
    with pytest.raises(ValueError, match="same seed and field"):
        ascot5.orbit_width_limit([*batches, batches[0]])
    # a marker that ran out of CPU time carries less current than it should
    cut = [*batches[:-1], scan_batch(1, 5.0, 66.0, {"THERMAL": 97, "CPUMAX": 3})]
    with pytest.raises(ValueError, match="1.5% of the markers at 5 T"):
        ascot5.orbit_width_limit(cut)
    assert ascot5.orbit_width_limit(cut, max_cut_off=0.02)


@pytest.mark.parametrize(("cut_off", "accepted"), [(99, True), (101, False)])
def test_orbit_width_limit_allows_one_percent_cut_off(cut_off, accepted):
    # 10000 markers at 5 T in two batches, all the cut-off ones in the second
    batches = [
        scan_batch(seed, b, 66.0, {"THERMAL": 5000})
        for b in (2.5, 5.0)
        for seed in (0, 1)
    ]
    batches[-1]["orbits"]["end_conditions"] = {
        "THERMAL": 5000 - cut_off,
        "CPUMAX": cut_off,
    }
    if accepted:
        assert ascot5.orbit_width_limit(batches)["limit"] == pytest.approx(66.0)
    else:
        with pytest.raises(ValueError, match="1.0% of the markers at 5 T"):
            ascot5.orbit_width_limit(batches)


SCRIPTS = ROOT / "benchmarks" / "ascot5"

needs_preload = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("cc") is None,
    reason="the seed is set by a library compiled and preloaded on Linux",
)


@pytest.fixture
def seeding(monkeypatch):
    monkeypatch.syspath_prepend(SCRIPTS)
    yield importlib.import_module("seeding")
    sys.modules.pop("seeding", None)


# what ascot5_main does with drand48: a run's name from the clock, then seed 0
DRAWS = """
import ctypes, sys
c = ctypes.CDLL(None)
c.drand48.restype = ctypes.c_double
c.srand48.argtypes = [ctypes.c_long]
draws = []
for seed in map(int, sys.argv[2:]):
    c.srand48(seed)
    draws += [c.drand48() for _ in range(3)]
open(sys.argv[1], "w").write(repr(draws))
"""


def draws(run, path, *seeds):
    run([sys.executable, "-c", DRAWS, str(path), *map(str, seeds)])
    return ast.literal_eval(path.read_text())


@needs_preload
def test_each_batch_has_its_own_random_numbers(seeding, tmp_path):
    library = seeding.build_library(tmp_path)
    plain = draws(
        partial(subprocess.run, check=True), tmp_path / "plain", 12345, 0, 3_000_000_001
    )

    def seeded(seed, *calls):
        run = partial(seeding.run_seeded, seed=seed, library=library)
        return draws(run, tmp_path / "seeded", *calls)

    first = seeded(seeding.random_seed(1), 12345, 0)
    assert first == seeded(seeding.random_seed(1), 12345, 0)
    assert first[3:] != seeded(seeding.random_seed(2), 12345, 0)[3:]
    # only the seed 0 is replaced, and by the stream srand48 gives for the new one
    assert first[:3] == plain[:3]
    assert seeded(3_000_000_001, 0) == plain[6:]
    assert seeded(0, 0) == plain[3:6]


@needs_preload
def test_a_program_that_ignores_the_seed_is_refused(seeding, tmp_path):
    library = seeding.build_library(tmp_path)
    draws(partial(seeding.run_seeded, seed=5, library=library), tmp_path / "x", 0)
    # another generator, or a loader that does not preload: srand48(0) is never called
    with pytest.raises(RuntimeError, match="did not take the random seed 5"):
        draws(partial(seeding.run_seeded, seed=5, library=library), tmp_path / "x", 7)


@pytest.fixture
def field_scan(monkeypatch, seeding):
    """The script with ASCOT5 replaced: it notes the runs and gives made-up currents."""
    calls = SimpleNamespace(births=0, seeds=[], commit="abc", stop=False)

    def write_inputs(path, case, ne0):
        path.write_text("inputs")

    def run(command):
        calls.births += 1

    def run_seeded(command, seed, library):
        if calls.stop:
            raise KeyboardInterrupt
        calls.seeds.append(seed)
        return 1.0

    def moments(path, case):
        names = ("fast_ions", "birth_power", "lost_power")
        return dict.fromkeys(names, 1.0) | {
            "fast_ion_current": 1.0,
            "end_conditions": {"THERMAL": 1},
        }

    def slowing_down(path, markers, seed, births):
        a5 = SimpleNamespace(create_input=lambda *args, **options: None)
        return SimpleNamespace(data=a5)

    fake = ModuleType("run_ascot5")
    fake.__dict__.update(
        write_inputs=write_inputs,
        run=run,
        moments=moments,
        slowing_down=slowing_down,
        slowing_down_options=lambda *args: {},
    )
    monkeypatch.setitem(sys.modules, "run_ascot5", fake)
    script = importlib.import_module("field_scan")
    monkeypatch.setattr(script, "build_library", lambda work: work / "none.so")
    monkeypatch.setattr(script, "run_seeded", run_seeded)
    monkeypatch.setattr(script, "commit", lambda folder: calls.commit)
    monkeypatch.setattr(
        script.ascot5,
        "benchmark_case",
        lambda **k: SimpleNamespace(parameters={"ne0": 1.0}),
    )
    ours = {"fast_ion_current": 1.0, "local": {"fast_ion_current": 1.0}}
    monkeypatch.setattr(script.ascot5, "run_freeofcharge", lambda case: ours)
    yield script, calls
    sys.modules.pop("field_scan", None)


def scan_arguments(folder, *more):
    paths = ["--ascot5", str(folder), "--work", str(folder), "--out"]
    return [*paths, str(folder / "scan.json"), "--batches", "2", *more]


def test_field_scan_seeds_the_batches_and_goes_on(field_scan, tmp_path):
    script, calls = field_scan
    script.main(scan_arguments(tmp_path))
    batches = ascot5.load_results(tmp_path / "scan.json")["batches"]
    # one stream per batch, the same at every field and for both runs
    seeds = {b["seed"]: b["random_seed"] for b in batches}
    assert (
        len(batches) == 6 and len(set(seeds.values())) == 2 and 0 not in seeds.values()
    )
    assert calls.seeds == [seeds[1]] * 6 + [seeds[2]] * 6
    script.main(scan_arguments(tmp_path, "--batches", "3"))
    assert calls.births == 1 and len(calls.seeds) == 18
    with pytest.raises(SystemExit, match="batch_2.5T_1.json has other settings"):
        script.main(scan_arguments(tmp_path, "--markers", "32"))


def test_field_scan_tells_two_uncommitted_states_apart(
    field_scan, monkeypatch, tmp_path
):
    monkeypatch.undo()  # the real `commit`
    commit = field_scan[0].commit
    stored = tmp_path / "benchmarks" / "ascot5" / "field_scan.json"
    stored.parent.mkdir(parents=True)
    code = tmp_path / "code.py"

    def git(*command):
        subprocess.run(["git", "-C", str(tmp_path), *command], check=True)

    stored.write_text("old")
    code.write_text("old")
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "first")
    clean = commit(tmp_path)
    stored.write_text("a new scan")
    assert commit(tmp_path) == commit(stored.parent) == clean
    states = []
    for text in ("one", "two"):
        code.write_text(text)
        states.append(commit(tmp_path))
    assert len({clean, *states}) == 3
    assert all(state.startswith(f"{clean}-dirty-") for state in states)


@pytest.mark.parametrize("change", ["commit", "no record", "new births"])
def test_field_scan_refuses_other_births(field_scan, tmp_path, change):
    script, calls = field_scan
    calls.stop = change != "new births"
    if calls.stop:
        # stopped after the births: there is no batch whose settings could differ
        with pytest.raises(KeyboardInterrupt):
            script.main(scan_arguments(tmp_path))
        calls.stop = False
    else:
        script.main(scan_arguments(tmp_path))
    (born,) = tmp_path.glob("births*.h5")
    if change == "commit":
        calls.commit = "def"
    elif change == "no record":
        script.births_record(born).unlink()
    else:
        # made again from other random numbers: the batches would not share them
        born.unlink()
    refused = "batch_2.5T_1.json" if change == "new births" else born.name
    with pytest.raises(SystemExit, match=f"{refused} has other settings"):
        script.main(scan_arguments(tmp_path))
    assert not (tmp_path / "scan.json").exists() or change == "new births"


def test_the_stored_field_scan_gives_the_numbers_of_the_docs():
    batches = ascot5.load_results(RESULTS.with_name("field_scan.json"))["batches"]
    page = ROOT / "docs/src/content/docs/benchmarks/ascot5.md"
    rows = {
        cells[1].strip(): cells[2:4]
        for cells in (line.split("|") for line in page.read_text().splitlines())
        if len(cells) == 5
    }
    for column, run in enumerate(("orbits", "local")):
        scan = ascot5.orbit_width_limit(batches, run=run)
        values = zip(
            [*(f"{b:g} T" for b in scan["toroidal_field"]), "zero orbit width"],
            [*scan["current"], scan["limit"]],
            [*scan["current_error"], scan["limit_error"]],
            strict=True,
        )
        for name, value, error in values:
            quoted = rows[f"ASCOT5, {name}"][column].strip()
            assert quoted == f"{value / 1e3:.1f} ± {error / 1e3:.1f}"
