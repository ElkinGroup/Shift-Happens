"""The Analysis's library in its workspace: ``import app`` (or ``from app import *``) in run_python gives these.

Each function reads the files ``workspace.build`` wrote in the current folder and measures with the app's own
readers (integrals, amounts, line fits, map maxima, LC-MS traces), so a number here is the number the app's tools give.
Shifts are those of the arrays: the axis the app compares on (see ``spectra()[...]["referencing"]``).

What they give prints short (``Row``, ``Rows``, ``Peak``) and is indexed as ever (dicts, lists, tuples): a dict as {key:
value} without quotes, a list of dicts as one table (the columns every row shares as key=value first, then the header and a
row per line, "-" for no value), floats to four decimals. Every tool-result character is written to the prompt cache and
read again on each later call: tool results were 40-45 % of a run's final context.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

FOLDER = Path(".")   # the workspace; the child runs in it
SNR = 5.             # every signal from five times its spectrum's noise, never a cut relative to other peaks
SAME_J_HZ = .5       # two multiplets share a coupling within this
SHARED_J_HZ = 9.     # a coupling shared by two multiplets links them only from here: below it (aromatic ortho, ethyl) a
                     # crude's many 7-8 Hz multiplets share one by chance
MOST_LISTED = 25     # unused 1H regions coverage prints one by one; the rest are summed
MOST_WING = 100.     # a misfit level (times the noise) up to which coverage reads signals over the residual's baseline
MOST_REGION_HZ = 40.  # an unused 1H region wider than this is cut at its valleys
MOST_MEMBERS = 8     # places of one group: a compound's spin system rarely has more resolved ones
NEAREST_PPM = .01    # an assignment that gives a 1H shift alone takes the table entry nearest it within this
FLANK_MISFIT = 1.    # a table line on a held line's flank is a line of its own where it stands this many times the held
                     # lines' fitted wing above that wing (and five times the noise): a real line's foot is not
                     # Lorentzian and reads above the fitted wing, by a fraction of it
BASELINES = ("local", "ends", "flat")   # integrate and amounts give each window by all three (consult_tools.BASELINES)
SPREAD = .1          # baselines that disagree by more than this share of their median are said in words: on known mixtures and
                     # within one molecule, agreeing baselines read within 10 %; a neighbor outside the window or a sloping
                     # wing put them 14-40 % apart (local low beside a neighbor, flat 4x high beside a huge solvent line)
FLANK_TALLER = 3.    # a table entry stands on a neighbor's flank when the neighbor is this many times taller, its top within
FLANK_HZ = 40.       # this many Hz, and the spectrum between the two tops never falls below FLANK_VALLEY of the entry's own
FLANK_VALLEY = .3    # top (or the entry has no top of its own, only a rise toward the neighbor): its area is half wing
                     # (an entry on the flank of a 340,000x singlet read 2.2 times its integral)
DECIMALS = {"1H": 3, "13C": 1, "15N": 1}   # a shift is given to these decimals (others to 2): the arrays' digits are noise
MOST_WINDOWS = 12    # windows of one plot_windows picture
FIT_WIDEST_HZ = 20.  # a line of fit_at or integrate_without is at most this wide

__all__ = ["spectra", "spectrum", "noise", "signals", "ch_table", "scheme", "integrate", "amounts", "integrate_without", "fit_lines",
           "fit_at", "fit_multiplet", "map_peaks", "map_table", "cross_peak", "partners", "integrate_2d", "roesy_distances", "score_roesy",
           "open_pass", "groups", "coverage", "residues", "reported", "components", "lcms_run", "ion_trace", "mass_spectrum", "uv_spectrum",
           "plot", "plot_windows", "deconvolved", "lookup_ch", "search_pool", "preassigned", "simulate_spin_system", "conformer_j_noe",
           "calibrate_shifts", "score_2d", "fit_mixture_spectrum", "demix_tubes", "balance_draft", "compile_report"]


def _ppm(value, nucleus: str = "1H") -> float:
    return round(float(value), DECIMALS.get(nucleus, 2))


def _sig(value) -> float:
    """Four significant digits: an area's scale is arbitrary, its fifth digit noise."""
    return float(f"{float(value):.4g}")


BARE = re.compile(r"[A-Za-z_][\w.+\-/()\[\]#=@*%]*")   # a string printed without quotes: no space, comma, colon or quote in it
BARE_KEY = re.compile(r"[\w.+\-/()#=@*%]+")


def _number(value) -> str:
    """A float as the helpers print it: to four decimals (five significant digits from 100,000; four below 1, where four
    decimals would cut a small ratio or print 0), without a trailing ".0"; from 100,000 and below 0.0001 in the exponent
    form where shorter."""
    value = float(value)
    if not np.isfinite(value):
        return repr(value)
    size = abs(value)
    value = float(f"{value:.5g}") if size >= 1e5 else float(f"{value:.4g}") if size < 1 else round(value, 4)
    plain = repr(value).removesuffix(".0")
    if 1e-4 <= size < 1e5 or not value:
        return plain
    digits = next(places for places in range(17) if float(f"{value:.{places}e}") == value)
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    raised = f"{mantissa}e{int(exponent)}"
    return raised if len(raised) < len(plain) else plain


def _empty(value) -> bool:
    return value is None or isinstance(value, (str, list, tuple, dict)) and not value


def _text(value) -> str:
    """One value as the helpers print it (``Row``): dict keys and plain words without quotes, floats by ``_number``, a
    list of two or more dicts or map maxima as one table (``_table``)."""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return _number(value)
    if isinstance(value, str):
        return value if BARE.fullmatch(value) else repr(value)
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key if isinstance(key, str) and BARE_KEY.fullmatch(key) else repr(key)}: {_text(item)}"
                               for key, item in value.items() if not _empty(item)) + "}"
    if isinstance(value, Peak):
        return "(" + ", ".join(_text(item) for item in value[:4]) + f", {value[4]})"
    if isinstance(value, list) and len(value) > 1 and all(isinstance(item, (dict, Peak)) for item in value):
        return "[" + _table(value, "; ") + "]"
    if isinstance(value, (list, tuple)):
        inner = ", ".join(_text(item) for item in value)
        return f"[{inner}]" if isinstance(value, list) else f"({inner}{',' if len(value) == 1 else ''})"
    return repr(value)


def _table(items, between: str) -> str:
    """Dicts (or map maxima) as one table: the columns every item holds the same value in first, as key=value; then the
    header and a row per item, ``between`` them; "-" where an item holds no value. A dict-valued column is spread into
    key.subkey columns. Printed so, a crude's first 20 signals took 2,629 characters against 5,503 as dicts, eight
    integrate windows 2,078 against 2,896."""
    records = [dict(zip(Peak.FIELDS, item)) if isinstance(item, Peak) else item for item in items]
    columns = []
    for record in records:
        for key, value in record.items():
            found = [(key, sub) for sub, inner in value.items() if not _empty(inner)] if isinstance(value, dict) else [] if _empty(value) else [(key, None)]
            columns += [column for column in found if column not in columns]

    def cell(record, key, sub, peak):
        value = record.get(key)
        value = (value.get(sub) if sub is not None else None) if isinstance(value, dict) else value if sub is None else None
        return value if peak and key == "sign" else "-" if _empty(value) else _text(value)   # a maximum always has a sign

    cells = [[cell(record, key, sub, isinstance(item, Peak)) for key, sub in columns] for record, item in zip(records, items)]
    named = [key if sub is None else f"{key}.{sub}" for key, sub in columns]
    same = [place for place in range(len(columns)) if all(row[place] == cells[0][place] != "-" for row in cells)]
    same = same if len(same) < len(columns) else []
    kept = [place for place in range(len(columns)) if place not in same]
    head = "".join(f"{named[place]}={cells[0][place]} " for place in same)
    return (f"{head}| " if head else "") + " ".join(named[place] for place in kept) + (": " if between != "\n" else "\n") + between.join(
        " ".join(row[place] for place in kept) for row in cells)


class Row(dict):
    """A dict of the workspace's files or of a helper's answer that prints short (``_text``): keys and plain words
    without quotes, floats to four decimals, empty fields (None, [], "") left out, a list of dicts as a table. They stay
    in the dict; ``json.dumps`` gives it whole. Printed whole, the signal table of a crowded crude was 63,000 characters,
    past what one call shows."""

    def __repr__(self):
        return _text(self)


class Rows(list):
    """A helper's list of dicts (or map maxima) that prints as one table (``_table``), a row per line; a slice of it too."""

    def __getitem__(self, key):
        found = super().__getitem__(key)
        return Rows(found) if isinstance(key, slice) else found

    def __repr__(self):
        if len(self) < 2 or not all(isinstance(item, (dict, Peak)) for item in self):
            return _text(list(self))
        return _table(self, "\n")


class Peak(tuple):
    """A map maximum: (f2 ppm, f1 ppm, height over the noise, height above the surroundings over the noise, sign)."""
    __slots__ = ()
    FIELDS = ("f2", "f1", "height", "over", "sign")

    def __repr__(self):
        return _text(self)


class Text(str):
    """Multi-line text that prints cleanly both via print(...) and bare REPL evaluation."""
    def __repr__(self) -> str:
        return str(self)


@lru_cache(maxsize=None)
def _json(name: str):
    path = FOLDER / name
    return json.loads(path.read_text(encoding="utf-8"), object_hook=Row) if path.is_file() else None


def _entry(label: str) -> dict:
    found = next((entry for entry in spectra(peaks=True) if entry["label"] == label), None)
    if found is None:
        raise ValueError(f"No spectrum {label}; the spectra are {', '.join(entry['label'] for entry in spectra())}.")
    if found.get("error"):
        raise ValueError(f"{label} was {found['error']}.")
    return found


def spectra(peaks: bool = False) -> list[dict]:
    """The index of spectra.json: label, kind, isotopes, timepoint, role, solvent, frequency_mhz, noise, referencing,
    and conditioning (pass peaks=True to include the raw peak list)."""
    raw = _json("spectra.json")["spectra"]
    if peaks:
        return Rows(raw)
    return Rows({k: v for k, v in entry.items() if k != "peaks"} for entry in raw)


def spectrum(label: str, residual: bool = False):
    """A 1D spectrum as (ppm ascending, values), or a map as (f2 ppm, f1 ppm, values[f1, f2]) with the edited sign kept.
    ``residual``: what is left after the app subtracted the medium's lines (1H and 13C, where it subtracted any)."""
    entry = _entry(label)
    x = np.load(FOLDER / f"{label}.x.npy")
    if len(entry["isotopes"]) == 2:
        return x, np.load(FOLDER / f"{label}.y.npy"), np.load(FOLDER / f"{label}.npy")
    if residual:
        path = FOLDER / f"{label}.residual.npy"
        if not path.is_file():
            raise ValueError(f"The app subtracted nothing from {label}: use it as measured.")
        return x, np.load(path)
    return x, np.load(FOLDER / f"{label}.npy")


def noise(label: str, residual: bool = False) -> float:
    """The noise (one standard deviation) the app divides a spectrum's values by."""
    entry = _entry(label)
    return float(entry["residual_noise"] if residual and entry.get("residual_noise") else entry["noise"])


def signals(timepoint: str | None = None) -> list[dict]:
    """The typed 1H signals of signals.json (id, ppm, range_ppm, multiplicity, couplings_hz, area, hydrogens in the
    unit, snr), of the analyzed timepoint, or of the timepoint named ("T2")."""
    table = _json("signals.json") or {"spectra": []}
    return Rows(item for entry in table["spectra"] if entry["kind"] == "1H"
                and (entry["timepoint"] == timepoint if timepoint else entry["analyzed"]) for item in entry["items"])


def _flanks(x, y, items, mhz: float) -> dict[str, str]:
    """{entry id: the id of the taller neighbor on whose flank it stands} of a 1H signal table on its spectrum (x
    ascending): an entry whose highest point is at the end of its range facing a taller entry (a rise, no top of its
    own), or whose top has a neighbor FLANK_TALLER times taller within FLANK_HZ with the spectrum never below
    FLANK_VALLEY of the entry's top between them."""
    tops, widths = {}, {item["id"]: item["range_ppm"] for item in items}
    for item in items:
        low, high = sorted(item["range_ppm"])
        first, last = (int(place) for place in np.searchsorted(x, [low, high]))
        last = min(max(last, first + 1), len(x))
        if first >= len(x):
            continue
        place = first + int(np.argmax(y[first:last]))
        tops[item["id"]] = (place, float(y[place]), first, last)
    found = {}
    for item in items:
        if item["id"] not in tops:
            continue
        place, height, first, last = tops[item["id"]]
        if height <= 0:
            continue
        edge = place == first and first > 0 and y[first - 1] > height or place == last - 1 and last < len(x) and y[last] > height
        best = None
        for other, (there, tall, *_) in tops.items():
            if other == item["id"] or abs(x[there] - x[place]) * mhz > FLANK_HZ or tall <= height:
                continue
            reach = (abs(there - place), abs(float(np.subtract(*widths[other]))))
            if edge and (there < place) == (place == first) and (best is None or reach < best[1]):
                best = (other, reach)   # the nearest taller entry on the side it rises toward, the narrowest of equals
            elif not edge and tall >= FLANK_TALLER * height:
                start, end = sorted((place, there))
                valley = float(y[start:end + 1].min()) / height
                if valley >= FLANK_VALLEY and (best is None or valley > best[1]):
                    best = (other, valley)
        if best:
            found[item["id"]] = best[0]
    return found


def _sized(folder, label: str, items: list[dict]) -> list[dict]:
    """The 1H signal table's ``items`` of spectrum ``label`` with each entry on a taller neighbor's flank (``_flanks``)
    marked ``flank_of`` and given no size (area, hydrogens, relative): a flank's table area is half the neighbor's wing."""
    folder = Path(folder)
    index = {entry["label"]: entry for entry in (_read(folder, "spectra.json") or {"spectra": []})["spectra"]}
    if label not in index or not (folder / f"{label}.npy").is_file():
        return items
    x, y = np.load(folder / f"{label}.x.npy"), np.load(folder / f"{label}.npy")
    flanked = _flanks(x, y, items, index[label].get("frequency_mhz") or 400.)
    return [dict(item, area=None, hydrogens=None, relative=None, flank_of=flanked[item["id"]]) if item["id"] in flanked else item
            for item in items]


def ch_table() -> dict:
    """The C-H table of the 2D maps (ch_table.json): rows with 1H / 13C, sign, the 1H signal, COSY partners, HMBC carbons."""
    return _json("ch_table.json") or {}


def scheme() -> dict:
    """scheme.json: the reaction as drawn, what was charged, the listed compounds by label, the internal standard."""
    return _json("scheme.json")


def _arrays(label: str) -> list[bool]:
    """[False] (the spectrum as measured), with True after it where the app subtracted the medium's lines."""
    return [False] + [True] * (FOLDER / f"{label}.residual.npy").is_file()


def _says(found: dict, sd: float) -> tuple[float | None, str]:
    """(the spread of a window's numbers by the three baselines, on each array, as a share of their median; the words
    for a spread above SPREAD, with what it usually means, or ""). ``found``: {"measured": {baseline: value},
    "residual": {...} where there is one}."""
    measured, left = found["measured"], found.get("residual")
    values = list(measured.values()) + list((left or {}).values())
    middle = float(np.median(values))
    if abs(middle) <= 3 * abs(sd):
        return None, "No signal: the window holds less than three times what the noise alone gives."
    spread = (max(values) - min(values)) / abs(middle)
    if spread <= SPREAD:
        return round(spread, 3), ""
    causes = []
    if all(how in measured for how in ("local", "ends", "flat")):   # a baseline that failed is left out (``amounts``)
        local, ends, flat = (measured[how] for how in ("local", "ends", "flat"))
        if local < (1 - SPREAD) * min(ends, flat):
            causes.append("local reads low: a neighbor's line just outside the window lifts the line it draws (widen the window "
                          "to the valleys, or take the neighbor off with integrate_without)")
        if flat > (1 + SPREAD) * max(local, ends):
            causes.append("flat reads high: the window stands on the sloping wing of a large line or on a hump that only flat counts")
        if ends < (1 - SPREAD) * min(local, flat):
            causes.append("ends reads low: an end of the window stands on a neighbor's slope, or the window cuts its line's own feet")
    if left:
        moved = float(np.median(list(left.values()))) / float(np.median(list(measured.values()))) - 1
        if abs(moved) > SPREAD:
            causes.append(f"the medium's subtraction changes it by {moved:+.0%}: a medium line or its misfit lies in the window")
    if not causes:
        causes.append("usually a neighbor's line outside the window or the sloping wing of a large one")
    return round(spread, 3), f"The baselines disagree by {spread:.0%} of their median: " + "; ".join(causes) + "."


def _areas(label: str, windows) -> tuple[list[tuple], dict]:
    """(the windows as (low, high, sd), {"measured" (and "residual"): [{baseline: area} per window]})."""
    from reactionnmr.consult_tools import window_areas
    found, bounds = {}, None
    for residual in _arrays(label):
        x, y = spectrum(label, residual)
        sigma = noise(label, residual)
        each = {how: window_areas(x, y, sigma, windows, how, label) for how in BASELINES}
        found["residual" if residual else "measured"] = [{how: each[how][place][2] for how in BASELINES} for place in range(len(windows))]
        bounds = bounds or [(low, high, sd) for low, high, _, sd in each["local"]]
    return bounds, found


def integrate(label: str, windows) -> list[dict]:
    """Integrals of windows ([(low, high), ...]) of a 1D spectrum by all three baselines, as measured and after the
    medium's subtraction, with their spread and, above 10 %, its usual cause in words. Each ``{low, high, area (the
    median of the three baselines as measured), ratio (to the first window's), sd (what the noise alone gives), measured
    {local, ends, flat}, residual {local, ends, flat} (where there is one), spread (of all of them, as a share of their
    median), says}``. Baselines: "local" a line through the stretches just outside the window, "ends" through the
    window's own ends, "flat" one line through the spectrum's quietest stretches (the integrate tool's numbers).
    Agreeing baselines measure; disagreeing ones name the window's problem."""
    bounds, found = _areas(label, windows)
    unit = float(np.median(list(found["measured"][0].values()))) or 1.
    made = []
    for place, (low, high, sd) in enumerate(bounds):
        by = {array: rows[place] for array, rows in found.items()}
        spread, says = _says(by, sd)
        area = float(np.median(list(by["measured"].values())))
        made.append(Row(low=_ppm(low), high=_ppm(high), area=_sig(area), ratio=round(area / unit, 4), sd=_sig(sd),
                        **{array: {how: _sig(value) for how, value in values.items()} for array, values in by.items()},
                        spread=spread, says=says))
    return Rows(made)


def amounts(label: str, standard, windows) -> list[dict]:
    """Mol per mol of the standard (low, high, hydrogens) of windows [(low, high, hydrogens of ONE compound), ...] from 1H
    integrals by all three baselines, as integrate gives them. The standard is integrated by the same baseline, as
    measured and after the medium's subtraction; the division by hydrogens is done here. Each ``{low, high, hydrogens,
    amount (the median of the three as measured), sd, measured {local, ends, flat}, residual {...}, spread, says,
    left_out (a baseline or array that could not be measured, with why: the others stand)}``: integrate's spread and
    words."""
    from reactionnmr.consult_tools import per_standard

    def window(given):
        low, high, hydrogens = given
        return {"low_ppm": low, "high_ppm": high, "hydrogens": hydrogens}

    found, failed = {}, []
    for residual in _arrays(label):
        x, y = spectrum(label, residual)
        array = "residual" if residual else "measured"
        for how in BASELINES:   # one baseline or array that fails (the unit's line taken by the medium's subtraction) is left out
            try:
                rows = per_standard(x, y, noise(label, residual), window(standard), [window(item) for item in windows], how, label)[1]
                found.setdefault(array, {})[how] = rows
            except ValueError as error:
                failed.append(f"{array} {how}: {error}")
    if not found.get("measured"):
        raise ValueError("; ".join(failed) or "The standard's window holds no signal.")
    made, first = [], next(iter(found["measured"].values()))
    for place, (low, high, hydrogens, _, _) in enumerate(first):
        by = {array: {how: values[place][3] for how, values in rows.items()} for array, rows in found.items()}
        amount = float(np.median(list(by["measured"].values())))
        sd = float(np.median([rows[place][4] for rows in found["measured"].values()]))
        spread, says = _says(by, sd)
        made.append(Row(low=_ppm(low), high=_ppm(high), hydrogens=hydrogens, amount=_sig(amount), sd=_sig(sd),
                        **{array: {how: _sig(value) for how, value in values.items()} for array, values in by.items()},
                        spread=spread, says=says, **({"left_out": failed} if failed else {})))
    return Rows(made)


def _lorentzians(x, y, centers, mhz: float, move_hz: float, width_hz, fitted) -> tuple[list[dict], np.ndarray, float]:
    """Lorentzian lines at ``centers`` (each free to move ``move_hz``; one full width ``width_hz`` for all, or each its own
    up to FIT_WIDEST_HZ) on a straight baseline, fitted by bounded least squares to the points ``fitted`` (a mask on x).
    Returns (lines {ppm, half (ppm), height}, the lines' sum on all of x, the residual's rms on the fitted points)."""
    from scipy.optimize import least_squares
    u, v = x[fitted], y[fitted]
    if len(u) < 3 * len(centers) + 2:
        raise ValueError("Too few points to fit these lines: widen the window or reach.")
    step = abs(float(np.median(np.diff(x))))
    middle = float(np.mean(u))
    narrowest, widest = step / 2, FIT_WIDEST_HZ / 2 / mhz
    half = min(max(float(width_hz) / 2 / mhz, narrowest), widest) if width_hz else None
    starts, lower, upper = [], [], []
    for center in centers:
        center = float(center)
        move = max(float(move_hz) / mhz, step)
        top = float(np.interp(center, x, y)) if x[0] <= center <= x[-1] else float(np.max(v))
        starts += [center, half or max(.5 / mhz, narrowest)] + [max(top, 1e-12)]
        lower += [center - move, (half * .999 if half else narrowest)] + [0.]
        upper += [center + move, (half * 1.001 if half else widest)] + [np.inf]
    starts += [float(np.median(v)), 0.]
    lower += [-np.inf, -np.inf]
    upper += [np.inf, np.inf]

    def lines(parameters, at):
        position, width, height = parameters[:-2].reshape(-1, 3).T
        return (height / (1 + ((at[:, None] - position) / width) ** 2)).sum(axis=1)

    def misfit(parameters):
        return lines(parameters, u) + parameters[-2] + parameters[-1] * (u - middle) - v

    starts = np.clip(starts, lower, upper)
    result = least_squares(misfit, starts, bounds=(lower, upper), x_scale="jac", max_nfev=200 * len(starts))
    made = [{"ppm": float(position), "half": float(width), "height": float(height)} for position, width, height in result.x[:-2].reshape(-1, 3)]
    return made, lines(result.x, x), float(np.sqrt(np.mean(result.fun ** 2)))


def _line_rows(label: str, made, sigma: float) -> list[dict]:
    """Fitted lines (ppm, half width in ppm, height) as the helpers give them: rounded, heights over ``sigma``, areas in
    integrate's units (the Lorentzian's area on the ppm axis): runs that got areas in noise x Hz spent 35,000 to 77,000
    output tokens rescaling them against known peaks."""
    entry = _entry(label)
    mhz, nucleus = entry.get("frequency_mhz"), entry["isotopes"][0]
    return Rows(Row(ppm=_ppm(line["ppm"], nucleus), hz=round(line["ppm"] * mhz, 2) if mhz else None,
                width_hz=round(2 * line["half"] * mhz, 2) if mhz else None, height=int(round(line["height"] / sigma)),
                area=_sig(np.pi * line["half"] * line["height"]))
            for line in sorted(made, key=lambda line: -line["ppm"]))


def fit_at(label: str, low: float, high: float, centers, width=None, move_hz: float = 1.) -> dict:
    """Lorentzian lines at the positions you give (``centers``, ppm) fitted with a straight baseline to a window, in a
    fraction of a second: for a multiplet whose lines you can place. Each line moves at most ``move_hz``. ``width``:
    one full width in Hz for every line, or None to fit each (up to 20 Hz). ``{"lines": [{ppm, hz, width_hz, height
    (over the noise), area (in integrate's units, as fit_lines)}], "misfit" (the residual's rms over the noise)}``. Areas
    carry fit_lines' caution."""
    entry = _entry(label)
    x, y = spectrum(label)
    keep = (x >= min(low, high)) & (x <= max(low, high))
    made, _, rms = _lorentzians(x, y, list(centers), entry.get("frequency_mhz") or 400., move_hz, width, keep)
    return Row(lines=_line_rows(label, made, noise(label)), misfit=round(rms / noise(label), 1))


def integrate_without(label: str, low: float, high: float, remove, reach_hz: float = 20., residual: bool = False) -> dict:
    """A window's integral once neighbor lines (``remove``, ppm) are fitted and subtracted: for a signal on a flank or
    partly overlapped. Lorentzians at ``remove`` are fitted to the points within ``reach_hz`` of them and outside the
    window, and the window is integrated as integrate does. ``{low, high, area (the median of the three baselines after),
    before {local, ends, flat}, after {...}, removed_share (the neighbors' fitted lines inside the window, as a share of
    its area before), removed [{ppm, width_hz, height}], misfit (of the neighbor fit, over the noise), spread, says}``."""
    from reactionnmr.consult_tools import window_areas
    entry = _entry(label)
    mhz = entry.get("frequency_mhz") or 400.
    x, y = spectrum(label, residual)
    sigma = noise(label, residual)
    low, high = min(low, high), max(low, high)
    near = np.zeros(len(x), bool)
    for ppm in remove:
        near |= np.abs(x - float(ppm)) * mhz <= reach_hz
    made, taken, rms = _lorentzians(x, y, list(remove), mhz, 1., None, near & ~((x >= low) & (x <= high)))
    before = {how: window_areas(x, y, sigma, [(low, high)], how, label)[0] for how in BASELINES}
    after = {how: window_areas(x, y - taken, sigma, [(low, high)], how, label)[0][2] for how in BASELINES}
    sd = before["local"][3]
    before = {how: found[2] for how, found in before.items()}
    spread, says = _says({"measured": after}, sd)
    area, was = float(np.median(list(after.values()))), float(np.median(list(before.values())))
    inside = (x >= low) & (x <= high)
    removed = float(np.trapezoid(taken[inside], x[inside]))   # what the neighbors' lines put inside the window
    return Row(low=_ppm(low), high=_ppm(high), area=_sig(area), before={how: _sig(value) for how, value in before.items()},
               after={how: _sig(value) for how, value in after.items()}, removed_share=round(removed / was, 3) if was else None,
               removed=[Row(ppm=line["ppm"], width_hz=line["width_hz"], height=line["height"]) for line in _line_rows(label, made, sigma)],
               misfit=round(rms / sigma, 1), spread=spread, says=says)


def fit_lines(label: str, low: float, high: float, snr: float = 6.) -> list[dict]:
    """Lorentzian lines fitted to a window of a 1D spectrum, for positions, widths and spacings; their areas are not
    amounts unless the lines are sharp and resolved (real lines are not exactly Lorentzian, and overlapped lines trade
    area in the fit). The app's deconvolution. Each ``{ppm, hz, width_hz, height (over the noise), area (in integrate's
    units: a line's area compares with an integral directly)}``."""
    from reactionnmr import deconvolution
    entry = _entry(label)
    x, y = spectrum(label)
    fitted = deconvolution.fit_lines(x, y, entry.get("frequency_mhz"), snr=max(float(snr), 3.), window=(low, high))
    return _line_rows(label, [{"ppm": line["ppm"], "half": line["width_ppm"] / 2, "height": line["height"]} for line in fitted["lines"]], noise(label))


def map_peaks(label: str, f2=None, f1=None) -> list[tuple]:
    """The maxima of a map the app counts as real (standing out of their row and column, five times the noise above
    their surroundings): (f2 ppm, f1 ppm, height over the noise, height above the surroundings over the noise, sign),
    within the boxes ``f2`` and ``f1`` ((low, high) each) when given; shifts rounded (1H 3 decimals, 13C 1), heights
    whole. map_table prints them compactly."""
    from reactionnmr.consult_tools import map_peaks as read
    if label not in _MAPS:   # a map is read once per call of the code
        entry = _entry(label)
        x, y, values = spectrum(label)
        _MAPS[label] = [Peak((_ppm(a, entry["isotopes"][0]), _ppm(b, entry["isotopes"][1]), int(round(height)), int(round(over)), sign))
                        for a, b, height, over, sign in read(x, y, values, noise(label))]
    return Rows(peak for peak in _MAPS[label] if (f2 is None or min(f2) <= peak[0] <= max(f2)) and (f1 is None or min(f1) <= peak[1] <= max(f1)))


_MAPS: dict = {}


def map_table(label: str, f2=None, f1=None, most: int = 300) -> str:
    """A map's maxima as a compact table to print, in place of map_peaks' tuples (a crude's HSQC holds 3,000): the tallest
    ``most`` within the boxes ``f2`` and ``f1`` when given, a line per f2 column (maxima within 0.005 ppm in f2 share
    one), highest f2 first: "f2 | f1 (height over the noise, sign), ..."."""
    entry = _entry(label)
    found = sorted(map_peaks(label, f2, f1), key=lambda peak: -peak[2])
    peaks, rest = sorted(found[:most], key=lambda peak: -peak[0]), found[most:]
    columns = []
    for peak in peaks:
        if columns and columns[-1][0] - peak[0] <= .005:
            columns[-1][1].append(peak)
        else:
            columns.append([peak[0], [peak]])
    signed = entry["kind"] in ("HSQC", "HMQC") or any(peak[4] == "-" for peak in peaks)
    lines = [f"{label} {entry['kind']}: the {len(peaks)} tallest of {len(found)} maxima from five times the noise, in {len(columns)} f2 columns; "
             f"{entry['isotopes'][0]} | {entry['isotopes'][1]} (height over the noise{', sign' if signed else ''})"]
    for _, members in columns:
        members.sort(key=lambda peak: -peak[2])
        top = members[0][0]
        lines.append(f"{top} | " + ", ".join(f"{peak[1]} ({peak[2]}{peak[4] if signed else ''})" for peak in members))
    if rest:
        lines.append(f"and {len(rest)} smaller maxima ({rest[-1][2]} to {rest[0][2]} times the noise): give f2 and f1 boxes, or a larger most")
    return "\n".join(lines)


def cross_peak(label: str, h: float, c: float, dh: float = .05, dc: float = 3.) -> list[tuple]:
    """map_peaks within dh and dc of (h, c), the tallest first."""
    return Rows(sorted(map_peaks(label, (h - dh, h + dh), (c - dc, c + dc)), key=lambda peak: -peak[2]))


def partners(h: float, within: float = .02) -> dict:
    """Everything the maps of the analyzed timepoint show at one 1H shift: the C-H table's rows there (with their COSY
    partners and HMBC carbons) and each map's maxima in that 1H column."""
    rows = [row for row in ch_table().get("rows", []) if abs(row["h"] - h) <= within]
    columns = {entry["label"]: map_peaks(entry["label"], (h - within, h + within)) for entry in spectra()
               if len(entry["isotopes"]) == 2 and entry.get("role") == "reaction" and not entry.get("error")}
    return Row(rows=Rows(rows), maps=Row(columns))


def open_pass(ids=None, within: float = .02, most: int = 6) -> str:
    """The closing pass, as text to print: for each 1H signal of the analyzed timepoint (``ids`` such as ["M36",
    "M81"]; by default every one the app gave no owner), each map's maxima in its 1H column (the other axis in ppm with
    the height over the noise, the tallest ``most``; a COSY's diagonal left out) and the signals of the other
    timepoints and reference tubes at the same shift. Run before the report on every signal still without a compound
    and on the signals of each compound held possible: "no cross-peak" is a result only after this."""
    wanted = {str(key).upper() for key in ids} if ids is not None else None
    table = _json("signals.json") or {"spectra": []}
    others = [(entry["timepoint"], item) for entry in table["spectra"] if entry["kind"] == "1H" and not entry["analyzed"]
              for item in entry["items"]]
    maps = [entry for entry in spectra() if len(entry["isotopes"]) == 2 and entry.get("role") == "reaction" and not entry.get("error")]
    arrays = {entry["label"]: (*spectrum(entry["label"]), noise(entry["label"])) for entry in maps}   # once a call, not once a signal
    lines = []
    for item in signals():
        if item["id"] not in wanted if wanted is not None else not item.get("needs_owner", True):
            continue
        size = f"{item['hydrogens']:.3g} H" if item.get("hydrogens") is not None else ""
        lines.append(f"{item['id']} {item['ppm']:.3f} {item.get('multiplicity') or ''} {size}".rstrip())
        outside = []
        for entry in maps:
            same = entry["isotopes"][0] == entry["isotopes"][1]
            places = DECIMALS.get(entry["isotopes"][1], 2) - (entry["isotopes"][1] == "1H")   # 1H to 2 decimals, 13C to 1
            found = [peak for peak in map_peaks(entry["label"], (item["ppm"] - within, item["ppm"] + within))
                     if not (same and abs(peak[1] - peak[0]) <= 2 * within)]
            found.sort(key=lambda peak: -peak[2])
            said = ", ".join(f"{peak[1]:.{places}f} ({peak[2]:.0f})" for peak in found[:most]) or "nothing"
            # what the picker passed over (a broad NH's cross-peak, a shoulder): the raw column's maxima from eight
            # times the noise, away from the picked ones; a ridge or a neighbor's tail can stand here too
            x, y, values, level = arrays[entry["label"]]
            inside = (x >= item["ppm"] - within) & (x <= item["ppm"] + within)
            if not inside.any():   # the map does not reach this shift: one line for every such map
                outside.append(f"{entry['label']} {entry['kind']}")
                continue
            column = np.abs(values[:, inside]).max(axis=1) / level
            apart = 4 * within if same else 1.5
            raw = []
            for place in np.argsort(-column):
                if column[place] < 8 or len(raw) == 3:
                    break
                near = [peak[1] for peak in found] + [value for value, _ in raw] + ([item["ppm"]] if same else [])
                if all(abs(y[place] - value) > apart for value in near):
                    raw.append((float(y[place]), float(column[place])))
            unpicked = "; unpicked: " + ", ".join(f"{value:.{places}f} ({height:.0f})" for value, height in raw) if raw else ""
            lines.append(f"    {entry['label']} {entry['kind']}: {said}{unpicked}")
        if outside:
            lines.append(f"    outside the map: {', '.join(outside)}")
        same = [f"{timepoint}:{other['id']}" for timepoint, other in others if abs(other["ppm"] - item["ppm"]) <= within / 2]
        if others:
            lines.append("    other tubes at this shift: " + (", ".join(same) or "none"))
    return "\n".join(lines) or "No such signal."


def _read(folder, name: str):
    path = Path(folder) / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _proton(folder) -> dict:
    """The analyzed timepoint's 1H spectrum as coverage and groups measure it: ``{"label", "x", "y", "noise", "floor"
    (what each point must pass: five times the noise, more where the medium's misfit hides), "residual", "mhz",
    "items" (its signal table)}``. The residual where the app subtracted the medium's lines (they are the app's), else
    the spectrum as measured."""
    folder = Path(folder)
    analyzed = next((entry for entry in (_read(folder, "signals.json") or {"spectra": []})["spectra"]
                     if entry["kind"] == "1H" and entry["analyzed"]), None)
    index = {entry["label"]: entry for entry in (_read(folder, "spectra.json") or {"spectra": []})["spectra"]}
    label = analyzed["label"] if analyzed else next((label for label, entry in index.items() if entry["kind"] == "1H"
                                                     and entry.get("role") == "reaction" and not entry.get("error")), None)
    if label not in index:
        raise ValueError("The workspace holds no 1H spectrum of the analyzed timepoint.")
    entry = index[label]
    residual = (folder / f"{label}.residual.npy").is_file()
    x = np.load(folder / f"{label}.x.npy")
    y = np.load(folder / (f"{label}.residual.npy" if residual else f"{label}.npy"))
    sigma = float(entry["residual_noise"] if residual and entry.get("residual_noise") else entry["noise"])
    floor = np.full(len(x), SNR * sigma)
    hidden = (entry.get("conditioning") or {}).get("hidden") or [] if residual else []
    if hidden:
        from scipy.ndimage import grey_opening
        # in the far wings of the medium's lines (misfit level up to MOST_WING times the noise) a signal stands five
        # times the noise above the residual's own baseline over 0.1 ppm: the level alone hid a 20x-noise singlet 1 ppm
        # from a hexane line; nearer the line the misfit ripples, and conditioning's level stands
        smooth = np.convolve(y, np.ones(5) / 5, mode="same")
        base = grey_opening(smooth, size=max(int(.1 / abs(float(np.median(np.diff(x))))), 3))
        for low, high, level in hidden:
            inside = (x >= low) & (x <= high)
            floor[inside] = np.clip(base[inside] + SNR * sigma, SNR * sigma, level * sigma) if level <= MOST_WING else level * sigma
    return {"label": label, "x": x, "y": y, "noise": sigma, "floor": floor, "residual": residual,
            "mhz": entry.get("frequency_mhz") or 400., "items": analyzed["items"] if analyzed else []}


def _proton_or_none(folder) -> dict | None:
    try:
        return _proton(folder)
    except ValueError:
        return None


def _lcms_coverage_lines(folder, report: dict) -> list[str]:
    """Summarize which non-background chromatography/MS components in lcms_*.json are claimed by the report."""
    folder = Path(folder)
    files = sorted(folder.glob("lcms_*.json"))
    if not files:
        return []
    entries = [e for k in ("compounds", "sets", "unknowns") for e in (report.get(k) or [])
               if isinstance(e, dict) and e.get("confidence") != "absent"]
    owners = {str(k).strip().lower(): v for k, v in (report.get("owners") or {}).items()} if isinstance(report.get("owners"), dict) else {}
    claimed_rts: list[float] = []
    claimed_masses: list[float] = []
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    for e in entries:
        for a in e.get("assignments") or []:
            if not isinstance(a, dict):
                continue
            nuc = str(a.get("nucleus") or "").strip().upper()
            if nuc in ("LC-MS", "GC-MS", "UV", "HPLC", "GC", "MS", "HRMS"):
                m = re.search(r"(\d+(?:\.\d+)?)\s*min", str(a.get("shift") or ""), re.I)
                if m:
                    claimed_rts.append(float(m.group(1)))
                elif nuc in ("LC-MS", "GC-MS", "UV", "HPLC", "GC"):
                    m2 = re.match(r"\s*(\d+(?:\.\d+)?)", str(a.get("shift") or ""))
                    if m2:
                        claimed_rts.append(float(m2.group(1)))
        for smi in ([e.get("smiles")] + [mb.get("smiles") for mb in e.get("members") or [] if isinstance(mb, dict)]):
            if smi:
                mol = Chem.MolFromSmiles(str(smi))
                if mol is not None:
                    claimed_masses.append(float(Descriptors.ExactMolWt(mol)))
    for key in owners:
        m = re.search(r"(\d+(?:\.\d+)?)", key)
        if m and ("lcms" in key or "gcms" in key or "min" in key or "chrom" in key):
            claimed_rts.append(float(m.group(1)))

    lines = []
    for fp in files:
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        comps = [c for c in (doc.get("components") or []) if not c.get("background") and not c.get("contaminant")]
        if not comps:
            continue
        unclaimed = []
        for c in comps:
            rt = float(c.get("minutes") or 0.0)
            mass = c.get("neutral_mass")
            share = c.get("uv_share") if c.get("uv_share") is not None else c.get("tic_share")
            hit_rt = any(abs(rt - crt) <= 0.06 for crt in claimed_rts)
            hit_m = isinstance(mass, (int, float)) and any(abs(float(mass) - cm) <= 0.4 for cm in claimed_masses)
            if not (hit_rt or hit_m):
                unclaimed.append((share or 0.0, c))
        unclaimed.sort(key=lambda item: -item[0])
        lines.append(f"Chromatography/MS components in {fp.name}: {len(comps) - len(unclaimed)}/{len(comps)} accounted for, {len(unclaimed)} unclaimed:")
        for share, c in unclaimed[:15]:
            lines.append(f"  [lcms {float(c['minutes']):.2f}] {c.get('line') or ''}")
    return lines


def _taken(proton, windows) -> np.ndarray:
    """The points the windows ((low, high) ppm) take, each widened down its slopes to the first valley or the floor:
    a tall line's wings stand above five times the noise far past its table range."""
    x, floor = proton["x"], proton["floor"]
    smooth = np.convolve(proton["y"], np.ones(5) / 5, mode="same")
    taken = np.zeros(len(x), bool)
    for low, high in windows:
        start, end = (int(place) for place in np.searchsorted(x, [min(low, high), max(low, high)]))
        if start >= len(x) or end <= 0:
            continue
        end = min(max(end, start + 1), len(x))
        while start > 0 and floor[start - 1] < smooth[start - 1] <= smooth[start]:
            start -= 1
        while end < len(x) and floor[end] < smooth[end] <= smooth[end - 1]:
            end += 1
        taken[start:end] = True
    return taken


def _split(proton, smooth, start: int, end: int) -> list[tuple]:
    """A stretch above the floor cut at its deepest valley (below 70 % of the lower top beside it) until each piece is
    at most MOST_REGION_HZ wide: in a crowded crude one stretch ran 0.9 ppm."""
    x = proton["x"]
    if abs(x[end - 1] - x[start]) * proton["mhz"] <= MOST_REGION_HZ or end - start < 5:
        return [(start, end)]
    part = smooth[start:end]
    left, right = np.maximum.accumulate(part), np.maximum.accumulate(part[::-1])[::-1]
    depth = part[1:-1] / np.maximum(np.minimum(left[:-2], right[2:]), 1e-12)
    place = int(np.argmin(depth))
    if depth[place] > .7:
        return [(start, end)]
    return _split(proton, smooth, start, start + place + 1) + _split(proton, smooth, start + place + 1, end)


def _regions(proton, taken) -> list[dict]:
    """Each stretch of three or more points above the floor that ``taken`` leaves, cut at its valleys (``_split``):
    ppm of its top, bounds, height over the noise, area (values x ppm), and ``flank``. Beside a taken point the height
    is counted from the stretch's value at that edge (the higher such edge), the line taken there being what it
    stands on; a stretch that rises less than five times the noise over it is that line's slope (``flank``), not a
    signal. On a crowded crude, regions a report was answered with had their top at the edge of an assigned line, and
    a 25x-noise bump on a 200x-noise foot read as 230x."""
    x, y = proton["x"], proton["y"]
    up = np.concatenate(([0], ((y > proton["floor"]) & ~taken).astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(up))
    step = abs(float(np.median(np.diff(x))))
    smooth = np.convolve(y, np.ones(5) / 5, mode="same")
    found = []
    for start, end in ((a, b) for first, last in zip(edges[::2], edges[1::2]) for a, b in _split(proton, smooth, first, last)):
        if end - start < 3:   # a lone point over the floor is noise
            continue
        top = start + int(np.argmax(y[start:end]))
        beside = [float(y[start])] * bool(start > 0 and taken[start - 1]) + [float(y[end - 1])] * bool(end < len(x) and taken[end])
        height = (float(y[top]) - max(beside, default=0.)) / proton["noise"]
        found.append({"ppm": round(float(x[top]), 4), "low": round(float(x[start]), 4), "high": round(float(x[end - 1]), 4),
                      "height_snr": round(height, 1), "area": float(np.sum(y[start:end])) * step, "flank": bool(beside) and height < SNR})
    return found


def _owned(proton) -> list[tuple]:
    """The windows of the lines the app owns: each owned line of the signal table."""
    reach = 1. / proton["mhz"]   # 1 Hz either side; _taken widens it down the line's slopes
    return [(line["ppm"] - reach, line["ppm"] + reach) for item in proton["items"] if isinstance(item.get("lines"), list)
            for line in item["lines"] if line.get("owner")]


def _top(proton, ppm: float) -> tuple[int, float]:
    """(index, half width at half height in ppm) of the line at ``ppm``: the highest point within two points of it,
    and the narrower of its two sides measured down to half its height or to the first valley."""
    x, y = proton["x"], proton["y"]
    place = min(int(np.searchsorted(x, ppm)), len(x) - 1)
    low, high = max(place - 2, 0), min(place + 3, len(x))
    top = low + int(np.argmax(y[low:high]))
    half, sides = y[top] / 2, []
    for way in (-1, 1):
        at = top
        while 0 < at + way < len(x) - 1 and half < y[at + way] < y[at]:
            at += way
        sides.append(abs(at - top) + 1)
    return top, min(sides) * abs(float(np.median(np.diff(x))))


def _on_flanks(proton, taken, held, others) -> list[tuple]:
    """(start, end) of each line of the table that stands on the flank of a held line: a line of ``others`` (ppm) in
    the ``taken`` points, outside every held line's own top, found by subtracting the held lines' fitted Lorentzians
    (``held``: ppm of each line held; height and width measured at its top) and looking at what is left. It is a line
    of its own where what is left stands five times the noise and ``FLANK_MISFIT`` times the fitted wing; its stretch
    runs down what is left to the first valley or the floor. On a crowded crude a tert-butyl singlet at 1.31 ppm, 6,600
    times the noise, stood in a flank entry of the standard's 1.37 ppm line and was invisible."""
    x, floor = proton["x"], proton["floor"]
    tops = [_top(proton, ppm) for ppm in held]
    wing = np.zeros(len(x))
    for top, width in tops:
        wing += proton["y"][top] * width ** 2 / ((x - x[top]) ** 2 + width ** 2)
    rest = np.convolve(proton["y"] - wing, np.ones(3) / 3, mode="same")
    made = []
    for ppm in others:
        place, _ = _top(proton, ppm)
        place = max(place - 2, 0) + int(np.argmax(rest[max(place - 2, 0):place + 3]))   # the top of what is left
        if not taken[place] or any(abs(x[place] - x[top]) <= 2 * width for top, width in tops):
            continue
        if rest[place] < max(floor[place], FLANK_MISFIT * wing[place]):
            continue
        start, end = place, place + 1
        while start > 0 and floor[start - 1] < rest[start - 1] <= rest[start]:
            start -= 1
        while end < len(x) and floor[end] < rest[end] <= rest[end - 1]:
            end += 1
        made.append((start, end))
    return made


def _spans(entry, nucleus: str, reach: float) -> list[tuple]:
    """(low, high) of each assignment of a nucleus: a range as written ("1.99-2.21 m"), else the shift either side."""
    made = []
    for given in entry.get("assignments") or []:
        if not isinstance(given, dict) or nucleus not in str(given.get("nucleus")):
            continue
        text = str(given.get("shift") or "")
        wide = re.match(r"\s*(-?\d+\.?\d*)\s*(?:-|to|–)\s*(-?\d+\.?\d*)", text)
        one = re.search(r"-?\d+\.?\d*", text)
        if wide:
            made.append((min(float(wide.group(1)), float(wide.group(2))) - reach, max(float(wide.group(1)), float(wide.group(2))) + reach))
        elif one:
            made.append((float(one.group()) - reach, float(one.group()) + reach))
    return made


LINES_OF = {"s": 0, "d": 1, "t": 2, "q": 3, "p": 4, "quint": 4, "sext": 5, "sept": 6}   # equal couplings a letter stands for
COUPLINGS = re.compile(r"(?:\bJ\s*=?\s*)?(\d+(?:\.\d+)?(?:\s*[/,]\s*\d+(?:\.\d+)?)*)(?=\s*Hz)|\bJ\s*=?\s*(\d+(?:\.\d+)?(?:\s*[/,]\s*\d+(?:\.\d+)?)*)")
LINE_HZ, MULTIPLET_HZ = 1., 3.   # half a window around a written line; around a multiplet whose couplings are not written


def _half_width_hz(text: str) -> float:
    """Half the width in Hz of the 1H multiplet an assignment writes ("7.54 d, 8.4 Hz, 4 H": 4.2 + ``LINE_HZ``): its
    letters times its couplings; ``MULTIPLET_HZ`` for "m", a broad line or couplings not written."""
    found = re.match(r"\s*-?\d+\.?\d*\s*(br\.?\s*)?([a-z]+)", text)
    if not found:
        return MULTIPLET_HZ
    letters = found.group(2)
    counts = [LINES_OF[letters]] if letters in LINES_OF else [LINES_OF[letter] for letter in letters] if set(letters) <= set("dtq") else None
    couplings = [float(value) for match in COUPLINGS.finditer(text[found.end():]) for value in re.split(r"\s*[/,]\s*", match.group(1) or match.group(2))]
    if counts is None or counts != [0] and len(couplings) < len(counts):
        return MULTIPLET_HZ
    half = sum(count * value for count, value in zip(counts, couplings)) / 2 + LINE_HZ
    return max(half, MULTIPLET_HZ) if found.group(1) else half


def _claimed(entry, items: dict, mhz: float) -> tuple[set[str], list[tuple]]:
    """(the table ids a report entry holds, the 1H windows it holds beyond them): the signals it names; for each 1H
    assignment that names none, a range as written, else the table entry nearest its shift within ``NEAREST_PPM`` and
    the written multiplet's own width around the shift (``_half_width_hz``; ``_taken`` widens a window down the
    lines' slopes). A fixed 0.02 ppm either side of every shift hid lines that close to an assigned one."""
    ids, windows = _named(entry) & set(items), []
    for given in entry.get("assignments") or []:
        if not isinstance(given, dict) or "1H" not in str(given.get("nucleus")) or str(given.get("signal") or "").strip().upper() in items:
            continue
        text = str(given.get("shift") or "")
        if not re.match(r"\s*-?\d", text):   # a note first ("m (centre 2.640)", "~4.15"): the numbers in it
            text = text[re.search(r"-?\d|$", text).start():]
        wide = re.match(r"\s*(-?\d+\.?\d*)\s*(?:-|to|–)\s*(-?\d+\.?\d*)", text)
        one = re.match(r"\s*(-?\d+\.?\d*)", text)
        if wide:
            windows.append((float(wide.group(1)), float(wide.group(2))))
        elif one:
            shift, reach = float(one.group(1)), _half_width_hz(text) / mhz
            near = min(items.values(), key=lambda item: abs(item["ppm"] - shift), default=None)
            if near is not None and abs(near["ppm"] - shift) <= NEAREST_PPM:
                ids.add(near["id"])
            windows.append((shift - reach, shift + reach))
    return ids, windows


def _named(entry) -> set[str]:
    """The signal ids an entry of a report or draft names: its ``signals`` and its assignments' ``signal``."""
    given = entry.get("signals") or []
    text = " ".join([given] if isinstance(given, str) else [str(value) for value in given])
    text += " " + " ".join(str(item.get("signal") or "") for item in entry.get("assignments") or [] if isinstance(item, dict))
    return {found.upper() for found in re.findall(r"(?<![\w:])M\d+\b", text)}


def _assigned(entry) -> str:
    """For a compound held certain or probable whose assignments fall short of its structure: "<name>: 3 of 5 distinct
    carbons and 2 of 4 hydrogen-bearing positions assigned"; "" otherwise (coverage, and the app's checks of a report)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(str(entry.get("smiles") or "")) if entry.get("smiles") else None
    if mol is None or entry.get("confidence") not in ("certain", "probable"):
        return ""
    c13, h1 = _spans(entry, "13C", .3), _spans(entry, "1H", .02)
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    distinct = {ranks[atom.GetIdx()] for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6}
    bearing = {ranks[atom.GetIdx()] for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs()}
    if len(c13) >= len(distinct) and len(h1) >= len(bearing):
        return ""
    return f"{entry.get('name')}: {len(c13)} of {len(distinct)} distinct carbons and {len(h1)} of {len(bearing)} hydrogen-bearing positions assigned"


MAP_KEY = re.compile(r"(-?\d+(?:\.\d+)?)\s*[/|]\s*(-?\d+(?:\.\d+)?)")


def _map_key(key) -> tuple[float, float] | None:
    """(1H, 13C) of an owners key that names a cross-peak, as the checks print it ("hsqc 3.27/35.5") or map_table does
    ("3.270 | 35.5"); None for a key that names a 1H signal."""
    found = MAP_KEY.search(str(key))
    return (float(found.group(1)), float(found.group(2))) if found else None


def _draft(folder, report) -> dict:
    return json.loads((Path(folder) / report).read_text(encoding="utf-8")) if isinstance(report, str) else report


def _unused(folder, report) -> tuple[list[dict], dict]:
    """(the unused 1H regions, largest first; what was measured) of a report or light draft (or its file's name in
    ``folder``), for ``coverage`` and the app's checks of a report (``closing``): the 1H regions of the analyzed
    spectrum above five times the noise in the arrays (the residual where the medium was subtracted) once the ranges of
    the signals it names or assigns (``_claimed``) and the lines the app owns are taken out, with the slopes of those
    lines and their 13C satellites; a line of the table on such a slope stays in (``_on_flanks``). Each region
    ``{"ppm", "low", "high", "height_snr", "area_share" (of the 1H area the app does not own), "spectrum", "ids" (the
    signal table's entries there, [] for none), "named_by": {table id there: the entry that names it}}``."""
    folder = Path(folder)
    report = _draft(folder, report)
    proton = _proton(folder)
    entries = [entry for key in ("compounds", "sets", "unknowns") for entry in report.get(key) or [] if isinstance(entry, dict)]
    owners = report.get("owners") if isinstance(report.get("owners"), dict) else {}
    keys = [str(key).strip() for key in owners if not _map_key(key)]   # "M12", "1.315" or a checks item's id "unused 1.315"
    entries.append({"name": "owners", "signals": [key for key in keys if re.search(r"(?<![\w:])M\d+\b", key.upper())],
                    "assignments": [{"nucleus": "1H", "shift": found.group()} for key in keys
                                    if not re.search(r"M\d+", key.upper()) and (found := re.search(r"-?\d+\.\d+|-?\d+", key))]})
    items = {item["id"]: item for item in proton["items"]}
    named, windows, by = set(), [], {}
    for entry in entries:
        ids, more = _claimed(entry, items, proton["mhz"])
        named |= ids
        windows += more
        for key in ids:
            by.setdefault(key, str(entry.get("name") or entry.get("fragment") or "an entry"))
    # a signal named that stands on a taller neighbor's flank (``flank_of``, ``_flanks``) takes no range of its own: its
    # points are the neighbor's slope, taken with the neighbor where the neighbor is held, and its range can run over
    # another compound's line. Its own lines are held all the same (a flank line named by its id was never closed: the
    # case of a tert-butyl singlet at 1.31), and a region left that holds one of them is its own (below: in one run four
    # unknowns' signals stayed open until the run re-assigned them by shift)
    every = set(named)
    flank_lines = [line["ppm"] for key in named if items[key].get("flank_of") and isinstance(items[key].get("lines"), list)   # a table
                   for line in items[key]["lines"] if isinstance(line, dict)]   # saved before its lines were kept gives their number
    named = {key for key in named if not items[key].get("flank_of")}
    owned = _taken(proton, _owned(proton))
    taken = owned | _taken(proton, [tuple(items[key]["range_ppm"]) for key in named] + windows)
    # held: the app's lines, every line of a signal named, and every line inside a window an assignment writes; any
    # other line of the table in the points taken (on a slope, or inside a neighbor entry's range) may be one of its own
    lines = [(line["ppm"], bool(line.get("owner")) or item["id"] in every or any(min(window) <= line["ppm"] <= max(window) for window in windows))
             for item in proton["items"] if isinstance(item.get("lines"), list) for line in item["lines"]]   # a table saved before
    # its lines were kept gives their number
    for start, end in _on_flanks(proton, taken, [ppm for ppm, held in lines if held], [ppm for ppm, held in lines if not held]):
        taken[start:end] = False
    free = sum(region["area"] for region in _regions(proton, owned)) or 1.
    x, mhz = proton["x"], proton["mhz"]
    # a line the draft or the app holds brings its 13C satellites (0.55 % each, half of 1J(CH) either side): they are
    # its owner's, not a compound missing
    parents = [item for item in proton["items"] if item.get("snr") and taken[min(int(np.searchsorted(x, item["ppm"])), len(x) - 1)]]
    regions, satellites, flanks = [], [], 0
    for region in _regions(proton, taken):
        if region.pop("flank") or any(region["low"] <= ppm <= region["high"] for ppm in flank_lines):
            flanks += 1
            continue
        parent = max((item for item in parents if 50 <= abs(item["ppm"] - region["ppm"]) * mhz <= 115
                      and .002 <= region["height_snr"] / item["snr"] <= .015), key=lambda item: item["snr"], default=None)
        inside = sorted((item for item in proton["items"] if item["range_ppm"][0] <= region["high"] and item["range_ppm"][1] >= region["low"]),
                        key=lambda item: (not min(item["range_ppm"]) <= region["ppm"] <= max(item["range_ppm"]), abs(item["ppm"] - region["ppm"])))
        region.update(area_share=round(region.pop("area") / free, 5), spectrum=proton["label"] + (" residual" if proton["residual"] else ""),
                      ids=[item["id"] for item in inside], named_by={item["id"]: by[item["id"]] for item in inside if item["id"] in by})
        (satellites if parent else regions).append(dict(region, satellite_of=parent["id"]) if parent else region)
    regions.sort(key=lambda region: -region["area_share"])
    return regions, {"label": proton["label"], "residual": proton["residual"], "named": len(named), "satellites": satellites, "flanks": flanks}


def _why(region) -> str:
    """Why nothing claims an unused region, in words for coverage and the app's checks."""
    named = region.get("named_by") or {}
    by = "; ".join(f"{key} is named by {name}" for key, name in named.items())
    free = [key for key in region["ids"] if key not in named]
    if free:
        return f"no entry names {' or '.join(free)}" + (f" ({by})" if by else "")
    if named:
        return f"{by}, but its table range misses this region's top at {region['ppm']:.3f}: an assignment with this shift claims it"
    return "no table entry here: an assignment with this shift, or an owners key, claims it"


def coverage(report) -> str:
    """What a draft leaves out, measured on the spectra, as text to print. ``report``: a light draft ({"compounds":
    [{"name", "smiles", "signals": ["M12", ...]}], "sets": [...]}) or the full report, or the name of its JSON file in
    the workspace. First, per compound held certain or probable, its distinct carbons and hydrogen-bearing positions
    against the 13C and 1H assignments it has. Then what the 1H arrays still hold above five times the noise once the
    signals the draft names, its 1H shifts and the lines the app owns are taken out, largest first by area, with the
    signal table's entry there and why nothing claims it; then the 13C lines and HSQC cross-peaks no entry uses, the
    tallest first. Each unused region belongs to a compound not yet found, or to one found and not fully assigned.

    What claims a 1H region, for compounds, sets and unknowns alike: a signal id the entry names (in ``signals`` or an
    assignment's ``signal``) takes that signal's table range; an assignment's shift takes the range written ("1.99-2.21
    m") or the written multiplet's width around the shift, and the table entry nearest it; a signal on a taller line's
    flank takes no range of its own, but a region whose top lies in its range is its own; ``owners`` keys ("M12",
    "1.315" or a checks item's id) claim as a signal id or a shift does. A cross-peak is used by a 13C assignment within
    0.3 ppm and a 1H assignment within 0.02 ppm, or by its 1H signal named."""
    report = _draft(FOLDER, report)
    lines, carbons, hydrogens, named = [], [], [], set()
    for entry in (report.get("compounds") or []) + (report.get("sets") or []) + (report.get("unknowns") or []):
        carbons += _spans(entry, "13C", .3)
        hydrogens += _spans(entry, "1H", .02)
        named |= _named(entry)
        lines += [said for said in [_assigned(entry)] if said]
    if _proton_or_none(FOLDER) is None:
        lines.append("No 1H spectrum in the workspace (chromatography / MS-only coverage):")
        lines += _lcms_coverage_lines(FOLDER, report) or ["  No chromatography/MS components found in workspace."]
        return "\n".join(lines)
    regions, made = _unused(FOLDER, report)
    lines.append(f"1H regions no compound uses ({len(regions)}, {100 * sum(region['area_share'] for region in regions):.1f} % of the 1H area the "
                 f"app does not own), measured on {made['label']}{' after the medium was subtracted' if made['residual'] else ''} once the "
                 f"{made['named']} signals named, the 1H shifts assigned and the app's own lines are out; largest first:")
    for region in regions[:MOST_LISTED]:
        broad = " broad" if region["high"] - region["low"] > .2 else ""   # no valley to cut it at: a hump or the baseline
        why = "none named" if region["ids"] and not region.get("named_by") else _why(region)   # not the ids again
        lines.append(f"  {region['ppm']:.3f} ({region['low']:.3f}-{region['high']:.3f}){broad}: {region['height_snr']:.0f}x noise, "
                     f"{100 * region['area_share']:.2f} % [{', '.join(region['ids']) or 'no table entry'}]: {why}")
    if len(regions) > MOST_LISTED:
        rest = regions[MOST_LISTED:]
        lines.append(f"  and {len(rest)} smaller ({100 * sum(region['area_share'] for region in rest):.2f} % together)")
    if made["flanks"]:
        lines.append(f"Left out as slopes of lines held (top at the edge beside the line): {made['flanks']}")
    if made["satellites"]:
        by = {}
        for region in made["satellites"]:
            by.setdefault(region["satellite_of"], []).append(f"{region['ppm']:.3f}")
        lines.append("Left out as 13C satellites of lines held, by the line: " + "; ".join(f"{key} {' '.join(ppms)}" for key, ppms in by.items()))

    def used(value, kept):
        return any(low <= value <= high for low, high in kept)

    reaction = [entry for entry in spectra(peaks=True) if entry.get("role") == "reaction" and not entry.get("error")]
    free = []
    for entry in reaction:
        if entry["kind"] == "13C" and entry.get("peaks"):
            x, y = spectrum(entry["label"])
            free += [(peak["ppm"], float(np.interp(peak["ppm"], x, y)) / noise(entry["label"])) for peak in entry["peaks"] if not used(peak["ppm"], carbons)]
    lines.append(f"13C lines no compound uses ({len(free)}), the tallest first: " + ", ".join(
        f"{ppm:.1f} ({height:.0f}x)" for ppm, height in sorted(free, key=lambda pair: -pair[1])))
    rows = [row for row in ch_table().get("rows", []) if row.get("c") is not None and not row.get("residue")
            and not used(row["c"], carbons) and not used(row["h"], hydrogens) and str(row.get("signal") or "").upper() not in named]
    maps = [entry["label"] for entry in reaction if entry["kind"] == "HSQC"]

    def height(row):
        return max((peak[2] for label in maps for peak in cross_peak(label, row["h"], row["c"], .02, .5)), default=0.)

    sized = sorted(((height(row), row) for row in rows), key=lambda pair: -pair[0])
    lines.append(f"HSQC cross-peaks no compound uses ({len(rows)}), the tallest first: " + ", ".join(
        f"{row['h']:.2f}/{row['c']:.1f} {row['kind']}" + (f" [{row['signal']}]" if row.get("signal") else "") for _, row in sized))
    return "\n".join(lines)


def _couplings(proton, item) -> list[float]:
    """A multiplet's couplings in Hz: the table's, else the spacings of its two to four lines standing five times the
    noise out of their surroundings in the arrays (a d, dd, t or q the table left without them)."""
    from scipy.signal import find_peaks
    given = [float(value) for value in item.get("couplings_hz") or [] if value]
    if given:
        return given
    x = proton["x"]
    inside = np.flatnonzero((x >= min(item["range_ppm"])) & (x <= max(item["range_ppm"])))
    if len(inside) < 5:
        return []
    tops, _ = find_peaks(proton["y"][inside], prominence=SNR * proton["noise"])
    if not 2 <= len(tops) <= 4:
        return []
    hz = sorted(float(x[inside[place]]) * proton["mhz"] for place in tops)
    return sorted({round(b - a, 1) for place, a in enumerate(hz) for b in hz[place + 1:] if 2 <= b - a <= 20})


def _at(items, ppm: float):
    """The narrowest table entry whose range holds ``ppm``, or None."""
    holding = [item for item in items if min(item["range_ppm"]) - .002 <= ppm <= max(item["range_ppm"]) + .002]
    return min(holding, key=lambda item: abs(item["range_ppm"][1] - item["range_ppm"][0]), default=None)


def _groups(folder) -> list[dict]:
    """``groups``' groups, the largest summed area first: ``{"members": [{"ppm", "item" (the table's entry there or
    None)}], "links": [(ppm, ppm, why)], "area", "hydrogens", "ratio"}``."""
    from reactionnmr.consult_tools import map_peaks as read
    folder = Path(folder)
    proton = _proton(folder)
    items = proton["items"]
    pairs = []   # (ppm, ppm, why, reach, strength)

    def stands(ppm, reach):
        inside = (proton["x"] >= ppm - reach) & (proton["x"] <= ppm + reach)
        return bool(np.any(proton["y"][inside] > proton["floor"][inside]))

    timepoint = next((entry["timepoint"] for entry in (_read(folder, "signals.json") or {"spectra": []})["spectra"]
                      if entry["kind"] == "1H" and entry["analyzed"]), None)
    for entry in (_read(folder, "spectra.json") or {"spectra": []})["spectra"]:
        if entry["kind"] != "COSY" or entry.get("error") or entry.get("role") != "reaction" or str(entry.get("timepoint") or "").split()[:1] != [timepoint]:
            continue
        f2, f1 = np.load(folder / f"{entry['label']}.x.npy"), np.load(folder / f"{entry['label']}.y.npy")
        reach = 1.5 * max(abs(float(np.median(np.diff(f2)))), abs(float(np.median(np.diff(f1)))))   # a cross-peak's place is a grid point
        shift = (entry.get("referencing") or {}).get("offset_ppm", {}).get("1H", 0.)
        peaks = [(a + shift, b + shift, height) for a, b, height, *_ in read(f2, f1, np.load(folder / f"{entry['label']}.npy"), entry["noise"])
                 if abs(a - b) > 2 * reach]
        # kept only with its mirror across the diagonal (a t1 ridge or noise stands on one side), as strong as the weaker,
        # and with a 1D signal at both ends: t1 noise rows put mirrored maxima where the 1H spectrum holds nothing
        f2s, f1s, heights = (np.array([peak[place] for peak in peaks], dtype=float) for place in range(3))
        for a, b, height in peaks:
            if a <= b:
                continue
            across = heights[(np.abs(f2s - b) <= reach) & (np.abs(f1s - a) <= reach)]   # a crude's 7,600 maxima: one array test each, not 50 M
            mirror = float(across.max()) if len(across) else 0.
            if mirror and stands(a, reach) and stands(b, reach):
                pairs.append((a, b, "COSY", reach, min(height, mirror)))
    # couplings read on a multiplet near the noise are noise's spacings
    free = [item for item in items if item.get("needs_owner", True) and (item.get("snr") or 0) >= 4 * SNR]
    couplings = {item["id"]: [value for value in _couplings(proton, item) if value >= SHARED_J_HZ] for item in free}
    for place, one in enumerate(free):
        for other in free[place + 1:]:
            for a in couplings[one["id"]]:
                for b in couplings[other["id"]]:
                    # one coupling partner only: a value three multiplets share within 0.5 Hz links none of them
                    if abs(a - b) <= SAME_J_HZ and sum(any(abs(value - (a + b) / 2) <= SAME_J_HZ for value in values) for values in couplings.values()) == 2:
                        pairs.append((one["ppm"], other["ppm"], f"J {(a + b) / 2:.1f}", .002, 0.))
    nodes = []   # one place in the 1H spectrum: [ppm, reach]

    def node(ppm, reach):
        for number, (at, near) in enumerate(nodes):
            if abs(at - ppm) <= max(reach, near):
                return number
        nodes.append([ppm, reach])
        return len(nodes) - 1

    links = [(node(a, reach), node(b, reach), why, strength) for a, b, why, reach, strength in pairs]
    parent, size, kept = list(range(len(nodes))), [1] * len(nodes), []

    def root(number):
        while parent[number] != number:
            parent[number] = parent[parent[number]]
            number = parent[number]
        return number

    # the strongest links first, and none that would make a group of more than MOST_MEMBERS places: in a crowded crude
    # overlapping multiplets chain every spin system into one
    for one, other, why, _ in sorted(links, key=lambda link: -link[3]):
        a, b = root(one), root(other)
        if a != b and size[a] + size[b] <= MOST_MEMBERS:
            parent[a], size[b] = b, size[a] + size[b]
        if root(one) == root(other):
            kept.append((one, other, why))
    found = {}
    for number in range(len(nodes)):
        found.setdefault(root(number), []).append(number)
    made = []
    for numbers in found.values():
        members = sorted(({"ppm": nodes[number][0], "item": _at(items, nodes[number][0])} for number in numbers), key=lambda member: -member["ppm"])
        held = {member["item"]["id"]: member["item"] for member in members if member["item"]}
        if len(members) < 2 or (held and all(not item.get("needs_owner", True) for item in held.values()) and len(held) == len(members)):
            continue   # one place, or only signals the app owns
        areas = [abs(item.get("area") or 0.) for item in held.values()]
        smallest = min((area for area in areas if area > 0), default=0.)
        ratios = [area / smallest for area in areas] if smallest and len(areas) > 1 else []
        whole = bool(ratios) and min(areas) > 0 and max(ratios) <= 9.5 and all(abs(value - round(value)) <= .15 * round(value) for value in ratios)
        made.append({"members": members, "links": sorted({(nodes[one][0], nodes[other][0], why) for one, other, why in kept if root(one) == root(numbers[0])}),
                     "area": sum(areas), "hydrogens": sum(item.get("hydrogens") or 0. for item in held.values()) or None,
                     "ratio": ":".join(str(round(value)) for value in ratios) if whole else None})
    made.sort(key=lambda group: -group["area"])
    return made


def _groups_text(found) -> list[str]:
    lines = []
    for number, group in enumerate(found, 1):
        members = ", ".join(f"{member['ppm']:.3f}" + (f" {member['item']['id']}" + ("" if member["item"].get("needs_owner", True) else " (the app's)")
                                                      if member["item"] else " (no table entry)") for member in group["members"])
        joined = ", ".join(f"{a:.2f}-{b:.2f} {why}" for a, b, why in group["links"])
        size = f"area {group['area']:.4g}" + (f" = {group['hydrogens']:.3g} H" if group["hydrogens"] else "")
        lines.append(f"G{number}: {members} | {joined} | {size}" + (f", entries in ratio {group['ratio']}" if group["ratio"] else ""))
    return lines


def groups() -> str:
    """The free signals grouped as one compound's might be, as text to print: places of the analyzed 1H spectrum
    linked by a COSY cross-peak seen on both sides of the diagonal, or by a coupling of 9 Hz or more that exactly two
    multiplets share within 0.5 Hz (the table's, else the spacings of the arrays' lines); each group with its places
    and their table entries, the links, the entries' summed area (hydrogens in the unit) and their whole-number ratio
    where they have one. Groups of the app's own signals alone are left out. A starting point: a group can join two
    compounds' signals or miss one."""
    if _proton_or_none(FOLDER) is None:
        return "No 1H spectrum in the workspace (use app.components() and app.lcms_run() for chromatography/MS data)."
    return "\n".join(_groups_text(_groups(FOLDER))) or "No two free signals are linked."


def residues(ppm: float, nucleus: str = "1H", within: float | None = None) -> list[dict]:
    """The residue table's compounds (measured shifts of common solvents and impurities in this NMR solvent,
    residues.json) with a line within ``within`` ppm of ``ppm`` (0.05 for 1H, 1 for 13C)."""
    within = within if within is not None else .05 if nucleus == "1H" else 1.
    found = []
    for compound in (_json("residues.json") or {}).get("compounds", []):
        lines = compound["1H"] if nucleus == "1H" else compound["13C"]
        near = [line for line in lines if abs(line["ppm"] - ppm) <= within]
        if near:
            found.append(Row(compound, near=near))
    return Rows(found)


def reported(structure: str = "") -> list[dict]:
    """Shifts reported for a compound. No argument or a listed compound's label ("C3"): reported.json, the measured
    spectra nmrshiftdb2 holds for the listed compounds and the data the chemist pasted for them. A SMILES: the measured
    spectra nmrshiftdb2 holds for that exact structure, listed or not ([] when it holds none). Another laboratory's
    values, most without a recorded solvent: information, not constraints."""
    listed = (_json("reported.json") or {}).get("compounds", [])
    if not structure or any(entry["label"] == structure for entry in listed):
        return Rows(entry for entry in listed if structure in ("", entry["label"]))
    from . import reported as table
    return Rows(Row(row) for row in table.measured(structure))


def components(timepoint: str = "T1") -> dict:
    """The app's reading of one timepoint's LC-MS run (lcms_<T>.json): its components (time, UV share and maximum,
    neutral mass, the ions that agree on it) and the peaks no listed compound explains."""
    found = _json(f"lcms_{timepoint}.json")
    if found is None:
        raise ValueError(f"No LC-MS run of {timepoint} in the workspace.")
    return found


def lcms_run(timepoint: str = "T1") -> dict:
    """The raw run of a timepoint: ``{"detectors": [{name, kind ("MS" or a UV channel), polarity, time_min, labels
    (m/z or nm), data [time, label]}], "array": the diode array or None}``, as the app's LC-MS reader unpacks it."""
    from reactionnmr import lcms
    path = FOLDER / f"lcms_{timepoint}.traces.npz"
    if not path.is_file():
        raise ValueError(f"No LC-MS traces of {timepoint} in the workspace.")
    return lcms.unpack(path.read_bytes())


def _detector(timepoint, polarity):
    found = [item for item in lcms_run(timepoint)["detectors"] if item["kind"] == "MS" and item.get("polarity") in (None, polarity)]
    if not found:
        raise ValueError(f"No {polarity} mass signal in the run of {timepoint}.")
    return found[0]


def ion_trace(timepoint: str, mz: float, polarity: str = "+", tolerance: float = .3):
    """(minutes, signal) of one m/z within ``tolerance``: an extracted-ion chromatogram."""
    from reactionnmr import lcms
    return lcms.ion_trace(_detector(timepoint, polarity), mz, tolerance)


def mass_spectrum(timepoint: str, minutes: float, polarity: str = "+", reach: float = .005):
    """(m/z, mean intensity) of the spectra within ``reach`` min of ``minutes`` (no background taken off)."""
    from reactionnmr import lcms
    detector = _detector(timepoint, polarity)
    return np.asarray(detector["labels"], dtype=float), lcms.spectrum_at(detector["time_min"], detector["data"], minutes, reach)


def uv_spectrum(timepoint: str, minutes: float, reach: float = .005):
    """(nm, mean absorbance) of the diode array within ``reach`` min of ``minutes``."""
    from reactionnmr import lcms
    array = lcms_run(timepoint)["array"]
    if array is None:
        raise ValueError(f"The run of {timepoint} has no diode array.")
    return np.asarray(array["labels"], dtype=float), lcms.spectrum_at(array["time_min"], array["data"], minutes, reach)


def plot(label: str, low: float, high: float, scale: float = 1., residual: bool = False, path: str = "figure.png") -> str:
    """Draw a window of a 1D spectrum (highest shift left) with the signal table's ranges marked, and save it as
    ``figure.png``, which comes back as a picture. ``scale`` > 1 cuts the tallest line to see small ones."""
    return plot_windows(label, [(low, high)], scale, residual, path)


def plot_windows(label: str, windows, scale: float = 1., residual: bool = False, path: str = "figure.png") -> str:
    """Several windows ([(low, high), ...], up to 12) of a 1D spectrum in one picture (figure.png), each panel as plot
    draws one, at its own vertical scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    windows = list(windows)
    if not 1 <= len(windows) <= MOST_WINDOWS:
        raise ValueError(f"Give 1 to {MOST_WINDOWS} windows.")
    x, y = spectrum(label, residual)
    y = y / noise(label, residual)
    across = 1 if len(windows) == 1 else min(3, len(windows))
    down = -(-len(windows) // across)
    figure, axes = plt.subplots(down, across, figsize=(10, 4) if across == 1 else (5 * across, 3 * down), dpi=100, squeeze=False)
    for axis in axes.flat[len(windows):]:
        axis.set_visible(False)
    items = signals()
    for axis, (low, high) in zip(axes.flat, windows):
        low, high = min(low, high), max(low, high)
        keep = (x >= low) & (x <= high)
        if not keep.any():
            raise ValueError(f"{label} holds no point from {low} to {high} ppm.")
        axis.plot(x[keep], y[keep], lw=.7, color="k")
        top = float(np.max(y[keep])) / max(scale, 1.)
        axis.set_ylim(-.05 * top, 1.05 * top)
        for item in items:
            if low <= item["ppm"] <= high:
                axis.axvspan(*item["range_ppm"], color="tab:blue", alpha=.12)
                axis.text(item["ppm"], top, item["id"], fontsize=7, ha="center", va="top")
        axis.set_xlim(high, low)
        axis.set_xlabel(f"{label} ppm")
        axis.set_ylabel("times the noise")
    figure.tight_layout()
    figure.savefig(FOLDER / path)
    plt.close(figure)
    return str(path)


def integrate_2d(label: str, pairs, box=None) -> list[dict]:
    """2D cross-peak volumes at pairs [(f2, f1), ...] with ridge removal, ROE/exchange sign separation and symmetry-mate weighting."""
    from . import roesy
    return roesy.integrate_2d(label, pairs, box=box)


def roesy_distances(label: str | None = None, reference=None, pairs=None, snr: float = 6.) -> dict:
    """Calibrated H...H upper-bound distances (A) from a ROESY/NOESY map against geminal CH2 references (1.78 A), plus exchange peaks."""
    from . import roesy
    return roesy.roesy_distances(label=label, reference=reference, pairs=pairs, snr=snr)


def score_roesy(structures, assignments: dict, restraints=None, label: str | None = None, conformers: int = 64, slack: float = .25, j_restraints=None) -> dict:
    """Score candidate 3D stereoisomers/conformers against ROESY/NOESY distance bounds and optional 3J_HH couplings."""
    from . import roesy
    return roesy.score_roesy(structures, assignments, restraints=restraints, label=label, conformers=conformers, slack=slack, j_restraints=j_restraints)


def preassigned(target: str | None = None, brief: bool | None = None):
    """Pre-computed 1D and 2D assign output for every listed compound (C1..) and top pool leads from preassigned.json."""
    data = _json("preassigned.json") or {}
    listed = data.get("listed") or {}
    leads = data.get("leads") or {}
    if target is None:
        use_brief = True if brief is None else bool(brief)
        blocks = []
        for label, entry in listed.items():
            if not isinstance(entry, dict):
                continue
            body = entry.get("brief") if use_brief and entry.get("brief") else entry.get("assign") or ""
            blocks.append(f"=== {label}: {entry.get('name') or entry.get('smiles')} ({entry.get('smiles')}) ===\n{body}")
        if leads:
            blocks.append(f"=== Top pool leads preassigned ({len(leads)}): " + ", ".join(list(leads.keys())[:8]) + " ===")
        return Text("\n\n".join(blocks)) if blocks else Text("No preassigned entries.")
    key = str(target).strip()
    use_brief = False if brief is None else bool(brief)
    if key in listed and isinstance(listed[key], dict):
        entry = listed[key]
        body = entry.get("brief") if use_brief and entry.get("brief") else entry.get("assign") or ""
        return Text(f"=== {key}: {entry.get('name') or entry.get('smiles')} ({entry.get('smiles')}) ===\n{body}")
    if key in leads:
        return Text(str(leads[key]))
    for label, entry in listed.items():
        if isinstance(entry, dict) and (entry.get("smiles") == key or str(entry.get("name") or "").lower() == key.lower()):
            body = entry.get("brief") if use_brief and entry.get("brief") else entry.get("assign") or ""
            return Text(f"=== {label}: {entry.get('name') or entry.get('smiles')} ({entry.get('smiles')}) ===\n{body}")
    return Text(f"No preassigned entry for {target!r}.")


def deconvolved(signal_id: str | None = None):
    """Pre-computed tube line-shape kernel, broad humps, hump-free sharp 1H integrals, and second-order spin systems from deconvolved_1h.json."""
    data = _json("deconvolved_1h.json") or {}
    if signal_id is not None:
        key = str(signal_id).strip().upper()
        found = (data.get("signals") or {}).get(key)
        return Row(found) if isinstance(found, dict) else Row()
    return Row(data)


def lookup_ch(positions, solvent: str | None = None, limit: int = 10) -> list[dict]:
    """Search 91,378 US-patent reaction molecules and measured impurities by (1H, 13C) HSQC cross-peak pairs in under 50 ms."""
    from reactionnmr import compound_lookup
    from reactionnmr.processing import normalize_solvent

    if solvent is None:
        solvent = next((entry.get("solvent") for entry in spectra() if entry.get("solvent")), None)
    norm = normalize_solvent(solvent) if solvent else None
    hits = compound_lookup.holders(positions, solvent=norm)[:max(1, int(limit))]
    return Rows(Row(smiles=h["smiles"], score=round(float(h["score"]), 3), reactions=int(h["reactions"]), measured=bool(h.get("measured"))) for h in hits)


def search_pool(formula: str | None = None, mass: float | None = None, has_vinyl: bool | None = None,
                has_chiral: bool | None = None, min_ar_h: int | None = None, smarts: str | None = None,
                limit: int = 25) -> list[dict]:
    """Filter the 2-step mechanistic reaction pool (pool_index.json) by formula, exact mass, chirality, vinyl/aryl counts, or SMARTS."""
    data = _json("pool_index.json") or {}
    rows = data.get("candidates") or []
    patt = None
    if smarts:
        from rdkit import Chem
        patt = Chem.MolFromSmarts(str(smarts))
        if patt is None:
            raise ValueError(f"Invalid SMARTS pattern: {smarts!r}")
    out = []
    for r in rows:
        if formula and str(r.get("formula") or "").lower() != str(formula).strip().lower():
            continue
        if mass is not None and abs(float(r.get("exact_mass") or 0.0) - float(mass)) > 0.35:
            continue
        if has_vinyl is not None and bool(r.get("n_vinyl_ch", 0) > 0) != bool(has_vinyl):
            continue
        if has_chiral is not None and bool(r.get("has_chiral_center")) != bool(has_chiral):
            continue
        if min_ar_h is not None and int(r.get("n_ar_ch") or 0) < int(min_ar_h):
            continue
        if patt is not None:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(str(r.get("smiles") or ""))
            if mol is None or not mol.HasSubstructMatch(patt):
                continue
        out.append(Row(smiles=r["smiles"], formula=r.get("formula"), exact_mass=r.get("exact_mass"),
                       chiral=r.get("has_chiral_center"), ar_h=r.get("n_ar_ch"), vinyl=r.get("n_vinyl_ch"),
                       reason=r.get("reason")))
        if len(out) >= max(1, int(limit)):
            break
    return Rows(out)


def balance_draft(report="report.json") -> dict:
    """Compare regional hump-free 1H integrals (deconvolved_1h.json) against claimed H-counts in a draft report."""
    draft = _draft(FOLDER, report)
    deconv = _json("deconvolved_1h.json") or {}
    regs = deconv.get("region_integrals") or []
    entries = [e for k in ("compounds", "sets", "unknowns") for e in (draft.get(k) or []) if isinstance(e, dict)]
    rows = []
    for r in regs:
        lo, hi = float(r["range_ppm"][0]), float(r["range_ppm"][1])
        obs = r.get("sharp_hydrogens")
        claimed_h = 0.0
        for e in entries:
            amt_m = re.search(r"\d+(?:\.\d+)?", str(e.get("amount") or ""))
            amt = float(amt_m.group()) if amt_m else 0.0
            if amt <= 0:
                continue
            for a in e.get("assignments") or []:
                if not isinstance(a, dict) or "1H" not in str(a.get("nucleus") or ""):
                    continue
                sh = str(a.get("shift") or "")
                pm = re.search(r"-?\d+(?:\.\d+)?", sh)
                if not pm:
                    continue
                ppm = float(pm.group())
                if lo <= ppm <= hi:
                    hm = re.search(r"(\d+(?:\.\d+)?)\s*H\b", sh)
                    nh = float(hm.group(1)) if hm else 1.0
                    claimed_h += amt * nh
        gap = round(float(obs) - claimed_h, 2) if obs is not None else None
        rows.append(Row(region=f"{lo:g}-{hi:g}", sharp_H=obs, claimed_H=round(claimed_h, 2), gap_H=gap))
    return Rows(rows)


def compile_report(compounds: list[dict], *, absent: list[dict] | None = None, sets: list[dict] | None = None,
                   unknowns: list[dict] | None = None, owners: dict | None = None, unit: str = "",
                   sample: str = "", axis_note: str = "", mass_balance: str = "",
                   next_experiments: list[dict] | None = None, isomer_ratios: list[dict] | None = None, path: str = "report.json",
                   auto_shared: bool = True) -> str:
    """Compile, validate, and write report.json with auto-filled signal owners, auto-shared flags, closing checks, and local coverage."""
    from reactionnmr import analysis_report, closing

    deconv = _json("deconvolved_1h.json") or {}
    deconv_sigs = deconv.get("signals") or {}
    auto_owners = {}
    try:
        for item in signals():
            if item.get("owner"):
                kind = str(item["owner"]).lower()
                if "satellite" in kind:
                    auto_owners[item["id"]] = "13C satellite"
                elif "solvent" in kind or "water" in kind:
                    auto_owners[item["id"]] = "solvent"
    except Exception:
        pass
    for art in deconv.get("baseline_artifacts") or []:
        auto_owners[f"unused {float(art['ppm']):.3f}"] = "artifact"
    built_compounds = []
    schema_errors = []
    for raw in compounds or []:
        entry = dict(raw)
        if not entry.get("amount") and entry.get("amount_signals"):
            vals, basis_parts = [], []
            for spec in entry.pop("amount_signals"):
                sid, nh = (spec[0], float(spec[1])) if isinstance(spec, (list, tuple)) else (str(spec), 1.0)
                sid = str(sid).strip().upper()
                d_row = deconv_sigs.get(sid) or {}
                sh = d_row.get("sharp_hydrogens")
                if sh is not None and nh > 0:
                    vals.append(float(sh) / nh)
                    basis_parts.append(f"{sid} ({d_row.get('ppm')} ppm, {sh:.3g}/{nh:g} H)")
            if vals:
                entry["amount"] = f"{float(np.median(vals)):.3g}"
                entry.setdefault("amount_basis", "hump-free sharp integral: " + ", ".join(basis_parts))
        else:
            entry.pop("amount_signals", None)
        _, refusal = analysis_report.read_entry(entry, "compound")
        if refusal:
            schema_errors.append(refusal)
        built_compounds.append(entry)

    # Auto-mark shared=True when two or more found entries claim the same 1H signal (by signal ID or shift)
    if auto_shared:
        try:
            proton_now = _proton(FOLDER)
            p_items = {it["id"]: it for it in proton_now["items"]}
            found_entries = [c for grp in (built_compounds, sets or []) for c in grp
                             if isinstance(c, dict) and c.get("confidence") in ("certain", "probable")]
            held_maps = [closing._holds(c, p_items) for c in found_entries]
            sig_holders: dict[str, list[int]] = {}
            for idx, hm in enumerate(held_maps):
                for sid in hm:
                    sig_holders.setdefault(sid, []).append(idx)
            shared_sids = {sid for sid, idxs in sig_holders.items() if len(idxs) > 1}
            if shared_sids:
                for idx in {i for sid in shared_sids for i in sig_holders[sid]}:
                    c = found_entries[idx]
                    for a in c.get("assignments") or []:
                        if not isinstance(a, dict) or "1H" not in str(a.get("nucleus") or ""):
                            continue
                        asid = str(a.get("signal") or "").strip().upper()
                        if asid in shared_sids:
                            a["shared"] = True
                            continue
                        pm = re.search(r"-?\d+(?:\.\d+)?", str(a.get("shift") or ""))
                        if pm:
                            sh_ppm = float(pm.group())
                            if any(abs(sh_ppm - p_items[sid]["ppm"]) <= NEAREST_PPM for sid in shared_sids):
                                a["shared"] = True
        except Exception:
            pass

    # Exclude any signal IDs explicitly claimed by compounds/sets/unknowns from auto_owners
    claimed_ids = set()
    for grp in (built_compounds, sets or [], unknowns or []):
        for c in grp:
            if not isinstance(c, dict):
                continue
            for a in c.get("assignments") or []:
                if isinstance(a, dict) and a.get("signal"):
                    claimed_ids.add(str(a["signal"]).strip())
            for s in c.get("signals") or []:
                if s:
                    claimed_ids.add(str(s).strip())
    for cid in claimed_ids:
        auto_owners.pop(cid, None)

    norm_user_owners = {}
    for k, v in (owners or {}).items():
        ks = str(k).strip()
        if re.fullmatch(r"-?\d+(?:\.\d+)?", ks):
            ks = f"unused {ks}"
        norm_user_owners[ks] = v
    merged_owners = {**auto_owners, **norm_user_owners}

    # Auto-enrich rests_on from objective evidence already in assignments + workspace tables so no compound is
    # accidentally downgraded from Found->Likely or Likely->Possibly due to an omitted tag.
    try:
        from reactionnmr import analysis_report, connectivity
        sig_doc = _read(FOLDER, "signals.json") or {}
        c13_peaks = [float(it["ppm"]) for sp in sig_doc.get("spectra") or [] if sp.get("analyzed") and sp.get("kind") == "13C"
                     for it in sp.get("items") or [] if isinstance(it.get("ppm"), (int, float))]
        ch_rows = (_read(FOLDER, "ch_table.json") or {}).get("rows") or []
        lcms_masses, lcms_ions = [], []   # components' neutral masses, and their ions at S/N 25 as (m/z, mode)
        for lp in FOLDER.glob("lcms_*.json"):
            try:
                ld = json.loads(lp.read_text(encoding="utf-8"))
                for comp in ld.get("components") or []:
                    if not comp.get("background") and isinstance(comp.get("neutral_mass"), (int, float)):
                        lcms_masses.append(float(comp["neutral_mass"]))
                        lcms_ions += [(float(ion["mz"]), ion["ion"][-1]) for ion in comp.get("ions") or []
                                      if (ion.get("snr") or 0) >= 25 and ion.get("ion")]
            except Exception:
                pass
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        for entry in built_compounds + list(sets or []):
            if not isinstance(entry, dict) or entry.get("confidence") == "absent":
                continue
            asgns = [a for a in (entry.get("assignments") or []) if isinstance(a, dict) and not a.get("shared")]
            if not asgns:
                continue
            ro = list(dict.fromkeys(entry.get("rests_on") or []))
            h_asgns = [a for a in asgns if str(a.get("nucleus") or "").strip() == "1H"]
            c_asgns = [a for a in asgns if str(a.get("nucleus") or "").strip() == "13C"]
            fp_asgns = [a for a in asgns if str(a.get("nucleus") or "").strip() in ("19F", "31P")]
            if h_asgns and "own_1h_multiplets" not in ro:
                ro.append("own_1h_multiplets")
            if fp_asgns and "f19_or_p31" not in ro:
                ro.append("f19_or_p31")
            if c_asgns and c13_peaks and "c13_lines" not in ro:
                for ca in c_asgns:
                    spn = analysis_report._span(ca.get("shift"))
                    if spn and any(abs(0.5 * (spn[0] + spn[1]) - cp) <= 0.45 for cp in c13_peaks):
                        ro.append("c13_lines")
                        break
            if ch_rows and h_asgns and c_asgns:
                h_vals = [0.5 * (s[0] + s[1]) for a in h_asgns if (s := analysis_report._span(a.get("shift")))]
                c_vals = [0.5 * (s[0] + s[1]) for a in c_asgns if (s := analysis_report._span(a.get("shift")))]
                matched_rows = [r for r in ch_rows if any(abs(float(r["h"]) - hv) <= 0.08 for hv in h_vals)
                                and any(abs(float(r["c"]) - cv) <= 1.2 for cv in c_vals)]
                if matched_rows and "hsqc" not in ro:
                    ro.append("hsqc")
                if matched_rows and "hmbc_or_cosy" not in ro:
                    for r in matched_rows:
                        if any(any(abs(float(hc) - cv) <= 1.5 for cv in c_vals) for hc in (r.get("hmbc") or [])):
                            ro.append("hmbc_or_cosy")
                            break
                        if any(any(abs(shift - hv) <= 0.08 for hv in h_vals) for cp in r.get("cosy") or []
                               if (shift := connectivity.partner_shift(cp, ch_rows)) is not None):
                            ro.append("hmbc_or_cosy")
                            break
            if lcms_masses and entry.get("smiles") and "mass_major_ion" not in ro:
                m_rd = Chem.MolFromSmiles(str(entry["smiles"]))
                if m_rd is not None:
                    em = float(Descriptors.ExactMolWt(m_rd))
                    # its mass, or an in-source fragment of a group it has (a Boc compound seen only as [M+H-C4H8]+) that is
                    # no other compound's own ion (a Boc amine's [M+H-C5H8O2]+ is its free amine's [M+H]+)
                    from reactionnmr.ions import family
                    others = [ion for other in built_compounds + list(sets or []) if isinstance(other, dict) and other is not entry
                              and other.get("smiles") for ion in family(str(other["smiles"])) if ion["ion"] in ("[M+H]+", "[M-H]-")]
                    if any(abs(em - lm) <= 0.35 for lm in lcms_masses) or any(
                            ion.get("fragment") and ion["polarity"] == mode and abs(ion["mz"] - mz) <= 0.35
                            and not any(own["polarity"] == mode and abs(own["mz"] - mz) <= 0.35 for own in others)
                            for ion in family(str(entry["smiles"])) for mz, mode in lcms_ions):
                        ro.append("mass_major_ion")
            entry["rests_on"] = ro
    except Exception:
        pass

    payload = {
        "sample": sample,
        "axis_note": axis_note,
        "unit": unit,
        "compounds": built_compounds,
        "absent": list(absent or []),
        "sets": list(sets or []),
        "unknowns": list(unknowns or []),
        "owners": merged_owners,
        "mass_balance": mass_balance,
        "next_experiments": list(next_experiments or []),
        "isomer_ratios": list(isomer_ratios or []),
    }
    try:
        proton_chk0 = _proton(FOLDER)
        x_min0 = float(proton_chk0["x"].min()) if len(proton_chk0["x"]) else -1.0
        extra_arts = 0
        for reg in _unused(FOLDER, payload)[0]:
            if reg["low"] <= x_min0 + 0.20 and reg["high"] < -0.25 and reg["area_share"] < 0.03 and not reg["ids"]:
                akey = f"unused {reg['ppm']:.3f}"
                if akey not in merged_owners:
                    merged_owners[akey] = "artifact"
                    extra_arts += 1
        if extra_arts:
            payload["owners"] = merged_owners
    except Exception:
        pass
    target = FOLDER / path
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    cov = ""
    try:
        cov = "\n" + str(coverage(path))[:4000]
    except Exception:
        pass
    flags_note = ""
    try:
        from reactionnmr import analysis_report
        proton_chk = _proton_or_none(FOLDER)
        specs = spectra()
        if proton_chk is not None:
            x_min = float(proton_chk["x"].min()) if len(proton_chk["x"]) else -1.0
            one_d_only = bool(specs) and all(len(s.get("isotopes") or ["1H"]) == 1 and (s.get("isotopes") or ["1H"]) == ["1H"] for s in specs)
            max_analyte_snr = max((float(it.get("height_snr") or 0.) for it in proton_chk["items"]
                                   if not it.get("solvent") and not it.get("satellite")), default=0.)
            eff_snr = min(500., max(closing.UNUSED_SNR, 0.005 * max_analyte_snr)) if one_d_only else closing.UNUSED_SNR
            raw_flags = closing._flags(FOLDER, payload, proton_chk)
            regions_chk, _ = _unused(FOLDER, payload)
            unused_items = [{"id": f"unused {r['ppm']:.3f}", "kind": "unused", "ppm": [r["low"], r["high"]],
                             "size": r["height_snr"], "share": r["area_share"],
                             "min_snr": 1e9 if (r["low"] <= x_min + 0.20 and r["high"] < -0.25 and r["area_share"] < 0.03 and not r["ids"]) else eff_snr,
                             "text": f"{r['ppm']:.3f} ({r['low']:.3f}-{r['high']:.3f}): {r['height_snr']:.0f}x noise, "
                                     f"{100 * r['area_share']:.2f}% [{', '.join(r['ids']) or 'no table entry'}]: {_why(r)}"}
                            for r in regions_chk]
            sig_tbl = _read(FOLDER, "signals.json") or {}
            no_nmr = False
        else:
            no_nmr = not bool(specs)
            sig_tbl = {"spectra": [], "no_nmr": no_nmr}
            raw_flags = []
            unused_items = closing._lcms_unused(FOLDER, payload)
        blocking = [it for it in raw_flags + unused_items if closing.required(it)]
        advisory = ([f"{it['id']}: {it['text']}" for it in raw_flags if not closing.required(it)]
                    + ([] if no_nmr else [s for c in built_compounds if (s := _assigned(c))]))
        # Confidence & assignment audit so compounds reach their highest physically justified tier
        word_map = {"certain": "Found", "probable": "Likely", "possible": "Possibly", "absent": "Not found"}
        conf_lines, bare_possible = [], 0
        for c in built_compounds:
            rw = analysis_report.rule_word(c, payload, sig_tbl)
            n_h = sum(1 for a in (c.get("assignments") or []) if isinstance(a, dict) and str(a.get("nucleus") or "").strip() == "1H")
            n_c = sum(1 for a in (c.get("assignments") or []) if isinstance(a, dict) and str(a.get("nucleus") or "").strip() == "13C")
            if not no_nmr and rw == "possible" and n_h == 0 and n_c == 0:
                bare_possible += 1
            if c.get("confidence") != rw:
                conf_lines.append(f"  - {c.get('name')}: your={c.get('confidence')} -> app={word_map.get(rw, rw)} (1H:{n_h}, 13C:{n_c}, rests_on={c.get('rests_on')})")
        if bare_possible > 3:
            conf_lines.append(f"  - {bare_possible} Possible compounds have 0 NMR assignments: group indistinguishable isomers into sets=[...] and move absent candidates to absent=[...].")
        if blocking:
            flags_note = ("\nBLOCKING SUBMIT ITEMS (" + str(len(blocking)) + "; resolve these for 1-shot final submit_report):\n"
                          + "\n".join(f"* [{it['id']}] {it['text']}" for it in blocking))
        else:
            flags_note = "\nBLOCKING SUBMIT ITEMS: 0 (submit_report will be immediately FINAL)"
        if conf_lines:
            flags_note += "\nCONFIDENCE & ASSIGNMENT AUDIT:\n" + "\n".join(conf_lines[:8])
        if advisory:
            flags_note += ("\nADVISORY NOTES (non-blocking; do NOT re-run compile_report for spread alone):\n"
                           + "\n".join(f"  - {line}" for line in advisory[:6]))
    except Exception:
        pass
    err_note = f"; {len(schema_errors)} schema issue(s): " + "; ".join(schema_errors[:4]) if schema_errors else "; 0 schema issues"
    return f"Wrote {target.name} ({len(built_compounds)} compounds, {len(merged_owners)} owners{err_note}).{flags_note}{cov}"


def fit_multiplet(label: str, low: float, high: float, counts, seconds: float = 2.5) -> dict:
    """Variable-projection first-order multiplet fit on a 1D window to count vicinal neighbors and exact J couplings."""
    from reactionnmr import multiplet_fit

    entry = _entry(label)
    mhz = float(entry.get("frequency_mhz") or 400.0)
    x, y = spectrum(label)
    keep = (x >= min(low, high)) & (x <= max(low, high))
    if keep.sum() < 16:
        raise ValueError("Multiplet fitting needs at least 16 points: widen the window.")
    res = multiplet_fit.fit(x[keep] * mhz, y[keep], noise(label), counts, seconds=float(seconds))
    mults = Rows(Row(ppm=round(m["centre_hz"] / mhz, 4), couplings_hz=[round(j, 2) for j in m["couplings_hz"]],
                     area=_sig(m["area"])) for m in res.get("multiplets") or [])
    return Row(rms=round(float(res["rms"]), 2), width_hz=round(float(res["width_hz"]), 2),
               solutions=int(res.get("solutions") or 1), multiplets=mults)


def simulate_spin_system(shifts_ppm, couplings_hz, mhz: float = 400.0, fwhm_hz: float = 1.5,
                         lorentz_fraction: float = 0.7, window_ppm=None, points: int = 2048) -> dict:
    """Simulate an exact quantum-mechanical 1 to 8 spin coupled 1H multiplet (AB, ABX, AA'BB', ABC)."""
    from reactionnmr import spin_physics
    res = spin_physics.simulate_spin_system(shifts_ppm, couplings_hz, mhz=mhz, fwhm_hz=fwhm_hz,
                                            lorentz_fraction=lorentz_fraction, window_ppm=window_ppm, points=points)
    return Row(n_spins=res["n_spins"], mhz=res["mhz"], transitions=Rows(Row(t) for t in res["transitions"]))


def conformer_j_noe(smiles: str, max_confs: int = 8) -> dict:
    """Compute Boltzmann-weighted 3D conformer Karplus 3J_HH couplings and short NOE contacts (<= 3.5 A)."""
    from reactionnmr import spin_physics
    res = spin_physics.conformer_j_noe(smiles, max_confs=max_confs)
    return Row(smiles=res["smiles"], conformers=res["conformers"],
               vicinal_3j_hz=Rows(Row(r) for r in res["vicinal_3j_hz"]),
               noe_contacts=Rows(Row(r) for r in res["noe_contacts"]))


def calibrate_shifts(anchors: list[dict], target_smiles: list[str]) -> list[dict]:
    """Transfer empirical in-tube medium shift offsets from confirmed anchor atoms to candidate SMILES."""
    from reactionnmr import spin_physics
    return Rows(Row(r) for r in spin_physics.calibrate_tube_shifts(anchors, target_smiles))


def score_2d(smiles_list: list[str]) -> list[dict]:
    """Score candidate SMILES against ch_table.json edited HSQC signs and COSY/HMBC bond-path connectivity."""
    from reactionnmr import spin_physics
    return Rows(Row(r) for r in spin_physics.score_2d_connectivity(smiles_list, FOLDER))


def fit_mixture_spectrum(compounds_or_report="report.json") -> dict:
    """Run constrained NNLS full-spectrum reconstruction to get global molar ratios and detect hidden co-resonant peaks."""
    from reactionnmr import spin_physics
    res = spin_physics.fit_mixture_spectrum(compounds_or_report, FOLDER)
    return Row(fitted=Rows(Row(r) for r in res["fitted"]),
               hidden_under_claimed=Rows(Row(r) for r in res["hidden_under_claimed"]))


def demix_tubes(n_components: int | None = None) -> dict:
    """Run multiplicative NMF blind source separation across multiple 1H timepoints or reference tubes."""
    from reactionnmr import spin_physics
    return Row(spin_physics.demix_tubes(FOLDER, n_components=n_components))


draft_report = compile_report
