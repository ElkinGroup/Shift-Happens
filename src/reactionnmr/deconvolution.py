"""Fit Lorentzian lines to a 1D spectrum, so that overlapped lines get their own position, width and area."""
from __future__ import annotations

import math
import pickle

import numpy as np

from . import machine
from .joint_fit import _line_width
from .spectral_screen import noise_sd

METHOD = "lorentzian-line-fit-v2"   # candidate lines from 5 times the noise; a narrow line alone is kept
MOST_LINES = 16   # lines fitted together; a longer run of overlapping lines is cut at its deepest valleys
BROAD_ROUNDS = 3  # lines added, one at a time, where the first fit leaves signal over (broad lines have little curvature)
# processes the stretches of a long spectrum are fitted in (each alone: the same lines either way): up to 4, by the
# computer's processors and memory
FIT_PROCESSES = machine.fit_processes()
PARALLEL_POINTS = 20_000  # points of signal from which those processes pay for their start


def _model(parameters, u):
    position, half_width, height = parameters.reshape(-1, 3).T
    return (height / (1 + ((u[:, None] - position) / half_width) ** 2)).sum(axis=1)


def _jacobian(parameters, u):
    position, half_width, height = parameters.reshape(-1, 3).T
    offset = (u[:, None] - position) / half_width
    shape = 1 / (1 + offset ** 2)
    columns = np.empty((len(u), 3 * len(position)))
    columns[:, 0::3] = height * 2 * offset * shape ** 2 / half_width
    columns[:, 1::3] = height * 2 * offset ** 2 * shape ** 2 / half_width
    columns[:, 2::3] = shape
    return columns


def _fit(x, target, starts, width, narrowest, widest):
    """Least-squares Lorentzians (centre ppm, half width ppm, height) from starting (ppm, half width ppm, height) rows."""
    from scipy.optimize import least_squares

    scale = float(target.max())
    if scale <= 0:   # the lines fitted before this run already account for everything here
        return []
    origin = starts[0][0]
    first = np.array([[(ppm - origin) / width, half / width, max(height / scale, .01)] for ppm, half, height in starts])
    lower = np.column_stack([first[:, 0] - .6, np.full(len(first), narrowest / width), np.zeros(len(first))])
    upper = np.column_stack([first[:, 0] + .6, np.full(len(first), widest / width), np.full(len(first), 4.)])
    first[:, 1:] = np.clip(first[:, 1:], lower[:, 1:], upper[:, 1:])
    u = (x - origin) / width
    result = least_squares(lambda p: _model(p, u) - target / scale, first.ravel(), jac=lambda p: _jacobian(p, u),
                           bounds=(lower.ravel(), upper.ravel()), max_nfev=200)
    return [(origin + position * width, half * width, height * scale) for position, half, height in result.x.reshape(-1, 3)]


def _prune(x, target, rows, width, narrowest, widest, noise):
    """Drop lines the data does not need.

    Noise on the top of a broad line gives several candidates, and the fit then splits that line.
    A line closer to a neighbour than three quarters of the wider one's width is removed when the
    remaining lines, refitted, reproduce the points as well as before to within the noise (the
    summed squared misfit rises by less than 30 noise variances).
    """
    def misfit(lines):
        model = sum(height / (1 + ((x - centre) / half) ** 2) for centre, half, height in lines)
        return float(((model - target) ** 2).sum())

    rows = sorted(rows)
    removed = True
    while removed and len(rows) > 1:
        removed = False
        crowded = [i for i in range(len(rows)) if any(
            abs(rows[i][0] - rows[j][0]) < 1.5 * max(rows[i][1], rows[j][1]) for j in (i - 1, i + 1) if 0 <= j < len(rows))]
        allowed = misfit(rows) + 30 * noise ** 2
        for i in sorted(crowded, key=lambda i: rows[i][1] * rows[i][2]):   # the smallest area first
            fewer = sorted(_fit(x, target, rows[:i] + rows[i + 1:], width, narrowest, widest))
            if misfit(fewer) <= allowed:
                rows, removed = fewer, True
                break
    return rows


def _chunks(candidates, y):
    """Runs of at most MOST_LINES candidate lines, cut where the spectrum between two neighbours is lowest."""
    if len(candidates) <= MOST_LINES:
        return [candidates]
    middle = range(len(candidates) // 4, 3 * len(candidates) // 4)
    cut = min(middle, key=lambda k: y[candidates[k]:candidates[k + 1] + 1].min()) + 1
    return _chunks(candidates[:cut], y) + _chunks(candidates[cut:], y)


def _stretch(xs, ys, candidates, span, width, step, noise, threshold, frequency_mhz):
    """One stretch of signal of ``fit_lines``: (its lines, the area its lines leave unexplained, its area above the threshold)."""
    found = []
    for index in candidates:   # one candidate per stretch of half a line width
        if found and index - found[-1] < max(2, span // 2):
            if ys[index] > ys[found[-1]]:
                found[-1] = int(index)
        else:
            found.append(int(index))
    fitted, region, lines = np.zeros(len(xs)), [], []

    def add(rows):
        for centre, half, height in rows:
            region.append((centre, half, height))
            fitted[:] += height / (1 + ((xs - centre) / half) ** 2)

    for chunk in _chunks(found, ys) if found else []:
        low, high = max(0, chunk[0] - 6 * span), min(len(xs), chunk[-1] + 6 * span + 1)
        target = (ys - fitted)[low:high]
        add(_prune(xs[low:high], target, _fit(xs[low:high], target, [(xs[i], width / 2, ys[i]) for i in chunk],
                                              width, step / 2, 4 * width), width, step / 2, 4 * width, noise))
    for _ in range(BROAD_ROUNDS):
        rest = ys - fitted
        top = int(rest.argmax())
        if rest[top] < 2 * threshold:
            break
        above = rest > rest[top] / 2
        left = top - int(np.argmin(above[:top + 1][::-1])) if not above[:top + 1].all() else 0
        right = top + int(np.argmin(above[top:])) if not above[top:].all() else len(xs) - 1
        half = max((xs[right] - xs[left]) / 2, width / 2)
        reach = max(6 * span, 4 * (right - left))
        low, high = max(0, top - reach), min(len(xs), top + reach + 1)
        add(_fit(xs[low:high], rest[low:high], [(xs[top], half, rest[top])], width, step / 2, 40 * width))

    def patch(centre, half):   # a narrower line on a wider one's top: the difference between a real line and a Lorentzian
        return any(other > half and abs(place - centre) < other for place, other, _ in region)

    for centre, half, height in region:
        # A line narrower than two points is a fitting artefact only on a wider line's top: alone it is a real line
        # of a finely shimmed tube (0.7 Hz lines at 0.36 Hz a point: a doublet at 120 times the noise was lost)
        if height >= threshold / 2 and (2 * half >= 2 * step or not patch(centre, half)):
            lines.append({"ppm": float(centre), "width_ppm": float(2 * half), "height": float(height),
                          "width_hz": float(2 * half * frequency_mhz) if frequency_mhz else None,
                          "area": float(math.pi * half * height), "snr": float(height / noise)})
    above = ys > threshold
    return lines, float(np.abs(ys - fitted)[above].sum()), float(ys[above].sum())


def _each(stretches, common):
    """``_stretch`` of each stretch, in order: in up to ``FIT_PROCESSES`` processes when the fit is large enough to pay
    for starting them (``PARALLEL_POINTS``), else here. Each stretch is fitted alone either way, so the lines are the
    same."""
    if FIT_PROCESSES > 1 and len(stretches) > 1 and sum(len(item[0]) for item in stretches) >= PARALLEL_POINTS:
        try:
            return _in_processes(stretches, common)
        except (OSError, ValueError, EOFError, KeyError, pickle.UnpicklingError):   # a process that did not answer: here
            pass
    return [_stretch(*item, *common) for item in stretches]


def _in_processes(stretches, common):
    """The stretches dealt out longest first to ``python -m reactionnmr.deconvolution <in> <out>`` processes, started
    hidden (as every process of the app: no console flashes beside the window), each answer back in the stretches'
    order. Raises when a process fails."""
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    order = sorted(range(len(stretches)), key=lambda k: -len(stretches[k][0]))
    shares = [order[place::FIT_PROCESSES] for place in range(min(FIT_PROCESSES, len(stretches)))]
    options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
               "env": dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[1]),
                                                                   *filter(None, [os.environ.get("PYTHONPATH")])]))}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    answers = {}
    with tempfile.TemporaryDirectory(prefix="shift-happens-lines-") as folder:
        started = []
        for place, share in enumerate(shares):
            given, out = Path(folder) / f"{place}.in", Path(folder) / f"{place}.out"
            given.write_bytes(pickle.dumps({"common": common, "stretches": {k: stretches[k] for k in share}}))
            started.append((subprocess.Popen([sys.executable, "-m", __name__, str(given), str(out)], **options), out))
        for child, out in started:
            if child.wait() != 0:
                raise OSError("a line-fit process failed")
            answers.update(pickle.loads(out.read_bytes()))
    return [answers[k] for k in range(len(stretches))]


def _main(argv) -> int:
    """The process ``_in_processes`` starts: the stretches in ``argv[0]`` fitted, their answers written to ``argv[1]``."""
    from pathlib import Path
    given = pickle.loads(Path(argv[0]).read_bytes())
    Path(argv[1]).write_bytes(pickle.dumps({k: _stretch(*item, *given["common"]) for k, item in given["stretches"].items()}))
    return 0


def fit_lines(axis, data, frequency_mhz=None, *, snr=5.0, window=None):
    """Lorentzian lines that together reproduce the signal of a 1D spectrum, or of its stretch between the two shifts
    of ``window``. The baseline is taken from the whole spectrum either way: one taken from a window alone lies on the
    flanks of the window's own multiplet and takes a quarter off the area of a clean doublet's lines.

    A candidate line is a point above ``snr`` times the noise where the smoothed second derivative
    has a significant minimum: the top of a line, or a shoulder on a neighbour's flank. Each run of
    overlapping candidates is fitted by least squares (position, width and height per line) to the
    baseline-corrected points around it, and a line is dropped again when its neighbours reproduce the
    points without it; signal those lines leave over is then given up to three broader lines. ``residual_fraction`` is the part of the area above the detection threshold that
    the lines do not reproduce. Fitted lines narrower than two points on a wider line's top are dropped: they patch the
    difference between a real line's top and a Lorentzian. Real lines are not exactly Lorentzian (shimming, unresolved
    couplings), so a broad or lopsided line can come out as two; areas are relative and say nothing
    about which compound a line belongs to.
    """
    from scipy.signal import savgol_filter

    x, y = np.asarray(axis, dtype=float), np.asarray(data, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 32 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Line fitting needs matching finite 1D arrays.")
    if x[0] > x[-1]:
        x, y = x[::-1], y[::-1]
    pieces = np.array_split(np.arange(len(x)), min(32, max(1, len(x) // 128)))
    y = y - np.interp(x, [np.median(x[c]) for c in pieces], [np.median(y[c]) for c in pieces])
    if window is not None:
        inside = (x >= min(window)) & (x <= max(window))
        if inside.sum() < 32:
            raise ValueError("Line fitting needs at least 32 points: widen the window.")
        x, y = x[inside], y[inside]
    noise = max(noise_sd(y), float(np.abs(y).max()) * 1e-12, np.finfo(float).tiny)
    threshold, step = snr * noise, float(np.median(np.diff(x)))
    width = max(_line_width(x, y, threshold), 2 * step)   # typical full width at half maximum, ppm
    span = max(3, int(round(width / step)))
    curvature = savgol_filter(y, max(5, 2 * (span // 2) + 1), 3, deriv=2)
    curvature_noise = max(noise_sd(curvature), np.finfo(float).tiny)
    inner = np.arange(1, len(x) - 1)
    candidate = np.zeros(len(x), dtype=bool)
    candidate[inner] = ((curvature[inner] < curvature[inner - 1]) & (curvature[inner] <= curvature[inner + 1])
                        & (curvature[inner] < -snr * curvature_noise) & (y[inner] > threshold))
    signal = np.convolve(y > threshold, np.ones(6 * span + 1), mode="same") > 0
    edges = np.flatnonzero(np.diff(np.concatenate(([0], signal.astype(int), [0]))))
    stretches = [(x[start:stop], y[start:stop], np.flatnonzero(candidate[start:stop])) for start, stop in zip(edges[::2], edges[1::2])]
    common = (span, width, step, noise, threshold, frequency_mhz)
    lines, unexplained, total = [], 0., 0.
    for found, missed, above in _each(stretches, common):   # summed in the stretches' order, as one loop did
        lines += found
        unexplained += missed
        total += above
    return {"method": METHOD, "lines": sorted(lines, key=lambda line: line["ppm"]), "noise_sigma": noise,
            "line_width_ppm": width, "residual_fraction": unexplained / total if total else 0.,
            "parameters": {"snr": float(snr), "most_lines_fitted_together": MOST_LINES, "broad_rounds": BROAD_ROUNDS}}


if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv[1:]))
