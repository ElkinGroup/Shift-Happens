"""Peaks of an LC-MS run: where each elutes, its share of the UV trace, the ions that elute with it, and which listed compound they fit.
"""
from __future__ import annotations

import re

import numpy as np

from .ions import ISOTOPE_DA, carbon_isotope_peak

METHOD = "lcms-peaks-v2"
AREA_NM = 254.0            # the wavelength area shares are quoted at, when the run recorded it
BASELINE_MIN = .4          # anything wider than this is baseline, not a peak
# The global floor on all methods is a reasonable signal to noise: every floor here is a
# signal-to-noise, none a share of the tallest peak or ion.
UV_SNR = 10.               # a UV peak stands this many times the trace's ripple above the baseline (the usual limit of quantitation)
SMOOTH_MIN = .01           # the ripple is measured on the trace averaged over this (0.6 s), so that fine noise does not count
RIPPLE_REACH_MIN = .5      # and from the maxima within this of a peak: the ripple grows along a gradient
SAME_PEAK_MIN = .012       # apexes this close (0.7 s) are one peak on two channels, or ions eluting together
UV_TO_IONS_MIN = .02       # an ion group belongs to the UV peak this close, after the detector delay
INJECTION_ZONE_MIN = .2    # after the strongest UV peak of the first half minute: the injection, left out of area shares
ION_SNR = 10.              # an ion trace's peak is real at this S/N on its own trace (``_snr``), as a UV peak at UV_SNR,
SPIKE_TIMES = 5.           # and at this many times the trace's typical noise hit (the median of its scattered non-zero points):
# chance hits of a sparse background piling up in one window otherwise read S/N 25 to 45 against the spread of the hits
MOST_IONS = 6              # major ions (S/N ``SNR_PARENT`` or more) listed for one peak in each mode, tallest first
POOL_GROUPS = 10           # unassigned groups handed on to the candidate pool: this many strongest
PROTON = 1.007276
ARRAY_STEP_MIN = .2 / 60   # the diode-array spectra are kept at five a second: a peak 2 s wide at half height still has ten
FLANK_MIN = .03            # the background of a stretch's spectrum is what the detector saw this long before and after it
HALF_ION_PEAK_MIN = .025   # the stretch taken either side of the apex of a peak that only the mass spectrometer saw
MATCH_FROM_NM = 210.       # UV spectra are compared from here up: below it the mobile phase absorbs
SAME_SHAPE = 990.          # the match factor from which two UV spectra have one shape (the usual reading in diode-array software)
WEAK_SPECTRUM = 10.        # a UV spectrum is compared only when it stands this many times its own point-to-point noise
PARENT_ION = re.compile(r"^\[M([+-](H|2H|Na|K|NH4|Cl|HCOO|CH3COO))?\]\d?[+-]$|^M[+-]$")   # the molecule itself or an adduct of it
SNR_PARENT = 25.   # a parent ion counts as its mass seen only at this S/N or above
SNR_AWAY_MIN = .15   # the noise of an ion's trace is read this far or more from the peak
TIED_SHARE = .8   # a second place whose tallest parent ion is this share of the first's, with as many ions, is a tie
OWN_IONS = ("[M+H]+", "[M-H]-")   # the molecule with a proton gained or lost; a structure drawn as an ion is labelled "M+", "M-"
FIRST_IONS = OWN_IONS + ("[M+Na]+",)   # a parent ion that can stand alone; [M+K]+, [M+NH4]+, [M+2H]2+, [M+Cl]- and the
# like count only beside one of these at the same peak: on a real run a lone [M+K]+ of under 1% of the peak's tallest
# ion made a small mass "seen" there and hid that the tallest ion was unexplained
BAND_FROM_NM = 220.   # a peak's chromophore is its tallest UV band from here up; below it every spectrum rises to the cut-off
BAND_SNR = 10.   # a band stands this many times the spectrum's noise above its lower flank
BAND_NOISE_FROM_NM = 340.   # the spectrum's noise is read from here up, where the compounds of these runs absorb nothing


def read_run(path):
    """The detectors of a chromatography or mass-spectrometry run (Agilent OpenLab, ChemStation, Waters .raw,
    mzML, mzXML, ANDI NetCDF .cdf/.nc, or chromatogram text export)."""
    from pathlib import Path
    from .adapters.chromatography import read_chromatography

    found = read_chromatography(Path(path))
    if found["kind"] != "run":
        raise ValueError(f"{Path(path).name} holds a single mass spectrum rather than a time-resolved chromatogram.")
    return found["run"]


# ---- one trace ----------------------------------------------------------------------------------------

def baseline(time, signal, window_min=BASELINE_MIN):
    """The trace's baseline: its morphological opening over ``window_min``, smoothed, never above the trace.

    A peak narrower than the window is cut off; a gradient's rise and a wash step, which are wider, stay in the baseline.
    """
    from scipy.ndimage import grey_opening, uniform_filter1d

    step = float(np.median(np.diff(time)))
    size = max(3, int(round(window_min / step)) | 1)
    return np.minimum(uniform_filter1d(grey_opening(signal, size=size), size), signal)


def ripple(level, step_min=None):
    """(times as point numbers, prominences) of every local maximum of a baseline-free trace: what is not a peak.

    Most maxima of a chromatogram are the pump's ripple, so the median of their prominences measures it even when
    the ripple is as wide as a real peak, where point-to-point noise would say nothing about it. The trace is
    first averaged over ``SMOOTH_MIN`` (given the spacing of its points), or the far more numerous maxima of the
    detector's fine noise would set the median instead.
    """
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import find_peaks, peak_prominences

    if step_min:
        level = uniform_filter1d(np.asarray(level, dtype=float), max(1, int(round(SMOOTH_MIN / step_min))))
    tops, _ = find_peaks(level)
    return tops, (peak_prominences(level, tops)[0] if len(tops) else np.array([]))


def _apex(time, signal, index):
    """The apex time from a parabola through the top three points: finer than the sampling, which matters at 1 s per scan."""
    if index in (0, len(signal) - 1):
        return float(time[index])
    left, top, right = (float(signal[index + k]) for k in (-1, 0, 1))
    bend = left - 2 * top + right
    return float(time[index] + (.5 * (left - right) / bend if bend else 0.) * (time[index + 1] - time[index]))


def chromatogram_peaks(time, signal, *, factor=UV_SNR):
    """Peaks of one chromatogram trace: retention time, height, bounds, area and share of the summed peak area.

    The baseline (``baseline``) is removed, and a peak must rise ``factor`` times the ripple (``ripple``) above
    its surroundings and be narrower at half height than half the baseline window. The ripple is the median
    over the maxima within ``RIPPLE_REACH_MIN`` of the peak, because it grows along a gradient; ``ripple`` in the
    result is the median over the whole trace. A peak is integrated between the points where it has fallen to 2%
    of its height, or to the valley shared with a neighbour. Areas are in signal units x s.
    """
    from scipy.signal import find_peaks, peak_widths

    time, signal = np.asarray(time, dtype=float), np.asarray(signal, dtype=float)
    if time.ndim != 1 or time.shape != signal.shape or len(time) < 16:
        raise ValueError("A chromatogram needs matching 1D time and signal arrays.")
    level = signal - baseline(time, signal)
    step = float(np.median(np.diff(time)))
    crests, sizes = ripple(level, step)
    overall = float(np.median(sizes)) if len(sizes) else 0.
    tops, properties = find_peaks(level, prominence=max(factor * (float(sizes.min()) if len(sizes) else 0.), np.finfo(float).tiny))   # refined below
    reach = RIPPLE_REACH_MIN / step
    # The crests within reach of each top, found by bisection in the sorted crests (a mask over all of them for every
    # top took a second on a long, noisy trace with thousands of both).
    lows, highs = np.searchsorted(crests, tops - reach, "left"), np.searchsorted(crests, tops + reach, "right")
    local = np.array([np.median(sizes[low:high]) if high - low >= 5 else overall for low, high in zip(lows, highs)])
    steps = np.diff(level)   # white noise, which the smoothed ripple does not see: the noise is the larger of the two
    white = 1.4826 * float(np.median(np.abs(steps - np.median(steps)))) / np.sqrt(2) if len(steps) else 0.
    local = np.maximum(local, max(white, 1e-6 * float(np.ptp(level))))   # and never below the numbers' own precision
    keep = properties["prominences"] >= factor * local
    tops, prominences, local = tops[keep], properties["prominences"][keep], local[keep]
    if not len(tops):
        return {"peaks": [], "ripple": overall}
    half, foot = peak_widths(level, tops, rel_height=.5), peak_widths(level, tops, rel_height=.98)
    index, peaks = np.arange(len(time)), []
    for number, top in enumerate(tops):
        if half[0][number] * step > BASELINE_MIN / 2:
            continue
        low, high = int(np.floor(foot[2][number])), int(np.ceil(foot[3][number]))
        peaks.append({"retention_time_min": _apex(time, level, top), "height": float(level[top]),
                      "prominence": float(prominences[number]), "times_ripple": float(min(prominences[number] / local[number], 1e6)) if local[number] else 1e6,
                      "area": float(np.trapezoid(np.clip(level[low:high + 1], 0, None), time[low:high + 1]) * 60),
                      "start_min": float(time[low]), "end_min": float(time[high]),
                      "half_height_min": [float(np.interp(half[2][number], index, time)), float(np.interp(half[3][number], index, time))]})
    total = sum(peak["area"] for peak in peaks) or 1.
    for peak in peaks:
        peak["area_fraction"] = peak["area"] / total
    return {"peaks": peaks, "ripple": overall}


# ---- the UV side ----------------------------------------------------------------------------------------

def _channels(run):
    """(name, wavelength or None, time, signal) of each trace peaks are picked on.

    Every single-wavelength UV channel; of a detector that recorded spectra and no channel, the wavelength nearest
    254 nm; without any UV detector, another detector's trace.
    """
    uv = [detector for detector in run["detectors"] if detector["kind"] == "UV" and detector["data"].shape[1]]
    single = [detector for detector in uv if len(detector["labels"]) == 1]
    array = next((detector for detector in uv if len(detector["labels"]) > 1), None)
    if single:
        return [(detector["name"], float(detector["labels"][0]), *_unreferenced(detector, array)) for detector in single]
    for detector in uv:
        column = int(np.abs(np.asarray(detector["labels"], dtype=float) - AREA_NM).argmin())
        return [(detector["name"], float(detector["labels"][column]), detector["time_min"], detector["data"][:, column].astype(float))]
    return [(detector["name"], None, detector["time_min"], detector["data"][:, 0].astype(float))
            for detector in run["detectors"] if detector["kind"] == "other" and detector["data"].shape[1]][:1]


def _unreferenced(detector, array):
    """(time, signal) of a single-wavelength channel; one recorded against a reference wavelength ("Sig=254,4 Ref=360,100")
    is read from the raw diode array at its own wavelength and band instead, when the run has the array: a compound that
    absorbs at the reference (enaminones, 350 to 357 nm) drove the referenced channels negative under its peak."""
    found = re.search(r"Sig=(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\s+Ref=(\d+)", detector.get("description") or "")
    if found is None or array is None:
        return detector["time_min"], detector["data"][:, 0].astype(float)
    time, signal = wavelength_trace(array, float(found.group(1)), float(found.group(2)))
    return np.asarray(time, dtype=float), np.asarray(signal, dtype=float)


def _zone(when, zones):
    if zones["injection_until_min"] is not None and when < zones["injection_until_min"]:
        return "injection"
    return "wash" if zones["wash_from_min"] is not None and when > zones["wash_from_min"] else None


def uv_peaks(run):
    """The run's UV peaks, found on every channel and merged where their apexes agree.

    Returns ``(peaks, area channel, {channel: ripple}, zones)``. A peak has ``retention_time_min`` (on the channel
    where it stands highest above the ripple), ``channels`` ({name: height, area, start, end, times the ripple})
    and ``on``. The area channel is the one nearest 254 nm. ``zones`` are the stretches left out of area shares:
    the injection (until ``INJECTION_ZONE_MIN`` after the strongest peak of the run's first half minute) and what
    follows the gradient's step back, when the run states it. A peak stands ``UV_SNR`` times the ripple; no share of
    the tallest peak is asked (it dropped compounds 20 to 480 times the ripple beside a large peak).
    """
    channels = _channels(run)
    zones = {"injection_until_min": None, "wash_from_min": run.get("gradient_end_min")}
    if not channels:
        return [], None, {}, zones
    area_channel = min(channels, key=lambda item: abs((item[1] or AREA_NM) - AREA_NM))[0]
    found = {name: chromatogram_peaks(time, signal) for name, _, time, signal in channels}
    early = [peak for item in found.values() for peak in item["peaks"] if peak["retention_time_min"] < .5]
    if early:   # the injection's own disturbance: the peak that stands highest above the ripple in the first half minute
        zones["injection_until_min"] = max(early, key=lambda peak: peak["times_ripple"])["retention_time_min"] + INJECTION_ZONE_MIN
    merged = []
    for name, item in found.items():
        for peak in item["peaks"]:
            entry = {"height": peak["height"], "area": peak["area"], "start_min": peak["start_min"], "end_min": peak["end_min"],
                     "times_ripple": peak["times_ripple"],
                     "retention_time_min": peak["retention_time_min"]}
            home = next((other for other in merged if abs(other["retention_time_min"] - peak["retention_time_min"]) <= SAME_PEAK_MIN
                         and name not in other["channels"]), None)
            if home is None:
                merged.append({"retention_time_min": peak["retention_time_min"], "channels": {name: entry}, "on": name})
            else:
                home["channels"][name] = entry
                if entry["times_ripple"] > home["channels"][home["on"]]["times_ripple"]:
                    home.update(retention_time_min=peak["retention_time_min"], on=name)
    return (sorted(merged, key=lambda item: item["retention_time_min"]), area_channel,
            {name: item["ripple"] for name, item in found.items()}, zones)


# ---- the ion side ---------------------------------------------------------------------------------------

def ion_peaks(detector):
    """Every ion of a full-scan MS signal whose extracted-ion trace shows a real peak: m/z, apex time, height above its own background.

    Each nominal-mass window is one trace. On a 0.1 Da axis the windows are taken twice, from x.7 and from x.2, so
    that an ion whose m/z scatters across one boundary is whole in the other set; the copy is dropped. A peak is
    real when it stands ``ION_SNR`` times its trace's noise (``_snr``) and ``SPIKE_TIMES`` its typical noise hit (``_spike``)
    above the level the trace holds through the run
    (so an ion that is always there is no peak), lasts at least two scans (so a one-scan spike is none) and is
    narrower than half the baseline window.
    """
    from scipy.signal import find_peaks

    time, labels, data = detector["time_min"], np.asarray(detector["labels"], dtype=float), detector["data"]
    if len(labels) < 2 or len(time) < 8:
        return []
    per_da = max(1, int(round(1 / float(np.median(np.diff(labels))))))
    starts = sorted({int(round((offset - labels[0] % 1) * per_da)) % per_da for offset in ((.7, .2) if per_da >= 5 else (0.,))})
    found = []
    widest = max(3., BASELINE_MIN / 2 / float(np.median(np.diff(time))))
    for first in starts:
        usable = (len(labels) - first) // per_da
        block = data[:, first:first + usable * per_da].reshape(len(time), usable, per_da)
        traces = block.sum(axis=2, dtype=np.float64)
        background = np.median(traces, axis=0)
        for column in np.where(traces.max(axis=0) > background)[0]:
            trace = traces[:, column]
            scatter = 1.4826 * float(np.median(np.abs(trace - background[column])))
            tops, _ = find_peaks(trace, prominence=max(ION_SNR * scatter, np.finfo(float).tiny), width=(1.2, widest))
            for top in tops:
                height = float(trace[top] - background[column])
                snr = _snr(time, trace - background[column], top, height)
                if snr is not None and snr < ION_SNR or height < SPIKE_TIMES * _spike(time, trace - background[column], top):
                    continue
                fine = block[max(0, top - 1):top + 2, column].sum(axis=0, dtype=np.float64)
                found.append({"mz": round(float((labels[first + column * per_da:first + (column + 1) * per_da] * fine).sum() / fine.sum()), 4),
                              "time_min": _apex(time, trace, top), "height": height, "snr": snr})
    found.sort(key=lambda ion: -ion["height"])
    kept, places = [], {}
    for ion in found:   # the two sets of windows see most ions twice: keep the taller copy
        nominal = int(round(ion["mz"]))
        if not any(abs(ion["mz"] - other["mz"]) <= .35 and abs(ion["time_min"] - other["time_min"]) <= SAME_PEAK_MIN
                   for near in (nominal - 1, nominal, nominal + 1) for other in places.get(near, ())):
            kept.append(dict(ion, signal=detector["name"], polarity=detector.get("polarity")))
            places.setdefault(nominal, []).append(ion)
    return kept


def _spike(time, flat, top):
    """The typical noise hit of an ion trace: the median of its non-zero points ``SNR_AWAY_MIN`` or more from the peak, 0
    for a trace with noise all along (``_snr`` then reads its noise from every point)."""
    quiet = flat[np.abs(time - time[top]) >= SNR_AWAY_MIN]
    busy = quiet[quiet > 0]
    return float(np.median(busy)) if busy.size and busy.size <= quiet.size / 2 else 0.


def _snr(time, flat, top, height):
    """An ion peak's signal-to-noise on its own extracted trace: its height over 1.4826 x MAD of the trace's points that
    carry any signal, SNR_AWAY_MIN or more from the peak (most points of an ion trace are zero, so the plain MAD is 0);
    the standard deviation of those points when fewer than ten carry signal.
    On a trace whose quiet points are all zero (the instrument kept nothing under its threshold) the noise lies below
    the smallest value kept, so the height over that value is the least the S/N can be. None when there is no quiet
    point to measure noise on."""
    quiet = flat[np.abs(time - time[top]) >= SNR_AWAY_MIN]
    busy = quiet[quiet > 0]
    if busy.size > quiet.size / 2:   # a trace with noise all along (not mostly zeros): its noise is read from every quiet point,
        busy = quiet                 # as the busy ones alone are only the upper half of it and make every bump look clear
    noise = 1.4826 * float(np.median(np.abs(busy - np.median(busy)))) if busy.size >= 10 else float(np.std(quiet)) if quiet.size else 0.
    if noise <= 0:
        kept = flat[flat > 0]
        noise = float(kept.min()) if quiet.size and kept.size else 0.
    return round(height / noise, 1) if noise > 0 else None


def ion_groups(ions):
    """Ions grouped by apex time, the tallest seeding: what elutes together, in every mode. ``time_min`` is the seed's."""
    groups = []
    for ion in sorted(ions, key=lambda item: -item["height"]):
        home = next((group for group in groups if abs(group["time_min"] - ion["time_min"]) <= SAME_PEAK_MIN), None)
        if home is None:
            groups.append({"time_min": ion["time_min"], "ions": [ion]})
        else:
            home["ions"].append(ion)
    return sorted(groups, key=lambda group: group["time_min"])


def _major(group):
    """The group's major ions, tallest first: those at ``SNR_PARENT`` or more on their own trace, without the 13C peak of
    a taller one."""
    major = []
    for ion in sorted(group["ions"], key=lambda item: -item["height"]):
        if (ion.get("snr") or 0.) < SNR_PARENT:
            continue
        if any(other["signal"] == ion["signal"] and carbon_isotope_peak(ion["mz"], ion["height"], other["mz"], other["height"]) for other in major):
            continue
        major.append(ion)
    return major


def _spectrum(ions, signal, top, most=40):
    """[m/z, height relative to the tallest] of the ``most`` tallest ions of one signal in a group, in order of m/z."""
    mine = sorted((ion for ion in ions if ion["signal"] == signal), key=lambda ion: -ion["height"])[:most]
    return [[ion["mz"], ion["height"] / top] for ion in sorted(mine, key=lambda ion: ion["mz"])]


def estimated_delay(peaks, groups):
    """How much later than the UV detector the mass spectrometer sees a compound, from the run itself, or 0.

    The median, over the five tallest UV peaks, of the time to the tallest ion group between 0.02 min before and
    0.1 min after each. Used when the run does not state the delay its software applied.
    """
    late = []
    for peak in sorted(peaks, key=lambda item: -max(entry["height"] for entry in item["channels"].values()))[:5]:
        near = [group for group in groups if -.02 <= group["time_min"] - peak["retention_time_min"] <= .1]
        if near:
            late.append(max(near, key=lambda group: max(ion["height"] for ion in group["ions"]))["time_min"] - peak["retention_time_min"])
    return float(np.median(late)) if late else 0.


# ---- the run --------------------------------------------------------------------------------------------

def interpret(run):
    """The peaks of a run: each UV peak with the ions that elute with it, and each group of ions without a UV peak.

    Returns ``{"method", "source", "trace", "channels", "area_channel", "ripple", "delay_min", "delay_from", "zones",
    "peaks", "ms_signals", "selected_ion_signals"}``. A peak has ``retention_time_min`` on the UV detector's
    clock, ``zone`` (None, "injection" or "wash"), ``uv`` (None or the merged UV peak), ``area_fraction`` (its share
    of the area channel's peak area outside the zones, None without a peak there), ``ions`` (major ions, each with
    ``mz``, ``relative_intensity``, ``height``, ``signal`` and ``polarity``; none for a group of small ions),
    ``all_ions`` (every ion with a real peak there, as [m/z, height, signal, polarity]) and ``spectra`` ({signal:
    [m/z, relative height] pairs of the tallest ions eluting with it}, kept for isotope checks and the display). Area shares compare peaks on one channel
    only: compounds differ in absorbance, so a share is not an amount.
    """
    peaks, area_channel, ripples, zones = uv_peaks(run)
    scans = [detector for detector in run["detectors"] if detector["kind"] == "MS" and len(detector["labels"]) > 1]
    ions = [ion for detector in scans for ion in ion_peaks(detector)]
    if not _channels(run) and not scans:
        raise ValueError("This run has no UV trace, other detector trace or full-scan MS signal to pick peaks on.")
    groups = ion_groups(ions)
    delay, delay_from = run.get("delay_min"), "stated by the run's software"
    if delay is None:
        delay, delay_from = estimated_delay(peaks, groups), "estimated from the run"
    rows = []
    for group in groups:
        major = _major(group)
        when = group["time_min"] - delay
        near = min(peaks, key=lambda peak: abs(peak["retention_time_min"] - when), default=None)
        uv = near if near is not None and abs(near["retention_time_min"] - when) <= UV_TO_IONS_MIN else None
        if uv is not None:   # one UV peak takes the ion group nearest to it; a second group beside it is its own row
            rival = next((row for row in rows if row["uv"] is uv), None)
            if rival is not None and abs(rival["ion_time_min"] - delay - uv["retention_time_min"]) <= abs(when - uv["retention_time_min"]):
                uv = None
            elif rival is not None:
                rival.update(uv=None, retention_time_min=rival["ion_time_min"] - delay)
        top = {signal: max(ion["height"] for ion in group["ions"] if ion["signal"] == signal) for signal in {ion["signal"] for ion in group["ions"]}}
        rows.append({"retention_time_min": uv["retention_time_min"] if uv is not None else when, "ion_time_min": group["time_min"], "uv": uv,
                     "ions": [{"mz": ion["mz"], "relative_intensity": ion["height"] / top[ion["signal"]], "height": ion["height"],
                               "signal": ion["signal"], "polarity": ion["polarity"], "snr": ion.get("snr")}
                              for place, ion in enumerate(major) if sum(other["signal"] == ion["signal"] for other in major[:place]) < MOST_IONS],
                     "all_ions": [[ion["mz"], ion["height"], ion["signal"], ion["polarity"]] for ion in group["ions"]],
                     "all_snr": [ion.get("snr") for ion in group["ions"]],
                     "spectra": {signal: _spectrum(group["ions"], signal, top[signal]) for signal in top}})
    rows += [{"retention_time_min": peak["retention_time_min"], "ion_time_min": None, "uv": peak, "ions": [], "all_ions": [], "spectra": {}}
             for peak in peaks if id(peak) not in {id(row["uv"]) for row in rows if row["uv"] is not None}]
    rows.sort(key=lambda row: row["retention_time_min"])
    for row in rows:
        row["zone"] = _zone(row["retention_time_min"], zones)
    total = sum(row["uv"]["channels"][area_channel]["area"] for row in rows
                if row["uv"] is not None and row["zone"] is None and area_channel in row["uv"]["channels"]) or 1.
    tic_heights = [sum(float(item[1]) for item in row["all_ions"]) if row["zone"] is None and row["all_ions"] else 0.0 for row in rows]
    tic_total = sum(tic_heights) or 0.0
    for row, tic_h in zip(rows, tic_heights):
        counted = row["uv"] is not None and row["zone"] is None and area_channel in row["uv"]["channels"]
        row["area_fraction"] = row["uv"]["channels"][area_channel]["area"] / total if counted else None
        row["tic_share"] = (tic_h / tic_total) if (tic_total > 0 and tic_h > 0) else None
    label = next((f"UV {wavelength:.0f} nm" if wavelength is not None else name for name, wavelength, _, _ in _channels(run) if name == area_channel),
                 "ion peaks")
    return {"method": METHOD, "source": run["source"], "trace": label, "channels": [name for name, _, _, _ in _channels(run)],
            "area_channel": area_channel, "ripple": ripples, "delay_min": float(delay), "delay_from": delay_from, "zones": zones,
            "peaks": rows, "ms_signals": [detector["name"] for detector in scans],
            "selected_ion_signals": [detector["name"] for detector in run["detectors"]
                                     if detector["kind"] == "MS" and len(detector["labels"]) < 2]}


def ion_trace(detector, mz, tolerance_da=.3):
    """(time, signal) of the ions within ``tolerance_da`` of ``mz`` in one MS signal: an extracted-ion chromatogram."""
    labels = np.asarray(detector["labels"], dtype=float)
    return detector["time_min"], detector["data"][:, np.abs(labels - mz) <= tolerance_da + 1e-6].sum(axis=1, dtype=np.float64)


def vendor_comparison(run, result):
    """The vendor software's own peak table beside this app's, channel by channel, for a run that carries one.

    Returns rows of ``{"signal", "vendor_peaks", "own_peaks", "both"}`` (peaks whose times agree within 0.02 min),
    with the vendor's peaks this app does not list and the reverse; an empty list for a run without a vendor table.
    """
    rows = []
    for signal, vendor in (run.get("vendor") or {}).get("peaks", {}).items():
        own = [row["uv"]["channels"][signal]["retention_time_min"] for row in result["peaks"] if row["uv"] and signal in row["uv"]["channels"]]
        if signal not in result["channels"]:
            continue
        theirs = [peak["retention_time_min"] for peak in vendor]
        both = [time for time in theirs if any(abs(time - mine) <= UV_TO_IONS_MIN for mine in own)]
        rows.append({"signal": signal, "vendor_peaks": len(theirs), "own_peaks": len(own), "both": len(both),
                     "vendor_only": [time for time in theirs if time not in both],
                     "own_only": [mine for mine in own if not any(abs(time - mine) <= UV_TO_IONS_MIN for time in theirs)]})
    return rows


# ---- listed compounds against the peaks --------------------------------------------------------------------

def _mode(ion, polarity):
    """The mode an observed ion is matched in: its own when the run recorded it, else the project's setting."""
    return ion.get("polarity") or polarity


def parent_ion(label):
    """Whether an ion is the molecule itself or one of its adducts (no loss, no dimer): the ions a mass counts by;
    a fragment ([M+H-C4H8]+) and an isotope partner are clues beside it, and a fragment counts only where no parent
    ion does (``in_source_fragment``)."""
    return bool(PARENT_ION.match(label))


def own_ion(label):
    """Whether an ion is the molecule itself, with a proton gained or lost or as it is drawn: no adduct, dimer or fragment."""
    return label in OWN_IONS or label.startswith("M")


def first_ion(label):
    """Whether a parent ion can make a mass seen on its own (``FIRST_IONS``, or the molecule drawn as an ion)."""
    return label in FIRST_IONS or label.startswith("M")


def peak_lines(result, candidates=(), tolerance_da=.3, polarity=None, reagents=()):
    """One line of text per peak; ``candidates`` are (name, SMILES) pairs matched to its ions.

    A compound matched through its own ion is named before one matched through adducts only, and a compound named in
    ``reagents`` that fits only as an adduct, dimer or fragment is set apart at the end: on a real run such fits
    took ions that belonged to products.
    """
    from .ions import matches

    lines = []
    for peak in result["peaks"]:
        text = f"{peak['retention_time_min']:.2f} min"
        if peak.get("area_fraction") is not None:
            text += f" · {100 * peak['area_fraction']:.0f}% of the {result['trace']} peak area"
        elif peak.get("zone"):
            text += f" · {peak['zone']} zone"
        elif peak.get("uv") is None:
            text += " · no UV peak"
        if peak["ions"]:
            text += " · m/z " + ", ".join(f"{ion['mz']:.1f}".rstrip("0").rstrip(".") + (ion.get("polarity") or "")
                                           for ion in sorted(peak["ions"], key=lambda ion: ((ion.get("polarity") or ""), ion["mz"])))
        else:
            text += " · no ion above background"
        fits, adducts = [], []
        for name, smiles in candidates:
            found = sorted({match["adduct"] for ion in peak["ions"]
                            for match in (matches(smiles, [ion["mz"]], tolerance_da=tolerance_da, polarity=_mode(ion, polarity)) if smiles else [])})
            if found:
                own = any(own_ion(label) for label in found)
                (adducts if name in reagents and not own else fits).append((not own, f"{name} ({', '.join(found)})"))
        fits = [fit for _, fit in sorted(fits, key=lambda item: item[0])]   # stable: the list's order within each kind
        lines.append(text + (" → fits " + "; ".join(fits) if fits else "")
                     + (" → only as a reagent's adduct: " + "; ".join(fit for _, fit in adducts) if adducts else ""))
    return lines


def pattern_words(check, composition) -> str:
    """An ion's isotope check (``ions.isotope_check``) in words, for the screen: "Br pattern agrees (M+2 0.95 of the
    ion, 0.98 expected)", or "isotope pattern is not that of Br (M+2 0.33 of the ion, 0.98 expected)". The
    relative heights (1:1 for Br, 3:1 for Cl) are checked for every such ion, and this says what the check found."""
    named = " and ".join(("" if composition.get(element) == 1 else f"{composition[element]} ") + element
                         for element in ("Br", "Cl") if composition.get(element, 0) > 0)
    numbers = f"M+2 {check['observed'][0]:.2f} of the ion, {check['expected'][0]:.2f} expected"
    if check["agrees"]:
        return f"{named or 'isotope'} pattern agrees ({numbers})"
    return (f"isotope pattern is not that of {named}" if named else "isotope pattern does not fit") + f" ({numbers})"


def pattern_refused(combined) -> dict:
    """{retention time rounded to 4 places: [sentence]} for each listed compound whose ion is at a peak but is not
    counted there because its isotope pattern does not fit, and whose mass is not otherwise seen at that peak."""
    places = {}
    for entry in combined["tiers"].values():
        for item in entry["seen"]:
            bad = [match for match in item["matches"] if match["isotopes"] is not None and not match["isotopes"]["agrees"]
                   and parent_ion(match["adduct"])]
            if bad and not item["mass"] and item["retention_time_min"] is not None:
                match = max(bad, key=lambda match: match["height"] or 0.)
                places.setdefault(round(item["retention_time_min"], 4), []).append(
                    f"m/z {match['mz']:.1f} fits {entry['name']} as {match['adduct']}, but its "
                    + pattern_words(match["isotopes"], match["composition"]))
    return places


def peak_fits(combined, reagents=()):
    """The listed compounds whose mass is seen at each peak, the best supported first: {retention time rounded to 4 places: [fit]}.

    ``combined`` is what ``combine`` returns and ``reagents`` the ids of the scheme's reagents. A fit is ``{"id",
    "name", "ions"`` (the labels of its ions seen there), ``"mz", "together"`` (how many different ions of the
    compound peak together there, ``combine``'s count), ``"pairs"`` (each ion as (label, m/z), its own ion first),
    ``"height", "reagent_adduct", "pattern"`` (``pattern_words`` of its first ion whose isotope pattern was checked,
    else "")``}``. A reagent that fits only as
    an adduct, dimer or fragment (``reagent_adduct``) comes after every other fit: a reagent's [M+NH4]+ or [2M+H]+
    is a chance match far more often than its own ion, and on a real run such fits took ions that belonged to
    products. Before them the order is: most ions together, then a compound's own ion before adducts alone, then
    the taller ion. Nothing is dropped, and what counts as a mass seen is ``combine``'s rule, unchanged.
    """
    places = {}
    for identifier, entry in combined["tiers"].items():
        for item in entry["seen"]:
            if not item["mass"] or not item.get("chosen", True) or item["retention_time_min"] is None:
                continue
            good = [match for match in item["matches"] if match["isotopes"] is None or match["isotopes"]["agrees"]]
            labels = sorted({match["adduct"] for match in good})
            own = any(own_ion(label) for label in labels)
            pairs = sorted({(match["adduct"], round(match["mz"], 1)) for match in good}, key=lambda pair: (not own_ion(pair[0]), pair[1]))
            checked = min((match for match in good if match["isotopes"] is not None),
                          key=lambda match: (not own_ion(match["adduct"]), match["mz"]), default=None)
            places.setdefault(round(item["retention_time_min"], 4), []).append({
                "id": identifier, "name": entry["name"], "ions": labels, "mz": sorted({round(match["mz"], 1) for match in good}),
                "pairs": pairs, "pattern": pattern_words(checked["isotopes"], checked["composition"]) if checked else "",
                "together": item["together"], "own": own, "height": max((match["height"] or 0.) for match in good),
                "reagent_adduct": identifier in reagents and not own})
    for fits in places.values():
        fits.sort(key=lambda fit: (fit["reagent_adduct"], -fit["together"], not fit["own"], -fit["height"], fit["name"]))
    return places


TIERS = {   # (NMR verdict, mass seen) -> what the two together say
    (True, True): "NMR and mass agree",
    (True, False): "NMR fits; mass not seen (it may not ionize)",
    (False, True): "Mass seen, NMR pattern does not fit: a compound of this formula, perhaps an isomer, may be the one present",
    (False, False): "Neither NMR nor mass supports it",
    (None, True): "Mass seen; no NMR comparison yet",
    (None, False): "No NMR comparison yet; mass not seen",
}


def nmr_supports(row):
    """Whether the NMR comparison supports this candidate: True, False, or None when there is no usable comparison.

    ``row`` is the candidate's screening row: ``eligible``, ``pattern`` (``matched``, ``total``, ``score``,
    ``kind``) when an HSQC, 13C or COSY spectrum ranked it, ``mixture_fit`` (``call``: present,
    undetermined or absent) from the 1H fit, and ``screening_score`` (0-100) with ``screening_rank``.

    The pattern match decides when there is one, because HSQC, 13C and COSY separate candidates far
    better than 1H: at least three quarters of the predicted signals found supports the compound,
    fewer than half does not, and in between says nothing. Without a pattern the 1H mixture fit's
    call is used, "undetermined" saying nothing. The 1H window score alone never decides: on real
    crudes it ranked present compounds no better than chance. Before any of that, ``distinct``
    (``screening_workflow._judge``) is read: a compound none of whose predicted signals is its own
    gets no verdict, and one whose own signals have no peak is not supported.
    """
    if not row or not row.get("eligible"):
        return None
    if (row.get("distinct") or {}).get("mass_partner"):   # found by an NMR signal set and a strong LC-MS case together
        return True
    distinct = (row.get("distinct") or {}).get("status")
    if distinct == "found" and (row["distinct"].get("fluorine") or {}).get("status") == "found":   # it alone explains its 19F signals
        return True
    if distinct in ("indistinguishable", "unclear"):   # nothing of its own is seen for certain: the spectra cannot say
        return None
    if distinct == "not_found":                        # its own signals have no peak, whatever its shared ones match
        return False
    pattern = row.get("pattern")
    if pattern and pattern.get("total"):
        found = pattern["matched"] / pattern["total"]
        return True if found >= .75 else False if found < .5 else None
    return {"present": True, "absent": False}.get((row.get("mixture_fit") or {}).get("call"))


def _neutral(mz, mode):
    """The neutral mass an ion would mean as [M+H]+, or as [M-H]- in negative mode."""
    return mz + PROTON if mode == "-" else mz - PROTON


def _every(peak):
    """Every ion with a real peak in a run's peak, as dicts; of a typed mass list, the masses."""
    if "all_ions" in peak:
        snrs = peak.get("all_snr") or [None] * len(peak["all_ions"])
        roles = peak.get("all_roles") or [None] * len(peak["all_ions"])
        return [{"mz": mz, "height": height, "signal": signal, "polarity": mode, "snr": snr, "role": role}
                for (mz, height, signal, mode), snr, role in zip(peak["all_ions"], snrs, roles)]
    return peak["ions"]


METAL_LIGHTER = {"Ir": (2.0, .373 / .627)}   # a metal's lighter isotopologue: its distance below the most abundant one
METAL_RATIO = 2.5  # (the formula's mass is for that one) and its height relative to it, within this factor either way: the
# run's centroids split a cluster unevenly (191Ir read 1.26 of 193Ir in one vial whose spectrum gives 0.79, natural 0.59)


def _own_isotopologue(match, peak) -> bool:
    """Whether a compound's own cation (M+ or M-, drawn as a charged structure), tagged an isotope by the components
    step, is the heavier isotopologue of its own metal: its lighter one stands below it at the metal's spacing and in
    the metal's ratio (an iridium photocatalyst's 193Ir M+ 769.2 was taken as the M+2 of its 191Ir ion 767.2 and
    never counted). Its metal pattern then counts as the compound's isotope evidence (``metal_pair``)."""
    if match["adduct"] not in ("M+", "M-") or not match.get("height"):
        return False
    for metal, (below, ratio) in METAL_LIGHTER.items():
        if (match.get("composition") or {}).get(metal):   # composition: element counts
            lighter = [ion["height"] or 0. for ion in peak.get("ions") or [] if abs(ion["mz"] - (match["mz"] - below)) <= .3]
            if any(ratio / METAL_RATIO <= height / match["height"] <= ratio * METAL_RATIO for height in lighter):
                return True
    return False


def in_source_fragment(good, claimed=(), tolerance_da=.3):
    """The in-source fragment that makes a compound's mass seen at a place where no parent ion does, or None
    ("Possibly from fragment": a Boc group falls off, an alcohol leaves as water, and some products show only
    that ion). Of ``good`` (a place's matches whose isotopes agree), the tallest that is a fragment of a group the
    structure has (``ions.LOSSES``, from [M+H]+ or [M-H]-, and ``ions.CATIONS``) at S/N ``SNR_PARENT`` or more on its
    own trace, which the components step read as a compound's own ion (one it read as a fragment or isotope of
    another reading there is that compound's), and which no other listed compound gives as its own ion or as a fragment
    (``claimed``: (m/z, mode) pairs): a Boc amine's [M+H-C5H8O2]+ is its free amine's [M+H]+, and a tropylium ion
    names no one benzyl compound."""
    found = [match for match in good if match.get("fragment") and (match.get("snr") or 0.) >= SNR_PARENT
             and match.get("role") in (None, "family")
             and not any(mode == match["polarity"] and abs(match["mz"] - mz) <= tolerance_da for mz, mode in claimed)]
    return max(found, key=lambda match: match["snr"], default=None)


def case_clues(case) -> str:
    """What a strong LC-MS case (``strong_case``) rests on, in words: "2 ions agree", "parent ion S/N 40, with 152.1
    ([M+H-C4H8]+)", or, seen through a fragment, "as the fragment [M+H-C4H8]+ (S/N 30), with its isotope pattern"."""
    if case.get("fragment"):
        head = f"as the fragment {case['fragment']} (S/N {case['snr']:.0f})"
        return head + (f", {case['together']} ions agree" if case["together"] >= 2 else
                       ", with " + (", ".join(case["fragments"]) or "its isotope pattern"))
    return (f"{case['together']} ions agree" if case["together"] >= 2 else
            f"parent ion S/N {case['snr']:.0f}, with " + (", ".join(case["fragments"]) or "its isotope pattern"))


def strong_case(entry, same_mass: bool) -> dict | None:
    """Whether a compound's LC-MS case is strong ("Equal partner"), from its ``combine`` entry: its
    mass is seen at one chosen peak (not tied with another place), and the ions there pass ``strong_evidence``, the
    one test components are listed by too. Never when another listed compound has the same mass (``same_mass``): among isomers and isobars only NMR
    decides; nor where its ions read two ways (an undecided pair: a monomer with its dimer, or one doubly charged ion). ``{"retention_time_min", "together", "snr", "fragments", "isotopes", "uv", "fragment"}`` (``uv``: a UV peak at that
    place; ``fragment``: the label of the in-source fragment the mass is seen through, standing in for the parent ion,
    else None) or None. The one test both uses of
    LC-MS in the verdict read (``screening_workflow._lcms_partner``)."""
    place = next((item for item in (entry or {}).get("seen") or [] if item.get("mass") and item.get("chosen", True)), None)
    if same_mass or place is None or place.get("tied") or place.get("alternative"):
        return None
    good = [match for match in place["matches"] if match["isotopes"] is None or match["isotopes"]["agrees"]]
    crediting = place.get("fragment")   # seen through a fragment: it stands where the parent ion would
    stands = [match for match in good if (match["adduct"] == crediting["adduct"] and match["mz"] == crediting["mz"] if crediting
                                          else parent_ion(match["adduct"]))]
    parent = max((match["snr"] for match in stands if match.get("snr") is not None), default=None)
    fragments = sorted({f"{match['mz']:.1f} ({match['adduct']})" for match in good
                        if not parent_ion(match["adduct"]) and "2M" not in match["adduct"] and match not in stands})
    isotopes = any(match["isotopes"] is not None and match["isotopes"]["agrees"] or match.get("metal_pair") for match in stands)
    together = place.get("together") or 0
    if not strong_evidence(together, parent, fragments, isotopes):
        return None
    best = max((match for match in stands if match.get("snr") is not None), key=lambda match: match["snr"], default=None)
    return {"retention_time_min": place.get("retention_time_min"), "together": together, "snr": parent,
            "fragments": fragments, "isotopes": isotopes, "uv": bool(place.get("uv")),
            "parent_mz": best["mz"] if best else None, "fragment": crediting["adduct"] if crediting else None}


def combine(candidates, rows, observed_mz, tolerance_da=.3, peaks=(), polarity=None, solvents=(), elements=None, preformed=(), detectors=(),
            ionization=None, losses=None):
    """NMR and LC-MS evidence side by side, for every candidate and for the masses no candidate explains.

    ``candidates`` are (id, name, SMILES) triples and ``rows`` their screening rows by id. ``peaks`` are
    the peaks of a run (``interpret``), read as its components (``components``: one per compound, background left out;
    ``solvents`` for [M+solvent+H]+, ``elements``, ``preformed`` and ``losses`` as ``components`` takes them); without them the
    observed masses count as one peak with no retention time. ``detectors``:
    the run's saved traces (``run_detectors``), so that the components are those the LC-MS tab shows, an ion read
    doubly charged or two ways (``_doubly_charged``) included: one reader, one reading. Each ion is matched to a compound's whole family (``ions.family``) in the ion's own
    mode when the run recorded it, else in ``polarity``.

    A compound's mass counts as seen when the extracted-ion trace of one ion of its family shows a real peak
    (``ion_peaks``) outside the injection and wash zones, unless that ion's isotope peaks contradict the
    compound's formula, and only through a parent ion at ``SNR_PARENT`` or, with none there,
    an in-source fragment of a group the compound has at that S/N (``in_source_fragment``; the place's ``fragment``).
    Each place records how many different ions of the family peak
    together there (``together``): one ion alone can be another compound's, two together rarely, so the number is
    shown beside every match.

    Returns ``tiers`` (candidate id -> tier, NMR verdict, ``mass`` ("seen" or None) and the places its ions
    were found, the place with most ions together first), ``unassigned`` (peaks with major ions no candidate
    explains: their m/z, mode, height, the neutral mass each would mean as [M+H]+ or [M-H]-, the Cl/Br content
    its own M+2 and M+4 suggest, ``main_ion_open`` (the m/z of the peak's tallest ion when a compound's mass is
    placed there and does not explain it, else None) and ``hand_on``, whether the group is large enough to look
    for a structure for) and ``repeated`` (one ion at two or more retention times: compounds of one formula, often isomers,
    that NMR must tell apart).
    """
    from .ions import family, halogen_hint, isotope_check, pattern

    typed = not peaks
    if peaks and any("all_snr" in peak and "component" not in peak for peak in peaks):   # a run's peaks with S/N: its components
        peaks = component_peaks(components({"peaks": peaks, "detectors": list(detectors), "metadata": {"ionization": ionization} if ionization else {}},
                                           solvents=solvents, tolerance_da=tolerance_da, loose=True,
                                           elements=elements, preformed=preformed, losses=losses))   # the flask's elements, drawn ions and groups
    if typed:
        peaks = [{"retention_time_min": None, "area_fraction": None, "ions": [{"mz": mz} for mz in observed_mz]}] if observed_mz else []
    flat = [(index, ion) for index, peak in enumerate(peaks) if not peak.get("zone") for ion in _every(peak)]
    masses = np.array([ion["mz"] for _, ion in flat], dtype=float)
    tiers, explained = {}, [[] for _ in peaks]
    # the ions each compound gives as its own or as a fragment: a fragment another listed compound gives too names neither
    by_fragment = not typed and str(ionization or "").upper() != "EI"
    claims = {identifier: [(ion["mz"], ion["polarity"]) for ion in family(smiles, ionization=ionization) if first_ion(ion["ion"]) or ion.get("fragment")]
              for identifier, _, smiles in candidates if smiles} if by_fragment else {}
    for identifier, name, smiles in candidates:
        places, ions_at = {}, {}
        for expected in family(smiles, neutral=typed, ionization=ionization) if smiles and len(masses) else ():   # a typed mass may be the molecule's own
            for position in np.flatnonzero(np.abs(masses - expected["mz"]) <= tolerance_da):
                index, ion = flat[position]
                if expected["polarity"] is not None and _mode(ion, polarity) not in (None, expected["polarity"]):
                    continue
                check = isotope_check(expected["composition"], (peaks[index].get("spectra") or {}).get(ion.get("signal")),
                                      ion["mz"], expected["charge"], tolerance_da)
                places.setdefault(index, []).append({"mz": float(ion["mz"]), "adduct": expected["ion"], "error_da": float(ion["mz"] - expected["mz"]),
                                                     "charge": expected["charge"], "composition": expected["composition"],
                                                     "height": ion.get("height"), "snr": ion.get("snr"), "isotopes": check,
                                                     "role": ion.get("role"),
                                                     **({"fragment": True, "polarity": expected["polarity"]} if expected.get("fragment") else {})})
                if check is None or check["agrees"]:
                    shares = pattern(expected["composition"]) or [0., 0.]
                    ions_at.setdefault(index, []).extend(
                        [ion["mz"]] + [ion["mz"] + k / expected["charge"] for k, share in zip((2, 4), shares) if share >= .1])
        seen = []
        for index, found in places.items():
            for match in found:   # a metal complex's own cation under its lighter isotopologue: its pattern is evidence
                if match.get("role") == "isotope" and _own_isotopologue(match, peaks[index]):
                    match["metal_pair"] = True
            good = [match for match in found if match["isotopes"] is None or match["isotopes"]["agrees"]]
            # A mass counts only when its ion can be extracted as a major peak, a rule that does not hold for
            # fragments: a parent ion at SNR_PARENT or above (or with no S/N recorded: typed masses, older runs)
            # makes the mass seen; fragments and dimers there are clues whatever their size.
            # For typed masses (no run, no S/N; a slide's neutral mass among them) any match counts.
            parents = good if typed else [match for match in good if parent_ion(match["adduct"])
                                          and (match.get("snr") is None or match["snr"] >= SNR_PARENT)
                                          and (match.get("role") not in ("fragment", "isotope") or match.get("metal_pair"))]   # a component's fragment is a clue
            if not typed and not any(first_ion(match["adduct"]) for match in parents):   # a lone [M+K]+ and the like
                parents = []
            # "Possibly from fragment": with no parent ion, a group's in-source fragment at SNR_PARENT
            # makes the mass seen too (a Boc compound seen only as [M+H-C4H8]+), as a fragment
            fragment = None if parents or not by_fragment else in_source_fragment(
                good, [pair for other, pairs in claims.items() if other != identifier for pair in pairs], tolerance_da)
            seen.append({"retention_time_min": peaks[index]["retention_time_min"], "matches": found,
                         "mass": "seen" if parents or fragment else None, "alternative": peaks[index].get("alternative"),
                         "together": len({match["adduct"] for match in good}), "index": index, "uv": bool(peaks[index].get("uv")),
                         "parent_height": max((match["snr"] if match.get("snr") is not None else match["height"] or 0.)
                                              for match in parents) if parents else fragment["snr"] if fragment else 0.,
                         **({"fragment": {key: fragment[key] for key in ("adduct", "mz", "snr")}} if fragment else {})})
        # One peak per compound (a structure that is clearly, or even probably, one peak is not given a
        # second): the place with its tallest parent ion, the same as the highest S/N
        # within one ion's trace (on two keyed runs it was the hand analysis's place for 10 of 11 compounds). A place
        # within TIED_SHARE of it with as many ions is a tie: shown too, marked. The others are left over: their ions
        # stay unexplained, open to other compounds and to the pool. A place seen through a parent ion comes before one
        # seen through a fragment, and ties only with its own kind.
        seen.sort(key=lambda item: (item["mass"] is None, "fragment" in item, -item["parent_height"], -item["together"],
                                    -max((match["height"] or 0.) for match in item["matches"]), item["retention_time_min"] or 0.))
        first = next((item for item in seen if item["mass"]), None)
        for item in seen:
            item["chosen"] = item is first or (first is not None and item["mass"] is not None
                                                and ("fragment" in item) == ("fragment" in first)
                                                and item["parent_height"] >= TIED_SHARE * first["parent_height"]
                                                and item["together"] >= first["together"])
            if item["chosen"]:
                explained[item["index"]] += ions_at.get(item["index"], [])
        for item in seen:   # "tied" once every chosen place is known
            item["tied"] = item["chosen"] and sum(other["chosen"] for other in seen) > 1
        grade = "seen" if any(item["mass"] and item["chosen"] for item in seen) else None
        verdict = nmr_supports(rows.get(identifier) or {})
        tiers[identifier] = {"tier": TIERS[(verdict, grade == "seen")], "nmr": verdict, "seen": seen, "name": name, "mass": grade}
    unassigned = []
    for index, peak in enumerate(peaks):
        left = [ion for ion in peak["ions"] if not ion.get("other")   # a minor compound's ions here can show a listed mass, never an open peak
                and not any(abs(ion["mz"] - mz) <= tolerance_da for mz in explained[index])]
        hints = {ion["mz"]: halogen_hint((peak.get("spectra") or {}).get(ion.get("signal")), ion["mz"], tolerance_da) for ion in left}
        left = [ion for ion in left if not any(hints[other["mz"]] and other.get("signal") == ion.get("signal")
                                               and abs(ion["mz"] - other["mz"] - k) <= tolerance_da
                                               for other in left for k in (2, 4))]   # its own M+2 or M+4
        if left:
            modes = [_mode(ion, polarity) for ion in left]
            main = max((ion for ion in peak["ions"] if not ion.get("other")), key=lambda ion: ion.get("height") or 0., default=left[0])
            unassigned.append({"retention_time_min": peak["retention_time_min"], "area_fraction": peak.get("area_fraction"),
                               "zone": peak.get("zone"), "mz": [ion["mz"] for ion in left], "polarity": modes,
                               "heights": [ion.get("height") for ion in left],
                               "neutral_if_protonated": [_neutral(ion["mz"], mode) for ion, mode in zip(left, modes)],
                               "halogens": [hints[ion["mz"]] for ion in left],
                               "main_ion_open": main["mz"] if explained[index] and main in left else None,
                               "hand_on": not peak.get("zone")})   # a component exists only above its S/N floor
    repeated, timed = [], [peak for peak in peaks if peak["retention_time_min"] is not None and not peak.get("zone")]
    # Every ion of every timed peak, per mode and sorted by m/z, so each m/z below looks only at the ions in its window
    # (a high-resolution run: 377 peaks of ~60 ions each, and every peak's every ion had been read once per m/z)
    held = {}
    for peak in timed:
        when = round(peak["retention_time_min"], 2)
        for ion in peak["ions"]:
            held.setdefault(ion.get("polarity"), []).append((ion["mz"], when))
    for mode, pairs in held.items():
        pairs.sort(key=lambda pair: pair[0])
        held[mode] = (np.array([mz for mz, _ in pairs], dtype=float), [when for _, when in pairs])
    for mz, mode in sorted({(round(ion["mz"], 1), ion.get("polarity")) for peak in timed for ion in peak["ions"]}, key=lambda item: item[0]):
        near, whens = held[mode]
        low, high = np.searchsorted(near, mz - tolerance_da - 1e-9, "left"), np.searchsorted(near, mz + tolerance_da + 1e-9, "right")
        times = sorted({whens[low + index] for index in np.flatnonzero(np.abs(near[low:high] - mz) <= tolerance_da)})
        if len(times) > 1 and not any(abs(item["mz"] - mz) <= tolerance_da and item["polarity"] == mode for item in repeated):
            repeated.append({"mz": mz, "polarity": mode, "retention_times_min": times,
                             "fits": [entry["name"] for entry in tiers.values()
                                      if any(abs(match["mz"] - mz) <= tolerance_da for item in entry["seen"] for match in item["matches"])]})
    return {"tiers": tiers, "unassigned": unassigned, "repeated": repeated}


def unexplained_masses(combined):
    """(m/z values, {m/z: mode}) the candidate pool takes: what is worth looking for a structure for.

    Of a run, the ``POOL_GROUPS`` strongest unassigned groups marked ``hand_on``, and of each the tallest unexplained
    ion of each mode: a group is one compound seen as several ions, and a structure is looked for once per mode,
    not once per adduct. Of a typed list, every unexplained mass.
    """
    groups = [item for item in combined["unassigned"] if item.get("hand_on", True)]
    masses, modes = [], {}
    if any(height is not None for item in groups for height in item.get("heights") or ()):
        groups = sorted(groups, key=lambda item: -max(height or 0. for height in item["heights"]))[:POOL_GROUPS]
        for item in sorted(groups, key=lambda item: item["retention_time_min"]):
            for mode in dict.fromkeys(item["polarity"]):
                height, mz = max((height or 0., mz) for mz, height, own in zip(item["mz"], item["heights"], item["polarity"]) if own == mode)
                masses.append(mz)
                if mode:
                    modes[mz] = mode
        return masses, modes
    for item in groups:
        for mz, mode in zip(item["mz"], item.get("polarity") or [None] * len(item["mz"])):
            masses.append(mz)
            if mode:
                modes[mz] = mode
    return masses, modes


def _when(item):
    return f"{item['retention_time_min']:.2f} min" if item["retention_time_min"] is not None else "the run"


def summary_html(result):
    """The masses no candidate explains and the masses seen at several retention times, as HTML."""
    from html import escape

    parts = []
    listed = [item for item in result["unassigned"] if not item.get("zone")]
    if listed:
        parts.append("<h3>Masses no listed compound explains</h3><p>A compound missing from the list may give these. "
                     "Neutral masses assume [M+H]+ for a positive ion and [M-H]- for a negative one; other adducts, dimers "
                     "and fragments give others. A halogen named here is read from the ion's own M+2 and M+4 peaks.</p><ul>")
        for item in listed:
            share = f", {100 * item['area_fraction']:.0f}% of the peak area" if item.get("area_fraction") is not None else ""
            modes = item.get("polarity") or [None] * len(item["mz"])
            parts.append(f"<li>{escape(_when(item))}{share}: " + ", ".join(
                f"m/z {mz:.1f}{mode or ''} (M ≈ {neutral:.1f}" + (f"; isotope peaks suggest {hint}" if hint else "") + ")"
                for mz, mode, neutral, hint in zip(item["mz"], modes, item["neutral_if_protonated"],
                                                   item.get("halogens") or [None] * len(item["mz"])))
                + ("" if item.get("hand_on", True) else " <i>(small: no structure is looked for)</i>") + "</li>")
        parts.append("</ul>")
    if result["repeated"]:
        parts.append("<h3>One mass at several retention times</h3><p>Two or more compounds share these formulas, often "
                     "isomers; the NMR comparison has to tell them apart.</p><ul>")
        for item in result["repeated"]:
            fits = f"; fits {escape(', '.join(item['fits']))}" if item["fits"] else ""
            parts.append(f"<li>m/z {item['mz']:g}{item.get('polarity') or ''} at " + ", ".join(f"{time:.2f}" for time in item["retention_times_min"])
                         + f" min{fits}</li>")
        parts.append("</ul>")
    return "".join(parts)


def mass_grade(smiles, peaks, tolerance_da=.3, polarity=None):
    """("seen" or None, the ions that fit where most of them peak together) for one structure against a run's peaks, by `combine`'s rule."""
    entry = combine([("it", "", smiles)], {}, (), tolerance_da, peaks, polarity)["tiers"]["it"]
    best = [item for item in entry["seen"] if item["mass"]]
    return entry["mass"], sorted({(round(match["mz"], 1), match["adduct"]) for item in best[:1] for match in item["matches"]
                                  if match["isotopes"] is None or match["isotopes"]["agrees"]})


def main_peaks(peaks):
    """The peaks a chemist reads first: those with a UV peak, and ion groups with a major ion (S/N ``SNR_PARENT``)."""
    return [peak for peak in peaks if peak.get("uv") is not None or peak["ions"]]


# ---- the spectra of a stretch of the run -----------------------------------------------------------------------

def peak_stretch(peak):
    """(start, end) in minutes, on the UV detector's clock, of the stretch a peak's spectra are averaged over.

    A UV peak's own bounds on the channel where it stands highest (where it has fallen to 2% of its height, or the
    valley shared with a neighbour); ``HALF_ION_PEAK_MIN`` either side of a peak only the mass spectrometer saw.
    """
    uv = peak.get("uv")
    if uv:
        return uv["channels"][uv["on"]]["start_min"], uv["channels"][uv["on"]]["end_min"]
    return peak["retention_time_min"] - HALF_ION_PEAK_MIN, peak["retention_time_min"] + HALF_ION_PEAK_MIN


def stretch_spectrum(time, data, start, end, background=True):
    """The mean spectrum recorded between ``start`` and ``end``, less the local background: ``(spectrum, spectra averaged, background spectra)``.

    ``data`` has one row per time and one column per wavelength or m/z. The background is the mean of the rows
    within ``FLANK_MIN`` before the stretch and of those within it after, the two sides weighing the same, so a
    baseline that slopes under the stretch is removed at its middle. One moment (``start == end``) is the nearest
    row as recorded: beside a peak's apex there is no background to take. The last number is 0 when nothing was
    subtracted. A neighbour that elutes inside a flank is subtracted with it; nothing here checks for that.
    """
    time = np.asarray(time, dtype=float)
    inside = np.flatnonzero((time >= start) & (time <= end))
    if not len(inside):
        inside = np.array([int(np.abs(time - (start + end) / 2).argmin())])
    spectrum, used = data[inside].mean(axis=0, dtype=np.float64), 0
    if background and end > start:
        low, high = time[inside[0]], time[inside[-1]]
        sides = [np.flatnonzero((time >= low - FLANK_MIN) & (time < low)), np.flatnonzero((time > high) & (time <= high + FLANK_MIN))]
        sides = [side for side in sides if len(side)]
        if sides:
            spectrum = spectrum - np.mean([data[side].mean(axis=0, dtype=np.float64) for side in sides], axis=0)
            used = sum(len(side) for side in sides)
    return spectrum, len(inside), used


def spectrum_at(time, data, t, reach=.005):
    """The mean of the spectra recorded within ``reach`` min of ``t``, or the nearest one when none is that close."""
    time = np.asarray(time, dtype=float)
    rows = np.flatnonzero(np.abs(time - t) <= reach)
    return data[rows if len(rows) else [int(np.abs(time - t).argmin())]].mean(axis=0, dtype=np.float64)


def baseline_spectrum(time, data, start, end, base):
    """The mean spectrum between ``start`` and ``end`` less the baseline under it: ``(spectrum, spectra averaged)``.

    ``base`` holds the times of the peak's two baseline points; the background is the spectra recorded there, drawn
    in a straight line between them as the chromatogram's baseline is, so a peak on a sloping baseline or riding on a
    neighbour loses what lies under it and no more. One moment (``start == end``) is the spectrum there less that
    line at that moment.
    """
    time = np.asarray(time, dtype=float)
    inside = np.flatnonzero((time >= start) & (time <= end))
    if not len(inside):
        inside = np.array([int(np.abs(time - (start + end) / 2).argmin())])
    first, last = (spectrum_at(time, data, when) for when in base)
    share = (float(time[inside].mean()) - base[0]) / (base[1] - base[0]) if base[1] > base[0] else 0.
    return data[inside].mean(axis=0, dtype=np.float64) - (first + (last - first) * share), len(inside)


def wavelength_trace(array, wavelength_nm, bandwidth_nm=4.):
    """(time, absorbance) at one wavelength of the diode-array spectra: the mean over ``bandwidth_nm`` about it, no reference wavelength."""
    labels = np.asarray(array["labels"], dtype=float)
    columns = np.abs(labels - wavelength_nm) <= bandwidth_nm / 2 + 1e-6
    if not columns.any():
        columns = np.arange(len(labels)) == np.abs(labels - wavelength_nm).argmin()
    return array["time_min"], array["data"][:, columns].mean(axis=1, dtype=np.float64)


def match_factor(first, second):
    """How alike in shape two spectra are, 0 to 1000: 1000 times the squared correlation of their points.

    The measure diode-array software uses to compare UV spectra; it does not depend on how much of either compound
    there is. Spectra that run opposite score 0.
    """
    first, second = first - first.mean(), second - second.mean()
    scale = float(np.sqrt((first @ first) * (second @ second)))
    correlation = float(first @ second) / scale if scale else 0.
    return 1000 * correlation ** 2 if correlation > 0 else 0.


def _band(wavelengths, spectrum):
    """The wavelength of a UV spectrum's tallest band from ``BAND_FROM_NM`` up: a local maximum standing ``BAND_SNR``
    times the spectrum's noise (its point-to-point scatter from ``BAND_NOISE_FROM_NM`` up) above the lower of its two
    flanks; None when it has none. The highest point itself is not used: below about 220 nm nearly every spectrum rises to the
    cut-off, so it named 210 nm ("below 210 nm") for peaks with a clear band at 260 nm. On a real run the bands kept
    stood 0.1 to 14 mAU high; the wiggles left out 0.01 to 0.02 mAU."""
    from scipy.signal import find_peaks

    above = wavelengths >= BAND_FROM_NM
    quiet = np.diff(spectrum[wavelengths >= BAND_NOISE_FROM_NM])
    noise = 1.4826 * float(np.median(np.abs(quiet - np.median(quiet)))) / np.sqrt(2) if len(quiet) >= 10 else 0.
    tops, _ = find_peaks(spectrum[above], prominence=max(BAND_SNR * noise, np.finfo(float).tiny))
    if not len(tops):
        return None
    return float(wavelengths[above][tops[int(np.argmax(spectrum[above][tops]))]])


def chromophores(peaks, array):
    """Which UV peaks of a run absorb with the same spectral shape: one entry per peak, None or ``{"maximum_nm", "group"}``.

    A peak's UV spectrum is the mean of the array spectra over its stretch less the local background
    (``stretch_spectrum``), read from ``MATCH_FROM_NM`` up. ``maximum_nm`` is its tallest band from ``BAND_FROM_NM``
    up (``_band``), None when it has none. Peaks are compared
    by ``match_factor``, the strongest spectrum seeding a group and each weaker one joining the first group whose
    seed it matches to ``SAME_SHAPE`` or more; ``group`` is a letter shared by two or more peaks, in order of
    retention time, or None for a spectrum no other peak matches. None for a peak without a UV peak, in the
    injection zone, or with a spectrum under ``WEAK_SPECTRUM`` times its point-to-point noise. One shape means one
    chromophore, not one compound: isomers, homologues and a product that keeps the starting material's absorbing
    part share it, and so do compounds that only absorb on the falling edge above 210 nm.
    """
    found = [None] * len(peaks)
    if array is None:
        return found
    usable = np.asarray(array["labels"], dtype=float) >= MATCH_FROM_NM
    wavelengths, data, spectra = np.asarray(array["labels"], dtype=float)[usable], array["data"][:, usable], {}
    if len(wavelengths) < 8:
        return found
    for place, peak in enumerate(peaks):
        if peak.get("uv") is None or peak.get("zone") == "injection":
            continue
        spectrum = stretch_spectrum(array["time_min"], data, *peak_stretch(peak))[0]
        bend = np.diff(spectrum, 2)
        noise = 1.4826 * float(np.median(np.abs(bend - np.median(bend)))) / np.sqrt(6)
        if spectrum.max() > 0 and spectrum.max() >= WEAK_SPECTRUM * noise:
            spectra[place] = spectrum
            found[place] = {"maximum_nm": _band(wavelengths, spectrum), "group": None}
    groups = []
    for place in sorted(spectra, key=lambda place: -spectra[place].max()):
        home = next((group for group in groups if match_factor(spectra[group[0]], spectra[place]) >= SAME_SHAPE), None)
        if home is None:
            groups.append([place])
        else:
            home.append(place)
    shared = sorted((sorted(group) for group in groups if len(group) > 1), key=lambda group: peaks[group[0]]["retention_time_min"])
    for number, group in enumerate(shared):
        for place in group:
            found[place]["group"] = (chr(65 + number % 26) * (1 + number // 26))
    return found


# ---- kept with the project ---------------------------------------------------------------------------------

def pack(run, result) -> bytes:
    """The traces a saved run is drawn from, as one compressed file: every UV channel, the array spectra and every mass spectrum.

    Mass spectra are kept as the non-zero cells of their matrix. The diode-array spectra are averaged to one every
    ``ARRAY_STEP_MIN`` (five a second) and kept as float32, about 2 MB of a run's 8 MB: a peak's UV spectrum is drawn
    from them.
    """
    import io

    arrays, names = {}, []
    for index, detector in enumerate(run["detectors"]):
        single = detector["kind"] != "MS" and detector["data"].shape[1] == 1
        array = detector["kind"] == "UV" and detector["data"].shape[1] > 1
        if not single and not array and detector["name"] not in result["ms_signals"]:
            continue
        names.append([detector["name"], detector["kind"], detector.get("polarity") or "", float(detector["labels"][0]) if single else 0.])
        time = np.asarray(detector["time_min"], dtype=float)
        if array:
            step = float(np.median(np.diff(time))) if len(time) > 1 else 0.
            every = max(1, int(round(ARRAY_STEP_MIN / step))) if step > 0 else 1
            rows = len(time) // every * every
            time = time[:rows].reshape(-1, every).mean(axis=1)
            arrays[f"labels{index}"] = np.asarray(detector["labels"], dtype=np.float32)
            arrays[f"spectra{index}"] = detector["data"][:rows].reshape(rows // every, every, -1).mean(axis=1).astype(np.float32)
        elif single:
            arrays[f"data{index}"] = detector["data"][:, 0].astype(np.float32)
        else:
            cells = np.flatnonzero(detector["data"])
            arrays[f"labels{index}"] = np.asarray(detector["labels"], dtype=np.float32)
            arrays[f"cells{index}"] = cells.astype(np.uint32)
            arrays[f"values{index}"] = detector["data"].ravel()[cells].astype(np.float32)
        arrays[f"time{index}"] = time.astype(np.float32)
        arrays[f"index{len(names) - 1}"] = np.array([index])
    buffer = io.BytesIO()
    np.savez_compressed(buffer, names=np.array(names, dtype=str), **arrays)
    return buffer.getvalue()


def unpack(contents: bytes) -> dict:
    """What `pack` kept: ``{"detectors": [...], "array": ...}``, the detectors in the shape the readers give.

    ``detectors`` are the single-wavelength channels and the mass spectra; ``array`` is the diode-array detector
    (``time_min``, ``labels`` in nm, ``data``), or None for a run without one or saved before they were kept.
    """
    import io

    with np.load(io.BytesIO(contents)) as saved:
        detectors, array = [], None
        for place, (name, kind, polarity, label) in enumerate(saved["names"]):
            index = int(saved[f"index{place}"][0])
            time = saved[f"time{index}"].astype(float)
            if f"spectra{index}" in saved:
                array = {"name": str(name), "kind": "UV", "polarity": None, "time_min": time,
                         "labels": saved[f"labels{index}"].astype(float), "data": saved[f"spectra{index}"]}
                continue
            if f"data{index}" in saved:
                labels, data = np.array([float(label)]), saved[f"data{index}"].astype(float)[:, None]
            else:
                labels = saved[f"labels{index}"].astype(float)
                flat = np.zeros(len(time) * len(labels), dtype=np.float32)
                flat[saved[f"cells{index}"]] = saved[f"values{index}"]
                data = flat.reshape(len(time), len(labels))
            detectors.append({"name": str(name), "kind": str(kind), "polarity": str(polarity) or None, "time_min": time,
                              "labels": labels, "data": data})
    return {"detectors": detectors, "array": array}


def run_identity(run) -> dict:
    """Whose run it is and when it was injected: ``{"sample", "injected_at", "injection_volume", "method"}``, each None
    when the file does not say. ``injected_at`` is ISO 8601 in UTC, so runs sort in injection order (the order carry-over
    is read in). ``run`` is a saved run (``saved_run``), an ``lcms-run`` record, the settings that hold a run, or what a
    reader returned (its ``metadata``): the reader's facts (OpenLab's SampleName, RunDateTime, InjectionVolume) are read
    wherever they were kept."""
    facts = (run.get("facts") or (run.get("run") or {}).get("facts") or (run.get("lcms_run") or {}).get("facts")
             or run.get("metadata") or {})
    when = None
    if facts.get("date"):
        from datetime import datetime, timezone
        text = re.sub(r"(\.\d{6})\d+", r"\1", str(facts["date"]).strip())     # OpenLab writes seven digits of a second
        try:
            parsed = datetime.fromisoformat(text)
            when = (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).isoformat(timespec="seconds")
        except ValueError:
            when = None
    return {"sample": (str(facts["sample"]).strip() or None) if facts.get("sample") else None, "injected_at": when,
            "injection_volume": facts.get("injection_volume"), "method": facts.get("method")}


_DETECTORS = {}   # traces artifact hash -> its detectors: one run is read in every comparison of an analysis
DETECTORS_KEPT = 4


def run_detectors(store, digest) -> list:
    """The detectors of a run's saved traces (its ``lcms_traces`` artifact), unpacked once per hash; [] without one."""
    if not digest:
        return []
    if digest not in _DETECTORS:
        while len(_DETECTORS) >= DETECTORS_KEPT:
            _DETECTORS.pop(next(iter(_DETECTORS)))
        _DETECTORS[digest] = unpack(store.read_artifact(digest))["detectors"]
    return _DETECTORS[digest]


def saved_run(saved, traces=None) -> dict:
    """One saved run as a viewer draws it: ``{"kind", "source", "trace", "peaks", "run", "detectors", "array"}``.

    ``saved`` holds what ``AnalysisController.import_lcms`` keeps of a run (``lcms_source``, ``lcms_trace``,
    ``lcms_peaks``, ``lcms_run``) and ``traces`` the contents of its ``lcms_traces`` file, or None.
    """
    kept = unpack(traces) if traces else {"detectors": [], "array": None}
    return {"kind": "LC-MS", "source": saved.get("lcms_source", ""), "trace": saved.get("lcms_trace", ""),
            "peaks": saved.get("lcms_peaks", []), "run": saved.get("lcms_run", {}), **kept}


def fill_snr(peaks, traces: bytes) -> list:
    """A run's peaks with every ion's S/N, for a run kept before S/N was: each ion's nominal-mass trace is
    taken again from the kept mass spectra (``pack``) and measured as ``ion_peaks`` measures it (``_snr``). Without
    it a parent ion carried no S/N and counted whatever its size. Peaks that have S/N are returned unchanged."""
    if all("all_snr" in peak for peak in peaks if peak.get("all_ions")):
        return peaks
    signals = {detector["name"]: detector for detector in unpack(traces)["detectors"] if detector["kind"] == "MS"}
    filled = []
    for peak in peaks:
        if "all_snr" in peak or not peak.get("all_ions") or peak.get("ion_time_min") is None:
            filled.append(peak)
            continue
        snrs = []
        for mz, height, signal, _ in peak["all_ions"]:
            detector = signals.get(signal)
            if detector is None:
                snrs.append(None)
                continue
            time, trace = ion_trace(detector, mz, .5)
            flat = trace - float(np.median(trace))
            near = np.flatnonzero(np.abs(time - peak["ion_time_min"]) <= 2 * SAME_PEAK_MIN)   # the ion's own apex, beside the group's
            top = int(near[flat[near].argmax()]) if len(near) else int(np.abs(time - peak["ion_time_min"]).argmin())
            snrs.append(_snr(time, flat, top, height))
        by_ion = {(round(mz, 4), signal): snr for (mz, _, signal, _), snr in zip(peak["all_ions"], snrs)}
        filled.append(dict(peak, all_snr=snrs, ions=[dict(ion, snr=by_ion.get((round(ion["mz"], 4), ion.get("signal"))))
                                                     for ion in peak["ions"]]))
    return filled


# ---- components: one entry per compound the run shows -----------------------------------------------------------

SNR_MEMBER = 10.          # an ion at this S/N or more can belong to a component; below it, it is noise or drifting background
CLUSTER_MIN = .05         # ion groups this close to a cluster's tallest one elute together (no UV peak to bound them)
RECUR_GROUPS, RECUR_SPAN_MIN = 5, 2.   # an ion at this many places spread this far apart, never at SNR_PARENT, is background
RAISED_LEVEL = .2         # and so is one whose trace's median through the run is this share of its highest point
SAME_APEX_MIN = .025      # the ions of one compound (adducts, fragments) peak within this of each other; isotope partners within CLUSTER_MIN
APEX_MIN = .03            # a UV peak's own ion peaks this close to its apex; other ions inside its bounds are other compounds
FRAGMENT_SHARE = .5      # a fragment is at most this share of its parent ion, has no adduct family of its own, and, if
# clear (SNR_PARENT), is a named loss: a co-eluting salt's anion was taken for a 40 Da loss from an acid's [M-H]- otherwise
TAIL_MIN, TAIL_SHARE = .15, .2
# an ion-only cluster this close to a component with the same main ion, at this share of it, is its tail
MOST_COMPONENTS = 30      # a safety limit on the compounds listed (UV ones by share, then by S/N); said when it bites
STRONG_IONS = 2           # ions of one family that agree on a mass: strong evidence by themselves (``strong_evidence``)
FOLD_MIN = .25            # a compound not shown joins the shown one this close as "other ions here"; farther, no row
BATCH_SHARE, BATCH_LEAST = .75, 4      # and one at the same time in this share of a batch's runs (at least this many)
BATCH_SAME_MIN = .1
BACKGROUND_ELSEWHERE = 3.   # a batch background ion is background at other times too, unless this many times taller there
BATCH_RATIO = 10.         # and at heights within this factor of each other: a catalyst strong in some vials and faint in others is no background
SATURATED_SHARE, SATURATED_LEAST = .99, 5e6   # a trace is clipped when two or more of its top scans reach this share of the
# run's largest count, when that is this large: one scan at the run's largest is just the run's tallest ion (a 330 trace
# with one such scan kept its 13C/12C ratio across the apex and its neighbours on a Gaussian: not clipped)
SATURATED_SCANS = 2
FAMILY = (   # (label, molecules, charge, polarity, mass added) of the ions a neutral mass is read from
    ("[M+H]+", 1, 1, "+", PROTON), ("[M+Na]+", 1, 1, "+", 22.989221), ("[M+NH4]+", 1, 1, "+", 18.033823),
    ("[M+K]+", 1, 1, "+", 38.963158), ("[2M+H]+", 2, 1, "+", PROTON), ("[2M+Na]+", 2, 1, "+", 22.989221),
    ("[M-H]-", 1, 1, "-", -PROTON), ("[M+HCOO]-", 1, 1, "-", 44.998201), ("[M+Cl]-", 1, 1, "-", 34.969402),
    ("[M+CH3COO]-", 1, 1, "-", 59.013851), ("[2M-H]-", 2, 1, "-", -PROTON),
    ("[M+2H]2+", 1, 2, "+", 2 * PROTON))   # read only of an ion its traces show to be doubly charged (``_doubly_charged``)
# A doubly charged ion from the traces. The instrument's centroids lie on a 0.1 m/z grid, but the isotope peak half a
# unit above a doubly charged ion is never a centroid of its own (none of the doubly charged ions named in the real
# runs showed one): the cluster is one centroid. What shows is the pair [M+2H]2+ and [M+H]+ at 2 m/z - 1.007, the same
# arithmetic as [M+H]+ with [2M+H]+, told apart by the 13C partner one unit above the lower ion: half the upper ion's
# share as a monomer, none as a doubly charged ion. On the real pairs the lower ion's share was 0.70 to 1.28 of half the
# upper's, or within 0.03 of nothing; the peak list did not serve (a raised background hid a clear partner from it).
CHARGE_SCANS = 4          # a partner's share is fitted over this many scans either side of the apex (``_partner_share``)
CHARGE_PRECISION = 5.     # the upper ion's own partner is measured to this many standard errors, and is at most FOLD_MOST[1]
CHARGE_ERRORS, CHARGE_SHARE = 3., 1 / 3   # the lower ion's partner, this many standard errors high, is still under this
# share of what a monomer's would be
# The neutrals a lower ion is named a fragment by: (mass, formula, the modes it is lost in). "+" alone: lost from [M+H]+
# only, as protonation drives it (an acetal's alcohol, a silyl or THP ether's silanol or dihydropyran, Cbz's benzyl
# alcohol); "+-" from [M-H]- too (water, CO2 from a carboxylate, ketene from an acetamide, dibenzofulvene from an Fmoc
# carbamate, and the losses named before modes were told apart).
NAMED_LOSSES = ((17.027, "NH3", "+-"), (18.011, "H2O", "+-"), (27.995, "CO", "+-"), (28.031, "C2H4", "+-"), (31.042, "CH5N", "+-"),
                (32.026, "CH4O", "+-"), (42.011, "C2H2O", "+-"), (43.990, "CO2", "+-"), (45.058, "C2H7N", "+-"), (46.005, "CH2O2", "+-"),
                (46.042, "C2H6O", "+"), (56.063, "C4H8", "+-"), (60.021, "C2H4O2", "+-"), (84.058, "C5H8O", "+"),
                (90.050, "C3H10OSi", "+"), (100.052, "C5H8O2", "+-"), (107.073, "C7H9N", "+-"), (108.058, "C7H8O", "+"),
                (132.097, "C6H16OSi", "+"), (174.144, "C9H22OSi", "+"), (178.078, "C14H10", "+-"), (222.068, "C15H10O2", "+-"),
                (256.128, "C16H20OSi", "+"), (20.006, "HF", "+-"))
# A protecting group's or an acetal's loss (``ions.LOSSES``): named only where a structure of the flask has the group,
# when the flask's structures are known (``components``' ``losses``)
GROUP_LOSSES = {"C2H6O", "C4H8", "C5H8O", "C5H8O2", "C7H8O", "C14H10", "C15H10O2", "C3H10OSi", "C6H16OSi", "C9H22OSi", "C16H20OSi"}
BOC_LOSSES = ((56.063, "C4H8"), (100.052, "C5H8O2"))   # a Boc group's losses, also with water, HF, CO2 or ammonia after them
PARTNER_TALLER = 2.2   # an isotope partner peaking with its ion may stand this many times it (Cl3, Br2); otherwise it is shorter
FOLD_MOST = {1: .7, 2: PARTNER_TALLER, 3: .7, 4: 1.}   # the most a heavier isotopologue stands, per Da, against the lightest
# (13C of a large ion, Br2's M+2, Cl4's M+4): a heavier ion beyond it is another compound (triflate at m/z 149 beside a
# dichloro fragment's 145, whose M+4 is a tenth of it)
# Isotope patterns read beside a component's tallest ion: (name, {offset in Da: height relative to that ion}).
# Ir: 191Ir/193Ir 37.3/62.7; B: 10B/11B 19.9/80.1; Pd: 104/105/106/108/110 against 106; Cl, Br from their abundances.
# Then the lightest and heaviest ion read for it: no Ir complex ion is lighter than Ir(ppy)2+ (501), and a 10B partner
# is read only on small ions (boronic acids): on larger ones a 0.25 M-1 ion came from other causes (a clipped trace, a neighbour).
# Boron: n atoms give M-1 at 0.248 n and M-2 at 0.0615 n(n-1)/2 of the all-11B ion (10B 19.9 %), the heavier ions small;
# a ladder is read up to m/z 700 (the boron ions of these runs lay below 600; above 700 two overlapping Ir clusters fit it).
ISOTOPE_PATTERNS = (("Ir", {-2: .595}, 500., 5e3), ("Ir", {2: 1.68}, 500., 5e3), ("Pd", {-2: .41, -1: .82, 2: .97, 4: .43}, 200., 5e3),
                    ("four B", {-1: .99, -2: .37}, 0., 700.), ("three B", {-1: .745, -2: .18}, 0., 700.), ("two B", {-1: .496, -2: .06}, 0., 700.),
                    ("B", {-1: .248}, 0., 350.),
                    ("two Br", {-2: .51, 2: .49}, 0., 5e3), ("Br and Cl", {-2: .77, 2: .24}, 0., 5e3), ("Br", {2: .97}, 0., 5e3),
                    ("two Cl", {2: .64, 4: .10}, 0., 5e3), ("Cl", {2: .32}, 0., 5e3))
HALOGEN_PATTERNS = ("two Br", "Br and Cl", "Br", "two Cl", "Cl")
UNEXPLAINED = "unexplained"   # a component's halogen pair (M+2 peaking with the ion, on two of its ions) in a flask without that halogen
IR_HEAVIER_MOST = .3   # an Ir ion's M+2 holds only 13C and 15N partners; a tetrachloro dimer's M-2 at 0.78 had passed for 191Ir
IR_CARBON_LEAST = .15  # an Ir complex carries 20 carbons or more: its heavier ion's 13C partner stands at least this share of it
IR_MIDDLE_MOST = .6    # between an Ir pair only the lighter ion's 13C partner stands, at most this share of it; a three-boron
# cluster (567 : 568 : 569 = 0.68 : 1 : 0.48) with its tallest ion in the middle had passed for Ir
CONTAMINANTS = ((102.128, "+", "triethylamine [M+H]+"), (130.159, "+", "DIPEA [M+H]+"), (256.264, "+", "palmitamide [M+H]+"),
                (282.279, "+", "oleamide [M+H]+"), (284.295, "+", "stearamide [M+H]+"), (279.159, "+", "dibutyl phthalate [M+H]+"),
                (301.141, "+", "dibutyl phthalate [M+Na]+"), (391.284, "+", "bis(2-ethylhexyl) phthalate [M+H]+"),
                (413.266, "+", "bis(2-ethylhexyl) phthalate [M+Na]+"), (214.090, "+", "N-butylbenzenesulfonamide [M+H]+"))


def _ions_of(peak):
    """A run peak's ions with S/N as dicts, outside nothing: [{"mz", "height", "signal", "polarity", "snr"}]."""
    when = peak.get("ion_time_min", peak["retention_time_min"]) if peak.get("all_ions") else peak.get("ion_time_min")
    return [dict(ion, time=when, rt=peak["retention_time_min"]) for ion in _every(peak)]


def _background(peaks, others, detectors=()):
    """The (nominal m/z, mode) pairs that are background, and the (nominal, mode, time) of a batch's recurrences.

    In its own run an ion is background when it has a real peak at ``RECUR_GROUPS`` places spread over
    ``RECUR_SPAN_MIN`` and never reaches ``SNR_PARENT`` (a strong compound's ion also shows small peaks all along the
    run), or when its trace (``detectors`` given) stays at ``RAISED_LEVEL`` of its highest point through the run. With
    ``others``, an ion at the same time in ``BATCH_SHARE`` of the batch's runs is background there."""
    places, best = {}, {}
    for peak in peaks:
        for ion in _ions_of(peak):
            if ion["time"] is not None:
                key = (round(ion["mz"]), ion.get("polarity"))
                places.setdefault(key, []).append(ion["time"])
                best[key] = max(best.get(key, 0.), ion.get("snr") or 0.)
    always = {key for key, times in places.items()
              if len(times) >= RECUR_GROUPS and max(times) - min(times) >= RECUR_SPAN_MIN and best[key] < SNR_PARENT}
    for detector in detectors:
        if detector["kind"] != "MS":
            continue
        for key in places:
            if key[1] == detector.get("polarity") and key not in always:
                trace = ion_trace(detector, key[0], .5)[1]
                if trace.max() > 0 and float(np.median(trace)) >= RAISED_LEVEL * float(trace.max()):
                    always.add(key)
    timed = []
    if others:
        runs = [peaks] + [run["peaks"] if isinstance(run, dict) else run for run in others]
        clear = [[(round(ion["mz"]), ion.get("polarity"), ion["time"], ion["height"]) for peak in run for ion in _ions_of(peak)
                  if ion["time"] is not None and (ion.get("snr") or 0) >= SNR_PARENT] for run in runs]   # weak traces of a compound do not count
        if len(runs) >= BATCH_LEAST:
            for mz, mode, when, height in clear[0]:
                heights = [max(item[3] for item in matched) for matched in
                           ([item for item in run if item[0] == mz and item[1] == mode and abs(item[2] - when) <= BATCH_SAME_MIN] for run in clear) if matched]
                if len(heights) >= BATCH_SHARE * len(runs) and max(heights) <= BATCH_RATIO * min(heights):
                    timed.append((mz, mode, when, height))
    return always, timed


def _is_background(ion, always, timed):
    key = (round(ion["mz"]), ion.get("polarity"))
    return key in always or any(key == (mz, mode) and (abs((ion.get("time") or 0) - when) <= BATCH_SAME_MIN
                                                       or ion["height"] <= BACKGROUND_ELSEWHERE * height) for mz, mode, when, height in timed)


def _family(ions, top, solvents, doubly=(), preformed=()):
    """(neutral mass, [{"mz", "ion", "snr"}]) best supported by the ions eluting with ``top``: the reading of ``top``
    as [M+H]+, [M+Na]+, ... (or [M-H]-, ... in negative mode), and as [M+solvent+H]+, that most other ions agree with.

    An ion whose m/z is in ``doubly`` (``_doubly_charged``) is read as [M+2H]2+ and as nothing else; no other ion is.
    A ``top`` that is one of the flask's ``preformed`` ions (m/z, label: ``ions.preformed``) is that ion and no adduct:
    the mass is its own, and no ion agrees with it."""
    drawn = next((label for mz, label in preformed if label[-1] == (top.get("polarity") or "+") and abs(top["mz"] - mz) <= .3), None)
    if drawn:
        mass = top["mz"] * int(drawn[1:-1] or 1)
        return mass, [{"mz": top["mz"], "ion": drawn, "snr": top.get("snr"), "implied": mass}]
    family = FAMILY + tuple((f"[M+{name}+H]+", 1, 1, "+", mass + PROTON) for name, mass in solvents)
    readings = [entry for entry in family if entry[3] == (top.get("polarity") or "+") and (entry[2] == 2) == (top["mz"] in doubly)]
    masses = [(top["mz"] * charge - added) / molecules for _, molecules, charge, _, added in readings]
    # Which ion is which member of the family under every reading at once (reading x ion x member): the same sums as
    # one ion and member at a time, which had been most of reading a high-resolution run's peaks
    molecules_, charges, signs, added_ = (np.array(column) for column in list(zip(*family))[1:])
    places = np.array([ion["mz"] for ion in ions], dtype=float)
    fits = ((np.array([ion.get("polarity") or "+" for ion in ions], dtype=object)[:, None] == signs[None, :])
            & ((charges[None, :] == 2) == np.array([ion["mz"] in doubly for ion in ions], dtype=bool)[:, None]))
    expected = (molecules_[None, :] * np.array(masses, dtype=float)[:, None] + added_[None, :]) / charges[None, :]
    hits = (np.abs(places[None, :, None] - expected[:, None, :]) <= .3) & fits[None, :, :]
    best = None
    for (label, *_), mass, hit in zip(readings, masses, hits):
        agree = [{"mz": ions[index]["mz"], "ion": family[member][0], "snr": ions[index].get("snr"),
                  "implied": (ions[index]["mz"] * family[member][2] - family[member][4]) / family[member][1]}
                 for index, member in zip(*(axis.tolist() for axis in np.nonzero(hit)))]
        agree = list({(item["mz"], item["ion"]): item for item in agree}.values())
        others = len({item["mz"] for item in agree}) - 1
        if label == "[M+Na]+":   # an Na adduct is confirmed by its positive siblings or by [M-H]-: a negative acetate, formate
            # or chloride adduct within 0.3 Da of nearly any guess (one at S/N 29 made a 147.0 [M+H]+ read as [M+Na]+ of M 123.9)
            others = len({item["mz"] for item in agree if item["ion"].endswith("+") or item["ion"] == "[M-H]-"}) - 1
        if label not in FIRST_IONS + ("[M+2H]2+",) and others < 2 or label == "[M+Na]+" and others < 1:
            continue   # the tallest ion read as a dimer, K or NH4 adduct needs two other ions to agree; as [M+Na]+, one
        if best is None or len({item["mz"] for item in agree}) > len({item["mz"] for item in best[1]}):
            best = (mass, agree)
    alone = top["mz"] - PROTON if (top.get("polarity") or "+") == "+" else top["mz"] + PROTON
    return best or (alone, [{"mz": top["mz"], "ion": "[M+H]+" if (top.get("polarity") or "+") == "+" else "[M-H]-",
                             "snr": top.get("snr"), "implied": alone}])


def _own_support(ion, ions, solvents, doubly=()):
    """How many ions peaking with ``ion`` agree on a reading of it as a parent ion (``_family``)."""
    together = [other for other in ions if abs((other.get("time") or 0) - (ion.get("time") or 0)) <= SAME_APEX_MIN]
    return len({item["mz"] for item in _family(together, ion, solvents, doubly)[1]})


def _own_family(ion, ions, solvents, doubly=()):
    """Whether two other ions peaking with ``ion`` agree with a reading of it as a parent ion: then it is a compound's,
    not a fragment of a taller one (a co-eluting compound's [M+H]+ with its [M+Na]+ and [2M+H]+)."""
    return _own_support(ion, ions, solvents, doubly) >= 3


def _partner_share(detector, ion):
    """(share, its standard error) of the trace one unit above an ion that rises and falls with the ion's own trace:
    its 13C partner, whatever else that trace holds. Least squares over ``CHARGE_SCANS`` either side of the apex, each
    trace less its own sloping level; None at the edge of the run or for a flat trace."""
    labels, time = np.asarray(detector["labels"], dtype=float), np.asarray(detector["time_min"], dtype=float)
    apex = int(np.abs(time - (ion.get("time") or 0)).argmin())
    block = detector["data"][max(0, apex - CHARGE_SCANS):apex + CHARGE_SCANS + 1]
    level = np.column_stack([np.ones(len(block)), np.arange(len(block), dtype=float)])
    own, above = (block[:, np.abs(labels - mz) <= .3 + 1e-6].sum(axis=1, dtype=np.float64) for mz in (ion["mz"], ion["mz"] + ISOTOPE_DA))
    own, above = (trace - level @ np.linalg.lstsq(level, trace, rcond=None)[0] for trace in (own, above))
    if len(block) < 2 * CHARGE_SCANS + 1 or not own @ own:
        return None
    share = float(own @ above / (own @ own))
    left = above - share * own
    return share, float(np.sqrt(left @ left / (len(block) - 3) / (own @ own)))


def _doubly_charged(ions, cells):
    """The m/z of the clear positive ions (``SNR_PARENT``) whose traces show them doubly charged, given the run's MS
    detectors by name (none: no ion). Such an ion peaks with another at 2 m/z - 1.007, its [M+H]+, which has a 13C
    partner, and has none of its own one unit up: as [M+H]+ under a [2M+H]+ it would have one of half that share.

    A pair whose lower ion's partner is shown neither absent nor present (in a screen vial 225.2 beside 449.4: 0.10 +/-
    0.05, against 0.10 for a monomer and 0 for a doubly charged ion) is added as the tuple (lower m/z, upper m/z): its
    reading as [M+H]+ with [2M+H]+ stands, with the other reading beside it (``alternative``)."""
    found, clear = set(), [ion for ion in ions if (ion.get("polarity") or "+") == "+" and (ion.get("snr") or 0) >= SNR_PARENT]
    for lower in clear:
        for upper in clear:
            if (upper.get("signal") in cells and upper.get("signal") == lower.get("signal") and abs(upper["mz"] - (2 * lower["mz"] - PROTON)) <= .3
                    and abs((upper.get("time") or 0) - (lower.get("time") or 0)) <= SAME_APEX_MIN):
                whole, half = (_partner_share(cells[lower["signal"]], ion) for ion in (upper, lower))
                if (whole and half and CHARGE_PRECISION * whole[1] <= whole[0] <= FOLD_MOST[1]
                        and max(half[0], 0.) + CHARGE_ERRORS * half[1] <= CHARGE_SHARE * whole[0] / 2):   # a share below zero is no partner, not more proof
                    found.add(lower["mz"])
                elif not (whole and half and CHARGE_PRECISION * whole[1] <= whole[0]
                          and half[0] - CHARGE_ERRORS * half[1] >= CHARGE_SHARE * whole[0] / 2):
                    found.add((lower["mz"], upper["mz"]))   # a monomer is shown only by both partners measured, the lower's there
    return found


def _alternative(doubly, agree):
    """The other reading of a monomer read with its [2M+H]+ from an undecided pair of ``_doubly_charged``:
    ``{"neutral_mass", "mass_from": [[M+2H]2+, [M+H]+]}``, or None. Only a reading that rests on that pair alone: an
    [M+Na]+ or another ion agreeing with the monomer decides for it."""
    if any(item["ion"] not in ("[M+H]+", "[2M+H]+") for item in agree):
        return None
    for low, high in (item for item in doubly if isinstance(item, tuple)):
        lower = next((item for item in agree if item["ion"] == "[M+H]+" and abs(item["mz"] - low) <= .3), None)
        upper = next((item for item in agree if item["ion"] == "[2M+H]+" and abs(item["mz"] - high) <= .3), None)
        if lower and upper:
            return {"neutral_mass": round(float(upper["mz"] - PROTON), 1),
                    "mass_from": [{"mz": lower["mz"], "ion": "[M+2H]2+", "snr": lower.get("snr")}, {"mz": upper["mz"], "ion": "[M+H]+", "snr": upper.get("snr")}]}
    return None


BASIC_N = ("[NX3;!$(N-[C,S,P]=[O,S,N]);!$(N-[N,O]);!$(N-a=O)]", "[nX2;r6]")   # amines (anilines too) and pyridine-type N


def basic_nitrogens(smiles) -> int:
    """The nitrogens of a structure that take a proton in an acidic eluent (``BASIC_N``)."""
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles or "")
    return 0 if molecule is None else len({match[0] for pattern in BASIC_N for match in molecule.GetSubstructMatches(Chem.MolFromSmarts(pattern))})


def undecided_word(alternative, mass, listed, tolerance=.3) -> tuple[str, str]:
    """(word, reason) of a listed compound of ``mass`` whose ions are an undecided pair (``alternative`` of its place):
    "Same mass as M x read doubly charged" for the monomer, "... read singly charged" for the doubled mass, and both
    readings in full. ``listed``: (name, SMILES, neutral mass) of the listed compounds, for the one tie-break the data
    allow: a doubly charged reading needs two basic sites, so where the listed structures at the doubled mass have two
    basic nitrogens and those at the single mass none, the reason says which reading they favor (the word stays)."""
    lower, upper = (item["mz"] for item in alternative["mass_from"])
    single, doubled = round(lower - PROTON, 1), alternative["neutral_mass"]
    is_doubled = abs(mass - doubled) <= tolerance
    word = f"Same mass as M {single:.1f} read singly charged" if is_doubled else f"Same mass as M {doubled:.1f} read doubly charged"
    reason = (f"Its mass rests on m/z {lower:.1f} and {upper:.1f}, which read either as [M+H]+ and [2M+H]+ of M {single:.1f} or as "
              f"[M+2H]2+ and [M+H]+ of M {doubled:.1f}: the run cannot tell which (the 13C partner of {lower:.1f} is too noisy).")
    at_single = [(name, basic_nitrogens(smiles)) for name, smiles, value in listed if abs(value - single) <= tolerance]
    at_doubled = [(name, basic_nitrogens(smiles)) for name, smiles, value in listed if abs(value - doubled) <= tolerance]
    if at_doubled and at_single and all(count >= 2 for _, count in at_doubled) and all(count == 0 for _, count in at_single):
        reason += (f" The listed structures favor the doubly charged reading: {', '.join(name for name, _ in at_doubled)} "
                   f"{'has' if len(at_doubled) == 1 else 'have'} two basic nitrogens to carry two protons, "
                   f"{', '.join(name for name, _ in at_single)} none.")
    return word, reason


def alternative_text(component) -> str:
    """Both readings of a component whose mass an undecided pair gives, in full, for the chemist to decide by eye;
    "" for any other."""
    other = component.get("alternative")
    if not other:
        return ""
    reading = ", ".join(f"{item['ion']} {item['mz']:.1f}" for item in component.get("mass_from") or [] if item["ion"] in ("[M+H]+", "[2M+H]+"))
    doubled = ", ".join(f"{item['ion']} {item['mz']:.1f}" for item in other["mass_from"])
    return (f"Either M {component['neutral_mass']:.1f} ({reading}) or M {other['neutral_mass']:.1f} ({doubled}): the 13C partner of "
            f"{other['mass_from'][0]['mz']:.1f} is too noisy in this run to tell a monomer with its dimer from one doubly charged ion.")


def _in_flask(name, elements, mode="+"):
    """Whether the flask can give a named isotope pattern: it holds every element of it (``elements`` None: the flask
    is not known, so any pattern can be named). One chlorine needs no source in negative mode: [M+Cl]- forms from the
    chloride of any system."""
    needed = set(re.findall(r"[A-Z][a-z]?", name))
    if mode == "-" and name != "two Cl":
        needed.discard("Cl")
    return elements is None or needed <= set(elements)


def _isotopes(spectrum, mz, elements=None, mode="+"):
    """The metal or halogen pattern beside an ion, from the peak's spectrum of [m/z, relative height]: {"pattern",
    "note"} or None. The patterns of the flask's ``elements`` (``_in_flask``) are tried first, so that an M+2 at 0.75
    with an M+4 is two Cl where the flask holds chlorine and no bromine; a pattern of an element it does not hold is
    returned only when none of its own fits, for ``components`` to report unnamed."""
    if not spectrum:
        return None
    points = np.asarray(spectrum, dtype=float)
    places, heights = points[:, 0], points[:, 1]

    def tallest(base, apart=0.):
        """The tallest point whose m/z is within 0.3 of ``base`` + ``apart``, reckoned as abs(at - base - apart): one
        filter of the spectrum, where each test had walked it point by point (most of reading a high-resolution run)."""
        near = heights[np.abs(places - base - apart) <= .3]
        return float(near.max()) if len(near) else 0.
    own = tallest(mz)
    if not own:
        return None
    for name, expected, lightest, heaviest in sorted(ISOTOPE_PATTERNS, key=lambda item: not _in_flask(item[0], elements, mode)):
        if not lightest <= mz <= heaviest:
            continue
        seen = {offset: tallest(mz, offset) / own for offset in expected}
        heavier = tallest(mz, 2) / own
        heaviest = tallest(mz, 4) / own
        if name == "Ir" and (-2 in expected and heavier > IR_HEAVIER_MOST or 2 in expected and heaviest > .5):
            continue   # a large M+2 beside an M-2, or an M+4 beside an M+2, is a halogen pattern (Cl4, Br2), not iridium's
        if name == "Ir":   # the pair is two units apart with only the lighter ion's 13C partner between them
            lighter = mz - 2 if -2 in expected else mz
            middle = tallest(lighter, 1) / own
            heavy = mz if -2 in expected else mz + 2
            heavy_height = tallest(heavy)
            carbon = tallest(heavy, 1)
            if middle > IR_MIDDLE_MOST * (seen.get(-2, 1.) if -2 in expected else 1.) or carbon < IR_CARBON_LEAST * heavy_height:
                continue   # a lone pair 2 Da apart with no 13C partner (m/z 513.7 / 515.7 in a boron vial) is no Ir complex
        if (name == "B" or name.endswith(" B")) and (tallest(mz, 2) / own > .5
                                                     or tallest(mz, 1) / own > .6):
            continue   # a boron ladder's heavier ions are only 13C partners (an Ir cluster's M+1 is its 193Ir peak)
        if all(abs(seen[offset] - share) <= max(.08, .25 * share) for offset, share in expected.items()) and not (
                name == "B" and tallest(mz, -2) / own > .1):   # 10B alone: no M-2
            return {"pattern": name, "note": ", ".join(f"m/z {mz + offset:.1f} at {seen[offset]:.2f}" for offset in expected)
                    + f" of m/z {mz:.1f}"}
    return None


EI_NAMED_LOSSES = ((15.024, "CH3"), (17.003, "OH"), (18.011, "H2O"), (27.995, "CO"), (28.031, "C2H4"),
                   (29.003, "CHO"), (29.039, "C2H5"), (31.018, "OCH3"), (34.969, "Cl"), (43.018, "C2H3O"),
                   (43.055, "C3H7"), (45.034, "C2H5O"), (45.993, "NO2"), (57.070, "C4H9"), (59.013, "C2H3O2"),
                   (68.995, "CF3"), (77.039, "C6H5"), (78.918, "Br"), (89.042, "C3H9OSi"), (90.050, "C3H10OSi"),
                   (91.055, "C7H7"), (126.904, "I"))
EI_CONTAMINANTS = ((207.033, "+", "siloxane column bleed (D3)"), (281.052, "+", "siloxane column bleed (D4)"),
                   (355.070, "+", "siloxane column bleed (D5)"))


def _ei_loss_formula(loss, elements=None):
    def held(formula):
        return elements is None or set(re.findall(r"[A-Z][a-z]?", formula)) - {"H"} <= set(elements)

    return next((formula for mass, formula in EI_NAMED_LOSSES if abs(mass - loss) <= .35 and held(formula)), None)


def _ei_family_reading(together, top):
    """For 70 eV EI (GC-MS): choose the highest-m/z clear non-isotopologue molecular ion M+ at this apex,
    which may be smaller than a base-peak fragment (e.g. [M-Br]+ or tropylium m/z 91)."""
    siloxane = {207, 281, 355}
    candidates = [ion for ion in together if (ion.get("snr") or 0) >= SNR_MEMBER and round(ion["mz"]) not in siloxane]
    if not candidates:
        candidates = [top]
    parent = max(candidates, key=lambda ion: ion["mz"])
    if parent is not top and parent["mz"] - top["mz"] < 14.0 and abs(parent["mz"] - top["mz"] - 1.0) > 0.35:
        parent = top
    mass = float(parent["mz"])
    agree = [{"mz": parent["mz"], "ion": "M+", "snr": parent.get("snr"), "implied": mass}]
    return parent, mass, agree


def _loss_formula(loss, elements=None, mode="+", losses=None):
    """The neutral lost from the ion of ``mode`` ("+" or "-"), from ``NAMED_LOSSES`` (the closest that fits in that mode)
    or a Boc loss followed by water, HF, CO2 or ammonia; None if none fits. A loss that needs an element the
    flask lacks (``elements``; None: not known) is not named: HF where nothing holds fluorine. Hydrogen is not asked
    for. A ``GROUP_LOSSES`` neutral needs its group in a structure of the flask (``losses``: ``ions.group_losses``;
    None: not known): a 132 Da loss is TBSOH only where a TBS or TES ether is drawn."""
    def held(formula):
        return ((elements is None or set(re.findall(r"[A-Z][a-z]?", formula)) - {"H"} <= set(elements))
                and (losses is None or formula not in GROUP_LOSSES or formula in losses))

    named = min(((abs(mass - loss), formula) for mass, formula, modes in NAMED_LOSSES
                 if mode in modes and abs(mass - loss) <= .3 and held(formula)), default=None)
    if named:
        return named[1]
    return next((f"{boc} + {other}" for boc_mass, boc in BOC_LOSSES for mass, other, _ in NAMED_LOSSES
                 if other in ("H2O", "HF", "CO2", "NH3") and abs(boc_mass + mass - loss) <= .3 and held(boc) and held(other)), None)


def strong_evidence(together, parent_snr, named_fragment, isotope_pattern) -> bool:
    """Whether an LC-MS mass stands on its own: ``STRONG_IONS`` or more ions of its family agree, or its parent ion
    stands at ``SNR_PARENT`` or more with a named fragment or an isotope pattern that agrees. The one test both for a
    component to be listed (``components``) and for a compound's LC-MS case to be strong (``strong_case``)."""
    return together >= STRONG_IONS or (parent_snr or 0.) >= SNR_PARENT and bool(named_fragment or isotope_pattern)


def _parents(mass, readings=()):
    """The [M+H]+ and [M-H]- of a neutral mass, which fragments are measured from even when the ion itself is absent;
    of a mass read from an ion as drawn (M+, M-: ``readings``, a component's ``mass_from``), that ion itself."""
    gained = 0. if any(item["ion"].startswith("M") for item in readings) else PROTON
    return {"+": mass + gained, "-": mass - gained}


def components(run, others=(), solvents=(), tolerance_da=.3, loose=False, listed=True, elements=None, preformed=(), losses=None):
    """The run as one entry per compound it shows: 10 to 30 for a crude where the raw peak list has hundreds.

    ``run`` is a saved run (``saved_run``: ``peaks``, ``detectors``, ``array``, ``run`` with ``zones`` and
    ``delay_min``) or ``interpret``'s result. ``others`` are the other runs of a batch, ``solvents`` (name, neutral
    mass) of the reaction solvent, for [M+solvent+H]+; ``tolerance_da`` the run's m/z tolerance. ``elements`` are the
    elements the flask holds (``ions.elements`` of its compounds, reagents, catalyst, solvents and counter-ions; None:
    not known), which an isotope pattern and a named loss must be made of, ``preformed`` the ions it holds as drawn (``ions.preformed``)
    and ``losses`` the neutrals its structures' groups lose in the source (``ions.group_losses``; None: not known), which a
    protecting group's loss is named by (``_loss_formula``). A component is ``{"id", "retention_time_min", "start_min",
    "end_min", "listed"`` (whether it is listed, below)``, "found"`` ({"real", "listed", "shown"}: how many compounds stand
    above the floors, how many of them are listed, how many fit the ``MOST_COMPONENTS`` limit)``, "uv": {"share", "lambda_max_nm"} or None, "neutral_mass"`` (to one decimal: a unit-resolution
    quadrupole gives no more)``, "mass_note"`` (when the agreeing ions' masses spread wider than the tolerance, else
    None)``, "mass_from": [{"mz", "ion", "snr"}],
    "isotopes": {"pattern", "note"} or None`` (``pattern`` is ``UNEXPLAINED`` for a halogen pair in a flask that does
    not hold the halogen, the measured heights kept in ``note``)``, "fragments": [{"mz", "loss", "loss_formula"}], "ionizes", "background",
    "saturated", "ions"`` (the member ions: ``mz``, ``polarity``, ``snr``, ``height``, ``signal``)``, "contaminant"`` (a
    common ESI contaminant's name, or None)``, with ``role`` ("family", "isotope" or "fragment") and ``other`` (True for
    the ions of a minor compound eluting here, see below)``}``.

    Built from the peaks already read: each UV peak takes the ion groups whose apex falls within its bounds after the
    detector delay; ion groups with no UV peak are clustered within ``CLUSTER_MIN``. Ions under ``SNR_MEMBER`` and
    ions that recur (``_background``) belong to no component. In each cluster the tallest ion is read as each member
    of its adduct family and the reading most other ions agree with gives the neutral mass; 13C partners and the
    named isotope patterns (``ISOTOPE_PATTERNS``) are folded into it, lower ions are fragments (a neutral loss from
    the parent ion), and a clear ion left over starts another component at that time. With the run's detectors, an ion
    the traces show to be doubly charged (``_doubly_charged``) is read as [M+2H]2+ beside its [M+H]+; a tallest ion that
    is one of the ``preformed`` ions is read as that ion (M+, M-), its mass the ion's own.
    A UV peak with no ion at ``SNR_PARENT`` does not ionize. An ion-only cluster is kept when its tallest ion reaches
    ``SNR_PARENT`` (a floor is a signal-to-noise, not a share of the tallest): it is real. A real compound is
    listed when it has a UV peak or ``strong_evidence`` (two ions agreeing on its mass, or its parent with a named
    fragment or an agreeing isotope pattern); one ion alone with none of these is real but not listed (``listed=False``
    returns every real one, each with ``listed``). Past ``MOST_COMPONENTS`` listed (UV ones by share, then by S/N) the
    rest are not listed either. A component's tail is minor, and so is a real one not listed. A minor compound is no entry: its ions join the nearest component within ``FOLD_MIN`` as other ions there (a listed compound's
    mass can still be seen in them), or none; with ``loose`` (``combine`` only) one with no component near is kept as a
    ``loose`` entry, matchable but never listed. On two older runs every clear ion had been its own entry: 337 and 100.
    """
    peaks = run["peaks"]
    facts = (run.get("run") or {}).get("facts") or run.get("metadata") or {}
    ionization = str(facts.get("ionization") or "").upper()
    is_ei = ionization == "EI"
    always, timed = _background(peaks, others, run.get("detectors") or ())
    lambdas = {id(peak): (found or {}).get("maximum_nm") for peak, found in zip(peaks, chromophores(peaks, run.get("array")))}
    ceiling = {detector["name"]: float(detector["data"].max()) for detector in run.get("detectors") or () if detector["kind"] == "MS"}
    cells = {detector["name"]: detector for detector in run.get("detectors") or () if detector["kind"] == "MS"}

    def member(ion):
        return (ion.get("snr") or 0) >= SNR_MEMBER and not _is_background(ion, always, timed)

    live = [peak for peak in peaks if not peak.get("zone")]
    uv = [peak for peak in live if peak.get("uv") is not None]
    groups = [peak for peak in live if peak.get("ion_time_min") is not None or peak.get("all_ions")]
    clusters, used = [], set()
    home = {}   # each ion group to the UV peak whose bounds hold it and whose apex is nearest (``interpret`` put both on one clock)
    for group in groups:
        holding = [peak for peak in uv if peak_stretch(peak)[0] <= group["retention_time_min"] <= peak_stretch(peak)[1]]
        if holding:
            home[id(group)] = id(min(holding, key=lambda peak: abs(peak["retention_time_min"] - group["retention_time_min"])))
    for peak in uv:
        start, end = peak_stretch(peak)
        inside = [group for group in groups if home.get(id(group)) == id(peak)]
        used |= {id(group) for group in inside}
        clusters.append({"uv": peak, "start": start, "end": end, "groups": inside})
    rest = sorted((group for group in groups if id(group) not in used),
                  key=lambda group: -max((ion["height"] for ion in _ions_of(group) if member(ion)), default=0.))
    for seed in rest:
        if id(seed) in used:
            continue
        near = [group for group in rest if id(group) not in used and abs(group["retention_time_min"] - seed["retention_time_min"]) <= CLUSTER_MIN]
        used |= {id(group) for group in near}
        clusters.append({"uv": None, "start": min(group["retention_time_min"] for group in near) - HALF_ION_PEAK_MIN,
                         "end": max(group["retention_time_min"] for group in near) + HALF_ION_PEAK_MIN, "groups": near})
    found = []
    for cluster in clusters:
        ions = []
        for ion in sorted((ion for group in cluster["groups"] for ion in _ions_of(group) if member(ion)), key=lambda ion: -ion["height"]):
            if not any(abs(ion["mz"] - other["mz"]) <= .35 and ion.get("polarity") == other.get("polarity") for other in ions):
                ions.append(ion)   # one ion split over neighbouring groups (a tailing trace) is one ion, at its tallest
        ions, heavier = _lightest(ions)   # Cl, Br and 13C isotopologues folded before any family is read
        doubly = _doubly_charged(ions, cells)
        faint = [ion for group in cluster["groups"] for ion in _ions_of(group)   # fragments count at any S/N (the major-peak
                 if (ion.get("snr") or 0) < SNR_MEMBER and not _is_background(ion, always, timed)]   # rule does not hold for fragments)
        spectra = {}
        for group in cluster["groups"]:
            for signal, pairs in (group.get("spectra") or {}).items():
                top = max((ion["height"] for ion in _ions_of(group) if ion.get("signal") == signal), default=1.)
                spectra.setdefault(signal, []).extend([mz, share * top] for mz, share in pairs)
        peak_uv = cluster["uv"]
        share = peak_uv.get("area_fraction") if peak_uv else None
        tic_share = sum(float(g.get("tic_share") or 0.0) for g in cluster["groups"]) or None
        base = {"retention_time_min": peak_uv["retention_time_min"] if peak_uv else
                max(cluster["groups"], key=lambda group: max((ion["height"] for ion in _ions_of(group)), default=0.))["retention_time_min"],
                "start_min": cluster["start"], "end_min": cluster["end"],
                "tic_share": round(tic_share, 4) if tic_share else None,
                "uv": {"share": share, "lambda_max_nm": lambdas.get(id(peak_uv))} if peak_uv else None}
        apex = []
        if peak_uv is not None:   # the UV peak's compound gives the clear ion that peaks at its apex, or it does not ionize
            apex = [ion for ion in ions if (ion.get("snr") or 0) >= SNR_PARENT and abs(ion["rt"] - peak_uv["retention_time_min"]) <= APEX_MIN]
            if apex:
                ions = apex[:1] + [ion for ion in ions if ion is not apex[0]]
            else:
                found.append(dict(base, neutral_mass=None, mass_note=None, mass_from=[], isotopes=None, fragments=[], ionizes=False,
                                  background=False, saturated=False, minor=False, ions=[], contaminant=None, main=(None, 0., 0.)))
        if not ions or (ions[0].get("snr") or 0) < SNR_PARENT:
            continue
        first, left, made = True, ions, len(found)

        def drawn_at(ion):   # a drawn metal complex: the ion, or the heavy isotopologue folded under it (a metal's +2 at 40 % of
            # it or more), is one of the flask's drawn cations or anions
            heavy = [item for item in heavier.get(ion["mz"], ()) if abs(item["mz"] - ion["mz"] - 2) <= .3 and item["height"] >= .4 * ion["height"]]
            return bool(heavy) and (ion.get("snr") or 0) >= SNR_PARENT and any(
                abs(item["mz"] - mz) <= tolerance_da and label[-1] == (ion.get("polarity") or "+")
                for item in [ion, *heavy] for mz, label in preformed)
        # a drawn metal complex seeds before taller ions: an iridium photocatalyst's M+ 769.2 was left as the M+2 of its 191Ir
        # ion under a taller centroid merged between the isotopologues (768.76), read as [M+H]+ of M 767.8. Only a metal's:
        # a drawn organic cation (crystal violet) seeding first took a taller co-eluting [M+H]+ as its fragment
        left = sorted(left, key=lambda ion: not drawn_at(ion)) if preformed else left
        while any((ion.get("snr") or 0) >= SNR_PARENT for ion in left):   # every clear ion ends in a component, a minor one at the least
            top = next(ion for ion in left if (ion.get("snr") or 0) >= SNR_PARENT)   # the tallest clear ion left (a taller noisy one is no seed)
            attached = first and bool(apex)
            mode = top.get("polarity") or "+"
            pattern = _isotopes(spectra.get(top.get("signal")), top["mz"], elements, mode)
            heavy = next((ion for ion in heavier.get(top["mz"], ()) if abs(ion["mz"] - top["mz"] - 2) <= .3 and ion["height"] > top["height"]), None)
            if heavy is not None and pattern and pattern["pattern"] == "Ir" and _in_flask("Ir", elements):   # an Ir complex is read from its 193Ir ion, the one a
                heavier[heavy["mz"]] = [top] + [ion for ion in heavier.pop(top["mz"]) if ion is not heavy]   # formula's mass is for: the
                left = [heavy if ion is top else ion for ion in left]   # 191Ir ion, the lightest, led the cluster and gave a mass two units low
                top = heavy
            together = [ion for ion in left if abs((ion.get("time") or 0) - (top.get("time") or 0)) <= SAME_APEX_MIN]
            lower = [ion for ion in left if abs((ion.get("time") or 0) - (top.get("time") or 0)) <= CLUSTER_MIN]   # fragments trail a little
            lower += [ion for ion in faint if abs((ion.get("time") or 0) - (top.get("time") or 0)) <= SAME_APEX_MIN]
            if is_ei:
                top, mass, agree = _ei_family_reading(together, top)
                pattern = _isotopes(spectra.get(top.get("signal")), top["mz"], elements, mode)
            else:
                mass, agree = _family(together, top, solvents, doubly, preformed)
            own = [[ion["mz"], ion["height"]] for ion in together + [heavy for ion in together for heavy in heavier.get(ion["mz"], ())]
                   if ion.get("signal") == top.get("signal")]   # with the isotopologues folded under them
            if pattern and pattern["pattern"] == "B" and (_isotopes(own, top["mz"], elements, mode) or {}).get("pattern") != "B":
                pattern = None   # the 10B partner must peak with the ion too
            if pattern and pattern["pattern"] in HALOGEN_PATTERNS:
                carriers = [item for item in agree if item["mz"] != top["mz"]
                            and (_isotopes(own, item["mz"], elements, mode) or {}).get("pattern") == pattern["pattern"]]
                if (_isotopes(own, top["mz"], elements, mode) or {}).get("pattern") != pattern["pattern"] or (not is_ei and not carriers):
                    pattern = None   # Cl or Br is named only when its M+2 peaks with the ion (and repeats in ESI)
            if pattern and not _in_flask(pattern["pattern"], elements, mode):   # no element is named. A halogen pair, which passed
                pattern = ({"pattern": UNEXPLAINED, "note": f"{pattern['note']}, as {pattern['pattern']} would give; the flask holds none"}
                           if pattern["pattern"] in HALOGEN_PATTERNS else None)   # its guards, keeps its heights; a chance metal or boron ladder gets no note
            known = pattern is not None and pattern["pattern"] != UNEXPLAINED
            near = {item["mz"] for item in agree}
            base_height = {ion["mz"]: ion["height"] for ion in left}
            partners = set()
            for _ in range(2):   # partners of partners: a Cl2 ion's M+2 and M+4
                partners |= {ion["mz"] for ion in left for base_mz in near | {top["mz"]} | partners
                             if round(ion["mz"] - base_mz) in ((-2, -1, 1, 2, 3, 4) if known else (1, 2, 3, 4))   # lighter only in a named pattern
                             and abs(ion["mz"] - base_mz - round(ion["mz"] - base_mz)) <= .3 and ion["mz"] not in near
                             and ion.get("polarity") == next((other.get("polarity") for other in left if other["mz"] == base_mz), ion.get("polarity"))
                             and (ion["height"] < base_height.get(base_mz, top["height"])
                                  or ion["height"] <= PARTNER_TALLER * base_height.get(base_mz, 0.)
                                  and abs((ion.get("time") or 0) - (top.get("time") or 0)) <= SAME_APEX_MIN)
                             and abs((ion.get("time") or 0) - (top.get("time") or 0)) <= CLUSTER_MIN}
            if known and pattern["pattern"] not in HALOGEN_PATTERNS and any(item["ion"] == label and abs(item["mz"] - mz) <= tolerance_da
                                                                           for item in agree for mz, label in preformed):
                # a drawn metal complex: a centroid merged between its isotopologues is its cluster, not a compound
                lightest = min([top["mz"], *(ion["mz"] for ion in heavier.get(top["mz"], ())), *(ion["mz"] for ion in left if ion["mz"] in partners)])
                partners |= {ion["mz"] for ion in left if ion["mz"] not in near and ion.get("polarity") == top.get("polarity")
                             and lightest - .6 <= ion["mz"] <= top["mz"] + 4.3
                             and abs((ion.get("time") or 0) - (top.get("time") or 0)) <= SAME_APEX_MIN}
            parents, strength = _parents(mass, agree), len(near)
            fragments = []
            for ion in lower:   # measured from the reading's [M+H]+ or [M-H]-, present or not (a Boc compound gives no [M+H]+)
                parent = parents[ion.get("polarity") or "+"]
                loss = parent - ion["mz"]
                if ion["mz"] in near | partners or loss < 14:
                    continue
                named = _ei_loss_formula(loss, elements) if is_ei else _loss_formula(loss, elements, ion.get("polarity") or "+", losses)
                # the other half of the same cleavage stands at the loss's m/z (241.2 gave 107.0 and 134.0): each half is
                # a fragment unless it has a family of its own, not an open mass beside its parent
                complement = any(other is not ion and abs(other["mz"] - loss) <= .3 and (other.get("polarity") or "+") == (ion.get("polarity") or "+")
                                 for other in lower)
                if is_ei and (named or ion["mz"] < top["mz"] - 14.0):
                    fragments.append({"mz": ion["mz"], "loss": round(loss, 2), "loss_formula": named})
                elif (named or complement) and (_own_support(ion, left, solvents, doubly) <= strength   # a named loss may be the tallest ion (Boc)
                                              or complement and not _own_family(ion, left, solvents, doubly)):
                    fragments.append({"mz": ion["mz"], "loss": round(loss, 2), "loss_formula": named, **({"complement": True} if complement else {})})
                elif (ion.get("snr") or 0) < SNR_PARENT and ion["height"] <= FRAGMENT_SHARE * top["height"] and not _own_family(ion, left, solvents, doubly):
                    fragments.append({"mz": ion["mz"], "loss": round(loss, 2), "loss_formula": None})
            heights = {ion["mz"]: ion["height"] for ion in lower}
            for fragment in list(fragments):   # a fragment's own 13C and Cl or Br partners go with it
                partners |= {ion["mz"] for ion in lower if _isotopologue(ion, fragment["mz"], heights.get(fragment["mz"], 0.))
                             and ion["mz"] not in near and ion["mz"] not in {item["mz"] for item in fragments}
                             and abs((ion.get("time") or 0) - (top.get("time") or 0)) <= SAME_APEX_MIN}
            taken = near | partners | {fragment["mz"] for fragment in fragments}
            folded = [ion for base_mz in taken for ion in heavier.get(base_mz, ())]   # the isotopologues of every ion taken
            partners |= {ion["mz"] for ion in folded}
            taken |= partners
            members = [ion for ion in left + faint + folded if ion["mz"] in taken]
            faint = [ion for ion in faint if ion["mz"] not in taken]
            saturated = any(signal in cells and ceiling[signal] >= SATURATED_LEAST
                            and _top_scans(cells[signal], ion, SATURATED_SHARE * ceiling[signal]) >= SATURATED_SCANS
                            for ion in members for signal in [ion.get("signal")])
            minor = False   # a component above its S/N floor exists; only its tail or the cap makes it minor
            contam_list = EI_CONTAMINANTS + CONTAMINANTS if is_ei else CONTAMINANTS
            contaminant = next((name for mz, mode, name in contam_list if abs(top["mz"] - mz) <= .3 and (top.get("polarity") or "+") == mode), None)
            implied = [item["implied"] for item in agree]
            spread = max(implied) - min(implied)
            mass_note = (f"its ions give M from {min(implied):.1f} to {max(implied):.1f}, more than the run's {tolerance_da:g} Da apart"
                         if spread > tolerance_da else None)
            found.append(dict(base, neutral_mass=round(float(np.median(implied)), 1), mass_note=mass_note, alternative=_alternative(doubly, agree),
                              mass_from=sorted(({key: value for key, value in item.items() if key != "implied"} for item in agree),
                                               key=lambda item: -(item["snr"] or 0)),
                              isotopes=pattern, fragments=fragments, ionizes=True, background=False, saturated=saturated, minor=minor,
                              ions=[{**{key: ion.get(key) for key in ("mz", "polarity", "snr", "height", "signal")},
                                     "role": "family" if ion["mz"] in near else "isotope" if ion["mz"] in partners else "fragment"}
                                    for ion in members],
                              contaminant=contaminant,
                              main=(top["mz"], top["height"], top.get("snr") or 0.), apex_time=top.get("time") or 0.,
                              **({} if attached else {"uv": None, "retention_time_min": top["rt"]})))
            left, first = [ion for ion in left if ion["mz"] not in taken], False
        _merge_explained(found, made, elements, losses)
    # A tail of a component with the same main ion is minor too. Each is compared with those whose main ion lies within .35
    # (found by bisection of the sorted main ions), where every pair had been: 15 million tests in a run of 700 peaks.
    order = sorted((other["main"][0], place) for place, other in enumerate(found) if other["main"][0] is not None)
    mains = np.array([mz for mz, _ in order], dtype=float)
    for item in found:
        mz = item["main"][0]
        near = found if mz is None else [found[order[index][1]] for index in range(
            int(np.searchsorted(mains, mz - .35 - 1e-9, "left")), int(np.searchsorted(mains, mz + .35 + 1e-9, "right")))]
        if item["uv"] is None and any(other is not item and other["main"][0] is not None and abs(other["main"][0] - item["main"][0]) <= .35
                                      and abs(other["retention_time_min"] - item["retention_time_min"]) <= TAIL_MIN
                                      and item["main"][1] <= TAIL_SHARE * other["main"][1] for other in near):
            item["minor"] = True
    real = [item for item in found if not item["minor"]]
    for item in real:   # REAL is the S/N floor; LISTED asks a stated second criterion
        item["listed"] = (item["uv"] is not None
                          or (is_ei and item["main"][2] >= SNR_PARENT)
                          or strong_evidence(
                              len({match["mz"] for match in item["mass_from"]}), item["main"][2],
                              any(fragment["loss_formula"] for fragment in item["fragments"]),
                              item["isotopes"] and item["isotopes"]["pattern"] != UNEXPLAINED))
    candidates = [item for item in real if item["listed"]]
    ranked = sorted(candidates, key=lambda item: (item["uv"] is None, -((item["uv"] or {}).get("share") or 0.), -item["main"][2]))
    counts = {"real": len(real), "listed": len(candidates), "shown": min(len(candidates), MOST_COMPONENTS)}
    for item in ranked[MOST_COMPONENTS:]:
        item["listed"] = False   # past the safety limit: not listed or asked, still matchable
    if listed:
        for item in real:
            item["minor"] = not item["listed"]   # real but not listed: matchable as other ions of the nearest listed one
    kept = [item for item in found if not item["minor"]]
    for item in found:   # a minor entry's ions belong to the nearest main component as "other ions here", so a listed
        if not item["minor"]:   # compound's mass can still be seen in them; they are no open peak and no row
            continue
        if not kept:
            if loose:
                kept.append(dict(item, loose=True, ions=[dict(ion, other=True) for ion in item["ions"]]))
            continue
        host = min(kept, key=lambda other: abs(other["retention_time_min"] - item["retention_time_min"]))
        if abs(host["retention_time_min"] - item["retention_time_min"]) <= FOLD_MIN:
            host["ions"] += [dict(ion, other=True) for ion in item["ions"]]
        elif loose:   # no compound near: for matching only (``combine``), never listed
            kept.append(dict(item, loose=True, ions=[dict(ion, other=True) for ion in item["ions"]]))
    if not loose:
        kept = [item for item in kept if not item.get("loose")]
    found = sorted(kept, key=lambda item: item["retention_time_min"])
    for item in found:
        item.pop("main", None)
        item.pop("minor", None)
        item.pop("apex_time", None)
        item["found"] = counts
    for number, item in enumerate(found, 1):
        item["id"] = f"c{number}"
    return found


def _isotopologue(ion, base_mz, base_height):
    """Whether ``ion`` can be a heavier isotopologue of an ion at ``base_mz`` of ``base_height``: 1 to 4 Da heavier, at most
    ``FOLD_MOST`` of its height for that offset (a run's tallest ion had been taken for the M+2 of one 300 times smaller)."""
    offset = round(ion["mz"] - base_mz)
    return offset in FOLD_MOST and abs(ion["mz"] - base_mz - offset) <= .3 and (ion.get("height") or 0.) <= FOLD_MOST[offset] * base_height


def _lightest(ions):
    """(the ions that are no heavier isotopologue of another, {m/z of a lightest ion: its heavier isotopologues}).

    An ion 1 to 4 Da heavier than a lighter one of the same mode, peaking with it (within ``SAME_APEX_MIN``) and at most
    ``PARTNER_TALLER`` times its height, is its 13C, 37Cl or 81Br isotopologue. They are folded before any family is
    read: a dichloro amide with chloride adducts gave a lattice of ions 2 Da apart, and a chance reading of it ("M 409
    from 427.1 as [M+NH4]+") had more agreeing ions than the right one."""
    lightest, heavier = [], {}
    for ion in sorted(ions, key=lambda ion: ion["mz"]):
        base = next((other for other in lightest if other.get("polarity") == ion.get("polarity")
                     and round(ion["mz"] - other["mz"]) in FOLD_MOST and abs(ion["mz"] - other["mz"] - round(ion["mz"] - other["mz"])) <= .3
                     and abs((ion.get("time") or 0) - (other.get("time") or 0)) <= SAME_APEX_MIN
                     and ion["height"] <= FOLD_MOST[round(ion["mz"] - other["mz"])] * other["height"]), None)
        if base is None:
            lightest.append(ion)
        else:
            heavier.setdefault(base["mz"], []).append(ion)
    return sorted(lightest, key=lambda ion: -ion["height"]), heavier


def _merge_explained(found, start, elements=None, losses=None):
    """Fold each component made since ``start`` into a better-supported one peaking with it (within ``SAME_APEX_MIN``)
    when its main ion is that one's named-loss fragment (from its [M+H]+ or [M-H]-, present or not) or isotopologue: a Boc compound's tallest ion, [M+H-C4H8]+, had been read as [M+H]+ of a second compound beside the right
    one (M 366 beside 422, M 331 beside 404). The UV peak goes with the merged ions when the better one has none."""
    group = [item for item in found[start:] if item.get("neutral_mass") is not None]
    folded = set()   # ids of the components folded away: ``other in found`` had compared dicts by value, most of a 700-peak run
    for item in sorted(group, key=lambda item: len(item["mass_from"])):
        hosts = [other for other in group if other is not item and id(other) not in folded and len(other["mass_from"]) > len(item["mass_from"])
                 and abs(other["apex_time"] - item["apex_time"]) <= SAME_APEX_MIN]
        for host in sorted(hosts, key=lambda other: -len(other["mass_from"])):
            parents, mine = _parents(host["neutral_mass"], host["mass_from"]), {ion["mz"]: ion.get("height") or 0. for ion in host["ions"]}

            def explained(ion):
                loss = parents[ion.get("polarity") or "+"] - ion["mz"]
                return ((loss >= 14 and _loss_formula(loss, elements, ion.get("polarity") or "+", losses))
                        or any(_isotopologue(ion, mz, height) for mz, height in mine.items()))
            top = next((ion for ion in item["ions"] if ion["mz"] == item["main"][0]), None)
            if top is None or not explained(top):   # its main ion is the better reading's fragment or isotopologue
                continue
            for ion in item["ions"]:
                loss = parents[ion.get("polarity") or "+"] - ion["mz"]
                named = _loss_formula(loss, elements, ion.get("polarity") or "+", losses) if loss >= 14 else None
                if named:
                    host["ions"].append(dict(ion, role="fragment"))
                    host["fragments"].append({"mz": ion["mz"], "loss": round(loss, 2), "loss_formula": named})
                elif explained(ion):
                    host["ions"].append(dict(ion, role="isotope"))
                else:   # a chance companion of the merged ion: matchable here, no part of this compound's family
                    host["ions"].append(dict(ion, other=True))
            if item["uv"] is not None and host["uv"] is None:
                host.update(uv=item["uv"], retention_time_min=item["retention_time_min"], start_min=item["start_min"], end_min=item["end_min"])
            del found[next(place for place, other in enumerate(found) if other is item)]
            folded.add(id(item))
            break


def _top_scans(detector, ion, level):
    """How many scans near an ion's apex have a count of its own m/z window at ``level`` or more: a flat, clipped top."""
    labels, time = np.asarray(detector["labels"], dtype=float), np.asarray(detector["time_min"], dtype=float)
    rows = np.abs(time - (ion.get("time") or 0)) <= 4 * SAME_PEAK_MIN
    columns = np.abs(labels - ion["mz"]) <= .5
    if not rows.any() or not columns.any():
        return 0
    return int((detector["data"][np.ix_(rows, columns)].max(axis=1) >= level).sum())


def component_peaks(found):
    """Components in the shape of a run's peaks (``interpret``), so that ``combine`` and the open peaks read them."""
    peaks = []
    for item in found:
        ions = item["ions"]
        top = {}
        for ion in ions:
            top[ion.get("signal")] = max(top.get(ion.get("signal"), 0.), ion.get("height") or 0.)
        peaks.append({"retention_time_min": item["retention_time_min"], "ion_time_min": item["retention_time_min"], "zone": None,
                      "uv": item["uv"], "area_fraction": (item["uv"] or {}).get("share"), "component": item["id"],
                      "alternative": item.get("alternative"),
                      "ions": [dict(ion) for ion in ions],
                      "all_ions": [[ion["mz"], ion.get("height"), ion.get("signal"), ion.get("polarity")] for ion in ions],
                      "all_snr": [ion.get("snr") for ion in ions], "all_roles": [ion.get("role") for ion in ions],
                      "spectra": {signal: [[ion["mz"], (ion.get("height") or 0.) / (tallest or 1.)] for ion in ions if ion.get("signal") == signal]
                                  for signal, tallest in top.items()}})
    return peaks


# ---- runs on one scale ------------------------------------------------------------------

STANDARD_RT_MIN = .05      # the standard's UV peak is looked for this close to its retention time


def per_standard(result, standard_rt, tolerance_min=STANDARD_RT_MIN) -> dict | None:
    """UV areas on the standard's scale (``interpret``'s result): ``{"standard_rt", "standard_area", "peaks":
    [{"retention_time_min", "per_standard"}]}``, each UV peak's area on the area channel over the standard's UV
    area in the same run, so runs of different injection volume or detector response compare; None when the run has
    no UV peak within ``tolerance_min`` of ``standard_rt``."""
    channel = result.get("area_channel")
    rows = [row for row in result.get("peaks", []) if row.get("uv") is not None and channel in row["uv"].get("channels", {})]
    near = [row for row in rows if abs(row["retention_time_min"] - standard_rt) <= tolerance_min]
    if not near:
        return None
    standard = min(near, key=lambda row: abs(row["retention_time_min"] - standard_rt))
    area = standard["uv"]["channels"][channel]["area"]
    if not area:
        return None
    return {"standard_rt": standard["retention_time_min"], "standard_area": area,
            "peaks": [{"retention_time_min": row["retention_time_min"], "per_standard": row["uv"]["channels"][channel]["area"] / area}
                      for row in rows if row is not standard and row.get("zone") is None]}


# ---- UV calibrated on a compound NMR counted --------------------------------------------

UV_APEX_MIN = .03           # a compound's apex on a wavelength's trace is looked for this close to its retention time
UV_REACH_MIN = .2           # and its area runs to the valleys on either side, at most this far from the apex
UV_MATCH_MIN = .05          # a compound's UV peak is the one this close to its retention time
SAME_CLASS_NM = 8.          # a calibrant's UV maximum within this of the compound's, with the same band shape (SAME_SHAPE)
CLASS_WINDOW_NM = (15., 40.)   # a chromophore class is judged on its band: from 15 nm below the maximum to 40 nm above
CLASS_SHAPE = 980.          # ...where two spectra of one class match to this (a co-eluting compound's tail below 220 nm made a
                            # nitrile and its alkylated relative 740 to 917 over 210 to 400 nm, 981 to 992 over the band)
ANILINE_RATIO = 3.          # an aniline whose 210 / 254 nm height ratio exceeds this is mostly protonated in the eluent
ANILINE = "[NX3;!$(N-[C,S,P]=[O,S,N]);!$(N-[N,O])]-c"   # an amine nitrogen on an aromatic ring


def _uv_bounds(array, rt, wavelength):
    """(apex, low valley, high valley) indices of a compound on one wavelength's trace (``_uv_area``), or None."""
    time, trace = wavelength_trace(array, wavelength)
    time, trace = np.asarray(time, dtype=float), np.asarray(trace, dtype=float)
    near = np.flatnonzero(np.abs(time - rt) <= UV_APEX_MIN)
    if not len(near):
        return None
    top = int(near[np.argmax(trace[near])])
    low = high = top
    while low > 0 and trace[low - 1] <= trace[low] and time[top] - time[low - 1] <= UV_REACH_MIN:
        low -= 1
    while high < len(trace) - 1 and trace[high + 1] <= trace[high] and time[high + 1] - time[top] <= UV_REACH_MIN:
        high += 1
    return (top, low, high) if high - low >= 2 else None


def _uv_area(array, rt, wavelength):
    """A compound's area at one wavelength of the diode array (mAU x min): on that trace, from its apex within
    ``UV_APEX_MIN`` of ``rt`` out to the valley on either side (at most ``UV_REACH_MIN`` away), above the straight line
    between the two valleys. Read on the trace itself, not on a stretch picked at another wavelength: there a
    neighbour (the standard 0.1 min away) lay inside a small compound's stretch."""
    bounds = _uv_bounds(array, rt, wavelength)
    if bounds is None:
        return None
    _, low, high = bounds
    time, trace = wavelength_trace(array, wavelength)
    t, y = np.asarray(time, dtype=float)[low:high + 1], np.asarray(trace, dtype=float)[low:high + 1]
    return float(np.trapezoid(y - np.interp(t, [t[0], t[-1]], [y[0], y[-1]]), t))


def uv_amounts(run, nmr_amounts) -> dict:
    """Amounts per standard from UV, calibrated on compounds the NMR counted.

    ``run``: a saved run with its diode array (``saved_run`` with traces). ``nmr_amounts``: ``{key: {"retention_time_min",
    "per_standard" (the NMR amount, or None for a compound or component seen by UV only), "smiles" (optional), "name"
    (optional)}}``.

    Each compound with an NMR amount and a clean UV peak calibrates its chromophore class: its UV maximum and the shape
    of its band (``SAME_CLASS_NM``, ``CLASS_WINDOW_NM``, ``CLASS_SHAPE``); a spectrum with no band above 220 nm (an
    alkylbenzene) is not read as an amount. A compound without an NMR amount takes the factor of the calibrant of its
    class whose spectrum matches best, both read at the calibrant's maximum in the same run: ``amount = area /
    calibrant's area x calibrant's amount``. Within one run the internal standard's area would cancel, so its UV peak is
    not needed (mesitylene gives no ion to find its UV peak by); only areas compared across runs need it (``per_standard``).
    An aniline whose 210 / 254 nm height ratio exceeds ``ANILINE_RATIO`` is mostly protonated in the acidic eluent,
    where its 254 nm band is lost: it neither calibrates nor gets a UV amount (in one screen its 254 nm area made a bis
    product four times the mono product, against 0.6 by NMR). Returns per key ``{"per_standard", "calibrant",
    "wavelength", "note"}``; ``per_standard`` is None for a compound the NMR counted and wherever no amount can be given,
    and ``note`` says why."""
    from rdkit import Chem

    array = run.get("array")
    peaks = [peak for peak in run.get("peaks", []) if peak.get("zone") != "injection"]
    found = {key: {"per_standard": None, "calibrant": None, "wavelength": None, "note": ""} for key in nmr_amounts}
    if array is None:
        for entry in found.values():
            entry["note"] = "the run has no diode-array spectra to read a chromophore from"
        return found
    usable = np.asarray(array["labels"], dtype=float) >= MATCH_FROM_NM
    wavelengths, data = np.asarray(array["labels"], dtype=float)[usable], array["data"][:, usable]

    def peak_at(rt):
        """The UV peak at ``rt``; else the stretch of ``HALF_ION_PEAK_MIN`` about it, as for a peak only the mass
        spectrometer saw (a small compound under the picker's floor still has a spectrum there)."""
        near = [peak for peak in peaks if peak.get("uv") is not None and abs(peak["retention_time_min"] - rt) <= UV_MATCH_MIN]
        return min(near, key=lambda peak: abs(peak["retention_time_min"] - rt)) if near else {"retention_time_min": rt, "uv": None}

    def height(spectrum, nm):
        return float(spectrum[int(np.abs(wavelengths - nm).argmin())])

    reading = {}   # key: (peak, spectrum, maximum nm)
    for key, entry in nmr_amounts.items():
        if entry.get("retention_time_min") is None:
            found[key]["note"] = "no retention time to read its UV spectrum at"
            continue
        peak = peak_at(entry["retention_time_min"])
        spectrum = stretch_spectrum(array["time_min"], data, *peak_stretch(peak))[0]
        bend = np.diff(spectrum, 2)
        noise = 1.4826 * float(np.median(np.abs(bend - np.median(bend)))) / np.sqrt(6)
        if spectrum.max() <= 0 or spectrum.max() < WEAK_SPECTRUM * noise:
            found[key]["note"] = "no UV spectrum standing clear of the noise at its retention time"
            continue
        maximum = _band(wavelengths, spectrum)
        if maximum is None:   # alkylbenzenes: their end absorption tracked NMR amounts to a factor of 2.4 only
            found[key]["note"] = "no UV band above 220 nm: its UV area is not read as an amount"
            continue
        bounds = _uv_bounds(array, entry["retention_time_min"], maximum)
        if bounds is not None:   # the class is read where the area is: at the apex, less the line between the valleys
            top, low, high = bounds
            spectrum = baseline_spectrum(array["time_min"], data, array["time_min"][top], array["time_min"][top],
                                         (array["time_min"][low], array["time_min"][high]))[0]
        found[key]["wavelength"] = maximum
        molecule = Chem.MolFromSmiles(entry.get("smiles") or "")
        ratio = height(spectrum, 210.) / height(spectrum, 254.) if height(spectrum, 254.) > 0 else float("inf")
        if molecule is not None and molecule.HasSubstructMatch(Chem.MolFromSmarts(ANILINE)) and ratio > ANILINE_RATIO:
            found[key]["note"] = f"protonated aniline (210 / 254 nm height ratio {ratio:.1f}): its 254 nm area is not used for an amount"
            continue
        reading[key] = (peak, spectrum, maximum)
    calibrants = [key for key in reading if nmr_amounts[key].get("per_standard")]
    for key in calibrants:
        found[key]["note"] = f"counted by NMR; calibrates its chromophore class at {reading[key][2]:.0f} nm"
    for key, (peak, spectrum, maximum) in reading.items():
        if nmr_amounts[key].get("per_standard"):
            continue
        band = (wavelengths >= maximum - CLASS_WINDOW_NM[0]) & (wavelengths <= maximum + CLASS_WINDOW_NM[1])
        alike = [(match_factor(reading[other][1][band], spectrum[band]), other) for other in calibrants
                 if abs(reading[other][2] - maximum) <= SAME_CLASS_NM]
        alike = [(score, other) for score, other in alike if score >= CLASS_SHAPE]
        if not alike:
            found[key]["note"] = f"no calibrant of this chromophore class (UV maximum {maximum:.0f} nm) among the compounds the NMR counted"
            continue
        _, calibrant = max(alike)
        wavelength = reading[calibrant][2]
        areas = [_uv_area(array, item["retention_time_min"], wavelength) for item in (peak, reading[calibrant][0])]
        if any(area is None or area <= 0 for area in areas):
            found[key]["note"] = f"no area to read at {wavelength:.0f} nm"
            continue
        amount = areas[0] / areas[1] * nmr_amounts[calibrant]["per_standard"]
        name = nmr_amounts[calibrant].get("name") or calibrant
        found[key].update(per_standard=float(amount), calibrant=name, wavelength=wavelength,
                          note=f"about {amount:.2g} per standard by UV at {wavelength:.0f} nm, calibrated on {name} "
                               f"({areas[0] / areas[1]:.3g} times its area there)")
    return found
