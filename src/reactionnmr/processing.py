"""Reversible 1D baseline previews and conservative residual-solvent referencing.

The caller owns persistence. Input arrays are never changed, and returned arrays
are read-only. A clear residual-solvent signal provides a *tentative* reference,
not proof of its chemical identity. Ambiguous signals require a reviewed choice.
No measured line shape, model uncertainty or solvent correction is invented.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any

import numpy as np

from .spectral_screen import noise_sd


METHOD = "robust-baseline-and-solvent-reference-v3"   # v3: TMS first; an HSQC's 1H axis from the tube's 1D 1H
SOLVENT_SOURCE = {
    "title": "NMR Chemical Shifts of Common Laboratory Solvents as Trace Impurities",
    "authors": "Gottlieb, Kotlyar and Nudelman",
    "doi": "10.1021/jo971176v",
    "url": "https://pubs.acs.org/doi/10.1021/jo971176v",
    "table": "Table 1; room temperature (24 ± 1 °C); TMS reference except D2O",
}
# Proton residual-solvent positions from Table 1. D2O is deliberately excluded:
# the same paper establishes strong temperature dependence of residual HDO.
RESIDUAL_1H = {
    "chloroform": 7.26, "acetone": 2.05, "dimethylsulfoxide": 2.50,
    "benzene": 7.16, "acetonitrile": 1.94, "methanol": 3.31,
}
# Carbon signals of the deuterated solvents: Table 2 of the same paper, and for dichloromethane and
# tetrahydrofuran Fulmer et al., Organometallics 2010, doi 10.1021/om100106e.
SOLVENT_13C = {
    "chloroform": (77.16,), "acetone": (29.84, 206.26), "dimethylsulfoxide": (39.52,),
    "benzene": (128.06,), "acetonitrile": (1.32, 118.26), "methanol": (49.00,),
    "dichloromethane": (53.84,), "tetrahydrofuran": (25.31, 67.21),
}
SOLVENT_13C_HALF_WIDTH_PPM = 0.8   # covers the C-D multiplet (a septet spans 1.3 ppm at 100 MHz)
# The deuterated carbon a 13C spectrum is referenced to: centre (ppm), number of lines, nominal C-D coupling (Hz).
# Deuterium has spin 1, so CD gives 1:1:1, CD2 1:2:3:2:1 and CD3 1:3:6:7:6:3:1.
SOLVENT_13C_MULTIPLET = {
    "chloroform": (77.16, 3, 32.0), "dimethylsulfoxide": (39.52, 7, 21.0), "acetone": (29.84, 7, 19.4),
    "benzene": (128.06, 3, 24.3), "acetonitrile": (1.32, 7, 21.0), "methanol": (49.00, 7, 21.4),
    "dichloromethane": (53.84, 5, 27.2), "tetrahydrofuran": (25.31, 5, 20.2),
}
_MULTIPLET_HEIGHTS = {3: (1, 1, 1), 5: (1, 2, 3, 2, 1), 7: (1, 3, 6, 7, 6, 3, 1)}
SOLVENT_13C_SEARCH_PPM = 2.0   # how far an uncalibrated spectrum's solvent multiplet is looked for
# 13C shift of the solvent molecule that still carries one hydrogen; with RESIDUAL_1H it places the residual
# cross-peak of an HSQC. Chloroform: CHCl3 in CDCl3, Table 2 of the paper above. The others: the deuterated
# solvent's shift plus one deuterium's isotope shift, taken as a third of the difference between the CH3 and CD3
# solvent in that table (benzene: an assumed one-bond isotope shift of 0.29 ppm). Good to about 0.1 ppm.
RESIDUAL_13C = {
    "chloroform": 77.36, "dimethylsulfoxide": 39.83, "acetone": 30.09, "methanol": 49.29,
    "acetonitrile": 1.48, "benzene": 128.35,
}
RESIDUAL_CROSSPEAK_SEARCH_PPM = (0.15, 2.0)   # 1H, 13C
# TMS is 0.00 ppm by definition and, unlike the residual solvent line, does not move with what is dissolved (a
# CH3CN-rich CDCl3 crude: CHCl3 at 7.284, TMS at 0.002 on one scale). A 1H spectrum is referenced on it first: the
# tallest line within TMS_PPM of 0.00, TMS_SNR times the noise, at most TMS_HZ wide at half height (1.8 Hz in that
# crude), with no other line within TMS_PPM of it reaching TMS_RIVAL of its height (a multiplet, or two silyl methyls);
# heights stand above the lowest point within TMS_PPM (that crude's TMS, 46 times the noise, sat on a foot a third its height).
TMS_PPM, TMS_SNR, TMS_HZ, TMS_RIVAL = .03, 20., 3., .5
TMS_SOURCE = {"title": "Nomenclature and conventions for reporting NMR data (IUPAC Recommendations 2001)",
              "doi": "10.1351/pac200173111795", "table": "TMS 1H at 0 ppm by definition"}
_SINGLET_SOLVENTS = {"chloroform", "benzene"}
_SOLVENT_NAMES = {
    "cdcl3": "chloroform", "chcl3": "chloroform", "chloroformd": "chloroform",
    "chloroformd1": "chloroform", "dmso": "dimethylsulfoxide",
    "dmsod6": "dimethylsulfoxide", "dimethylsulfoxided6": "dimethylsulfoxide",
    "dimethylsulphoxide": "dimethylsulfoxide", "dimethylsulfoxide": "dimethylsulfoxide",
    "cd3od": "methanol", "meod": "methanol", "methanold4": "methanol",
    "methanold": "methanol", "cd3cn": "acetonitrile", "mecn": "acetonitrile", "ch3cn": "acetonitrile", "acetonitriled3": "acetonitrile",
    "acetoned6": "acetone", "cd32co": "acetone", "c6d6": "benzene",
    "benzened6": "benzene", "d2o": "water", "h2o": "water",
    "thfd8": "tetrahydrofuran", "thf": "tetrahydrofuran",
    "tetrahydrofurand8": "tetrahydrofuran", "toluened8": "toluene",
    "cd2cl2": "dichloromethane", "dichloromethaned2": "dichloromethane",
}
_TITLE_SOLVENT_PATTERNS = {
    "chloroform": r"\b(?:CDCl3|chloroform[- ]?d(?:1)?)\b",
    "methanol": r"\b(?:MeOD|CD3OD|methanol[- ]?d4)\b",
    "dimethylsulfoxide": r"\bDMSO[- ]?d6\b",
    "acetone": r"\bacetone[- ]?d6\b",
    "benzene": r"\b(?:C6D6|benzene[- ]?d6)\b",
    "acetonitrile": r"\b(?:CD3CN|acetonitrile[- ]?d3)\b",
    "water": r"\bD2O\b",
}


@dataclass(frozen=True)
class ProcessingResult:
    x: np.ndarray
    y: np.ndarray
    baseline: np.ndarray
    alignment_ppm: float
    alignment_status: str
    warnings: tuple[str, ...]
    provenance: dict[str, Any]

    @property
    def requires_review(self) -> bool:
        return self.alignment_status in {"review", "conflict", "unavailable"}


def normalize_solvent(value: Any) -> str:
    """Canonical solvent key; aliases do not imply model solvent calibration."""
    key = str(value or "").strip().lower()
    key = key.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    key = re.sub(r"[\s()_\-]", "", key)
    return _SOLVENT_NAMES.get(key, key)


def normalize_nucleus(value: Any) -> str:
    text = str(value or "").translate(str.maketrans("¹³²⁹", "1329"))
    return {"H": "1H", "C": "13C", "proton": "1H", "carbon": "13C"}.get(text, text)


def _digest(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value, dtype="<f8")
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def _arrays(axis: Any, data: Any) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.array(axis, dtype=float, copy=True), np.array(data, dtype=float, copy=True)
    if (x.ndim != 1 or x.shape != y.shape or len(x) < 3
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Processing needs matching finite 1D arrays with at least three samples.")
    delta = np.diff(x)
    if not (np.all(delta > 0) or np.all(delta < 0)):
        raise ValueError("Processing ppm coordinates must be strictly monotonic.")
    return x, y


def _noise(y: np.ndarray) -> float:
    return max(noise_sd(y), np.finfo(float).tiny, float(np.max(np.abs(y))) * 1e-12)


def estimate_baseline(axis: Any, data: Any, *, bins: int = 96,
                      degree: int = 4) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit a slow baseline to robust bin medians, excluding both peak signs.

    This is a reviewable polynomial correction, not phasing or peak smoothing.
    Narrow positive and negative features are retained. Broad/crowded signals
    can affect any automatic baseline; anchor rejection is recorded for review.
    """
    x, y = _arrays(axis, data)
    if isinstance(bins, bool) or not isinstance(bins, int) or not 8 <= bins <= 512:
        raise ValueError("Baseline bins must be an integer between 8 and 512.")
    if isinstance(degree, bool) or not isinstance(degree, int) or not 0 <= degree <= 6:
        raise ValueError("Baseline polynomial degree must be between 0 and 6.")
    number = min(bins, max(3, len(x) // 8))
    chunks = np.array_split(np.arange(len(x)), number)
    centers = np.array([np.median(x[c]) for c in chunks])
    medians = np.array([np.median(y[c]) for c in chunks])
    noise = _noise(y)
    use = np.ones(number, dtype=bool)
    fit_degree = min(degree, number - 2)
    fitted = None
    for _ in range(8):
        fitted = np.polynomial.Polynomial.fit(centers[use], medians[use], fit_degree)
        residual = medians - fitted(centers)
        center = float(np.median(residual[use]))
        scatter = float(np.median(np.abs(residual[use] - center)) / .67448975)
        threshold = max(4 * scatter, 4 * noise / math.sqrt(max(1, len(x) / number)),
                        float(np.max(np.abs(y))) * 1e-11)
        accepted = np.abs(residual - center) <= threshold
        if np.count_nonzero(accepted) < max(fit_degree + 3, number // 2):
            break
        if np.array_equal(accepted, use):
            break
        use = accepted
    assert fitted is not None
    result = np.asarray(fitted(x), dtype=float)
    result.setflags(write=False)
    return result, {
        "method": "robust-binned-polynomial-v1", "bins": number,
        "degree": fit_degree, "rejected_anchor_count": int(np.count_nonzero(~use)),
        "noise_estimate": noise, "preserves_signed_values": True,
        "limitation": "Broad or crowded signals can bias baseline anchors; review the correction.",
    }


def solvent_metadata_status(solvent: Any, metadata: dict | None = None) -> dict:
    """Flag explicit deuterated-solvent tokens that contradict saved metadata."""
    metadata = metadata or {}
    selected = normalize_solvent(solvent)
    # Do not inspect reaction-solvent fields: reaction medium and NMR solvent
    # are independent. A title conflict is disclosed rather than guessed away.
    title = " ".join(str(metadata.get(key, "")) for key in ("name", "title", "source_name"))
    title = title.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    named = sorted(key for key, pattern in _TITLE_SOLVENT_PATTERNS.items()
                   if re.search(pattern.replace(r"\b", r"(?<![A-Za-z0-9])", 1)
                                .removesuffix(r"\b") + r"(?![A-Za-z0-9])",
                                title, re.IGNORECASE))
    conflicts = bool(named and (len(named) > 1 or selected and selected not in named))
    warnings = []
    if conflicts:
        warnings.append("Solvent metadata conflicts with the spectrum title; confirm the NMR solvent.")
    elif not selected:
        warnings.append("Choose the NMR solvent before automatic alignment.")
    return {"solvent": selected, "title_solvents": named,
            "status": "conflict" if conflicts else "missing" if not selected else "consistent",
            "warnings": warnings}


def prediction_solvent_status(prediction: dict, solvent: Any, nucleus: str = "1H") -> dict:
    """Check a saved prediction against this experiment, including real limits.

    CSP5 has solvent-specific models for protons only, so its carbon shifts never count as corrected.
    """
    bundle = prediction.get("bundle", prediction)
    raw = bundle.get("raw_response", {})
    source = normalize_solvent(bundle.get("accepted_solvent") or bundle.get("solvent")
                              or raw.get("csp5", {}).get("sample_solvent")
                              or raw.get("nmrnet", {}).get("requested_solvent"))
    target = normalize_solvent(solvent)
    provenance = [bundle, raw.get("csp5", {}), raw.get("nmrnet", {})]
    no_correction = any(row.get("solvent_specific") is False or row.get("solvent_correction") is False
                        or row.get("solvent_specific") and nucleus != "1H" for row in provenance)
    # Published reference sources can state solvent at the source level.
    if not source:
        source = normalize_solvent(bundle.get("source", {}).get("solvent"))
    warnings = []
    if source and target and source != target:
        warnings.append(f"Expected shifts use {source}; this spectrum uses {target}.")
        status = "mismatch"
    elif not source or not target:
        warnings.append("Prediction or spectrum solvent is unspecified.")
        status = "unknown"
    else:
        status = "compatible"
    if no_correction:
        warnings.append("This model applies no solvent-specific shift correction.")
    return {"status": status, "prediction_solvent": source, "spectrum_solvent": target,
            "solvent_specific": False if no_correction else None,
            "warnings": warnings, "compatible": status == "compatible"}


def _frequency(metadata: dict) -> float | None:
    values = [metadata.get("frequency_mhz")]
    values.extend(a.get("frequency_mhz") for a in metadata.get("axes", []))
    return next((float(v) for v in values if isinstance(v, (int, float))
                 and not isinstance(v, bool) and math.isfinite(v) and v > 0), None)


def _reference_detection(x: np.ndarray, y: np.ndarray, solvent: str,
                         metadata: dict) -> dict:
    expected = RESIDUAL_1H[solvent]
    search = .10
    result = {"expected_ppm": expected, "search_window_ppm": [expected - search, expected + search],
              "candidates": [], "reference_source": dict(SOLVENT_SOURCE)}
    order = slice(None) if x[0] < x[-1] else slice(None, None, -1)
    axis, signal = x[order], y[order]
    region = np.flatnonzero(np.abs(axis - expected) <= search)
    if len(region) < 5:
        return dict(result, status="unavailable", warning="Residual-solvent region is outside this spectrum.")
    noise = _noise(signal)
    if abs(float(np.min(signal))) > 2 * max(noise, float(np.max(signal))):
        return dict(result, status="review", warning="Spectrum sign or phase needs review before alignment.")
    spacing = float(np.median(np.diff(axis)))
    # A small detection-only convolution suppresses noise maxima. Returned
    # spectral intensities themselves are never smoothed.
    width = min(9, max(1, int(round(.0004 / spacing))))
    if width % 2 == 0:
        width += 1
    local = signal[region]
    smooth = np.convolve(local, np.ones(width) / width, mode="same")
    threshold = max(12 * noise, float(np.max(smooth)) * .035)
    maxima = np.flatnonzero((smooth[1:-1] >= smooth[:-2])
                           & (smooth[1:-1] > smooth[2:]) & (smooth[1:-1] >= threshold)) + 1
    selected = []
    separation = max(.001, 2 * spacing)
    for index in sorted(maxima, key=lambda i: float(smooth[i]), reverse=True):
        if all(abs(axis[region[index]] - axis[region[other]]) >= separation for other in selected):
            selected.append(int(index))
    selected.sort()
    if not selected:
        return dict(result, status="review", warning="Not referenced to the solvent: no residual-solvent peak was found, so the file's "
                    "own scale is used.")
    clusters = []
    for index in selected:
        if not clusters or axis[region[index]] - axis[region[clusters[-1][-1]]] > .008:
            clusters.append([index])
        else:
            clusters[-1].append(index)
    for cluster in clusters:
        heights = np.array([smooth[index] for index in cluster])
        positions = np.array([axis[region[index]] for index in cluster])
        center = float(np.sum(positions * heights) / np.sum(heights))
        result["candidates"].append({"center_ppm": center, "line_count": len(cluster),
                                     "positions_ppm": positions.tolist(),
                                     "snr": float(np.max(heights) / noise)})
    # A resolved CHD2 quintet offers stronger identity information than merely
    # choosing the highest nearby line. Do not use proximity or height to choose
    # between several singlets or between two valid residual multiplets.
    quintets = []
    if solvent not in _SINGLET_SOLVENTS:
        for position, (cluster, candidate) in enumerate(zip(clusters, result["candidates"])):
            if len(cluster) != 5:
                continue
            intervals = np.diff(candidate["positions_ppm"])
            heights = np.array([smooth[index] for index in cluster])
            frequency = _frequency(metadata)
            symmetric = (abs(heights[0] - heights[-1]) < .25 * heights.max()
                         and abs(heights[1] - heights[-2]) < .25 * heights.max()
                         and heights[2] >= .8 * heights.max())
            ratios = heights / heights.max()
            envelope = bool(np.max(np.abs(ratios - np.array([1, 2, 3, 2, 1]) / 3)) < .30)
            regular = float(np.max(intervals) - np.min(intervals)) <= max(2 * spacing, .2 * np.mean(intervals))
            plausible_splitting = frequency is not None and .9 <= np.mean(intervals) * frequency <= 2.7
            candidate["supported_quintet"] = bool(symmetric and envelope and regular and plausible_splitting)
            if candidate["supported_quintet"]:
                quintets.append(position)
    if len(quintets) > 1 or not quintets and len(clusters) != 1:
        return dict(result, status="review", warning="Several possible solvent signals are present; choose the reference peak.")
    chosen = quintets[0] if quintets else 0
    cluster, candidate = clusters[chosen], result["candidates"][chosen]
    if len(cluster) != 1 and chosen not in quintets:
        return dict(result, status="review", warning="Solvent region is overlapping or its line pattern is unclear; choose the reference peak.")
    strongest = max(cluster, key=lambda i: smooth[i])
    half = smooth[strongest] / 2
    left, right = strongest, strongest
    while left > 0 and smooth[left] > half:
        left -= 1
    while right < len(smooth) - 1 and smooth[right] > half:
        right += 1
    linewidth = float(axis[region[right]] - axis[region[left]])
    if linewidth > .025 or left == 0 or right == len(smooth) - 1:
        return dict(result, status="review", warning="Possible solvent signal is broad or clipped; choose a reference manually.")
    offset = expected - candidate["center_ppm"]
    if abs(offset) > .08:
        return dict(result, status="review", warning="Possible solvent offset is unusually large; confirm the reference peak.")
    return dict(result, status="aligned", offset_ppm=offset,
                observed_ppm=candidate["center_ppm"], line_width_ppm=linewidth,
                tentative=True, identity_verified=False)


def _tms_detection(x: np.ndarray, y: np.ndarray, metadata: dict) -> dict | None:
    """The TMS line of a 1H spectrum (``TMS_PPM`` and the rest above), or None where there is none to trust."""
    frequency = _frequency(metadata)
    order = slice(None) if x[0] < x[-1] else slice(None, None, -1)
    axis, signal = x[order], y[order]
    region = np.flatnonzero(np.abs(axis) <= TMS_PPM)
    if frequency is None or len(region) < 5:
        return None
    noise = _noise(signal)
    top = int(region[np.argmax(signal[region])])
    near = np.flatnonzero(np.abs(axis - axis[top]) <= TMS_PPM)
    floor = float(np.min(signal[near]))   # heights above the local floor: a medium's broad foot can stand under the line
    height = float(signal[top]) - floor
    if not height > TMS_SNR * noise or top in (region[0], region[-1]):
        return None
    left, right = top, top
    while left > 0 and signal[left] - floor > height / 2:
        left -= 1
    while right < len(signal) - 1 and signal[right] - floor > height / 2:
        right += 1
    width_hz = float(axis[right] - axis[left]) * frequency
    rivals = [index for index in near[1:-1] if not left <= index <= right and signal[index] - floor >= TMS_RIVAL * height
              and signal[index] >= signal[index - 1] and signal[index] > signal[index + 1]]
    if width_hz > TMS_HZ or rivals:
        return None
    a, b, c = signal[top - 1:top + 2]
    center = float(axis[top] + .5 * (a - c) / (a - 2 * b + c) * (axis[top + 1] - axis[top]))
    return {"status": "aligned", "anchor": "TMS", "offset_ppm": -center, "observed_ppm": center, "expected_ppm": 0.,
            "line_width_hz": width_hz, "snr": height / noise, "reference_source": dict(TMS_SOURCE)}


def needs_solvent_choice(detection: dict) -> bool:
    """Whether a ¹H spectrum waits for the user to pick its residual-solvent peak before it is ranked.

    ``detection`` is the record ``_reference_detection`` returned: ``status`` ("aligned" when one peak
    was identified, "review" when it was not), ``warning`` (why), ``expected_ppm`` (the literature shift)
    and ``candidates``, one per peak found within 0.10 ppm of that shift, each with ``center_ppm``,
    ``line_count`` and ``snr``. Returning False leaves the spectrum on the file's own scale and ranks it.

    The rule: wait in every undecided case that has something to click, whether that is
    several peaks, one broad or clipped peak, or one far from the literature shift. With no candidate
    there is no prompt; the spectrum carries a "not referenced" warning instead.
    """
    return detection.get("status") == "review" and bool(detection.get("candidates"))


def _carbon_reference_detection(x: np.ndarray, y: np.ndarray, solvent: str, metadata: dict) -> dict:
    """Find the solvent's C-D multiplet near its literature position; the offset puts its centre there.

    Every line of the multiplet must be present in about the right proportion (one line may carry an
    overlapping analyte peak), and no second multiplet of at least half the size may be in range.
    """
    from scipy.ndimage import maximum_filter1d

    expected, lines, coupling = SOLVENT_13C_MULTIPLET[solvent]
    result = {"expected_ppm": expected, "reference_source": dict(SOLVENT_SOURCE),
              "search_window_ppm": [expected - SOLVENT_13C_SEARCH_PPM, expected + SOLVENT_13C_SEARCH_PPM]}
    kept = " The file's own referencing is kept."
    frequency = _frequency(metadata)
    if frequency is None:
        return dict(result, status="unavailable", warning="The observation frequency is unknown, so the solvent "
                    "multiplet cannot be recognised." + kept)
    order = slice(None) if x[0] < x[-1] else slice(None, None, -1)
    axis, signal = x[order], y[order]
    centres = np.flatnonzero(np.abs(axis - expected) <= SOLVENT_13C_SEARCH_PPM)
    if not len(centres):
        return dict(result, status="unavailable", warning="The solvent's carbon signal is outside this spectrum." + kept)
    spacing = float(np.median(np.diff(axis)))
    reach = max(1, int(round(.1 * coupling / frequency / spacing)))   # points a line may sit from its expected place
    tallest_nearby = maximum_filter1d(signal, 2 * reach + 1)
    heights = np.array(_MULTIPLET_HEIGHTS[lines], dtype=float)
    score, best = np.zeros(len(centres)), None
    for scale in np.linspace(.88, 1.12, 13):   # the coupling varies a little with temperature and concentration
        step = scale * coupling / frequency / spacing
        index = centres[:, None] + np.rint((np.arange(lines) - lines // 2) * step).astype(int)[None, :]
        inside = (index >= 0) & (index < len(signal))
        ratios = np.where(inside, tallest_nearby[np.clip(index, 0, len(signal) - 1)], 0) / heights
        weakest = ratios.min(axis=1)   # the size of the multiplet its least-supported line allows
        score = np.maximum(score, weakest)
        top = int(np.argmax(weakest))
        if best is None or weakest[top] > best[0]:
            best = (float(weakest[top]), ratios[top], index[top], step)
    unit, ratios, index, step = best
    typical = float(np.median(ratios))
    if unit < 6 * _noise(signal) or unit < .6 * typical or np.sum(ratios > 1.7 * typical) > 1:
        return dict(result, status="unavailable", warning=f"No {lines}-line solvent multiplet was found within "
                    f"{SOLVENT_13C_SEARCH_PPM:g} ppm of {expected:.2f} ppm." + kept)
    elsewhere = np.abs(centres - index[lines // 2]) > (lines // 2 + 1) * step
    if elsewhere.any() and score[elsewhere].max() >= .5 * unit:
        return dict(result, status="unavailable", warning=f"More than one signal near {expected:.2f} ppm could be the "
                    "solvent multiplet." + kept)
    tops = [int(np.argmax(signal[max(0, i - reach):i + reach + 1])) + max(0, i - reach) for i in index]
    positions = axis[tops]
    observed = float(positions.mean())
    return dict(result, status="aligned", offset_ppm=expected - observed, observed_ppm=observed, line_count=lines,
                coupling_hz=float(np.mean(np.diff(positions)) * frequency), tentative=True, identity_verified=False)


def reference_crosspeak(proton: Any, carbon: Any, data: Any, solvent: Any) -> dict:
    """Find the residual-solvent cross-peak of an HSQC or HMQC; the two offsets put it at its literature place.

    ``data`` has one row per carbon point. Only one cross-peak may stand in the search box: a second one of at
    least a quarter of its height (a sample signal, or noise along a strong proton's column) leaves the file's scale.
    """
    proton, carbon = np.asarray(proton, dtype=float), np.asarray(carbon, dtype=float)
    magnitude = np.abs(np.asarray(data, dtype=float))
    selected = normalize_solvent(solvent)
    kept = " The file's own referencing is kept."
    if selected not in RESIDUAL_13C:
        return {"status": "unavailable", "warning": "No residual-solvent cross-peak is known for this solvent." + kept}
    expected = (RESIDUAL_1H[selected], RESIDUAL_13C[selected])
    reach = RESIDUAL_CROSSPEAK_SEARCH_PPM
    place = f"{expected[0]:.2f} / {expected[1]:.2f} ppm"
    result = {"expected_ppm": list(expected), "reference_source": dict(SOLVENT_SOURCE, table="Tables 1 and 2"),
              "search_window_ppm": [[expected[0] - reach[0], expected[0] + reach[0]], [expected[1] - reach[1], expected[1] + reach[1]]]}
    rows = np.flatnonzero(np.abs(carbon - expected[1]) <= reach[1])
    cols = np.flatnonzero(np.abs(proton - expected[0]) <= reach[0])
    rows, cols = rows[(rows > 0) & (rows < len(carbon) - 1)], cols[(cols > 0) & (cols < len(proton) - 1)]
    if not len(rows) or not len(cols):
        return dict(result, status="unavailable", warning="The residual-solvent cross-peak is outside this spectrum." + kept)
    box = magnitude[np.ix_(rows, cols)]
    tops = box > 0
    for down, right in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        tops &= box >= magnitude[np.ix_(rows + down, cols + right)]
    noise = float(np.median(magnitude)) / .6745
    found = np.argwhere(tops & (box >= max(8 * noise, .25 * float(box.max()))))
    if not len(found):
        return dict(result, status="unavailable", warning=f"No residual-solvent cross-peak was found near {place}." + kept)
    found = found[np.argsort(-box[found[:, 0], found[:, 1]])]
    if np.any(np.abs(found[1:] - found[0]).max(axis=1) > 1):   # a neighbouring point of equal height is the same peak
        return dict(result, status="unavailable", warning=f"More than one cross-peak near {place} could be the "
                    "residual solvent." + kept)
    row, col = rows[found[0][0]], cols[found[0][1]]
    block = magnitude[row - 1:row + 2, col - 1:col + 2]   # centre of mass: the carbon axis is coarse
    observed = [float(block.sum(axis=0) @ proton[col - 1:col + 2] / block.sum()),
                float(block.sum(axis=1) @ carbon[row - 1:row + 2] / block.sum())]
    return dict(result, status="aligned", observed_ppm=observed, tentative=True, identity_verified=False,
                offset_ppm=[expected[0] - observed[0], expected[1] - observed[1]])


def rephase(real, imaginary, zero_order, first_order):
    """The real part of a complex spectrum after a further phase correction, in degrees.

    The first-order term turns about the tallest signal, so the zero-order angle sets that signal's
    phase and the first-order angle is the extra rotation across the full width of the spectrum.
    """
    values = np.asarray(real, dtype=float) + 1j * np.asarray(imaginary, dtype=float)
    position = (np.arange(len(values)) - int(np.abs(values).argmax())) / len(values)
    return (values * np.exp(1j * np.deg2rad(zero_order + first_order * position))).real


def process_1d(axis: Any, data: Any, solvent: Any, nucleus: str = "1H", *,
               metadata: dict | None = None, baseline: bool = True,
               alignment: bool = True) -> ProcessingResult:
    """Return a reversible baseline/reference preview, with explicit ambiguity."""
    x, y = _arrays(axis, data)
    metadata = metadata or {}
    nucleus = normalize_nucleus(nucleus)
    source_x, source_y = _digest(x), _digest(y)
    baseline_array, baseline_spec = (estimate_baseline(x, y) if baseline else
                                     (np.zeros_like(y), {"method": "disabled"}))
    corrected = y - baseline_array
    solvent_state = solvent_metadata_status(solvent, metadata)
    warnings = list(solvent_state["warnings"])
    selected = solvent_state["solvent"]
    spec: dict[str, Any] = {"method": METHOD, "original_axis_hash": source_x,
        "original_data_hash": source_y, "baseline": baseline_spec, "solvent": selected,
        "nucleus": nucleus, "solvent_metadata": solvent_state,
        "preserves_signed_values": True, "originals_unchanged": True}
    offset = 0.
    if solvent_state["status"] == "conflict":
        detected = {"status": "conflict"}
    elif not alignment:
        detected = {"status": "disabled"}
    elif nucleus == "1H" and selected != "water" and (tms := _tms_detection(x, corrected, metadata)):
        detected = tms   # D2O excepted: TMS does not dissolve, and a line at 0.00 there is DSS's or TSP's
        offset = float(tms["offset_ppm"])
    elif not selected:
        detected = {"status": "unavailable"}
    elif nucleus == "13C" and selected in SOLVENT_13C_MULTIPLET:
        detected = _carbon_reference_detection(x, corrected, selected, metadata)
        if detected["status"] == "aligned":
            offset = float(detected["offset_ppm"])
    elif nucleus != "1H":
        detected = {"status": "unavailable", "warning": "Automatic solvent alignment supports proton and carbon spectra in "
                    "solvents with a known reference signal; the file's own referencing is kept."}
    elif selected == "water":
        detected = {"status": "review", "warning": "HDO shifts with temperature; choose a reviewed aqueous reference."}
    elif selected not in RESIDUAL_1H:
        detected = {"status": "unavailable", "warning": "No verified residual-solvent reference is configured for this solvent."}
    else:
        detected = _reference_detection(x, corrected, selected, metadata)
        if detected["status"] == "aligned":
            offset = float(detected["offset_ppm"])
    if detected.get("warning"):
        warnings.append(detected["warning"])
    status = detected["status"]
    spec["alignment"] = detected
    if baseline and baseline_spec["rejected_anchor_count"] > baseline_spec["bins"] // 4:
        warnings.append("Crowded spectrum: review the automatic baseline.")
    aligned = x + offset
    for array in (aligned, corrected, baseline_array):
        array.setflags(write=False)
    spec["processed_axis_hash"], spec["processed_data_hash"] = _digest(aligned), _digest(corrected)
    return ProcessingResult(aligned, corrected, baseline_array, offset, status,
                            tuple(dict.fromkeys(warnings)), spec)


def align_to_selected_peak(axis: Any, data: Any, observed_ppm: float, solvent: Any,
                           *, reviewed: bool = False) -> ProcessingResult:
    """Apply a user-reviewed 1H residual-solvent position without resampling."""
    if not reviewed:
        raise ValueError("Manual alignment requires a reviewed reference selection.")
    x, y = _arrays(axis, data)
    selected = normalize_solvent(solvent)
    if selected not in RESIDUAL_1H:
        raise ValueError("Choose a solvent with a verified proton residual reference.")
    if (isinstance(observed_ppm, bool) or not isinstance(observed_ppm, (float, int))
            or not math.isfinite(observed_ppm) or not x.min() <= observed_ppm <= x.max()):
        raise ValueError("The selected reference must be a finite acquired ppm position.")
    offset = RESIDUAL_1H[selected] - float(observed_ppm)
    aligned = x + offset
    zero = np.zeros_like(y)
    for array in (aligned, y, zero):
        array.setflags(write=False)
    return ProcessingResult(aligned, y, zero, offset, "reviewed", (), {
        "method": "reviewed-residual-solvent-reference-v1", "solvent": selected,
        "original_axis_hash": _digest(x), "original_data_hash": _digest(y),
        "processed_axis_hash": _digest(aligned), "processed_data_hash": _digest(y),
        "alignment": {"status": "reviewed", "observed_ppm": float(observed_ppm),
            "expected_ppm": RESIDUAL_1H[selected], "offset_ppm": offset,
            "reviewed": True, "reference_source": dict(SOLVENT_SOURCE)},
        "preserves_signed_values": True, "originals_unchanged": True,
    })
