"""Quantitative 2D ROESY/NOESY cross-peak integration, distance calibration, and 3D conformer restraint scoring.

No Qt. Used by ``analysis_helper`` (``import app`` inside the Analysis workspace) so the model can:
1. Integrate 2D cross-peak volumes with t1/t2 ridge removal, local annular baseline subtraction, diagonal-sign
   ROE/NOE vs chemical-exchange classification, and inverse-variance symmetry-mate weighting (``integrate_2d``).
2. Calibrate intramolecular H...H upper-bound distances against geminal CH2 references (1.78 A) automatically
   discovered from edited HSQC + COSY/J-couplings (``roesy_distances``).
3. Score candidate 3D stereoisomers/conformers against experimental distance bounds while automatically solving
   optimal diastereotopic proton assignments (``score_roesy``).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

GEMINAL_REF_A = 1.78        # standard geminal CH2 H...H distance (Angstrom)
DEFAULT_BOX_H = (0.020, 0.025)   # default half-widths (f2, f1) in ppm for 1H-1H cross-peaks
DEFAULT_BOX_HC = (0.020, 1.0)    # default half-widths (1H, 13C) in ppm for 1H-13C cross-peaks
DIAGONAL_CUT_PPM = 0.08     # cross-peaks closer to f1 == f2 than this are diagonal
MERGE_PAIR_PPM = 0.038      # two cross-peak centers within this on both axes are one multiplet pair
MATCH_SHIFT_PPM = 0.018     # tolerance matching a restraint's 1H shift to an assigned shift
DEFAULT_SLACK_A = 0.25      # experimental upper-bound slack (Angstrom) when scoring 3D conformers
DEFAULT_CONFORMERS = 96
CONFORMER_SEED = 0x520E
_CLEAN_CACHE: dict[tuple[str, str, int], tuple[np.ndarray, float]] = {}


def _diagonal_sign(f2: np.ndarray, f1: np.ndarray, values: np.ndarray) -> int:
    from .consult import _diagonal_sign as read_sign
    return read_sign((f2, f1), values)


def _clean_map(values: np.ndarray, fallback_noise: float) -> tuple[np.ndarray, float]:
    """Subtract per-column and per-row medians (t1/t2 ridge baseline) and estimate robust noise."""
    arr = np.asarray(values, dtype=float)
    col_med = np.median(arr, axis=0, keepdims=True)
    row_med = np.median(arr, axis=1, keepdims=True)
    clean = arr - col_med - row_med + float(np.median(arr))
    sample = clean.ravel()[::max(1, clean.size // 200_000)]
    med = float(np.median(sample))
    sigma = 1.4826 * float(np.median(np.abs(sample - med)))
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(fallback_noise) or 1.0
    return clean, sigma


def _clean_map_cached(folder, label: str, values: np.ndarray, fallback_noise: float) -> tuple[np.ndarray, float]:
    """Cached wrapper around ``_clean_map`` keyed by workspace folder, spectrum label, and file mtime."""
    from pathlib import Path
    try:
        p = Path(folder) / f"{label}.npy"
        mtime = p.stat().st_mtime_ns if p.is_file() else 0
    except OSError:
        mtime = 0
    key = (str(folder), str(label), mtime)
    hit = _CLEAN_CACHE.get(key)
    if hit is not None:
        return hit
    res = _clean_map(values, fallback_noise)
    if len(_CLEAN_CACHE) >= 8:
        _CLEAN_CACHE.clear()
    _CLEAN_CACHE[key] = res
    return res


def _half_width_from_signals(ppm: float, items: list[dict], default: float, low: float = 0.015, high: float = 0.045) -> float:
    """Multiplet half-width in ppm from signals.json, clamped to [low, high]."""
    holding = [item for item in items if item.get("range_ppm")
               and min(item["range_ppm"]) - 0.005 <= ppm <= max(item["range_ppm"]) + 0.005]
    if not holding:
        return default
    item = min(holding, key=lambda it: abs(it["range_ppm"][1] - it["range_ppm"][0]))
    hw = 0.5 * abs(float(item["range_ppm"][1]) - float(item["range_ppm"][0])) + 0.004
    return float(min(max(hw, low), high))


def _column_mad(clean: np.ndarray, f2: np.ndarray, f1: np.ndarray, p2: float, w2: float, sigma: float, homonuclear: bool) -> float:
    """Robust vertical (t1) noise in the f2 column around p2, excluding the diagonal."""
    m2 = (f2 >= p2 - w2) & (f2 <= p2 + w2)
    if not np.any(m2):
        return sigma
    if homonuclear:
        away = np.abs(f1 - p2) > 0.25
        col = clean[np.ix_(away, m2)] if np.any(away) else clean[:, m2]
    else:
        col = clean[:, m2]
    if col.size < 8:
        return sigma
    med = float(np.median(col))
    mad = 1.4826 * float(np.median(np.abs(col - med)))
    return max(mad, sigma) if np.isfinite(mad) and mad > 0 else sigma


def _integrate_one_site(clean: np.ndarray, f2: np.ndarray, f1: np.ndarray, df2: float, df1: float,
                        c2: float, c1: float, w2: float, w1: float, sigma: float,
                        homonuclear: bool, diag_sign: int, col_mads: np.ndarray | None = None) -> dict:
    """Integrate one (f2, f1) cross-peak site with peak recentering and annular rim baseline."""
    s2 = np.flatnonzero((f2 >= c2 - min(w2, 0.02)) & (f2 <= c2 + min(w2, 0.02)))
    s1 = np.flatnonzero((f1 >= c1 - min(w1, 0.025)) & (f1 <= c1 + min(w1, 0.025)))
    if not len(s2) or not len(s1):
        return {"p2": c2, "p1": c1, "roe_vol": 0.0, "exsy_vol": 0.0, "net_vol": 0.0,
                "roe_snr": 0.0, "exsy_snr": 0.0, "roe_col_snr": 0.0, "exsy_col_snr": 0.0,
                "snr": 0.0, "col_mad": sigma}

    sub_s = clean[np.ix_(s1, s2)]
    if homonuclear and diag_sign != 0:
        roe_sign = -diag_sign
        roe_idx = np.unravel_index(int(np.argmax(roe_sign * sub_s)), sub_s.shape)
        exsy_idx = np.unravel_index(int(np.argmax(diag_sign * sub_s)), sub_s.shape)
        roe_peak = float(roe_sign * sub_s[roe_idx])
        exsy_peak = float(diag_sign * sub_s[exsy_idx])
        best_idx = roe_idx if roe_peak >= exsy_peak else exsy_idx
        best_peak = max(roe_peak, exsy_peak)
    else:
        best_idx = np.unravel_index(int(np.argmax(np.abs(sub_s))), sub_s.shape)
        best_peak = float(abs(sub_s[best_idx]))

    if best_peak >= 3.0 * sigma:
        p1, p2 = float(f1[s1[best_idx[0]]]), float(f2[s2[best_idx[1]]])
    else:
        p1, p2 = float(c1), float(c2)

    m2 = (f2 >= p2 - w2) & (f2 <= p2 + w2)
    m1 = (f1 >= p1 - w1) & (f1 <= p1 + w1)
    if not np.any(m2) or not np.any(m1):
        return {"p2": p2, "p1": p1, "roe_vol": 0.0, "exsy_vol": 0.0, "net_vol": 0.0,
                "roe_snr": 0.0, "exsy_snr": 0.0, "roe_col_snr": 0.0, "exsy_col_snr": 0.0,
                "snr": 0.0, "col_mad": sigma}

    # 4-point outer rim around the integration box, excluding the diagonal
    b2 = (f2 >= p2 - w2 - 4 * df2) & (f2 <= p2 + w2 + 4 * df2)
    b1 = (f1 >= p1 - w1 - 4 * df1) & (f1 <= p1 + w1 + 4 * df1)
    r_idx = np.flatnonzero(b1)
    c_idx = np.flatnonzero(b2)
    big = clean[np.ix_(r_idx, c_idx)]
    inner_r = (f1[r_idx] >= p1 - w1) & (f1[r_idx] <= p1 + w1)
    inner_c = (f2[c_idx] >= p2 - w2) & (f2[c_idx] <= p2 + w2)
    rim_mask = ~(inner_r[:, None] & inner_c[None, :])
    if homonuclear:
        diag_mask = np.abs(f1[r_idx][:, None] - f2[c_idx][None, :]) > 0.05
        if np.any(rim_mask & diag_mask):
            rim_mask = rim_mask & diag_mask
    loc_base = float(np.median(big[rim_mask])) if np.any(rim_mask) else 0.0

    patch = clean[np.ix_(m1, m2)] - loc_base
    cell = df2 * df1
    col_mad = float(np.median(col_mads[m2])) if col_mads is not None and np.any(m2) else _column_mad(clean, f2, f1, p2, w2, sigma, homonuclear)
    eff_sigma = max(sigma, col_mad)

    if homonuclear and diag_sign != 0:
        roe_sign = -diag_sign
        roe_arr = roe_sign * patch
        exsy_arr = diag_sign * patch
        roe_max = float(np.max(roe_arr))
        exsy_max = float(np.max(exsy_arr))
        roe_snr = roe_max / sigma
        exsy_snr = exsy_max / sigma
        roe_col_snr = roe_max / eff_sigma
        exsy_col_snr = exsy_max / eff_sigma
        roe_vol = float(np.sum(np.maximum(roe_arr, 0.0))) * cell
        exsy_vol = float(np.sum(np.maximum(exsy_arr, 0.0))) * cell
        net_vol = float(np.sum(roe_arr)) * cell
        return {"p2": p2, "p1": p1, "roe_vol": roe_vol, "exsy_vol": exsy_vol, "net_vol": net_vol,
                "roe_snr": max(roe_snr, 0.0), "exsy_snr": max(exsy_snr, 0.0),
                "roe_col_snr": max(roe_col_snr, 0.0), "exsy_col_snr": max(exsy_col_snr, 0.0),
                "snr": max(roe_snr, exsy_snr, 0.0), "col_mad": col_mad}

    net_vol = float(np.sum(patch)) * cell
    abs_max = float(np.max(np.abs(patch)))
    abs_snr = abs_max / sigma
    abs_col_snr = abs_max / eff_sigma
    return {"p2": p2, "p1": p1, "roe_vol": abs(net_vol), "exsy_vol": 0.0, "net_vol": net_vol,
            "roe_snr": abs_snr, "exsy_snr": 0.0, "roe_col_snr": abs_col_snr, "exsy_col_snr": 0.0,
            "snr": abs_snr, "col_mad": col_mad}


def integrate_2d(label: str, pairs, box: tuple[float, float] | None = None) -> list[dict]:
    """Integrate 2D cross-peak volumes at ``pairs`` ([(f2, f1), ...] or [(f2, f1, w2, w1), ...]) on spectrum ``label``.

    Subtracts per-column/per-row median ridges and a local annular rim baseline. On phase-sensitive ROESY/NOESY maps,
    separates opposite-sign through-space peaks (ROE/NOE) from same-sign exchange/TOCSY peaks and combines the
    (f2, f1) and (f1, f2) symmetry mates weighted by inverse column-noise variance.
    """
    from . import analysis_helper as ah

    entry = ah._entry(label)
    if len(entry["isotopes"]) != 2:
        raise ValueError(f"{label} is not a 2D spectrum.")
    f2, f1, values = ah.spectrum(label)
    f2 = np.asarray(f2, dtype=float)
    f1 = np.asarray(f1, dtype=float)
    df2 = abs(float(np.median(np.diff(f2))))
    df1 = abs(float(np.median(np.diff(f1))))
    clean, sigma = _clean_map_cached(ah.FOLDER, label, values, ah.noise(label))
    homonuclear = entry["isotopes"][0] == entry["isotopes"][1] == "1H"
    kind_upper = str(entry.get("kind") or "").upper()
    is_roe = "ROESY" in kind_upper
    is_noe = "NOESY" in kind_upper
    diag_sign = _diagonal_sign(f2, f1, values) if (homonuclear and (is_roe or is_noe)) else 0
    items = ah.signals() if homonuclear else []
    # Precompute per-column MAD once in O(N^2) rather than per-pair
    col_mads = 1.4826 * np.median(np.abs(clean - np.median(clean, axis=0, keepdims=True)), axis=0)
    col_mads = np.where(np.isfinite(col_mads) & (col_mads > sigma), col_mads, sigma)

    out = []
    for item in pairs:
        if len(item) == 4:
            a, b, w2, w1 = (float(v) for v in item)
        elif len(item) == 2:
            a, b = float(item[0]), float(item[1])
            if box is not None:
                w2, w1 = float(box[0]), float(box[1])
            elif homonuclear:
                w2 = _half_width_from_signals(a, items, DEFAULT_BOX_H[0])
                w1 = _half_width_from_signals(b, items, DEFAULT_BOX_H[1])
            else:
                w2, w1 = DEFAULT_BOX_HC
        else:
            raise ValueError("Each pair must be (f2, f1) or (f2, f1, w2, w1).")

        s_ab = _integrate_one_site(clean, f2, f1, df2, df1, a, b, w2, w1, sigma, homonuclear, diag_sign, col_mads)
        if homonuclear and abs(a - b) >= DIAGONAL_CUT_PPM:
            s_ba = _integrate_one_site(clean, f2, f1, df2, df1, b, a, w1, w2, sigma, homonuclear, diag_sign, col_mads)
            w_ab = 1.0 / (s_ab["col_mad"] ** 2)
            w_ba = 1.0 / (s_ba["col_mad"] ** 2)
            w_sum = w_ab + w_ba
            if diag_sign != 0:
                roe_v = (w_ab * s_ab["roe_vol"] + w_ba * s_ba["roe_vol"]) / w_sum
                exsy_v = (w_ab * s_ab["exsy_vol"] + w_ba * s_ba["exsy_vol"]) / w_sum
                roe_snr = max(s_ab["roe_snr"], s_ba["roe_snr"])
                exsy_snr = max(s_ab["exsy_snr"], s_ba["exsy_snr"])
                roe_col_snr = max(s_ab["roe_col_snr"], s_ba["roe_col_snr"])
                exsy_col_snr = max(s_ab["exsy_col_snr"], s_ba["exsy_col_snr"])
                tag = "ROE" if is_roe else "NOE"
                if roe_snr >= 3.5 and roe_col_snr >= 3.0 and roe_v >= 2.0 * exsy_v:
                    pk_kind, vol = tag, roe_v
                    v1, v2 = s_ab["roe_vol"], s_ba["roe_vol"]
                elif exsy_snr >= 5.0 and exsy_col_snr >= 3.5 and exsy_v > 2.0 * roe_v:
                    pk_kind, vol = "exchange", exsy_v
                    v1, v2 = s_ab["exsy_vol"], s_ba["exsy_vol"]
                elif roe_snr >= 3.5 and roe_col_snr >= 3.0 and exsy_snr >= 4.0 and exsy_col_snr >= 3.0:
                    pk_kind, vol = "mixed", roe_v
                    v1, v2 = s_ab["roe_vol"], s_ba["roe_vol"]
                else:
                    pk_kind, vol = "none", roe_v
                    v1, v2 = s_ab["roe_vol"], s_ba["roe_vol"]
                snr = max(roe_snr, exsy_snr)
            else:
                v1, v2 = s_ab["net_vol"], s_ba["net_vol"]
                vol = (w_ab * v1 + w_ba * v2) / w_sum
                snr = max(s_ab["snr"], s_ba["snr"])
                pk_kind = kind_upper or "crosspeak"
            top_v = max(abs(v1), abs(v2))
            asym = round(abs(v1 - v2) / top_v, 2) if top_v > 0 else 0.0
            out.append(ah.Row(
                f2=ah._ppm(a, "1H"), f1=ah._ppm(b, "1H"),
                volume=ah._sig(vol), f2_f1_vol=ah._sig(v1), f1_f2_vol=ah._sig(v2),
                snr=round(snr, 1), kind=pk_kind, asymmetry=asym,
            ))
        else:
            vol = s_ab["roe_vol"] if diag_sign != 0 else s_ab["net_vol"]
            out.append(ah.Row(
                f2=ah._ppm(a, entry["isotopes"][0]), f1=ah._ppm(b, entry["isotopes"][1]),
                volume=ah._sig(vol), snr=round(s_ab["snr"], 1),
                kind=("ROE" if is_roe else "NOE") if diag_sign != 0 else (kind_upper or "crosspeak"),
            ))
    return ah.Rows(out)


def _match_signal_item(ppm: float, items: list[dict], tol: float = 0.015) -> dict | None:
    """Match ``ppm`` to its holding 1H signal multiplet (preferring narrowest range_ppm), else nearest center."""
    holding = [it for it in items if it.get("range_ppm")
               and min(it["range_ppm"]) - 0.006 <= ppm <= max(it["range_ppm"]) + 0.006]
    if holding:
        return min(holding, key=lambda it: abs(it["range_ppm"][1] - it["range_ppm"][0]))
    return min((it for it in items if abs(it["ppm"] - ppm) <= tol), key=lambda it: abs(it["ppm"] - ppm), default=None)


def _match_signal_id(ppm: float, items: list[dict], tol: float = 0.015) -> str | None:
    near = _match_signal_item(ppm, items, tol=tol)
    return near["id"] if near else None


def _find_geminal_references(label: str, items: list[dict]) -> list[dict]:
    """Auto-detect clean geminal CH2 proton pairs (d = 1.78 A) from edited HSQC (ch_table) and 1H J-couplings."""
    from . import analysis_helper as ah

    table = ah.ch_table()
    rows = [r for r in (table.get("rows") or []) if r.get("c") is not None and not r.get("residue")]
    candidates = []

    # 1. HSQC pairs sharing the same 13C shift (within 0.25 ppm) and the same edited sign (if signed):
    #    two distinct 1H shifts on one carbon are diastereotopic CH2 protons regardless of HSQC phase polarity.
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            same_sign = (a.get("sign") == b.get("sign")) or not (a.get("sign") and b.get("sign"))
            if same_sign and abs(a["c"] - b["c"]) <= 0.25 and abs(a["h"] - b["h"]) >= 0.12:
                ov_a = any(r is not a and abs(r["h"] - a["h"]) <= 0.02 and abs(r["c"] - a["c"]) > 0.5 for r in rows)
                ov_b = any(r is not b and abs(r["h"] - b["h"]) <= 0.02 and abs(r["c"] - b["c"]) > 0.5 for r in rows)
                hi, lo = (a["h"], b["h"]) if a["h"] > b["h"] else (b["h"], a["h"])
                candidates.append((hi, lo, round(0.5 * (a["c"] + b["c"]), 1), ov_a or ov_b, "HSQC CH2"))

    # 2. Also scan 1H signal pairs sharing a geminal coupling 11.0-15.5 Hz (catches clean cage AB doublets
    #    whose second half missed an automatic ch_table row, while verifying HSQC carbons do not conflict).
    if items:
        free = [it for it in items if it.get("needs_owner", True) and (it.get("snr") or 0) >= 20]
        for i, a in enumerate(free):
            ja = [float(j) for j in a.get("couplings_hz") or [] if 11.0 <= float(j) <= 15.5]
            if not ja:
                continue
            for b in free[i + 1:]:
                if abs(a["ppm"] - b["ppm"]) < 0.14:
                    continue
                jb = [float(j) for j in b.get("couplings_hz") or [] if 11.0 <= float(j) <= 15.5]
                if not any(abs(x - y) <= 0.6 for x in ja for y in jb):
                    continue
                ca = [r["c"] for r in rows if abs(r["h"] - a["ppm"]) <= 0.025]
                cb = [r["c"] for r in rows if abs(r["h"] - b["ppm"]) <= 0.025]
                if ca and cb and not any(abs(x - y) <= 0.5 for x in ca for y in cb):
                    continue
                carbon = round(ca[0], 1) if ca else (round(cb[0], 1) if cb else None)
                hi, lo = (a["ppm"], b["ppm"]) if a["ppm"] > b["ppm"] else (b["ppm"], a["ppm"])
                candidates.append((hi, lo, carbon, False, "1H geminal J"))

    if not candidates:
        return []

    # Deduplicate candidate pairs (keep HSQC CH2 entry when both sources find the same pair)
    uniq = []
    for cand in candidates:
        if abs(cand[0] - cand[1]) < DIAGONAL_CUT_PPM + 0.03:
            continue
        if not any(abs(cand[0] - u[0]) <= 0.025 and abs(cand[1] - u[1]) <= 0.025 for u in uniq):
            uniq.append(cand)

    measured = integrate_2d(label, [(c[0], c[1]) for c in uniq])
    scored = []
    for (hi, lo, carbon, overlapped, source), res in zip(uniq, measured):
        if res["kind"] in ("ROE", "NOE") and res["snr"] >= 20 and res["volume"] > 0:
            scored.append({
                "f2": res["f2"], "f1": res["f1"], "carbon": carbon, "volume": res["volume"],
                "snr": res["snr"], "asymmetry": res["asymmetry"], "overlapped": overlapped, "source": source,
            })

    # Prefer clean (non-overlapped, low asymmetry) geminal pairs (top 6 by SNR); fall back to all valid ROE geminals
    scored.sort(key=lambda s: -s["snr"])
    clean = [s for s in scored if not s["overlapped"] and s["asymmetry"] <= 0.35][:6]
    if clean:
        return clean
    ok = [s for s in scored if s["asymmetry"] <= 0.50][:6]
    return ok if ok else scored[:6]


def _discover_roesy_pairs(label: str, items: list[dict], snr_floor: float) -> list[tuple[float, float]]:
    """Collect candidate (f2, f1) cross-peak pairs (f2 > f1) anchored to real 1H signals, without t1/quadrature ghosts."""
    from . import analysis_helper as ah

    f2, f1, values = ah.spectrum(label)
    f2 = np.asarray(f2, dtype=float)
    f1 = np.asarray(f1, dtype=float)
    clean, sigma = _clean_map_cached(ah.FOLDER, label, values, ah.noise(label))
    diag_sign = _diagonal_sign(f2, f1, values)
    mid = 0.5 * (float(f2.min()) + float(f2.max()))

    # Load 1D 1H trace of the analyzed timepoint (if present) to verify both coordinates sit on real 1H signals
    try:
        proton = ah._proton(ah.FOLDER)
        px, py, pnoise = proton["x"], proton["y"], max(float(proton["noise"]), 1e-30)
    except Exception:
        px = py = pnoise = None

    def _1h_snr(ppm: float) -> float:
        if px is None:
            return 100.0
        m = (px >= ppm - 0.025) & (px <= ppm + 0.025)
        return float(np.max(py[m])) / pnoise if np.any(m) else 0.0

    def _valid_pair(a: float, b: float) -> bool:
        if abs(a - b) < DIAGONAL_CUT_PPM:
            return False
        sa_1h, sb_1h = _1h_snr(a), _1h_snr(b)
        if sa_1h < 5.0 or sb_1h < 5.0:
            return False
        # Reject F1 quadrature reflections of intense singlets across the spectral center
        if px is not None and abs(0.5 * (a + b) - mid) <= 0.025:
            if max(sa_1h, sb_1h) >= 300.0 and min(sa_1h, sb_1h) < 25.0:
                return False
        return True

    raw_pairs = []
    # 1. Standard map_peaks filtered through 1D signal anchoring & quadrature check
    for p in ah.map_peaks(label):
        a, b = float(p[0]), float(p[1])
        if float(p[2]) >= snr_floor and _valid_pair(a, b):
            raw_pairs.append((max(a, b), min(a, b), float(p[2])))

    # 2. Scan clean map at every 1H signal center so weak inter-residue ROEs (down to snr_floor) are not missed
    centers = sorted({float(it["ppm"]) for it in items if it.get("needs_owner", True) and (it.get("snr") or 0) >= 15}, reverse=True)
    for r in (ah.ch_table().get("rows") or []):
        if r.get("h") is not None and not r.get("residue"):
            h = float(r["h"])
            if not any(abs(h - c) <= 0.012 for c in centers):
                centers.append(h)
    centers.sort(reverse=True)

    if centers and diag_sign != 0:
        roe_sign = -diag_sign
        for i, a in enumerate(centers):
            m2 = (f2 >= a - 0.015) & (f2 <= a + 0.015)
            if not np.any(m2):
                continue
            col = clean[:, m2]
            for b in centers[i + 1:]:
                if a - b < DIAGONAL_CUT_PPM or not _valid_pair(a, b):
                    continue
                m1 = (f1 >= b - 0.018) & (f1 <= b + 0.018)
                if not np.any(m1):
                    continue
                patch = col[m1, :]
                r_snr = float(np.max(roe_sign * patch)) / sigma
                e_snr = float(np.max(diag_sign * patch)) / sigma
                if max(r_snr, e_snr) >= snr_floor:
                    raw_pairs.append((a, b, max(r_snr, e_snr)))

    # Deduplicate: canonicalize pairs on distinct 1H multiplet entries so wide multiplets integrate once per pair
    raw_pairs.sort(key=lambda t: -t[2])
    kept = []
    seen_sigs = set()
    for a, b, _ in raw_pairs:
        ia = _match_signal_item(a, items)
        ib = _match_signal_item(b, items)
        if ia is not None and ib is not None and ia["id"] != ib["id"]:
            sig_key = (ia["id"], ib["id"]) if ia["id"] < ib["id"] else (ib["id"], ia["id"])
            if sig_key in seen_sigs:
                continue
            seen_sigs.add(sig_key)
            ca, cb = max(float(ia["ppm"]), float(ib["ppm"])), min(float(ia["ppm"]), float(ib["ppm"]))
            if abs(ca - cb) >= DIAGONAL_CUT_PPM:
                kept.append((ca, cb))
        elif not any(abs(a - ka) <= MERGE_PAIR_PPM and abs(b - kb) <= MERGE_PAIR_PPM for ka, kb in kept):
            kept.append((a, b))
        if len(kept) >= 300:
            break
    return kept


def roesy_distances(label: str | None = None, reference: tuple | None = None,
                    pairs=None, snr: float = 6.0) -> dict:
    """Calibrated intramolecular H...H upper-bound distances from a ROESY or NOESY spectrum.

    Uses r_ij = d_ref * (V_ref / V_ij)^(1/6) with geminal CH2 reference d_ref = 1.78 A (auto-detected from edited
    HSQC or geminal J-couplings when ``reference`` is None; pass ``(h1, h2)`` or ``(h1, h2, d_ref)`` to override).
    Returns ``{spectrum, kind, mixing_time_s, reference, references, restraints, exchange}``.
    """
    from . import analysis_helper as ah

    if label is None:
        all_spec = ah.spectra()
        found = next((s for s in all_spec if str(s.get("kind")).upper() == "ROESY" and s.get("role") == "reaction" and not s.get("error")), None)
        if found is None:
            found = next((s for s in all_spec if str(s.get("kind")).upper() == "NOESY" and s.get("role") == "reaction" and not s.get("error")), None)
        if found is None:
            raise ValueError("No ROESY or NOESY spectrum found for the analyzed timepoint.")
        label = found["label"]
    else:
        found = ah._entry(label)

    items = ah.signals()
    refs_list = []
    if reference is not None:
        if len(reference) == 2:
            ra, rb, d_ref = float(reference[0]), float(reference[1]), GEMINAL_REF_A
        elif len(reference) == 3:
            ra, rb, d_ref = float(reference[0]), float(reference[1]), float(reference[2])
        else:
            raise ValueError("reference must be (h1, h2) or (h1, h2, d_ref_angstrom).")
        m_ref = integrate_2d(label, [(max(ra, rb), min(ra, rb))])[0]
        if m_ref["volume"] <= 0:
            raise ValueError(f"Reference cross-peak ({ra}, {rb}) has no positive ROE/NOE volume in {label}.")
        v_ref = float(m_ref["volume"])
        ref_info = ah.Row(f2=m_ref["f2"], f1=m_ref["f1"], d_ref=d_ref, volume=m_ref["volume"], snr=m_ref["snr"], source="given")
        refs_list = [ref_info]
    else:
        cands = _find_geminal_references(label, items)
        if not cands:
            raise ValueError(f"Could not auto-detect a geminal CH2 reference in {label}; pass reference=(h1, h2, 1.78).")
        d_ref = GEMINAL_REF_A
        v_ref = float(np.median([c["volume"] for c in cands]))
        for c in cands:
            back_r = round(d_ref * (v_ref / c["volume"]) ** (1.0 / 6.0), 2)
            refs_list.append(ah.Row(f2=c["f2"], f1=c["f1"], carbon=c["carbon"], volume=c["volume"],
                                    snr=c["snr"], r_back=back_r, source=c["source"]))
        ref_info = ah.Row(d_ref=d_ref, volume=ah._sig(v_ref), count=len(cands), source=cands[0]["source"])

    if pairs is None:
        target_pairs = _discover_roesy_pairs(label, items, snr_floor=float(snr))
    else:
        target_pairs = [(max(float(p[0]), float(p[1])), min(float(p[0]), float(p[1]))) for p in pairs]

    measured = integrate_2d(label, target_pairs) if target_pairs else []
    restraints, exchange = [], []
    for row in measured:
        sig_a = _match_signal_id(row["f2"], items)
        sig_b = _match_signal_id(row["f1"], items)
        if row["kind"] == "exchange" and row["snr"] >= max(float(snr), 6.0):
            exchange.append(ah.Row(f2=row["f2"], f1=row["f1"], signal_a=sig_a, signal_b=sig_b,
                                   volume=row["volume"], snr=row["snr"]))
        elif row["kind"] in ("ROE", "NOE", "mixed") and row["volume"] > 0 and row["snr"] >= float(snr):
            r_eff = round(d_ref * (v_ref / float(row["volume"])) ** (1.0 / 6.0), 2)
            r_upper = round(r_eff * 1.10, 2)
            restraints.append(ah.Row(
                f2=row["f2"], f1=row["f1"], signal_a=sig_a, signal_b=sig_b,
                r_eff=r_eff, r_upper=r_upper, volume=row["volume"],
                snr=row["snr"], asymmetry=row.get("asymmetry", 0.0),
            ))

    restraints.sort(key=lambda r: (r["r_eff"], -r["snr"]))
    exchange.sort(key=lambda r: -r["snr"])
    mixing = (found.get("acquisition") or {}).get("mixing_time_s")
    return ah.Row(
        spectrum=label, kind=found["kind"], mixing_time_s=mixing,
        reference=ref_info, references=ah.Rows(refs_list),
        restraints=ah.Rows(restraints), exchange=ah.Rows(exchange),
    )


def _parse_mol_for_3d(smiles: str):
    """Parse SMILES for 3D embedding, tolerating organometallic coordination valences and stripping counterions."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raw = Chem.MolFromSmiles(smiles, sanitize=False)
        if raw is not None:
            _METALS = frozenset((*range(21, 31), *range(39, 49), *range(57, 81), 3, 11, 12, 13, 19, 20, 30, 50))
            if any(a.GetAtomicNum() in _METALS for a in raw.GetAtoms()):
                try:
                    Chem.SanitizeMol(raw, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
                    raw.UpdatePropertyCache(strict=False)
                    mol = raw
                except Exception:
                    mol = None
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles!r}")
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), sum(a.GetAtomicNum() for a in m.GetAtoms())))
        try:
            mol.UpdatePropertyCache(strict=False)
        except Exception:
            pass
    return mol


def _embed_and_optimize(smiles: str, n_confs: int):
    """Build 3D conformer ensemble with RDKit ETKDGv3 + MMFF94s (or UFF fallback)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = _parse_mol_for_3d(smiles)
    mh = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = CONFORMER_SEED
    params.enforceChirality = True
    params.pruneRmsThresh = 0.30
    params.numThreads = 4 if mh.GetNumAtoms() > 80 else 1
    try:
        cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=int(n_confs), params=params))
    except RuntimeError:
        cids = []
    if not cids:
        params.useRandomCoords = True
        try:
            cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=int(n_confs), params=params))
        except RuntimeError:
            cids = []
    if not cids:
        return mh, [], 0.0, None

    max_its = 200 if mh.GetNumAtoms() > 80 else 400
    mmff = AllChem.MMFFHasAllMoleculeParams(mh)
    props = AllChem.MMFFGetMoleculeProperties(mh, mmffVariant="MMFF94s") if mmff else None
    energies = []
    for cid in cids:
        ff = (AllChem.MMFFGetMoleculeForceField(mh, props, confId=cid) if props is not None
              else AllChem.UFFGetMoleculeForceField(mh, confId=cid))
        if ff is not None:
            ff.Minimize(maxIts=max_its)
            e = float(ff.CalcEnergy())
        else:
            e = 0.0
        if math.isfinite(e):
            energies.append((e, cid))
    if not energies:
        return mh, [], 0.0, props
    energies.sort(key=lambda pair: pair[0])
    e_min = energies[0][0]
    kept = [(e - e_min, cid) for e, cid in energies if e - e_min <= 18.0][:30]
    return mh, kept, e_min, props


def _unambiguous_constraints(mh, groups: dict, swaps: list, matched: list, slack: float) -> list[tuple[int, int, float]]:
    """Build flat-bottom upper-bound (idx1, idx2, max_len) constraints on fixed (non-swap) atom groups."""
    swap_ppms = {p for p1, p2, *_ in swaps for p in (p1, p2)}
    parent_of = {}
    for atom in mh.GetAtoms():
        if atom.GetAtomicNum() == 1 and atom.GetNeighbors():
            parent_of[atom.GetIdx()] = atom.GetNeighbors()[0].GetIdx()

    out = []
    for pa, pb, r_exp in matched:
        if pa in swap_ppms or pb in swap_ppms:
            continue
        ha, hb = groups[pa], groups[pb]
        if len(ha) == 1 and len(hb) == 1:
            if ha[0] != hb[0]:
                out.append((ha[0], hb[0], float(r_exp + slack)))
            continue
        # Multi-H group on a single heavy atom (CH3 / NH2 / collapsed CH2): constrain heavy parent with +1.05 A allowance
        pa_set = {parent_of.get(i, i) for i in ha}
        pb_set = {parent_of.get(i, i) for i in hb}
        if len(pa_set) == 1 and len(pb_set) == 1:
            ca, cb = next(iter(pa_set)), next(iter(pb_set))
            if ca == cb:
                continue
            ia = ha[0] if len(ha) == 1 else ca
            ib = hb[0] if len(hb) == 1 else cb
            pad = (0.0 if len(ha) == 1 else 1.05) + (0.0 if len(hb) == 1 else 1.05)
            out.append((ia, ib, float(r_exp + slack + pad)))
    return out


def _refine_conformer_with_restraints(mh, cid: int, props, e_min: float, constraints: list[tuple[int, int, float]]):
    """Restrained MMFF94s/UFF minimization with flat-bottom upper bounds; returns (work_mol, coords, strain_kcal) or None."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    if not constraints:
        return None
    work = Chem.Mol(mh, False)
    work.AddConformer(Chem.Conformer(mh.GetConformer(cid)), assignId=True)
    use_mmff = props is not None
    wprops = AllChem.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94s") if use_mmff else None

    def _make_ff():
        if wprops is not None:
            return AllChem.MMFFGetMoleculeForceField(work, wprops, confId=0), True
        return AllChem.UFFGetMoleculeForceField(work, confId=0), False

    ff, is_mmff = _make_ff()
    if ff is None:
        return None
    for i, j, bound in constraints:
        if is_mmff:
            ff.MMFFAddDistanceConstraint(int(i), int(j), False, 0.0, float(bound), 12.0)
        else:
            ff.UFFAddDistanceConstraint(int(i), int(j), False, 0.0, float(bound), 12.0)
    ff.Minimize(maxIts=250)

    # Light relaxation so bond-length kinks don't inflate unconstrained strain energy
    ff_relax, is_mmff = _make_ff()
    if ff_relax is not None:
        for i, j, bound in constraints:
            if is_mmff:
                ff_relax.MMFFAddDistanceConstraint(int(i), int(j), False, 0.0, float(bound + 0.15), 1.5)
            else:
                ff_relax.UFFAddDistanceConstraint(int(i), int(j), False, 0.0, float(bound + 0.15), 1.5)
        ff_relax.Minimize(maxIts=40)

    ff_plain, _ = _make_ff()
    e_plain = float(ff_plain.CalcEnergy()) if ff_plain is not None else e_min
    if not math.isfinite(e_plain):
        return None
    strain = round(max(0.0, e_plain - e_min), 2)
    coords = np.asarray(work.GetConformer(0).GetPositions(), dtype=float)
    return work, coords, strain


def _describe_diastereotopic(mol_3d, conf_id: int, coords: np.ndarray, atoms_a: list[int], atoms_b: list[int]) -> tuple[str, str]:
    """Compute IUPAC pro-R/pro-S (via 3D isotopic CIP) and spatial/vicinal landmarks for a diastereotopic pair."""
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms

    desc_a, desc_b = [], []
    conf = mol_3d.GetConformer(conf_id)

    # 1. Prochiral CH2 (two single H atoms on one heavy carbon)
    if len(atoms_a) == 1 and len(atoms_b) == 1:
        ha, hb = atoms_a[0], atoms_b[0]
        nbrs_a = mol_3d.GetAtomWithIdx(ha).GetNeighbors()
        nbrs_b = mol_3d.GetAtomWithIdx(hb).GetNeighbors()
        if nbrs_a and nbrs_b and nbrs_a[0].GetIdx() == nbrs_b[0].GetIdx():
            c_idx = nbrs_a[0].GetIdx()
            try:
                m_iso = Chem.Mol(mol_3d)
                m_iso.GetAtomWithIdx(ha).SetIsotope(2)
                Chem.AssignStereochemistryFrom3D(m_iso, confId=conf_id, replaceExistingTags=True)
                Chem.AssignStereochemistry(m_iso, cleanIt=False, force=False)
                cip = m_iso.GetAtomWithIdx(c_idx).GetPropsAsDict().get("_CIPCode")
                if cip == "R":
                    desc_a.append("pro-R")
                    desc_b.append("pro-S")
                elif cip == "S":
                    desc_a.append("pro-S")
                    desc_b.append("pro-R")
            except Exception:
                pass
            # Vicinal CH dihedral landmark (cis vs trans to adjacent methine H)
            for nb in mol_3d.GetAtomWithIdx(c_idx).GetNeighbors():
                if nb.GetAtomicNum() == 1:
                    continue
                nb_hs = [n.GetIdx() for n in nb.GetNeighbors() if n.GetAtomicNum() == 1]
                if len(nb_hs) == 1:
                    h_nb = nb_hs[0]
                    da = abs(float(rdMolTransforms.GetDihedralDeg(conf, ha, c_idx, nb.GetIdx(), h_nb)))
                    db = abs(float(rdMolTransforms.GetDihedralDeg(conf, hb, c_idx, nb.GetIdx(), h_nb)))
                    if abs(da - db) >= 40.0:
                        if da < db:
                            desc_a.append(f"cis to H@C{nb.GetIdx()} (dih {da:.0f} deg)")
                            desc_b.append(f"trans to H@C{nb.GetIdx()} (dih {db:.0f} deg)")
                        else:
                            desc_a.append(f"trans to H@C{nb.GetIdx()} (dih {da:.0f} deg)")
                            desc_b.append(f"cis to H@C{nb.GetIdx()} (dih {db:.0f} deg)")
                        break
            # Nearest discriminating heteroatom (O, N, S, F) within 2-4 bonds
            best_het = None
            for atom in mol_3d.GetAtoms():
                if atom.GetAtomicNum() in (7, 8, 9, 16) and atom.GetIdx() != c_idx:
                    path = Chem.GetShortestPath(mol_3d, c_idx, atom.GetIdx())
                    if 2 <= len(path) - 1 <= 4:
                        pa = float(np.linalg.norm(coords[ha] - coords[atom.GetIdx()]))
                        pb = float(np.linalg.norm(coords[hb] - coords[atom.GetIdx()]))
                        diff = abs(pa - pb)
                        if diff >= 0.35 and (best_het is None or diff > best_het[0]):
                            best_het = (diff, f"{atom.GetSymbol()}{atom.GetIdx()}", pa, pb)
            if best_het is not None:
                _, hlbl, pa, pb = best_het
                if pa < pb:
                    desc_a.append(f"syn to {hlbl} ({pa:.2f} vs {pb:.2f} A)")
                    desc_b.append(f"anti to {hlbl} ({pb:.2f} vs {pa:.2f} A)")
                else:
                    desc_a.append(f"anti to {hlbl} ({pa:.2f} vs {pb:.2f} A)")
                    desc_b.append(f"syn to {hlbl} ({pb:.2f} vs {pa:.2f} A)")
            return (", ".join(desc_a) or "H-a", ", ".join(desc_b) or "H-b")

    # 2. Prochiral gem-dimethyl / pair of heavy groups sharing a common quaternary center
    parents_a = {mol_3d.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() for i in atoms_a if mol_3d.GetAtomWithIdx(i).GetNeighbors()}
    parents_b = {mol_3d.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() for i in atoms_b if mol_3d.GetAtomWithIdx(i).GetNeighbors()}
    if len(parents_a) == 1 and len(parents_b) == 1:
        ca, cb = next(iter(parents_a)), next(iter(parents_b))
        if ca != cb:
            na = {n.GetIdx() for n in mol_3d.GetAtomWithIdx(ca).GetNeighbors() if n.GetAtomicNum() != 1}
            nb = {n.GetIdx() for n in mol_3d.GetAtomWithIdx(cb).GetNeighbors() if n.GetAtomicNum() != 1}
            shared = na & nb
            if len(shared) == 1:
                cq = next(iter(shared))
                try:
                    m_iso = Chem.Mol(mol_3d)
                    m_iso.GetAtomWithIdx(ca).SetIsotope(13)
                    Chem.AssignStereochemistryFrom3D(m_iso, confId=conf_id, replaceExistingTags=True)
                    Chem.AssignStereochemistry(m_iso, cleanIt=False, force=False)
                    cip = m_iso.GetAtomWithIdx(cq).GetPropsAsDict().get("_CIPCode")
                    if cip == "R":
                        desc_a.append("pro-R")
                        desc_b.append("pro-S")
                    elif cip == "S":
                        desc_a.append("pro-S")
                        desc_b.append("pro-R")
                except Exception:
                    pass
                best_het = None
                for atom in mol_3d.GetAtoms():
                    if atom.GetAtomicNum() in (7, 8, 9, 16) and atom.GetIdx() not in (ca, cb, cq):
                        path = Chem.GetShortestPath(mol_3d, cq, atom.GetIdx())
                        if 1 <= len(path) - 1 <= 4:
                            pa = float(np.linalg.norm(coords[ca] - coords[atom.GetIdx()]))
                            pb = float(np.linalg.norm(coords[cb] - coords[atom.GetIdx()]))
                            diff = abs(pa - pb)
                            if diff >= 0.35 and (best_het is None or diff > best_het[0]):
                                best_het = (diff, f"{atom.GetSymbol()}{atom.GetIdx()}", pa, pb)
                if best_het is not None:
                    _, hlbl, pa, pb = best_het
                    if pa < pb:
                        desc_a.append(f"syn to {hlbl} ({pa:.2f} vs {pb:.2f} A)")
                        desc_b.append(f"anti to {hlbl} ({pb:.2f} vs {pa:.2f} A)")
                    else:
                        desc_a.append(f"anti to {hlbl} ({pa:.2f} vs {pb:.2f} A)")
                        desc_b.append(f"syn to {hlbl} ({pb:.2f} vs {pa:.2f} A)")
                return (", ".join(desc_a) or f"C{ca}", ", ".join(desc_b) or f"C{cb}")

    return ("group-a", "group-b")


def _eff_distance(coords: np.ndarray, idx_a: list[int], idx_b: list[int]) -> float:
    """Exact r^-6 summed effective distance: (sum_{i in A, j in B} r_ij^-6)^(-1/6)."""
    pa = coords[idx_a]   # (na, 3)
    pb = coords[idx_b]   # (nb, 3)
    diff = pa[:, None, :] - pb[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    d2 = np.maximum(d2, 1e-6)
    inv6 = float(np.sum(d2 ** -3.0))
    return inv6 ** (-1.0 / 6.0) if inv6 > 0 else 99.0


def _resolve_atom_groups(mh, assignments: dict):
    """Map {shift_ppm: heavy_idx_or_list} into fixed H-index groups and diastereotopic 2-state swap pairs.

    - Two shifts mapping to the same CH2 heavy atom -> swap pair between its two attached H atoms.
    - Two shifts mapping to the same 2-element list of heavy atoms [c1, c2] -> swap pair between Hs(c1) and Hs(c2).
    """
    n_heavy = sum(1 for a in mh.GetAtoms() if a.GetAtomicNum() != 1)
    hs_of = {}
    for atom in mh.GetAtoms():
        if atom.GetAtomicNum() == 1:
            parent = atom.GetNeighbors()[0].GetIdx()
            hs_of.setdefault(parent, []).append(atom.GetIdx())

    # Normalize keys to float
    norm = {}
    for k, v in assignments.items():
        ppm = float(k)
        if isinstance(v, (int, np.integer)):
            norm[ppm] = [int(v)]
        elif isinstance(v, (list, tuple)):
            norm[ppm] = [int(x) for x in v]
        else:
            raise ValueError(f"Assignment target for {k} must be a heavy-atom index or list of indices.")

    by_target = {}
    for ppm, target in norm.items():
        by_target.setdefault(tuple(sorted(target)), []).append(ppm)

    groups = {}      # ppm -> list[int] of H indices (initial state)
    swaps = []       # list of (ppm1, ppm2, h_set_1, h_set_2, label)
    for target, ppms in by_target.items():
        ppms = sorted(ppms, reverse=True)
        if len(ppms) == 2 and len(target) == 1:
            c = target[0]
            hs = hs_of.get(c, [])
            if len(hs) == 2:
                groups[ppms[0]] = [hs[0]]
                groups[ppms[1]] = [hs[1]]
                swaps.append((ppms[0], ppms[1], [hs[0]], [hs[1]], f"CH2 C{c}"))
                continue
        if len(ppms) == 2 and len(target) == 2:
            h0, h1 = hs_of.get(target[0], []), hs_of.get(target[1], [])
            if h0 and h1:
                groups[ppms[0]] = h0
                groups[ppms[1]] = h1
                swaps.append((ppms[0], ppms[1], h0, h1, f"C{target[0]}/C{target[1]}"))
                continue
        # Fixed group: union of attached H's (or explicit H index if >= n_heavy)
        all_h = []
        for idx in target:
            if idx >= n_heavy:
                all_h.append(idx)
            else:
                all_h.extend(hs_of.get(idx, []))
        for ppm in ppms:
            if all_h:
                groups[ppm] = list(all_h)
    return groups, swaps


def _score_conformer(coords: np.ndarray, groups: dict, swaps: list, matched_restraints: list, slack: float):
    """Optimize diastereotopic swap states on one conformer and return violation metrics."""
    cur = dict(groups)

    def eval_state(state):
        viols = []
        for pa, pb, r_exp in matched_restraints:
            d = _eff_distance(coords, state[pa], state[pb])
            v = max(0.0, d - (r_exp + slack))
            viols.append((v, d, pa, pb, r_exp))
        sq = sum(v * v for v, *_ in viols)
        return sq, viols

    if swaps:
        if len(swaps) <= 8:
            best_sq = float("inf")
            best_bits = (0,) * len(swaps)
            for bits in itertools.product((0, 1), repeat=len(swaps)):
                st = dict(cur)
                for bit, (p1, p2, h1, h2, _) in zip(bits, swaps):
                    st[p1], st[p2] = (h2, h1) if bit else (h1, h2)
                sq, _ = eval_state(st)
                if sq < best_sq:
                    best_sq, best_bits = sq, bits
            for bit, (p1, p2, h1, h2, _) in zip(best_bits, swaps):
                cur[p1], cur[p2] = (h2, h1) if bit else (h1, h2)
        else:
            # Coordinate descent (2 passes) for >8 diastereotopic pairs
            for _ in range(2):
                changed = False
                for p1, p2, h1, h2, _ in swaps:
                    st0 = dict(cur)
                    sq0, _ = eval_state(st0)
                    st1 = dict(cur)
                    st1[p1], st1[p2] = cur[p2], cur[p1]
                    sq1, _ = eval_state(st1)
                    if sq1 + 1e-9 < sq0:
                        cur = st1
                        changed = True
                if not changed:
                    break

    sq, viols = eval_state(cur)
    n = len(viols) or 1
    mean_v = sum(v for v, *_ in viols) / n
    rmse_v = math.sqrt(sq / n)
    max_v = max((v for v, *_ in viols), default=0.0)
    over_05 = sum(1 for v, *_ in viols if v > 0.5)
    return {"mean_violation": round(mean_v, 3), "rmse_violation": round(rmse_v, 3),
            "max_violation": round(max_v, 3), "violations_over_0_5A": over_05,
            "state": cur, "details": viols}


def _karplus_3j(phi_deg: float) -> float:
    """Altona/Haasnoot-style generic 3J_HH Karplus curve (Hz) from H-C-C-H dihedral in degrees."""
    rad = math.radians(phi_deg)
    c = math.cos(rad)
    return 7.76 * c * c - 1.10 * c + 1.40


def _j_penalty(mh, cid: int, state: dict, j_restraints: list[dict] | None) -> float:
    """Mean Karplus violation (in Angstrom-equivalent units, 1 Hz ~ 0.08 A) for optional j_restraints."""
    if not j_restraints:
        return 0.0
    from rdkit.Chem import rdMolTransforms
    conf = mh.GetConformer(cid)
    errs = []
    for jr in j_restraints:
        try:
            pa, pb, j_exp = float(jr["a"]), float(jr["b"]), float(jr["j_hz"])
            tol = float(jr.get("tol_hz", 2.0))
        except (KeyError, TypeError, ValueError):
            continue
        ma = min((p for p in state if abs(p - pa) <= MATCH_SHIFT_PPM), key=lambda p: abs(p - pa), default=None)
        mb = min((p for p in state if abs(p - pb) <= MATCH_SHIFT_PPM), key=lambda p: abs(p - pb), default=None)
        if ma is None or mb is None or ma == mb:
            continue
        ha_list, hb_list = state[ma], state[mb]
        best_j_err = None
        for ha in ha_list:
            ca = mh.GetAtomWithIdx(ha).GetNeighbors()[0].GetIdx()
            for hb in hb_list:
                cb = mh.GetAtomWithIdx(hb).GetNeighbors()[0].GetIdx()
                if ca == cb or mh.GetBondBetweenAtoms(ca, cb) is None:
                    continue
                phi = abs(float(rdMolTransforms.GetDihedralDeg(conf, ha, ca, cb, hb)))
                j_calc = _karplus_3j(phi)
                err = max(0.0, abs(j_calc - j_exp) - tol)
                if best_j_err is None or err < best_j_err:
                    best_j_err = err
        if best_j_err is not None:
            errs.append(best_j_err)
    return (sum(errs) / len(errs)) * 0.08 if errs else 0.0


def score_roesy(structures, assignments: dict, restraints=None, label: str | None = None,
                conformers: int = DEFAULT_CONFORMERS, slack: float = DEFAULT_SLACK_A,
                j_restraints: list[dict] | None = None) -> dict:
    """Score candidate 3D stereoisomers/conformers against ROESY/NOESY distance bounds and resolve diastereotopic protons.

    ``structures``: one SMILES, a list of SMILES, or ``{name: smiles}``.
    ``assignments``: ``{shift_ppm: heavy_atom_idx_or_list}`` (two shifts on one CH2 carbon or on one ``[c1, c2]``
    geminal/prochiral pair are automatically optimized as a diastereotopic swap pair).
    ``restraints``: list of ``(ppm_a, ppm_b, r_eff)`` or ``roesy_distances(...)['restraints']``; if None, computed
    from ``roesy_distances(label)``.
    """
    from . import analysis_helper as ah

    if isinstance(structures, str):
        named = {"structure": structures}
    elif isinstance(structures, dict):
        named = {str(k): str(v) for k, v in structures.items()}
    else:
        named = {f"isomer_{i + 1}": str(s) for i, s in enumerate(structures)}

    if restraints is None:
        restraints = roesy_distances(label=label)["restraints"]

    # Normalize restraints into (ppm_a, ppm_b, r_eff)
    raw_rest = []
    for r in restraints:
        if isinstance(r, dict):
            raw_rest.append((float(r["f2"]), float(r["f1"]), float(r.get("r_eff") or r.get("r_upper"))))
        else:
            raw_rest.append((float(r[0]), float(r[1]), float(r[2])))

    rankings = []
    best_overall = None

    for name, smi in named.items():
        mh, confs, e_min, props = _embed_and_optimize(smi, conformers)
        if not confs:
            rankings.append(ah.Row(name=name, smiles=smi, error="3D embedding failed"))
            continue
        groups, swaps = _resolve_atom_groups(mh, assignments)
        assigned_ppms = list(groups.keys())

        # Match restraints to assigned shifts within MATCH_SHIFT_PPM
        matched = []
        for a, b, r_exp in raw_rest:
            ma = min((p for p in assigned_ppms if abs(p - a) <= MATCH_SHIFT_PPM), key=lambda p: abs(p - a), default=None)
            mb = min((p for p in assigned_ppms if abs(p - b) <= MATCH_SHIFT_PPM), key=lambda p: abs(p - b), default=None)
            if ma is not None and mb is not None and ma != mb:
                matched.append((ma, mb, r_exp))

        if not matched:
            rankings.append(ah.Row(name=name, smiles=smi, matched=0, error="no restraints matched assigned shifts"))
            continue

        def _rank_key(res_dict):
            st_e = float(res_dict.get("strain_kcal", 0.0))
            jp = _j_penalty(res_dict["mol_3d"], res_dict["conf_id"], res_dict["state"], j_restraints)
            return (float(res_dict["rmse_violation"]) + jp + 0.015 * max(0.0, st_e - 4.0),
                    float(res_dict["max_violation"]), st_e)

        # Stage 1: score unrestrained conformers
        best_unrest = None
        best_conf = None
        for rel_e, cid in confs:
            coords = np.asarray(mh.GetConformer(cid).GetPositions(), dtype=float)
            res = _score_conformer(coords, groups, swaps, matched, float(slack))
            res["rel_energy_kcal"] = round(rel_e, 2)
            res["strain_kcal"] = round(rel_e, 2)
            res["conf_id"] = int(cid)
            res["mol_3d"] = mh
            res["coords"] = coords
            if best_unrest is None or (res["rmse_violation"], res["max_violation"], rel_e) < (
                best_unrest["rmse_violation"], best_unrest["max_violation"], best_unrest["rel_energy_kcal"]
            ):
                best_unrest = res
            if best_conf is None or _rank_key(res) < _rank_key(best_conf):
                best_conf = res

        # Stage 2: restraint-guided MMFF94s/UFF refinement on the top K lowest-energy conformers
        constraints = _unambiguous_constraints(mh, groups, swaps, matched, float(slack))
        if constraints:
            for rel_e, cid in confs[:min(8, len(confs))]:
                refined = _refine_conformer_with_restraints(mh, cid, props, e_min, constraints)
                if refined is None:
                    continue
                work_mol, coords_r, strain_r = refined
                res_r = _score_conformer(coords_r, groups, swaps, matched, float(slack))
                res_r["rel_energy_kcal"] = round(rel_e, 2)
                res_r["strain_kcal"] = strain_r
                res_r["conf_id"] = 0
                res_r["mol_3d"] = work_mol
                res_r["coords"] = coords_r
                if _rank_key(res_r) < _rank_key(best_conf):
                    best_conf = res_r

        from rdkit import Chem
        resolved_mol = Chem.Mol(best_conf["mol_3d"])
        Chem.AssignStereochemistryFrom3D(resolved_mol, confId=best_conf["conf_id"], replaceExistingTags=False)
        resolved_smi = Chem.MolToSmiles(Chem.RemoveHs(resolved_mol))

        row = ah.Row(
            name=name, matched=len(matched), conformers=len(confs),
            mean_violation=best_conf["mean_violation"],
            rmse_violation=best_conf["rmse_violation"],
            unrestrained_rmse=best_unrest["rmse_violation"],
            strain_kcal=best_conf["strain_kcal"],
            max_violation=best_conf["max_violation"],
            violations_over_0_5A=best_conf["violations_over_0_5A"],
            rel_energy_kcal=best_conf["rel_energy_kcal"],
            resolved_smiles=resolved_smi,
            smiles=smi,
        )
        rankings.append(row)

        if best_overall is None or _rank_key(best_conf) < _rank_key(best_overall["score"]):
            best_overall = {"name": name, "smiles": smi, "score": best_conf, "swaps": swaps, "matched": matched}

    rankings.sort(key=lambda r: (
        float(r.get("rmse_violation", 99.0)) + 0.015 * max(0.0, float(r.get("strain_kcal", 0.0)) - 4.0),
        float(r.get("max_violation", 99.0)),
    ))

    diastereotopic = []
    worst = []
    if best_overall is not None:
        st = best_overall["score"]["state"]
        coords = best_overall["score"]["coords"]
        mol_3d = best_overall["score"]["mol_3d"]
        conf_id = best_overall["score"]["conf_id"]
        rmse_best = float(best_overall["score"]["rmse_violation"])
        n_matched = len(best_overall["matched"]) or 1
        for p1, p2, h1, h2, lbl in best_overall["swaps"]:
            # Compute flip_cost_A: how much RMSE worsens when only (p1, p2) is swapped
            flipped = dict(st)
            flipped[p1], flipped[p2] = st[p2], st[p1]
            sq_flip = 0.0
            for pa, pb, r_exp in best_overall["matched"]:
                d = _eff_distance(coords, flipped[pa], flipped[pb])
                v = max(0.0, d - (r_exp + float(slack)))
                sq_flip += v * v
            rmse_flip = math.sqrt(sq_flip / n_matched)
            flip_cost = round(max(0.0, rmse_flip - rmse_best), 3)
            label_a, label_b = _describe_diastereotopic(mol_3d, conf_id, coords, st[p1], st[p2])

            # Find the restraint that best discriminates p1 vs p2
            disc = []
            for pa, pb, r_exp in best_overall["matched"]:
                if pa in (p1, p2) or pb in (p1, p2):
                    other = pb if pa in (p1, p2) else pa
                    if other in (p1, p2):
                        continue
                    d1 = _eff_distance(coords, st[p1], st[other])
                    d2 = _eff_distance(coords, st[p2], st[other])
                    disc.append((abs(d1 - d2), other, round(d1, 2), round(d2, 2), r_exp))
            disc.sort(key=lambda t: -t[0])
            note = (f"vs {disc[0][1]:.3f}: {p1:.3f}->{disc[0][2]} A, {p2:.3f}->{disc[0][3]} A (exp {disc[0][4]} A)"
                    if disc else "no discriminating ROE")
            diastereotopic.append(ah.Row(
                group=lbl, shift_a=round(p1, 3), label_a=label_a,
                shift_b=round(p2, 3), label_b=label_b,
                flip_cost_A=flip_cost, settled=bool(flip_cost >= 0.04),
                decisive=note, atoms_a=st[p1], atoms_b=st[p2],
            ))
        if rankings and "error" not in rankings[0]:
            n_settled = sum(1 for d in diastereotopic if d["settled"])
            rankings[0]["settled_diastereotopic"] = f"{n_settled}/{len(diastereotopic)}"
        for v, d, pa, pb, r_exp in sorted(best_overall["score"]["details"], key=lambda t: -t[0])[:10]:
            if v > 0:
                worst.append(ah.Row(shift_a=round(pa, 3), shift_b=round(pb, 3),
                                    r_exp=round(r_exp, 2), r_calc=round(d, 2), violation=round(v, 2)))

    return ah.Row(
        best=best_overall["name"] if best_overall else None,
        rankings=ah.Rows(rankings),
        diastereotopic=ah.Rows(diastereotopic),
        worst_violations=ah.Rows(worst),
    )


def roesy_brief_lines(folder, most: int = 25) -> list[str]:
    """Compact Turn-1 summary lines of a workspace's ROESY/NOESY calibration and top restraints; [] when none."""
    from pathlib import Path
    from . import analysis_helper as ah

    prev_folder = ah.FOLDER
    try:
        ah.FOLDER = Path(folder)
        ah._json.cache_clear()
        ah._MAPS.clear()
        rd = roesy_distances(snr=8.0)
    except Exception:
        return []
    finally:
        ah.FOLDER = prev_folder
        ah._json.cache_clear()
        ah._MAPS.clear()

    mix = f", mixing {rd['mixing_time_s'] * 1000:g} ms" if rd.get("mixing_time_s") else ""
    refs = ", ".join(f"{r['f2']:.2f}/{r['f1']:.2f} ({r['r_back']:.2f} A)" for r in (rd.get("references") or [])[:4])
    lines = [f"{rd['spectrum']} {rd['kind']}{mix}: calibrated on {len(rd.get('references') or [])} geminal CH2 reference(s) [{refs}]; "
             f"{len(rd.get('restraints') or [])} ROE/NOE restraints above 8x noise."]
    # Prioritize inter-multiplet / long-range restraints (>0.3 ppm apart) first, then shortest overall
    restraints = list(rd.get("restraints") or [])
    long_range = [r for r in restraints if abs(r["f2"] - r["f1"]) >= 0.30]
    chosen = long_range[:most] if len(long_range) >= most else restraints[:most]
    for r in chosen:
        sa = f" {r['signal_a']}" if r.get("signal_a") else ""
        sb = f" {r['signal_b']}" if r.get("signal_b") else ""
        lines.append(f"  {r['f2']:.3f}{sa} <-> {r['f1']:.3f}{sb}: {r['r_eff']:.2f} A (upper {r['r_upper']:.2f} A, {r['snr']:.0f}x)")
    ex = [e for e in (rd.get("exchange") or []) if e["snr"] >= 15][:6]
    if ex:
        lines.append("  Same-sign exchange/TOCSY peaks: " + ", ".join(f"{e['f2']:.2f}<->{e['f1']:.2f} ({e['snr']:.0f}x)" for e in ex))
    return lines

