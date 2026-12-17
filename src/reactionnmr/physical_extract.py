"""Deterministic physical pre-extraction of 1D/2D NMR observables and reaction-pool leads.

Runs locally inside workspace.build ($0.00 API cost, ~1-3 s) so the Analysis starts with:
1. Tube-calibrated pseudo-Voigt + asymmetry line-shape kernel from the cleanest isolated singlet.
2. Simultaneous separation of rolling baseline, broad exchangeable humps (NH/NH2/OH/AcOH, >14 Hz),
   and hump-free sharp 1H integrals (<label>.sharp.npy).
3. Second-order spin-system detection (roofed AB quartets, diastereotopic ABX3/CH2 chiral indicators,
   AA'XX' para-aryl pairs, trans-CH=CH pairs) and stoichiometric integral-ratio / cross-tube clusters.
4. Pre-indexed 2-step mechanistic reaction pool (pool_index.json) and topologically matched,
   batch-predicted leads + 91k patent HSQC lookup hits (pool_leads.json).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

MOST_POOL_PREDICT = 16


def _fit_reference_kernel(x: np.ndarray, y: np.ndarray, mhz: float, items: list[dict], sigma: float) -> dict | None:
    """Fit a pseudo-Voigt + dispersion-asymmetry profile to the cleanest isolated singlet."""
    from scipy.optimize import least_squares

    candidates = [
        it for it in items
        if (it.get("multiplicity") == "s" or it.get("lines") == 1 or (isinstance(it.get("lines"), list) and len(it["lines"]) == 1))
        and (it.get("snr") or 0) >= 25
        and not it.get("flank_of")
        and -0.1 <= float(it.get("ppm") or 0) <= 10.5
    ]
    if not candidates:
        return None
    # Prefer a strong, clean singlet (e.g. residual solvent or internal standard)
    candidates.sort(key=lambda it: float(it.get("snr") or 0), reverse=True)
    ref = candidates[0]
    center = float(ref["ppm"])
    span = 15.0 / max(mhz, 100.0)
    mask = (x >= center - span) & (x <= center + span)
    if mask.sum() < 15:
        return None
    u = (x[mask] - center) * mhz
    v = y[mask].astype(float)
    amp = float(np.max(v) - np.min(v))
    if amp <= 0:
        return None
    v_norm = v / amp
    ln2 = math.log(2.0)

    def model(p):
        a, v0, g, eta, alpha, b0, b1 = p
        d = (u - v0) / g
        d2 = d * d
        lor = 1.0 / (1.0 + d2)
        gau = np.exp(-ln2 * d2)
        disp = d * lor
        return a * (eta * lor + (1.0 - eta) * gau + alpha * disp) + b0 + b1 * u

    p0 = [1.0, 0.0, 0.8, 0.7, 0.0, float(np.median(v_norm)), 0.0]
    lb = [0.1, -3.0, 0.1, 0.0, -0.4, -0.5, -0.05]
    ub = [2.0, 3.0, 6.0, 1.0, 0.4, 0.5, 0.05]
    try:
        res = least_squares(lambda p: model(p) - v_norm, p0, bounds=(lb, ub), max_nfev=150)
    except Exception:
        return None
    a, v0, g, eta, alpha, _, _ = res.x
    return {
        "reference_id": ref["id"],
        "reference_ppm": round(center + float(v0) / mhz, 4),
        "fwhm_hz": round(float(2.0 * g), 2),
        "lorentz_fraction": round(float(eta), 3),
        "asymmetry": round(float(alpha), 3),
        "fit_rms_snr": round(float(np.sqrt(np.mean((res.fun * amp) ** 2)) / max(sigma, 1e-12)), 1),
    }


def _morph_decompose(x: np.ndarray, y: np.ndarray, mhz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast 2-scale decomposition into (baseline_roll, broad_envelope, y_sharp) in <0.15 s."""
    from scipy.ndimage import gaussian_filter1d, grey_opening

    n = len(x)
    step = abs(float(np.median(np.diff(x)))) if n > 1 else 1e-4
    # Downsample to ~4000 points for fast morphological opening, then interpolate back
    stride = max(1, n // 4000)
    xd = x[::stride]
    yd = y[::stride].astype(float)
    dstep = step * stride

    # 1. Ultra-broad baseline roll (>1.2 ppm)
    w_roll = max(5, int(round(1.2 / max(dstep, 1e-9))))
    roll_d = gaussian_filter1d(grey_opening(yd, size=w_roll), sigma=max(2.0, w_roll * 0.25))
    baseline_roll = np.interp(x, xd, roll_d)
    y_leveled = y - baseline_roll

    # 2. Broad exchangeable humps (>14 Hz, separating broad NH/OH/NH2 from sharp C-H multiplets)
    w_broad_ppm = 14.0 / max(mhz, 100.0)
    w_broad = max(3, int(round(w_broad_ppm / max(dstep, 1e-9))))
    yd_pos = np.maximum(y_leveled[::stride], 0.0)
    broad_d = gaussian_filter1d(grey_opening(yd_pos, size=w_broad), sigma=max(1.5, w_broad * 0.35))
    broad_envelope = np.interp(x, xd, broad_d)
    y_sharp = y_leveled - broad_envelope
    return baseline_roll, broad_envelope, y_sharp


def _detect_spin_systems(items: list[dict], sharp_map: dict[str, dict], mhz: float) -> dict:
    """Detect second-order AB quartets, diastereotopic CH2/ABX3 chiral indicators, AA'XX' pairs, and trans-vinyl pairs."""
    ab_quartets, diastereotopic, para_aryl, trans_vinyl = [], [], [], []
    unowned = [it for it in items if it.get("needs_owner", True) and not it.get("flank_of")]

    def _sh(it):
        return (sharp_map.get(it["id"]) or {}).get("sharp_hydrogens") or it.get("hydrogens")

    def _js(it):
        return [float(j) for j in (it.get("couplings_hz") or []) if isinstance(j, (int, float))]

    # 1. Paired doublets (AB quartets, AA'XX' para-aryl, trans-CH=CH)
    doublets = [it for it in unowned if str(it.get("multiplicity") or "") in ("d", "dd") and _js(it)]
    used_para, used_vinyl = set(), set()
    for i, a in enumerate(doublets):
        ja = max(_js(a))
        ha = _sh(a)
        for b in doublets[i + 1:]:
            jb = max(_js(b))
            if abs(ja - jb) > 0.6:
                continue
            hb = _sh(b)
            ratio_ok = (ha is None or hb is None or (ha > 0 and hb > 0 and 0.80 <= ha / hb <= 1.25))
            if not ratio_ok:
                continue
            j_avg = round(0.5 * (ja + jb), 2)
            dv_hz = abs(float(a["ppm"]) - float(b["ppm"])) * mhz
            # Roofed AB quartet (strong coupling dv/J <= 5)
            if 6.0 <= j_avg <= 18.0 and 0.3 * j_avg < dv_hz <= 5.0 * j_avg:
                delta_true = math.sqrt(max(dv_hz * dv_hz - j_avg * j_avg, 0.0))
                mid = 0.5 * (float(a["ppm"]) + float(b["ppm"]))
                ab_quartets.append({
                    "signals": [a["id"], b["id"]],
                    "ppm_a": round(mid + 0.5 * delta_true / mhz, 4),
                    "ppm_b": round(mid - 0.5 * delta_true / mhz, 4),
                    "j_hz": j_avg,
                    "sharp_hydrogens": round(float(ha or 0) + float(hb or 0), 3) if (ha and hb) else None,
                })
            # AA'XX' para-disubstituted aryl ring
            if (6.4 <= float(a["ppm"]) <= 8.5 and 6.4 <= float(b["ppm"]) <= 8.5
                    and 7.8 <= j_avg <= 9.3 and (a["id"], b["id"]) not in used_para):
                used_para.add((a["id"], b["id"]))
                para_aryl.append({
                    "signals": [a["id"], b["id"]],
                    "ppm": [round(float(a["ppm"]), 3), round(float(b["ppm"]), 3)],
                    "j_hz": j_avg,
                    "equivalents_per_2h": round(0.25 * (float(ha) + float(hb)), 3) if (ha and hb) else None,
                })
            # trans-CH=CH alkene
            if (5.0 <= float(a["ppm"]) <= 8.5 and 5.0 <= float(b["ppm"]) <= 8.5
                    and 14.5 <= j_avg <= 18.0 and (a["id"], b["id"]) not in used_vinyl):
                used_vinyl.add((a["id"], b["id"]))
                trans_vinyl.append({
                    "signals": [a["id"], b["id"]],
                    "ppm": [round(float(a["ppm"]), 3), round(float(b["ppm"]), 3)],
                    "j_hz": j_avg,
                    "equivalents_per_1h": round(0.5 * (float(ha) + float(hb)), 3) if (ha and hb) else None,
                })

    # 2. Diastereotopic CH2 / ABX3 chiral indicators
    ch2_cands = [
        it for it in unowned
        if (1.5 <= float(it["ppm"]) <= 4.8)
        and (
            (str(it.get("multiplicity") or "") in ("dq", "ddq", "dd", "ddd", "m")
             and any(8.5 <= j <= 15.5 for j in _js(it)))
        )
    ]
    for i, a in enumerate(ch2_cands):
        ha = _sh(a)
        for b in ch2_cands[i + 1:]:
            if abs(float(a["ppm"]) - float(b["ppm"])) > 0.65:
                continue
            hb = _sh(b)
            if ha and hb and not (0.75 <= ha / hb <= 1.33):
                continue
            diastereotopic.append({
                "signals": [a["id"], b["id"]],
                "ppm": [round(float(a["ppm"]), 3), round(float(b["ppm"]), 3)],
                "kind": "diastereotopic CH2 / ABX3",
                "chiral_indicator": True,
                "note": "Paired diastereotopic methylene signals indicate a chiral or prochiral tetrahedral center nearby.",
            })

    return {
        "ab_quartets": ab_quartets[:12],
        "diastereotopic_ch2": diastereotopic[:10],
        "para_aryl_pairs": para_aryl[:12],
        "trans_vinyl_pairs": trans_vinyl[:8],
    }


def _stoichiometric_clusters(items: list[dict], sharp_map: dict[str, dict]) -> list[dict]:
    """Group unowned signals whose hump-free per-proton areas stand in small integer ratios."""
    pts = []
    for it in items:
        if not it.get("needs_owner", True) or it.get("flank_of"):
            continue
        sh = (sharp_map.get(it["id"]) or {}).get("sharp_hydrogens")
        if sh is None or sh < 0.02:
            continue
        pts.append((it["id"], round(float(it["ppm"]), 3), float(sh)))
    if len(pts) < 2:
        return []
    # Anchor on the largest signals and group signals matching within 8% of n * anchor (n in 1,2,3,4,6)
    pts.sort(key=lambda t: -t[2])
    used, clusters = set(), []
    for sid, ppm, val in pts:
        if sid in used:
            continue
        for denom in (1, 2, 3, 4, 6):
            unit = val / denom
            if unit < 0.01:
                continue
            members = []
            for oid, oppm, oval in pts:
                if oid in used:
                    continue
                ratio = oval / unit
                nearest = round(ratio)
                if nearest in (1, 2, 3, 4, 6, 9) and abs(ratio - nearest) / nearest <= 0.08:
                    members.append({"id": oid, "ppm": oppm, "h_est": nearest, "sharp_h": round(oval, 3)})
            if len(members) >= 3:
                for m in members:
                    used.add(m["id"])
                clusters.append({"molar_equiv": round(unit, 3), "members": members[:10]})
                break
        if len(clusters) >= 6:
            break
    return clusters


def _extract_j1ch_satellites(x: np.ndarray, y_sharp: np.ndarray, mhz: float, items: list[dict], sigma: float) -> list[dict]:
    """Harvest 13C satellites (+/- 0.5 * 1J_CH, ~0.55% each) on high-SNR 1H signals to read hybridization directly in 1D."""
    out = []
    for it in items:
        if (it.get("snr") or 0) < 350 or it.get("flank_of"):
            continue
        if str(it.get("multiplicity") or "") not in ("s", "d"):
            continue
        center = float(it["ppm"])
        c_idx = int(np.searchsorted(x, center))
        lo_c, hi_c = max(0, c_idx - 3), min(len(x), c_idx + 4)
        parent_h = float(np.max(y_sharp[lo_c:hi_c])) if hi_c > lo_c else 0.0
        if parent_h < 350.0 * sigma:
            continue
        # Scan symmetric offsets 58..110 Hz (1J_CH = 116..220 Hz)
        min_d, max_d = 58.0 / mhz, 110.0 / mhz
        left_mask = (x >= center - max_d) & (x <= center - min_d)
        if not left_mask.any():
            continue
        l_indices = np.flatnonzero(left_mask)
        l_vals = y_sharp[l_indices]
        # Candidate local maxima on the upfield side
        best = None
        for k in range(1, len(l_vals) - 1):
            lv = float(l_vals[k])
            if lv < 5.0 * sigma or lv < l_vals[k - 1] or lv < l_vals[k + 1]:
                continue
            ratio_l = lv / parent_h
            if not (0.002 <= ratio_l <= 0.014):
                continue
            delta_ppm = center - float(x[l_indices[k]])
            r_ppm = center + delta_ppm
            r_idx = int(np.searchsorted(x, r_ppm))
            lo_r, hi_r = max(0, r_idx - 2), min(len(x), r_idx + 3)
            if hi_r <= lo_r:
                continue
            rv = float(np.max(y_sharp[lo_r:hi_r]))
            ratio_r = rv / parent_h
            if rv < 5.0 * sigma or not (0.002 <= ratio_r <= 0.014):
                continue
            if max(lv, rv) / max(min(lv, rv), 1e-12) > 1.6:
                continue
            err = abs(0.5 * (ratio_l + ratio_r) - 0.0055)
            j1 = round(2.0 * delta_ppm * mhz, 1)
            if best is None or err < best[0]:
                best = (err, j1, round(0.5 * (ratio_l + ratio_r) * 100.0, 2))
        if best is not None:
            _, j1, pct = best
            hybrid = (
                "sp3 alkyl C-H" if j1 < 134.0 else
                "sp3 O/N/halo-attached C-H" if j1 < 152.0 else
                "sp2 aryl/alkene C-H" if j1 < 174.0 else
                "aldehyde, strained-ring, alkyne, or heteroaromatic C-H"
            )
            out.append({"id": it["id"], "ppm": round(center, 3), "j1_ch_hz": j1, "satellite_pct": pct, "hybridization": hybrid})
    return out[:12]


def extract_proton_physics(folder: Path) -> dict:
    """Extract tube kernel, broad humps, hump-free sharp integrals, spin systems, and clusters into deconvolved_1h.json."""
    from . import analysis_helper

    folder = Path(folder)
    try:
        proton = analysis_helper._proton(folder)
    except ValueError:
        return {}
    label = proton["label"]
    x = proton["x"]
    raw_path = folder / f"{label}.npy"
    y_raw = np.load(raw_path) if raw_path.is_file() else proton["y"]
    mhz = float(proton["mhz"])
    sigma = float(proton["noise"])
    items = proton["items"]
    step = abs(float(np.median(np.diff(x)))) if len(x) > 1 else 1e-4

    kernel = _fit_reference_kernel(x, y_raw, mhz, items, sigma)
    baseline_roll, broad_env, y_sharp = _morph_decompose(x, y_raw, mhz)
    np.save(folder / f"{label}.sharp.npy", y_sharp)

    # Calibrate sharp per-1H unit area from items that have hydrogens in signals.json
    unit_ratios = []
    raw_areas, sharp_areas = {}, {}
    for it in items:
        low, high = sorted(it["range_ppm"])
        mask = (x >= low) & (x <= high)
        if not mask.any():
            continue
        ra = float(np.sum(y_raw[mask])) * step
        sa = float(np.sum(y_sharp[mask])) * step
        raw_areas[it["id"]] = ra
        sharp_areas[it["id"]] = sa
        h_val = it.get("hydrogens")
        # Use clean non-flank, non-hump signals to calibrate sharp_area per 1H
        if h_val and h_val > 0 and ra > 0 and sa > 0 and not it.get("flank_of"):
            broad_share = float(np.sum(broad_env[mask])) * step / max(abs(ra), 1e-12)
            if broad_share < 0.05:
                unit_ratios.append(sa / float(h_val))
    per_h_sharp = float(np.median(unit_ratios)) if unit_ratios else None
    standard_calibration = None
    if per_h_sharp is None:
        # Fallback when signals.json has hydrogens=None: match a listed internal standard's cleanest singlet/multiplet
        _KNOWN_STDS = (
            ("trimethoxybenzene", [(6.09, 3.0), (3.77, 9.0)]),
            ("dibromomethane", [(4.95, 2.0)]),
            ("dinitrobenzene", [(8.40, 4.0)]),
            ("mesitylene", [(6.80, 3.0), (2.28, 9.0)]),
            ("hexamethylbenzene", [(2.24, 18.0)]),
            ("dimethyl sulfone", [(3.00, 6.0)]),
            ("maleic acid", [(6.28, 2.0)]),
            ("1,2,4,5-tetrachloro-3-nitrobenzene", [(7.74, 1.0)]),
        )
        try:
            scheme_path = folder / "scheme.json"
            if scheme_path.is_file():
                scheme_data = json.loads(scheme_path.read_text(encoding="utf-8"))
                listed_map = scheme_data.get("listed") or {}
                std_entries = [v for v in (listed_map.values() if isinstance(listed_map, dict) else listed_map)
                               if isinstance(v, dict) and ("standard" in str(v.get("role") or "").lower() or "standard" in str(v.get("name") or "").lower())]
                for std in std_entries:
                    sname = str(std.get("name") or "").lower()
                    for key, peaks in _KNOWN_STDS:
                        if key in sname:
                            cal_rows = []
                            for ref_ppm, nh in peaks:
                                near = min((it for it in items if abs(float(it["ppm"]) - ref_ppm) <= 0.15 and sharp_areas.get(it["id"], 0) > 0),
                                           key=lambda it: abs(float(it["ppm"]) - ref_ppm), default=None)
                                if near is not None:
                                    sa = sharp_areas[near["id"]]
                                    cal_rows.append({"id": near["id"], "ppm": round(float(near["ppm"]), 3), "nh": nh,
                                                     "per_h_sharp": sa / nh, "sharp_area": float(f"{sa:.4g}"),
                                                     "raw_area": float(f"{raw_areas.get(near['id'], sa):.4g}")})
                            if cal_rows:
                                # Prefer the most relaxed (largest per_h_sharp) clean peak
                                best = max(cal_rows, key=lambda r: r["per_h_sharp"])
                                per_h_sharp = best["per_h_sharp"]
                                standard_calibration = {"name": std.get("name") or key, "chosen": best, "peaks": cal_rows}
                                break
                    if standard_calibration is not None:
                        break
        except Exception:
            pass

    # Broad exchangeable humps (>12 Hz wide, >=6x noise)
    broad_humps = []
    up = np.concatenate(([0], (broad_env >= 6.0 * sigma).astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(up))
    for s_idx, e_idx in zip(edges[::2], edges[1::2]):
        width_hz = abs(float(x[e_idx - 1] - x[s_idx])) * mhz
        if width_hz < 12.0:
            continue
        top = s_idx + int(np.argmax(broad_env[s_idx:e_idx]))
        area = float(np.sum(broad_env[s_idx:e_idx])) * step
        broad_humps.append({
            "ppm": round(float(x[top]), 3),
            "range_ppm": [round(float(x[s_idx]), 3), round(float(x[e_idx - 1]), 3)],
            "width_hz": round(width_hz, 1),
            "height_snr": round(float(broad_env[top] / max(sigma, 1e-12)), 1),
            "area": float(f"{area:.4g}"),
            "hydrogens": round(area / per_h_sharp, 3) if per_h_sharp else None,
        })
    broad_humps.sort(key=lambda h: -h["area"])

    # Baseline roll artifacts strictly at spectrum edges (within 0.20 ppm of x.min/x.max); never flag interior metal hydrides!
    baseline_artifacts = []
    x_min, x_max = float(x.min()), float(x.max())
    edge_mask = (((x <= x_min + 0.20) & (x < -0.25)) | ((x >= x_max - 0.20) & (x > 16.0))) & (y_raw > 5.0 * sigma)
    up_e = np.concatenate(([0], edge_mask.astype(np.int8), [0]))
    for s_idx, e_idx in zip(np.flatnonzero(np.diff(up_e))[::2], np.flatnonzero(np.diff(up_e))[1::2]):
        if e_idx - s_idx < 3:
            continue
        top = s_idx + int(np.argmax(y_raw[s_idx:e_idx]))
        baseline_artifacts.append({
            "ppm": round(float(x[top]), 3),
            "range_ppm": [round(float(x[s_idx]), 3), round(float(x[e_idx - 1]), 3)],
            "reason": "spectrum-edge baseline roll",
        })

    # Upfield metal-hydride / agostic / shielded signals (< -0.35 ppm, away from spectrum edge)
    upfield_hydrides = []
    hyd_mask = (x < -0.35) & (x > x_min + 0.20) & (y_sharp >= 8.0 * sigma)
    up_h = np.concatenate(([0], hyd_mask.astype(np.int8), [0]))
    for s_idx, e_idx in zip(np.flatnonzero(np.diff(up_h))[::2], np.flatnonzero(np.diff(up_h))[1::2]):
        if e_idx - s_idx < 2:
            continue
        top = s_idx + int(np.argmax(y_sharp[s_idx:e_idx]))
        area = float(np.sum(np.maximum(y_sharp[s_idx:e_idx], 0.0))) * step
        upfield_hydrides.append({
            "ppm": round(float(x[top]), 3),
            "range_ppm": [round(float(x[s_idx]), 3), round(float(x[e_idx - 1]), 3)],
            "snr": round(float(y_sharp[top] / max(sigma, 1e-12)), 1),
            "hydrogens": round(area / per_h_sharp, 3) if per_h_sharp else None,
        })
    upfield_hydrides.sort(key=lambda h: -h["snr"])

    # Per-signal hump-free sharp integrals & contamination flags
    signals_out = {}
    contaminated = []
    for it in items:
        sid = it["id"]
        sa = sharp_areas.get(sid)
        ra = raw_areas.get(sid)
        raw_h = it.get("hydrogens")
        sharp_h = round(sa / per_h_sharp, 3) if (sa is not None and per_h_sharp) else (
            round(float(raw_h) * (sa / ra), 3) if (raw_h and ra and sa is not None and abs(ra) > 1e-12) else None
        )
        broad_share = round(max(0.0, (ra - sa) / ra), 3) if (ra and sa is not None and ra > 0) else 0.0
        is_contam = bool(raw_h and sharp_h is not None and abs(sharp_h - float(raw_h)) / max(abs(sharp_h), 1e-6) > 0.08 and broad_share > 0.08)
        entry = {
            "id": sid,
            "ppm": round(float(it["ppm"]), 3),
            "raw_hydrogens": raw_h,
            "sharp_hydrogens": sharp_h,
            "broad_underneath_share": broad_share,
            "hump_contaminated": is_contam,
        }
        signals_out[sid] = entry
        if is_contam:
            contaminated.append(entry)

    spin_systems = _detect_spin_systems(items, signals_out, mhz)
    clusters = _stoichiometric_clusters(items, signals_out)
    j1_sats = _extract_j1ch_satellites(x, y_sharp, mhz, items, sigma)

    region_windows = [(9.0, 16.0), (7.5, 9.0), (6.5, 7.5), (5.0, 6.5), (3.3, 5.0), (1.7, 3.3), (0.5, 1.7), (-0.35, 0.5)]
    if x_min < -0.55:
        region_windows.append((round(x_min + 0.20, 2), -0.35))
    if x_max > 16.5:
        region_windows.insert(0, (16.0, round(x_max - 0.20, 2)))
    region_integrals = []
    for lo_r, hi_r in region_windows:
        m = (x >= lo_r) & (x <= hi_r)
        if not m.any():
            continue
        raw_r = float(np.sum(np.maximum(y_raw[m] - baseline_roll[m], 0.0))) * step
        sharp_r = float(np.sum(np.maximum(y_sharp[m], 0.0))) * step
        region_integrals.append({
            "range_ppm": [lo_r, hi_r],
            "raw_area": float(f"{raw_r:.4g}"),
            "sharp_area": float(f"{sharp_r:.4g}"),
            "raw_hydrogens": round(raw_r / per_h_sharp, 2) if per_h_sharp else None,
            "sharp_hydrogens": round(sharp_r / per_h_sharp, 2) if per_h_sharp else None,
        })

    result = {
        "label": label,
        "mhz": mhz,
        "kernel": kernel,
        **({"standard_calibration": standard_calibration} if standard_calibration else {}),
        "broad_humps": broad_humps[:12],
        "baseline_artifacts": baseline_artifacts[:10],
        "upfield_hydride_signals": upfield_hydrides[:12],
        "hump_contaminated": contaminated[:15],
        "region_integrals": region_integrals,
        "signals": signals_out,
        "spin_systems": spin_systems,
        "stoichiometric_clusters": clusters,
        "j1_ch_satellites": j1_sats,
    }
    (folder / "deconvolved_1h.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result


def _mol_profile(smiles: str) -> dict | None:
    """Fast RDKit topological NMR profile for pool filtering."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    canon = Chem.MolToSmiles(mol)
    chiral = bool(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    n_ar_ch = len(mol.GetSubstructMatches(Chem.MolFromSmarts("[cH]")))
    n_vinyl_ch = len(mol.GetSubstructMatches(Chem.MolFromSmarts("[CH]=[CH]")))
    n_ald_ch = len(mol.GetSubstructMatches(Chem.MolFromSmarts("[CX3H1]=O")))
    n_och2 = len(mol.GetSubstructMatches(Chem.MolFromSmarts("[OX2][CH2]")))
    n_ch3 = len(mol.GetSubstructMatches(Chem.MolFromSmarts("[CH3]")))
    return {
        "smiles": canon,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "exact_mass": round(float(Descriptors.ExactMolWt(mol)), 3),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "has_chiral_center": chiral,
        "n_ar_ch": n_ar_ch,
        "n_vinyl_ch": n_vinyl_ch,
        "n_ald_ch": n_ald_ch,
        "n_och2": n_och2,
        "n_ch3": n_ch3,
    }


def build_pool_leads(store, data: dict, folder: Path, physics: dict) -> dict:
    """Build pool_index.json (2-step textbook reaction pool) and pool_leads.json (top pre-predicted leads + 91k HSQC lookup)."""
    from rdkit import Chem
    from . import candidate_pool, consult
    from .processing import normalize_solvent

    folder = Path(folder)
    reaction = data.get("reaction") or {}
    listed_canon = set()
    for item in data.get("listed") or []:
        m = Chem.MolFromSmiles(str(item.get("smiles") or ""))
        if m is not None:
            listed_canon.add(Chem.MolToSmiles(m))

    raw_pool = []
    try:
        raw_pool = candidate_pool.rule_rounds(reaction, rounds=2, widest=100, most=400)
    except Exception:
        pass

    seen, index_rows = set(listed_canon), []
    for item in raw_pool:
        smi = str(item.get("smiles") or "")
        if not smi:
            continue
        prof = _mol_profile(smi)
        if prof is None or prof["smiles"] in seen:
            continue
        seen.add(prof["smiles"])
        prof["source"] = item.get("source") or "pool"
        prof["reason"] = str(item.get("reason") or "")[:160]
        index_rows.append(prof)

    # Score pool candidates against unassigned 1H spin-system features
    spins = (physics or {}).get("spin_systems") or {}
    want_vinyl = bool(spins.get("trans_vinyl_pairs"))
    want_chiral = bool(spins.get("diastereotopic_ch2"))
    want_para = bool(spins.get("para_aryl_pairs"))

    def _lead_score(row):
        s = 0.0
        if want_vinyl and row["n_vinyl_ch"] >= 1:
            s += 3.0
        if want_chiral and row["has_chiral_center"]:
            s += 2.0
        if want_para and row["n_ar_ch"] >= 4:
            s += 1.0
        # Prefer compact 1-step structures over huge oligomers
        s -= 0.02 * row["heavy_atoms"]
        return s

    ranked = sorted(index_rows, key=_lead_score, reverse=True)
    top = ranked[:MOST_POOL_PREDICT]

    # Single batched CSP5 predict_many on top leads (cached in consult._kept for later assign/recompare)
    spectra = data.get("spectra") or []
    solvent = normalize_solvent(next((sp.get("solvent") for sp in spectra if sp.get("solvent")), "chloroform"))
    predictor = consult._predictor() if top else None
    top_leads = []
    if predictor is not None and top:
        iso_map = {row["smiles"]: consult._one_isomer(row["smiles"]) for row in top}
        batch = list(dict.fromkeys(iso_map.values()))
        try:
            ans = predictor(batch, solvent) or {}
            pred = ans.get("predicted") or {}
        except Exception:
            pred = {}
        for row in top:
            entry = pred.get(iso_map[row["smiles"]]) or pred.get(row["smiles"])
            res = ((entry or {}).get("source") or {}).get("bundle", {}).get("resonances") or {}
            h_shifts = sorted({round(float(r["shift_ppm"]), 2) for r in res.get("1H") or []})
            c_shifts = sorted({round(float(r["shift_ppm"]), 1) for r in res.get("13C") or []})
            top_leads.append(dict(row, predicted_1h=h_shifts[:16], predicted_13c=c_shifts[:16]))
    else:
        top_leads = top

    # 91k US-patent HSQC lookup on unclaimed C-H groups if ch_table.json is present
    hsqc_hits = []
    ch_path = folder / "ch_table.json"
    if ch_path.is_file():
        try:
            from . import compound_lookup
            ch_rows = (json.loads(ch_path.read_text(encoding="utf-8")) or {}).get("rows") or []
            unclaimed = [(float(r["h"]), float(r["c"])) for r in ch_rows if not r.get("claimed")]
            if 4 <= len(unclaimed) <= 24:
                hits = compound_lookup.holders(unclaimed, solvent=solvent)[:5]
                hsqc_hits = [{"smiles": h["smiles"], "score": round(float(h["score"]), 3), "reactions": h["reactions"]} for h in hits]
        except Exception:
            pass

    (folder / "pool_index.json").write_text(json.dumps({"count": len(index_rows), "candidates": index_rows}, indent=1), encoding="utf-8")
    leads_out = {
        "note": "Mechanical reaction-pool and 91k patent-index leads pre-scored against unassigned spin systems; test with assign, never evidence on their own.",
        "pool_count": len(index_rows),
        "top_leads": top_leads,
        "hsqc_lookup_hits": hsqc_hits,
    }
    (folder / "pool_leads.json").write_text(json.dumps(leads_out, indent=1, default=str), encoding="utf-8")
    return leads_out


def brief_summary(physics: dict, leads: dict, max_chars: int = 2600) -> list[str]:
    """Compact high-signal summary lines for workspace.brief (strictly under max_chars)."""
    lines = []
    if not physics and not leads:
        return lines
    kernel = (physics or {}).get("kernel")
    if kernel:
        lines.append(
            f"- Tube line-shape kernel ({kernel['reference_id']} at {kernel['reference_ppm']} ppm): "
            f"FWHM {kernel['fwhm_hz']} Hz, Lorentz fraction {kernel['lorentz_fraction']}, asymmetry {kernel['asymmetry']}."
        )
    std_cal = (physics or {}).get("standard_calibration")
    if std_cal and std_cal.get("chosen"):
        ch = std_cal["chosen"]
        lines.append(
            f"- Fallback standard calibration ({std_cal['name']}): {ch['id']} at {ch['ppm']} ppm = {ch['nh']:g} H "
            f"(sharp area {ch['sharp_area']}); sharp H-counts and regional integrals calibrated on this unit."
        )
    humps = (physics or {}).get("broad_humps") or []
    if humps:
        desc = "; ".join(
            f"{h['ppm']} ppm [{h['range_ppm'][0]}-{h['range_ppm'][1]}] ({h['width_hz']} Hz wide"
            + (f", ~{h['hydrogens']} H" if h.get("hydrogens") is not None else "") + ")"
            for h in humps[:6]
        )
        lines.append(f"- Broad exchangeable humps separated (>14 Hz): {desc}.")
    contam = (physics or {}).get("hump_contaminated") or []
    if contam:
        desc = "; ".join(f"{c['id']} ({c['ppm']} ppm): raw {c['raw_hydrogens']} H -> sharp {c['sharp_hydrogens']} H" for c in contam[:8])
        lines.append(f"- Hump-corrected sharp 1H integrals (deconvolved_1h.json): {desc}.")
    arts = (physics or {}).get("baseline_artifacts") or []
    if arts:
        desc = ", ".join(f"{a['ppm']} ppm [{a['range_ppm'][0]}-{a['range_ppm'][1]}]" for a in arts[:5])
        lines.append(f"- Edge baseline-roll artifacts auto-flagged: {desc}.")
    hyds = (physics or {}).get("upfield_hydride_signals") or []
    if hyds:
        desc = "; ".join(f"{h['ppm']} ppm ({h['snr']}x" + (f", ~{h['hydrogens']} H" if h.get("hydrogens") is not None else "") + ")" for h in hyds[:6])
        lines.append(f"- Upfield / metal-hydride signals (< -0.35 ppm): {desc}.")
    spins = (physics or {}).get("spin_systems") or {}
    if spins.get("diastereotopic_ch2"):
        desc = "; ".join(f"{d['signals'][0]}/{d['signals'][1]} ({d['ppm'][0]}/{d['ppm'][1]} ppm)" for d in spins["diastereotopic_ch2"][:4])
        lines.append(f"- Chiral/prochiral diastereotopic CH2 (ABX3) indicators: {desc}.")
    if spins.get("trans_vinyl_pairs"):
        desc = "; ".join(f"{v['signals'][0]}/{v['signals'][1]} ({v['ppm'][0]}/{v['ppm'][1]} ppm, J={v['j_hz']} Hz)" for v in spins["trans_vinyl_pairs"][:4])
        lines.append(f"- Trans-alkene pairs: {desc}.")
    if spins.get("para_aryl_pairs"):
        desc = "; ".join(
            f"{p['signals'][0]}/{p['signals'][1]} ({p['ppm'][0]}/{p['ppm'][1]} ppm, J={p['j_hz']} Hz"
            + (f", ~{p['equivalents_per_2h']} eq" if p.get("equivalents_per_2h") is not None else "") + ")"
            for p in spins["para_aryl_pairs"][:5]
        )
        lines.append(f"- AA'XX' para-aryl pairs: {desc}.")
    j1_sats = (physics or {}).get("j1_ch_satellites") or []
    if j1_sats:
        desc = "; ".join(f"{s['id']} ({s['ppm']} ppm): 1J_CH={s['j1_ch_hz']} Hz ({s['hybridization']})" for s in j1_sats[:5])
        lines.append(f"- 13C-satellite 1J_CH hybridization readouts: {desc}.")
    regs = [r for r in (physics or {}).get("region_integrals") or [] if r.get("sharp_hydrogens") is not None and r["sharp_hydrogens"] >= 0.05]
    if regs:
        desc = "; ".join(f"{r['range_ppm'][0]:g}-{r['range_ppm'][1]:g} ppm: {r['sharp_hydrogens']} H" for r in regs)
        lines.append(f"- Regional hump-free 1H integrals (unit H): {desc}.")
    if leads and (leads.get("pool_count") or leads.get("hsqc_lookup_hits")):
        lines.append(
            f"- Reaction pool & lookup: {leads.get('pool_count', 0)} 2-step candidates indexed in pool_index.json "
            f"(query with app.search_pool); top {len(leads.get('top_leads') or [])} pre-predicted in pool_leads.json"
            + (f"; {len(leads['hsqc_lookup_hits'])} 91k-patent HSQC hits" if leads.get("hsqc_lookup_hits") else "") + "."
        )
    # Enforce hard character cap
    out, total = [], 0
    for line in lines:
        if total + len(line) + 1 > max_chars:
            break
        out.append(line)
        total += len(line) + 1
    return out
