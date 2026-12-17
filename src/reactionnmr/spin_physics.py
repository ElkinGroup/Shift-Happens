"""Exact quantum spin-system simulation, 3D Karplus/NOE prediction, in-tube shift calibration,
2D graph-connectivity scoring, full-spectrum NNLS mixture residual analysis, and multi-tube NMF demixing.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np


def simulate_spin_system(
    shifts_ppm: list[float],
    couplings_hz: list[tuple[int, int, float]] | list[list[float]],
    mhz: float = 400.0,
    fwhm_hz: float = 1.5,
    lorentz_fraction: float = 0.7,
    window_ppm: tuple[float, float] | None = None,
    points: int = 2048,
) -> dict:
    """Exact quantum-mechanical spin-1/2 Zeeman + scalar-coupling spectrum for 1 to 8 coupled spins.

    Block-diagonalizes H = sum(v_i I_zi) + sum(J_ij I_i . I_j) by total M_z so N <= 8 runs in <5 ms.
    """
    n = len(shifts_ppm)
    if not 1 <= n <= 8:
        raise ValueError(f"simulate_spin_system supports 1 to 8 spins (got {n}).")
    nu = np.asarray(shifts_ppm, dtype=float) * float(mhz)
    j_mat = np.zeros((n, n), dtype=float)
    for item in couplings_hz or []:
        i, j, val = int(item[0]), int(item[1]), float(item[2])
        if 0 <= i < n and 0 <= j < n and i != j:
            j_mat[i, j] = j_mat[j, i] = val

    # Group basis states 0..(2^n - 1) by number of down spins k (M_z = n/2 - k)
    blocks: list[list[int]] = [[] for _ in range(n + 1)]
    for state in range(1 << n):
        blocks[state.bit_count()].append(state)

    eigvals, eigvecs, state_pos = [], [], []
    for states in blocks:
        dim = len(states)
        pos = {s: idx for idx, s in enumerate(states)}
        state_pos.append(pos)
        h_blk = np.zeros((dim, dim), dtype=float)
        for r, s in enumerate(states):
            # m_i = +0.5 if bit i is 0 else -0.5
            m = np.array([0.5 if not ((s >> i) & 1) else -0.5 for i in range(n)], dtype=float)
            diag = float(np.dot(nu, m))
            for i in range(n):
                for j in range(i + 1, n):
                    jij = j_mat[i, j]
                    if jij != 0.0:
                        diag += jij * m[i] * m[j]
                        if ((s >> i) & 1) != ((s >> j) & 1):
                            flipped = s ^ (1 << i) ^ (1 << j)
                            c = pos[flipped]
                            h_blk[r, c] += 0.5 * jij
            h_blk[r, r] = diag
        w, v = np.linalg.eigh(h_blk)
        eigvals.append(w)
        eigvecs.append(v)

    # Transitions between adjacent M_z blocks (k -> k + 1 via F_-)
    raw_lines = []
    for k in range(n):
        s_up, s_dn = blocks[k], blocks[k + 1]
        pos_dn = state_pos[k + 1]
        f_minus = np.zeros((len(s_dn), len(s_up)), dtype=float)
        for col, s in enumerate(s_up):
            for i in range(n):
                if not ((s >> i) & 1):
                    f_minus[pos_dn[s | (1 << i)], col] = 1.0
        amp = eigvecs[k + 1].T @ f_minus @ eigvecs[k]
        inten = amp * amp
        freqs = eigvals[k][None, :] - eigvals[k + 1][:, None]
        rows_idx, cols_idx = np.nonzero(inten > 1e-4)
        for r, c in zip(rows_idx, cols_idx):
            raw_lines.append((float(freqs[r, c]), float(inten[r, c])))

    raw_lines.sort(key=lambda t: t[0])
    merged = []
    for f_hz, inten in raw_lines:
        if merged and abs(f_hz - merged[-1][0]) <= 0.02:
            tot = merged[-1][1] + inten
            merged[-1] = ((merged[-1][0] * merged[-1][1] + f_hz * inten) / tot, tot)
        else:
            merged.append((f_hz, inten))

    max_i = max((i for _, i in merged), default=1.0)
    transitions = [{"ppm": round(f / mhz, 4), "hz": round(f, 2), "intensity": round(i / max_i, 4)} for f, i in merged]

    if window_ppm is None:
        lo, hi = min(shifts_ppm) - 0.15, max(shifts_ppm) + 0.15
    else:
        lo, hi = min(float(window_ppm[0]), float(window_ppm[1])), max(float(window_ppm[0]), float(window_ppm[1]))
    x_ppm = np.linspace(lo, hi, int(points))
    y = np.zeros_like(x_ppm)
    g = max(float(fwhm_hz) / (2.0 * mhz), 1e-6)
    eta = float(np.clip(lorentz_fraction, 0.0, 1.0))
    ln2 = math.log(2.0)
    for f_hz, inten in merged:
        d = (x_ppm - f_hz / mhz) / g
        d2 = d * d
        y += inten * (eta / (1.0 + d2) + (1.0 - eta) * np.exp(-ln2 * d2))
    if y.max() > 0:
        y = y / y.max()
    return {"n_spins": n, "mhz": mhz, "transitions": transitions, "x_ppm": x_ppm.tolist(), "y": y.tolist()}


def conformer_j_noe(smiles: str, max_confs: int = 8) -> dict:
    """Boltzmann-weighted 3D conformer Karplus 3J_HH couplings and short NOE contacts (<= 3.5 A)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms
    from . import equivalence

    mol_no_h = Chem.MolFromSmiles(str(smiles))
    if mol_no_h is None:
        raise ValueError(f"Unreadable SMILES: {smiles!r}")
    ranks = list(equivalence.ranks(mol_no_h))
    mol = Chem.AddHs(mol_no_h)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=max(1, int(max_confs)), params=params))
    if not cids:
        return {"smiles": Chem.MolToSmiles(mol_no_h), "conformers": 0, "vicinal_3j_hz": [], "noe_contacts": []}

    energies = []
    try:
        res = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=200)
        energies = [float(e) if conv == 0 else 1e6 for conv, e in res]
    except Exception:
        energies = [0.0] * len(cids)
    min_e = min(energies)
    weights = np.array([math.exp(-max(0.0, e - min_e) / 0.592) for e in energies], dtype=float)
    weights = weights / (weights.sum() or 1.0)

    # Map heavy atom index -> label C1..Ck and attached H indices
    h_by_heavy = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            p = atom.GetNeighbors()[0].GetIdx()
            if p < mol_no_h.GetNumAtoms():
                h_by_heavy.setdefault(p, []).append(atom.GetIdx())

    # 1. Vicinal 3J_HH couplings across H-C-C-H paths
    j_pairs = {}
    for bond in mol_no_h.GetBonds():
        a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
        i1, i2 = a1.GetIdx(), a2.GetIdx()
        if a1.GetAtomicNum() != 6 or a2.GetAtomicNum() != 6:
            continue
        hs1, hs2 = h_by_heavy.get(i1) or [], h_by_heavy.get(i2) or []
        if not hs1 or not hs2:
            continue
        n_het = sum(1 for a in (a1, a2) for nb in a.GetNeighbors() if nb.GetAtomicNum() in (7, 8, 9, 16, 17, 35, 53))
        is_double = bond.GetBondTypeAsDouble() == 2.0 and not bond.GetIsAromatic()
        j_vals = []
        for cid, w in zip(cids, weights):
            conf = mol.GetConformer(cid)
            pair_j = []
            for h1 in hs1:
                for h2 in hs2:
                    phi = rdMolTransforms.GetDihedralRad(conf, h1, i1, i2, h2)
                    if is_double:
                        j_val = 16.0 if abs(math.cos(phi)) > 0.5 and math.cos(phi) < 0 else 10.0
                    else:
                        c_phi = math.cos(phi)
                        j_val = (7.76 * c_phi * c_phi - 1.10 * c_phi + 1.40) * max(0.65, 1.0 - 0.06 * n_het)
                    pair_j.append(j_val)
            j_vals.append(w * float(np.mean(pair_j)))
        key = tuple(sorted((ranks[i1], ranks[i2])))
        j_pairs.setdefault(key, []).append((i1, i2, sum(j_vals)))

    vicinal = [
        {"atoms": f"C{rows[0][0]}-C{rows[0][1]}", "j3_hh_hz": round(float(np.mean([r[2] for r in rows])), 1)}
        for rows in j_pairs.values()
    ]

    # 2. Inter-proton NOE contacts (<= 3.5 A) between non-geminal proton groups
    heavy_list = sorted(h_by_heavy)
    noe = []
    for idx_a, a in enumerate(heavy_list):
        for b in heavy_list[idx_a + 1:]:
            if ranks[a] == ranks[b]:
                continue
            r6_sum = 0.0
            for cid, w in zip(cids, weights):
                conf = mol.GetConformer(cid)
                for ha in h_by_heavy[a]:
                    pa = conf.GetAtomPosition(ha)
                    for hb in h_by_heavy[b]:
                        pb = conf.GetAtomPosition(hb)
                        d = pa.Distance(pb)
                        if d > 0.5:
                            r6_sum += w * (d ** -6) / (len(h_by_heavy[a]) * len(h_by_heavy[b]))
            if r6_sum > 0:
                r_eff = r6_sum ** (-1.0 / 6.0)
                if r_eff <= 3.5:
                    strength = "strong" if r_eff <= 2.5 else "medium" if r_eff <= 3.0 else "weak"
                    noe.append({"pair": f"H(C{a})-H(C{b})", "eff_dist_A": round(r_eff, 2), "strength": strength})
    noe.sort(key=lambda item: item["eff_dist_A"])
    return {"smiles": Chem.MolToSmiles(mol_no_h), "conformers": len(cids), "vicinal_3j_hz": vicinal[:20], "noe_contacts": noe[:20]}


def _morgan_atom_envs(mol, radius: int = 2) -> dict[int, set[int]]:
    """Map each heavy atom index to its Morgan environment hashes at radii 1..radius."""
    from rdkit.Chem import rdMolDescriptors
    info = {}
    rdMolDescriptors.GetMorganFingerprint(mol, radius, bitInfo=info)
    envs: dict[int, set[int]] = {}
    for bit, occs in info.items():
        for atom_idx, rad in occs:
            if rad >= 1:
                envs.setdefault(atom_idx, set()).add((rad, bit))
    return envs


def calibrate_tube_shifts(anchors: list[dict], target_smiles: list[str]) -> list[dict]:
    """Transfer empirical in-tube medium shift offsets (delta_obs - delta_pred) by Morgan atom environment.

    Each anchor dict holds {"smiles": str, "deltas": {heavy_atom_idx: delta_ppm}}.
    Returns per-target-SMILES environment-matched delta corrections.
    """
    from rdkit import Chem

    env_deltas: dict[tuple[int, int], list[float]] = {}
    for anc in anchors or []:
        mol = Chem.MolFromSmiles(str(anc.get("smiles") or ""))
        deltas = anc.get("deltas") or {}
        if mol is None or not deltas:
            continue
        envs = _morgan_atom_envs(mol, radius=2)
        for idx_raw, d_ppm in deltas.items():
            idx = int(idx_raw)
            if abs(float(d_ppm)) > 0.8:
                continue
            for key in envs.get(idx, ()):
                env_deltas.setdefault(key, []).append(float(d_ppm))

    out = []
    for smi in target_smiles or []:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        envs = _morgan_atom_envs(mol, radius=2)
        corrections = {}
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 6 or atom.GetTotalNumHs() == 0:
                continue
            idx = atom.GetIdx()
            # Prefer radius-2 match, fallback to radius-1
            matched = [float(np.median(env_deltas[k])) for k in envs.get(idx, ()) if k[0] == 2 and k in env_deltas]
            if not matched:
                matched = [float(np.median(env_deltas[k])) for k in envs.get(idx, ()) if k[0] == 1 and k in env_deltas]
            if matched:
                corrections[idx] = round(float(np.mean(matched)), 3)
        out.append({"smiles": Chem.MolToSmiles(mol), "atom_deltas_ppm": corrections, "n_calibrated": len(corrections)})
    return out


def score_2d_connectivity(smiles_list: list[str], folder: Path) -> list[dict]:
    """Score candidate SMILES against ch_table.json (edited HSQC signs + COSY/HMBC bond-path consistency)."""
    from rdkit import Chem
    from scipy.optimize import linear_sum_assignment
    from . import connectivity, equivalence

    ch_path = Path(folder) / "ch_table.json"
    if not ch_path.is_file():
        return []
    ch_rows = (json.loads(ch_path.read_text(encoding="utf-8")) or {}).get("rows") or []
    if not ch_rows:
        return []

    leads_path = Path(folder) / "pool_leads.json"
    pred_by_smi = {}
    if leads_path.is_file():
        for row in (json.loads(leads_path.read_text(encoding="utf-8")) or {}).get("top_leads") or []:
            pred_by_smi[row.get("smiles")] = row

    scored = []
    for smi in smiles_list or []:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        canon = Chem.MolToSmiles(mol)
        ranks = list(equivalence.ranks(mol))
        classes = {}
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs() > 0:
                classes.setdefault(ranks[atom.GetIdx()], []).append(atom.GetIdx())
        ch_classes = list(classes.values())
        if not ch_classes:
            continue
        paths = Chem.GetDistanceMatrix(mol)
        # Match by edited HSQC multiplicity compatibility (CH2 vs CH/CH3) and carbon shift class
        n_c, n_r = len(ch_classes), len(ch_rows)
        cost = np.full((n_c, n_r), 10.0, dtype=float)
        for i, members in enumerate(ch_classes):
            a = mol.GetAtomWithIdx(members[0])
            nh = a.GetTotalNumHs()
            is_ar = a.GetIsAromatic()
            for j, r in enumerate(ch_rows):
                c_ppm = float(r["c"])
                r_kind = str(r.get("kind") or "")
                sign_ok = (nh == 2 and "CH2" in r_kind) or (nh != 2 and "CH2" not in r_kind) or not r_kind
                shift_ok = (is_ar and 95.0 <= c_ppm <= 165.0) or (not is_ar and c_ppm <= 165.0)
                cost[i, j] = (0.0 if sign_ok else 3.0) + (0.0 if shift_ok else 4.0)
        r_idx, c_idx = linear_sum_assignment(cost)
        matched = [(i, j) for i, j in zip(r_idx, c_idx) if cost[i, j] < 2.0]
        sign_bad = sum(1 for i, j in zip(r_idx, c_idx) if cost[i, j] >= 2.0)
        # Count COSY/HMBC topological hits among matched nodes
        cosy_hits = 0
        for i1, j1 in matched:
            partners = {shift for p in ch_rows[j1].get("cosy") or [] if (shift := connectivity.partner_shift(p, ch_rows)) is not None}
            for i2, j2 in matched:
                if i1 >= i2:
                    continue
                if any(int(paths[a][b]) == 1 for a in ch_classes[i1] for b in ch_classes[i2]):
                    if any(abs(float(ch_rows[j2]["h"]) - p) <= 0.04 for p in partners):
                        cosy_hits += 1
        frac = len(matched) / max(n_c, 1)
        score = round(frac + 0.1 * cosy_hits - 0.2 * sign_bad, 3)
        scored.append({
            "smiles": canon,
            "ch_matched": len(matched),
            "ch_total": n_c,
            "cosy_hits": cosy_hits,
            "sign_mismatches": sign_bad,
            "topology_score": score,
        })
    scored.sort(key=lambda r: -r["topology_score"])
    return scored


def _parse_h_count(text: str, atoms: str = "") -> float:
    m = re.findall(r"(\d+(?:\.\d+)?)\s*H\b", str(text or ""))
    if m:
        return float(m[-1])
    a = str(atoms or "")
    if re.search(r"3\s*[x×]\s*CH3|t-?Bu|tert-?butyl", a, re.I):
        return 9.0
    if re.search(r"2\s*[x×]\s*CH3", a, re.I):
        return 6.0
    if re.search(r"2\s*[x×]\s*CH2", a, re.I):
        return 4.0
    if re.search(r"\b(?:O?CH3|NMe|Me)\b", a, re.I):
        return 3.0
    if re.search(r"\b(?:O?CH2|CH2)\b|2\s*[x×]\s*CH|H-?\d+\s*/\s*H-?\d+", a, re.I):
        return 2.0
    return 1.0


def fit_mixture_spectrum(compounds_or_report, folder: Path) -> dict:
    """Constrained NNLS full-spectrum mixture reconstruction and hidden co-resonant peak detector."""
    from scipy.optimize import nnls
    from . import analysis_helper

    folder = Path(folder)
    if isinstance(compounds_or_report, (str, Path)):
        rep = json.loads((folder / compounds_or_report).read_text(encoding="utf-8"))
        compounds = rep.get("compounds") or []
        unit_name = str(rep.get("unit") or "").strip().lower()
    elif isinstance(compounds_or_report, dict):
        compounds = compounds_or_report.get("compounds") or []
        unit_name = str(compounds_or_report.get("unit") or "").strip().lower()
    else:
        compounds = list(compounds_or_report or [])
        unit_name = ""

    proton = analysis_helper._proton(folder)
    label = proton["label"]
    x = proton["x"]
    sharp_path = folder / f"{label}.sharp.npy"
    y = np.load(sharp_path) if sharp_path.is_file() else proton["y"]
    y_pos = np.maximum(y.astype(float), 0.0)
    sigma = float(proton["noise"])
    step = abs(float(np.median(np.diff(x)))) if len(x) > 1 else 1e-4
    items_by_id = {it["id"]: it for it in proton["items"]}

    names, cols, claimed_windows = [], [], []
    for comp in compounds:
        if not isinstance(comp, dict) or comp.get("confidence") == "absent":
            continue
        h_asgns = [a for a in (comp.get("assignments") or []) if isinstance(a, dict) and "1H" in str(a.get("nucleus") or "")]
        unshared = [a for a in h_asgns if not a.get("shared")]
        use_asgns = unshared or h_asgns
        col = np.zeros_like(y_pos)
        for asgn in use_asgns:
            sid = str(asgn.get("signal") or "").strip().upper()
            it = items_by_id.get(sid)
            if it is not None:
                lo, hi = sorted(it["range_ppm"])
            else:
                nums = re.findall(r"-?\d+(?:\.\d+)?", str(asgn.get("shift") or ""))
                if not nums:
                    continue
                c = float(nums[0])
                lo, hi = c - 0.04, c + 0.04
            nh = _parse_h_count(asgn.get("shift") or "", asgn.get("atoms") or "")
            mask = (x >= lo) & (x <= hi)
            area = float(np.sum(y_pos[mask])) * step
            if area > 0:
                col[mask] += (y_pos[mask] / area) * nh
                claimed_windows.append((lo, hi, sid or f"{0.5*(lo+hi):.3f}", comp.get("name") or ""))
        if col.max() > 0:
            names.append(str(comp.get("name") or comp.get("smiles") or f"comp_{len(names)+1}"))
            cols.append(col)

    if not cols:
        return {"fitted": [], "hidden_under_claimed": [], "unclaimed_peaks": []}

    s_mat = np.column_stack(cols)
    coeffs, _ = nnls(s_mat, y_pos)
    recon = s_mat @ coeffs
    resid = y_pos - recon
    np.save(folder / "mixture_residual.npy", resid)

    # Normalize to unit compound if present, else max coeff
    unit_scale = next((float(c) for n, c in zip(names, coeffs) if unit_name and n.lower() == unit_name and c > 0), None)
    if unit_scale is None:
        unit_scale = float(np.max(coeffs)) if np.max(coeffs) > 0 else 1.0

    fitted = [{"name": n, "nnls_amount": round(float(c) / unit_scale, 4)} for n, c in zip(names, coeffs)]

    # Detect hidden co-resonant excess inside claimed windows
    hidden = []
    seen_win = set()
    for lo, hi, sid, cname in claimed_windows:
        key = (round(lo, 3), round(hi, 3))
        if key in seen_win:
            continue
        seen_win.add(key)
        mask = (x >= lo) & (x <= hi)
        if not mask.any():
            continue
        r_peak = float(np.max(resid[mask]))
        r_area = float(np.sum(np.maximum(resid[mask], 0.0))) * step
        r_equiv = r_area / max(unit_scale, 1e-12)
        if r_peak >= 8.0 * sigma and r_equiv >= 0.05:
            top_ppm = float(x[np.flatnonzero(mask)[int(np.argmax(resid[mask]))]])
            hidden.append({
                "signal": sid,
                "claimed_by": cname,
                "ppm": round(top_ppm, 3),
                "excess_h_equiv": round(r_equiv, 3),
                "residual_snr": round(r_peak / max(sigma, 1e-12), 1),
            })
    hidden.sort(key=lambda h: -h["excess_h_equiv"])
    return {"fitted": fitted, "hidden_under_claimed": hidden[:10]}


def demix_tubes(folder: Path, n_components: int | None = None) -> dict:
    """Multiplicative NMF blind source separation across >= 2 aligned 1H spectra/timepoints."""
    folder = Path(folder)
    spec_path = folder / "spectra.json"
    if not spec_path.is_file():
        return {"n_tubes": 0, "components": []}
    specs = [s for s in (json.loads(spec_path.read_text(encoding="utf-8")).get("spectra") or [])
             if s.get("kind") == "1H" and not s.get("error")]
    if len(specs) < 2:
        return {"n_tubes": len(specs), "components": [], "note": "Needs at least 2 1H spectra/timepoints to demix."}

    ref = specs[0]
    x_ref = np.load(folder / f"{ref['label']}.x.npy")
    stride = max(1, len(x_ref) // 4000)
    xg = x_ref[::stride]
    rows = []
    labels = []
    for s in specs:
        xs = np.load(folder / f"{s['label']}.x.npy")
        ys = np.load(folder / f"{s['label']}.npy")
        yi = np.interp(xg, xs, ys)
        yi = np.maximum(yi - np.median(yi), 0.0)
        norm = float(np.max(yi)) or 1.0
        rows.append(yi / norm)
        labels.append(f"{s['label']} ({s.get('timepoint') or ''})")

    x_mat = np.vstack(rows)   # (K, P)
    k_tubes, n_pts = x_mat.shape
    m = min(int(n_components) if n_components else min(k_tubes, 5), k_tubes)
    rng = np.random.default_rng(42)
    w = rng.uniform(0.1, 1.0, size=(k_tubes, m))
    h = np.vstack([x_mat[i % k_tubes] + 1e-6 for i in range(m)])
    for _ in range(40):
        h *= (w.T @ x_mat) / ((w.T @ w @ h) + 1e-12)
        w *= (x_mat @ h.T) / ((w @ h @ h.T) + 1e-12)

    comps = []
    for comp_idx in range(m):
        trace = h[comp_idx]
        p_idx = np.argsort(-trace)
        top_ppms = []
        for idx in p_idx:
            if trace[idx] <= 0.05 * trace.max():
                break
            ppm = round(float(xg[idx]), 3)
            if all(abs(ppm - p) > 0.04 for p in top_ppms):
                top_ppms.append(ppm)
                if len(top_ppms) >= 10:
                    break
        prof = w[:, comp_idx]
        prof = prof / (prof.max() or 1.0)
        comps.append({
            "component": comp_idx + 1,
            "profile_by_tube": {lbl: round(float(v), 3) for lbl, v in zip(labels, prof)},
            "top_ppm": top_ppms,
        })
    return {"n_tubes": k_tubes, "components": comps}
