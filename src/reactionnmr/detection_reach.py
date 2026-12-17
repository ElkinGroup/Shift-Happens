"""How small an amount each acquired spectrum could show, as a fraction of a compound that is in the tube.

The picker of a spectrum takes no peak below a signal-to-noise floor. A compound present at a fraction ``f`` of a
reference compound gives, nucleus for nucleus, ``f`` times the reference's signal, so the least fraction the
spectrum can show is (floor S/N) / (reference S/N per nucleus): per hydrogen in a 1H spectrum, an HSQC and a COSY,
per carbon in a 13C spectrum.

This is an estimate, not a measured detection limit. It assumes the unknown's nuclei relax as fully as the
reference's between scans (and, for 13C, gain the same NOE), that a 2D cross-peak transfers magnetization as
efficiently as the reference's (the same 1J(CH) in an HSQC, couplings of the same size in a COSY), and that the
unknown's signal is split no more than the reference's: peak heights, not areas, are compared, so a multiplet needs
more material than a singlet. It also uses the floor over the whole spectrum; beside the tall lines of a solvent or
reagent the 1D picker asks more, the floor of the region the medium hides there (``conditioning``).
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

KINDS = {"1H": ("1H spectrum", "H"), "13C": ("13C spectrum", "C"), "HSQC": ("HSQC", "H"), "HMQC": ("HMQC", "H"),
         "COSY": ("COSY", "H")}
_NOISE = {}   # map noise by data hash (map_noise)


def least_fraction(snr_floor: float, reference_snr: float, nuclei: float) -> float:
    """The least amount a spectrum can show, as a fraction of a reference compound: the picker's S/N floor over the
    reference signal's S/N per nucleus (``reference_snr`` from a signal of ``nuclei`` hydrogens or carbons)."""
    if not (snr_floor > 0 and reference_snr > 0 and nuclei > 0):
        raise ValueError("The S/N floor, the reference S/N and its nuclei must all be positive.")
    return float(snr_floor) / (float(reference_snr) / float(nuclei))


def _percent(fraction):
    percent = 100 * fraction
    return f"{percent:.0f}" if percent >= 10 else f"{percent:.2g}"


def sentence(kind: str, fraction: float, name: str) -> str:
    """The reach in words: "This HSQC would show a compound only above about 5 % of styrene (per H)."."""
    label, unit = KINDS[kind]
    return f"This {label} would show a compound only above about {_percent(fraction)} % of {name} (per {unit})."


def map_noise(data) -> float:
    """The noise of a 2D map: the median over its rows of each row's noise (``spectral_screen.noise_sd``, the
    quietest quarter of its stretches). Rows on a t1 ridge are noisier; the median passes over them."""
    from .spectral_screen import noise_rows

    z = np.asarray(data, dtype=float)
    z = z - np.median(z)
    return float(np.median(noise_rows(z)))


def _kind(experiment):
    from .multispectral import hc_kind

    if experiment["dimension"] == 1:
        return experiment["isotopes"][0]
    if experiment["isotopes"] == ["1H", "1H"]:
        return "COSY"
    return hc_kind(experiment)


def _floor(store, experiment, scan, kind):
    """(S/N floor, noise) of the picker in this spectrum, in the units its peaks' heights are in; (None, 0) for a map
    without noise."""
    if experiment["dimension"] == 1:
        return scan["prominence_threshold"] / scan["noise_sigma"], scan["noise_sigma"]
    from .multispectral import CANDIDATE_FLOOR, TYPICAL_FLOOR, _typical

    z = np.asarray(store.read_array(experiment["data_hash"]), dtype=float)
    if experiment["data_hash"] not in _NOISE:   # a map's arrays never change under one hash; its noise takes seconds
        _NOISE[experiment["data_hash"]] = map_noise(z)
    noise = _NOISE[experiment["data_hash"]]
    if not noise > 0:
        return None, 0.
    picked = [peak for peak in scan["peaks"] if not peak.get("by_chemist")]
    floor = scan.get("parameters", {}).get("floor")
    if floor is None:   # a COSY scan does not record its floor: 2 % of its fifth strongest cross-peak, and no
        # candidate below a share of the map's strongest point is considered at all
        floor = max(TYPICAL_FLOOR * _typical(picked), CANDIDATE_FLOOR * float(np.abs(z - np.median(z)).max()))
    return floor / noise, noise


def _nuclei_1d(molecule, atom_ids, isotope):
    """How many of a signal's atoms count: hydrogens on carbon (1H), carbons that bear hydrogen (13C; carbons without
    one relax slowly and gain no NOE, so they would make the reference look weaker than the unknown's CH carbons)."""
    from .multispectral import _expanded

    expanded, lookup = _expanded(molecule)
    if expanded is None:
        return len(atom_ids)
    atoms = [expanded.GetAtomWithIdx(lookup[a]) for a in atom_ids if a in lookup]
    if isotope == "1H":
        return sum(atom.GetAtomicNum() == 1 and atom.GetNeighbors()[0].GetAtomicNum() == 6 for atom in atoms)
    if any(atom.GetAtomicNum() == 6 and not atom.GetTotalNumHs(includeNeighbors=True) for atom in atoms):
        return 0   # a peak shared with a carbon without hydrogen: its height per carbon means nothing
    return sum(atom.GetAtomicNum() == 6 for atom in atoms)


def _signals_2d(kind, molecule, source):
    """A compound's predicted cross-peaks in this map: [(position, nuclei)]; a COSY cross-peak counts the mean of
    its two hydrogen groups."""
    from .multispectral import cosy_signals, hc_signals

    if kind == "COSY":
        return [(position, len(hydrogens) / 2) for position, hydrogens in cosy_signals(molecule, source, atoms=True)]
    return [(position, len(hydrogens)) for position, _, hydrogens in hc_signals(molecule, source, atoms=True)]


def _nearest(peaks, position, reach):
    near = [peak for peak in peaks if all(abs(a - b) <= r for a, b, r in zip(peak["at"], position, reach))]
    return min(near, key=lambda peak: sum(abs(a - b) for a, b in zip(peak["at"], position))) if near else None


def _by_peak(found):
    """[(peak, nuclei)] with one entry per peak: the nuclei of every signal that fell on it added up (a methyl's three
    hydrogens are predicted one by one). A peak shared with atoms that do not count (0) is left out."""
    peaks, nuclei = {}, {}
    for peak, count in found:
        peaks[peak["id"]] = peak
        before = nuclei.get(peak["id"])
        nuclei[peak["id"]] = 0 if not count or before == 0 else (before or 0) + count
    return [(peaks[identifier], count) for identifier, count in nuclei.items() if count]


def _assigned(screen, scan, kind, row, peaks):
    """The signals of one compound that the comparison assigned in this spectrum (``row["distinct"]["assigned"]``):
    [(peak, nuclei)]. ``peaks`` are the scan's peaks with ``at`` (positions) and ``snr``. A 1H spectrum has none:
    its ``matches`` take the nearest peak to each predicted shift, which may be a small neighbour of the real one."""
    eid = scan["experiment_id"]
    inputs = screen["consumed_inputs"]
    molecule_id = next((c.get("molecule_id") for c in inputs["candidates"] if c["id"] == row["candidate_id"]), None)
    molecule = inputs["molecules"].get(molecule_id)
    assigned = [entry for entry in row.get("distinct", {}).get("assigned", []) if entry["experiment_id"] == eid]
    if not assigned:
        return []
    if kind in ("1H", "13C"):
        by_id = {peak["id"]: peak for peak in peaks}
        kept = {round(entry["peak"][0], 6) for entry in assigned}
        found = []
        for match in row.get("matches", []):
            peak = by_id.get(match.get("observed_peak_id"))
            if match.get("experiment_id") == eid and peak is not None and round(match["observed_ppm"], 6) in kept:
                found.append((peak, _nuclei_1d(molecule, match.get("atom_ids", []), kind)))
        return _by_peak(found)
    source = inputs.get("sources_by_experiment", {}).get(eid, {}).get(row["candidate_id"])
    predicted = _signals_2d(kind, molecule, source) if molecule and source else []
    found = []
    for entry in assigned:
        signal = _nearest([{"at": position, "nuclei": nuclei} for position, nuclei in predicted], entry["position"], (.01, .01))
        peak = _nearest(peaks, entry["peak"], (1e-6, 1e-6))
        if signal and peak and signal["nuclei"]:
            found.append((peak, signal["nuclei"]))
    return _by_peak(found)


def _predicted(screen, scan, kind, row, peaks):
    """Without an assignment in this spectrum: the tallest peak near each predicted signal of the compound."""
    eid = scan["experiment_id"]
    inputs = screen["consumed_inputs"]
    molecule_id = next((c.get("molecule_id") for c in inputs["candidates"] if c["id"] == row["candidate_id"]), None)
    molecule = inputs["molecules"].get(molecule_id)
    source = inputs.get("sources_by_experiment", {}).get(eid, {}).get(row["candidate_id"])
    if not molecule or not source:
        return []
    if kind in ("1H", "13C"):
        reach = (scan["tolerance_ppm"],)
        predicted = [([item["shift_ppm"]], _nuclei_1d(molecule, item.get("atom_ids", []), kind))
                     for item in source.get("bundle", {}).get("resonances", {}).get(kind, [])
                     if isinstance(item.get("shift_ppm"), (int, float))]
    else:
        reach = tuple(scan.get("tolerances_ppm") or (.2, .2))
        predicted = _signals_2d(kind, molecule, source)
    found = []
    for position, nuclei in predicted:
        near = [peak for peak in peaks if all(abs(a - b) <= r for a, b, r in zip(peak["at"], position, reach))]
        if near:
            found.append((max(near, key=lambda peak: peak["snr"]), nuclei))
    return _by_peak(found)


def _standards(store, screen):
    """Ids of the listed compounds that are internal standards: the one chosen in the settings first, then any listed
    compound with the role "standard" or the structure of a standard the app offers."""
    from .providers import load_settings
    from .reaction_candidates import INTERNAL_STANDARDS
    from .tubes import _canonical

    chosen = _canonical((load_settings(store).get("internal_standard") or {}).get("smiles"))
    offered = {_canonical(smiles) for _, smiles in INTERNAL_STANDARDS}
    listed = []
    for row in screen["results"]:
        try:
            candidate = store.get("candidate", row["candidate_id"])
        except KeyError:
            continue
        smiles = _canonical(candidate.get("smiles"))
        rank = 0 if chosen and smiles == chosen else 1 if candidate.get("role") == "standard" or smiles in offered else None
        if rank is not None:
            listed.append((rank, row["candidate_id"]))
    return [identifier for _, identifier in sorted(listed, key=lambda item: item[0])]


def reach(store, experiment_id: str, screen: dict | None = None) -> dict | None:
    """``_reach``; from the saved comparisons (``screen`` None) worked out once per spectrum while the database is
    unchanged (``Store.memo``), a copy per caller: the window asks it of every spectrum for each compound opened."""
    if screen is not None or not hasattr(store, "memo"):
        return _reach(store, experiment_id, screen)
    return deepcopy(store.memo(f"reach:{experiment_id}", lambda: _reach(store, experiment_id, None)))


def _reach(store, experiment_id: str, screen: dict | None = None) -> dict | None:
    """The detection reach of one acquired spectrum, read from the newest saved comparison that scanned it (or from
    ``screen``, a comparison being made: ``{"scans", "consumed_inputs", "results"}``).

    Returns ``{"snr_floor", "least_fraction", "against", "sentence", "kind", "noise", "reference_snr", "nuclei",
    "reference_peak", "basis", "crowded"}``, or None when no saved comparison scanned this spectrum or it is an HMBC
    (whose cross-peaks depend on each long-range coupling, so one compound's say little about another's).
    ``against`` is a listed compound clearly in the tube with its own signal here: the internal standard when it has
    one, else the found compound with the strongest signal. ``least_fraction`` and ``against`` are None when no such
    compound has a signal here. ``basis`` says where the reference signals came from: "assigned" (the comparison's own
    assignments) or "predicted shift" (the tallest peak within the tolerance of each predicted signal; always so in
    1H, which the comparison does not assign peak by peak). The reference's weakest signal per nucleus is used: a
    peak another compound also sits under can only look taller, and a taller reference would claim a reach the
    spectrum does not have. ``crowded`` (1D only, else None): ``{"ppm", "within_ppm", "snr_floor",
    "least_fraction"}`` near the tallest peak, where the picker asks more; the sentence then says so too.
    """
    if screen is None or not any(scan.get("experiment_id") == experiment_id for scan in screen.get("scans", [])):
        screen = next((screen for screen in store.newest("spectral-screen")
                       if any(scan.get("experiment_id") == experiment_id for scan in screen.get("scans", []))), None)
    if screen is None:
        return None
    scan = next(scan for scan in screen["scans"] if scan.get("experiment_id") == experiment_id)
    experiment = next(e for e in screen["consumed_inputs"]["experiments"] if e["id"] == experiment_id)
    kind = _kind(experiment)
    if kind not in KINDS:
        return None
    snr_floor, noise = _floor(store, experiment, scan, kind)
    if snr_floor is None:   # a map without noise (a made-up one): no floor to state
        return None
    if experiment["dimension"] == 1:
        peaks = [dict(peak, at=[peak["ppm"]], snr=peak["prominence_snr"]) for peak in scan["peaks"]
                 if isinstance(peak.get("prominence_snr"), (int, float))]
    else:
        peaks = [dict(peak, at=peak["positions"], snr=abs(peak["magnitude"]) / noise) for peak in scan["peaks"]]
    rows = {row["candidate_id"]: row for row in screen["results"]}
    found = [identifier for identifier, row in rows.items() if row.get("distinct", {}).get("status") == "found"]
    standards = _standards(store, screen)
    claims = {}
    for identifier in set(found) | set(standards):
        signals = _assigned(screen, scan, kind, rows[identifier], peaks)
        claims[identifier] = ((signals, "assigned") if signals else
                              (_predicted(screen, scan, kind, rows[identifier], peaks), "predicted shift") if identifier in found
                              else ([], None))
    # a peak a compound has by assignment is not another's by a predicted shift: two found compounds without an
    # assigned HSQC signal took the internal standard's cross-peak as the tallest near their predictions, and the reach
    # was stated against pyridinium, a factor of 20 off
    assigned = {peak["id"] for signals, basis in claims.values() if basis == "assigned" for peak, _ in signals}
    claims = {identifier: ([(peak, nuclei) for peak, nuclei in signals if peak["id"] not in assigned], basis)
              if basis == "predicted shift" else (signals, basis) for identifier, (signals, basis) in claims.items()}
    owners = {}
    for identifier in found:
        for peak, _ in claims[identifier][0]:
            owners.setdefault(peak["id"], set()).add(identifier)

    def own(identifier):   # a peak another found compound also claims is not this compound's own signal
        return [(peak, nuclei) for peak, nuclei in claims[identifier][0] if owners.get(peak["id"], set()) <= {identifier}]

    against = next((identifier for identifier in standards if own(identifier)), None)
    if against is None:
        strongest = [(max(peak["snr"] for peak, _ in own(identifier)), identifier) for identifier in found if own(identifier)]
        against = max(strongest)[1] if strongest else None
    result = {"snr_floor": float(snr_floor), "least_fraction": None, "against": None, "kind": kind, "noise": float(noise),
              "reference_snr": None, "nuclei": None, "reference_peak": None, "basis": None, "crowded": None,
              "sentence": f"No compound clearly in the tube has a signal of its own in this {KINDS[kind][0]} to compare with."}
    if against is None:
        return result
    peak, nuclei = min(own(against), key=lambda item: item[0]["snr"] / item[1])
    fraction = least_fraction(snr_floor, peak["snr"], nuclei)
    try:
        name = store.get("candidate", against).get("name") or against
    except KeyError:
        name = against
    words = sentence(kind, fraction, name)
    crowded = None
    if experiment["dimension"] == 1 and scan.get("medium") and scan.get("hidden_regions"):
        # Beside the tallest line of the medium (a solvent or reagent the picker took away first) the residual's misfit
        # raises the floor: the span hidden about it, and the least it needs anywhere in that span (at its edges).
        tallest = max(scan["medium"], key=lambda line: line["height"])
        regions = sorted(scan["hidden_regions"])
        span = next(([low, high] for low, high, _ in regions if low <= tallest["ppm"] <= high), None)
        if span:
            for low, high, _ in regions:   # the touching regions about it make one span
                if low <= span[1] + 1e-3 and high >= span[0] - 1e-3:
                    span = [min(span[0], low), max(span[1], high)]
            least = min(floor for low, high, floor in regions if span[0] <= low and high <= span[1]) / max(noise, 1e-300)
            if least > snr_floor:
                within = max(tallest["ppm"] - span[0], span[1] - tallest["ppm"])
                crowded = {"ppm": float(tallest["ppm"]), "within_ppm": float(within), "snr_floor": float(least),
                           "least_fraction": least_fraction(least, peak["snr"], nuclei), "owner": tallest["owner"]}
                words += (f" Within {within:.2g} ppm of the {tallest['owner']} peak at {tallest['ppm']:.2f} ppm it needs about "
                          f"{_percent(crowded['least_fraction'])} % or more.")
    return dict(result, least_fraction=fraction, against=against, reference_snr=float(peak["snr"]), nuclei=float(nuclei),
                reference_peak=list(peak["at"]), basis=claims[against][1], crowded=crowded, sentence=words)


def silent(nuclei, spectrum: dict | None, at_most: float | None) -> bool:
    """Whether a missing signal of ``nuclei`` hydrogens (carbons in a 13C spectrum) says nothing of a compound
    ("silence is not evidence against"): at ``at_most`` (its largest possible amount, as a
    fraction of the spectrum's reference compound ``spectrum["against"]``), the signal would stand below the
    spectrum's floor (``reach``'s ``least_fraction``, per nucleus). False when either is unknown."""
    fraction = (spectrum or {}).get("least_fraction")
    return bool(fraction and at_most is not None and nuclei and at_most * nuclei < fraction)
