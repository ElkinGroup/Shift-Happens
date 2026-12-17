"""Steps 2 and 5 of the data-first flow:
the typed signal table, and the unclaimed signals grouped and looked up. No model.

``build_table`` writes, once per analysis and per timepoint, every 1H multiplet of the timepoint's spectra as a typed
item: shift, range, multiplicity, couplings, area, hydrogens against the internal standard, and its owner when a known
accounts for it (the standard, the medium, the residual NMR solvent, water, a 13C satellite or a tall line's foot, a
listed compound the measured tables hold). The items come from fragments' line fit (the kept "line-fit" record) and
the owners from ``knowns.explained`` and conditioning's medium lines, so nothing is measured twice. ``table`` reads it.

``build_groups`` takes the items no owner and no listed compound account for, and groups them as one unknown compound
each: multiplets that share a coupling and whose areas per hydrogen agree (``fragments.spin_systems``, which also gives
each multiplet's whole-number hydrogens), and a singlet alone. Each group is looked up in the residue table (measured
shifts in the sample's solvent) and, with ``INDEX_FEWEST`` multiplets or more, in the shift index of patent molecules
(``compound_lookup``, by 1H shifts and the hydrogen pattern). A hit is a proposal: ``propose`` lists it as a compound
(origin "lookup", the group as its evidence) to be compared like any other; never a result by itself. ``groups`` reads.
"""
from __future__ import annotations

from . import equivalence

import numpy as np

TABLE, GROUPS = "signal-table", "signal-groups"
METHOD = "typed-signal-table-v3"   # v3: one multiplet per item, an owner on each line; v2: 13C, 19F and 2D maps, 5x noise
GROUP_METHOD = "signal-groups-v1"
RESIDUE_PPM = .05          # a group's line this close to a residue's measured line (both referenced) is that line
RESIDUE_SCORE = .5         # ...and the group's lines on average within this share of it, each with the residue's pattern
LONE_SNR = 200.            # a lone line is looked up only this many times the noise or taller: on the published Wittig crude
# lone lines 13-128 x the noise matched methane, 18-crown-6, dioxane, DMSO and hexamethylbenzene by chance; acetone's
# singlet in a crude of the screen stood at 1488 x; dichloromethane there (the analysts: possible) at 28 x stays open
INDEX_FEWEST = 3           # multiplets a group needs before the shift index is asked (a pair is held by chance too often)
INDEX_REACH = 1.           # each multiplet within this many nominal 1H prediction errors of a predicted proton
INDEX_SHOWN = 3            # shift-index hits kept for one group
PROPOSE_FEWEST = 2         # multiplets a group needs before its best hit is listed: on 27 reactions and a new one, lone lines
# named by the residue table were wrong 13 times in 14 (hexamethylbenzene, DMSO, methanol, benzene, ethane...) and one
# wrong proposal took a found compound's word; a lone line's hits stay in the record for the reader, not listed
CLAIM_PPM = .002           # a peak the comparison gave a compound, this close to an item's range, claims the item
SINGLET_RATIO = 5.         # a line this many times taller than its neighbors is a singlet of its own (``_pieces``)
SHOULDER_WIDTHS, SHOULDER_SHARE = 3., .5   # a line within 3 typical widths of one twice its height is its shoulder: the
# fit's patch on a line that is not Lorentzian (ethyl acetate's 1.26 triplet centre at 600 MHz carried one at 26 %, 2 Hz off)
MOST_HELD = .5             # one known's lines holding this share of an item's area own the item (``own_lines``)
MULTIPLET_HZ = 60.         # the widest one multiplet may be (``_pieces``)
RESIDUAL_HZ = 5.           # the residual NMR solvent owns lines this close to its table shift: CHD2 quintets span 10 Hz or less
KINDS = (("standard", "standard"), ("medium", "medium"), ("residual", "residual solvent"), ("nmr solvent", "residual solvent"), ("water", "water"),
         ("satellite", "satellite"), ("foot", "foot"), ("wing", "foot"))


def _owner_kind(owner, standards, names):
    """{name, kind} for one ``knowns.explained`` owner."""
    if owner in standards:
        return {"name": names.get(owner, owner), "kind": "standard"}
    if owner in names:
        return {"name": names[owner], "kind": "known"}
    text = str(owner)
    kind = next((kind for word, kind in KINDS if text.startswith(word) or word in text.split(" of ")[0]), "known")
    return {"name": text, "kind": kind}


def own_lines(items, knowns) -> list[dict]:
    """``items`` (``items_of``) with an owner on each line and on the item. ``knowns``: ``[(ppm, owner {name, kind},
    reach in ppm or None, side)]``, side None or (``"satellite"`` | ``"foot"`` | ``"wing"``, its parent line's ppm).

    Each line takes the nearest known within the known's reach (default one typical line width, ``CLAIM_PPM`` at least;
    a broad item's lines, its half range); a satellite or wing only a line of at most ``SIDE_SHARE``'s top of its
    parent's area (the parent's lines within ``SHOULDER_WIDTHS`` widths, summed; by area, since a medium's line can be
    broadened many times over its satellites), a foot at most ``FOOT_MOST``. An item is one multiplet (``items_of``), so
    where one known's lines hold ``MOST_HELD`` of its area and no other known has a line,
    its other lines are that known's too: the picking missed them (ethyl acetate's quartet at 400 MHz, three of four
    lines picked). The item's owner is set only then, every line with the same owner: before, any known inside an item's
    range owned it whole, and wide items holding a real compound were given away (a 9 H singlet at 6,906 times the noise
    owned by ethyl acetate, items at 8,449 and 12,406 times by "a satellite")."""
    from .consult import FOOT_MOST, SIDE_SHARE
    pads = [item["lines"][0]["ppm"] - item["range_ppm"][0] for item in items if item["multiplicity"] != "br" and item["lines"]]
    width = float(np.median(pads)) if pads else CLAIM_PPM
    every = [line for item in items for line in item["lines"]]

    def size(ppm):
        return sum(line["area"] for line in every if abs(line["ppm"] - ppm) <= SHOULDER_WIDTHS * width)

    found = []
    for item in items:
        broad = (item["range_ppm"][1] - item["range_ppm"][0]) / 2 if item["multiplicity"] == "br" else 0.
        lines = []
        for line in item["lines"]:
            near = [(abs(ppm - line["ppm"]), owner) for ppm, owner, reach, side in knowns
                    if abs(ppm - line["ppm"]) <= max(reach or max(CLAIM_PPM, width), broad)
                    and not (side and line["area"] > (FOOT_MOST if side[0] == "foot" else SIDE_SHARE[1]) * size(side[1]))]
            lines.append(dict(line, owner=min(near, key=lambda pair: pair[0])[1] if near else None))
        owners = [line["owner"] for line in lines if line["owner"]]
        held = sum(line["area"] for line in lines if line["owner"])
        owner = owners[0] if owners and all(one == owners[0] for one in owners) and held >= MOST_HELD * sum(line["area"] for line in lines) else None
        found.append(dict(item, lines=[dict(line, owner=owner) for line in lines] if owner else lines, owner=owner))
    return found


def _standard_area(items, store, solvent):
    """The internal standard's area per hydrogen among the items (median over its tabulated lines), with its name."""
    from . import knowns
    for key in knowns.tube_knowns(store)["standards"]:
        found = knowns.measured_lines(key, solvent) or {}
        per = []
        for ppm, environment, *_ in found.get("1H", []):
            counts = knowns._hydrogen_counts(key, [environment])
            item = next((item for item in items if item["range_ppm"][0] - knowns.MATCH_PPM["1H"] <= ppm <= item["range_ppm"][1] + knowns.MATCH_PPM["1H"]), None)
            if counts and item is not None and item["area"]:
                per.append(item["area"] / counts[0])
        if per:
            return float(np.median(per)), found.get("name")
    return None, None


def build_table(store, sample_id, screen=None, scans_only=False) -> dict | None:
    """The timepoint's typed signal table (see the module), saved and returned; None without a 1D 1H spectrum.
    ``screen`` (the comparison's result) gives the 2D maps' scans as the comparison read them; without it they are
    scanned here. ``scans_only``: ``screen`` holds only scans made before any comparison of this analysis is saved
    (the headless chain's data-first stage), and the knowns read their owners from them, not from the last saved
    comparison."""
    from . import knowns, tubes
    from .processed_spectra import effective_experiment
    from .processing import normalize_solvent

    tube = next((tube for tube in tubes.tubes(store) if tube["sample_id"] == sample_id), None)
    protons = [effective_experiment(store, experiment) for experiment in (tube or {}).get("experiments", [])
               if experiment["dimension"] == 1 and experiment["isotopes"] == ["1H"]]
    if not protons:
        return None
    names = {item["id"]: item.get("name") or item.get("smiles") for item in store.list("candidate")}
    standard_keys = set(knowns.tube_knowns(store)["standards"])
    standards = {item["id"] for item in store.list("candidate") if knowns._canonical(item.get("smiles")) in standard_keys}
    explained = knowns.explained(store, sample_id, screen if scans_only else None)
    spectra = []
    for place, proton in enumerate(protons):
        found, resolution, noise = items_of(store, proton, place)
        ids = {proton["id"], proton.get("source_experiment_id")}
        mhz = proton["axes"][0].get("frequency_mhz")
        solvent = normalize_solvent(proton.get("solvent") or proton.get("metadata", {}).get("solvent"))
        places = [(line["ppm"], {"name": line["owner"], "kind": "residual solvent" if str(line["owner"]).startswith("residual") else "medium"}, None, None)
                  for line in knowns.conditioned(store, proton).get("medium", [])]
        residual = knowns._residual(solvent) or {}
        # the spectrum is referenced on its residual NMR solvent, so that line stands at its table shift even where
        # conditioning fitted nothing and an exclusion window kept the knowns from naming it
        places += [(ppm, {"name": residual["name"], "kind": "residual solvent"}, RESIDUAL_HZ / mhz if mhz else None, None)
                   for ppm, *_ in residual.get("1H", [])]
        places += [(item["position"][0], _owner_kind(item["owner"], standards, names), None,
                    (item["side"], item["parent"][0]) if item.get("side") else None) for item in explained if item["experiment_id"] in ids]
        items = [dict(item, lines=[{key: line[key] for key in ("ppm", "height", "owner")} for line in item["lines"]]) for item in own_lines(found, places)]
        spectra.append({"experiment_id": proton["id"], "solvent": solvent, "frequency_mhz": mhz,
                        "resolution_hz": resolution, "noise": noise, "items": items})
    every = [item for spectrum in spectra for item in spectrum["items"]]
    area, name = _standard_area(every, store, spectra[0]["solvent"])
    largest = max((item["area"] or 0. for item in every if item["owner"] is None), default=0.) or None
    for item in every:
        item["hydrogens"] = round(item["area"] / area, 3) if area and item["area"] else None
        item["relative"] = round(item["area"] / largest, 4) if largest and item["area"] else None
    record = {"id": sample_id, "sample_id": sample_id, "method": METHOD, "spectra": spectra,
              "other_spectra": _other_spectra(store, tube, screen, explained, standards, names),
              "unit": {"by": "internal standard" if area else None, "name": name, "area_per_h": area}}
    with store.transaction():
        store.put(TABLE, record)
    return record


def _other_spectra(store, tube, screen, explained, standards, names) -> list[dict]:
    """The timepoint's 13C, 19F, 31P and 2D signals, one entry per spectrum: ``{experiment_id, kind, isotopes, noise_basis,
    items: [{id, ppm, ppm2 (2D), snr, ..., owner}]}``. Every signal the picker takes is an item (the cut
    is whatever stands just above the noise, never relative to the size of another peak):

    - 13C: the comparison's picking (``knowns.conditioned``: the medium taken off) at 5 times the noise, and the medium's
      lines, owned as the 1H items are (the medium, the residual solvent at its table shift, ``knowns.explained``);
    - 19F and 31P: ``fluorine_evidence.read``'s signals (area 5 times its noise); a 13C satellite is owned "satellite";
    - a 2D map: every cross-peak the scan keeps (3 times the map's false maxima, its own noise measure), a map
      artefact owned "artefact", and every peak the scan's cleaning took out (``multispectral.scan_hc``'s "dropped")
      owned "artefact" with the rule and the peak it belongs to. ``snr`` is then over the typical false maxima."""
    from . import fluorine_evidence, knowns
    from .multispectral import scan_cosy, scan_hc
    from .processed_spectra import effective_experiment
    from .processing import RESIDUAL_13C, normalize_solvent
    from .spectral_screen import DEFAULT_TOLERANCES

    scans = {scan.get("experiment_id"): scan for scan in (screen or {}).get("scans", [])}
    found = []
    for experiment in (tube or {}).get("experiments", []):
        experiment = effective_experiment(store, experiment)
        isotopes, kind = experiment["isotopes"], str(experiment.get("kind") or "")
        ids = {experiment["id"], experiment.get("source_experiment_id")}
        items = []
        if experiment["dimension"] == 1 and isotopes == ["13C"]:
            from .conditioning import ITEM_SNR
            scan = knowns.conditioned(store, experiment, floor=ITEM_SNR, peak_separation_ppm=0.015)   # the comparison's picking at the items' floor, resolving close 13C lines
            noise = scan.get("noise_sigma") or 0.
            solvent = normalize_solvent(experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"))
            residual = RESIDUAL_13C.get(solvent)
            named = [(item["position"][0], item["owner"]) for item in explained if item["experiment_id"] in ids]
            for peak in sorted(scan.get("peaks", []) + scan.get("excluded_peaks", []), key=lambda peak: -peak["ppm"]):
                if peak.get("owner"):
                    owner = {"name": peak["owner"], "kind": "residual solvent" if str(peak["owner"]).startswith("residual") else "medium"}
                elif residual is not None and abs(peak["ppm"] - residual) <= 1.:
                    owner = {"name": f"residual {solvent}", "kind": "residual solvent"}
                else:
                    near = [(abs(ppm - peak["ppm"]), name) for ppm, name in named if abs(ppm - peak["ppm"]) <= knowns.MATCH_PPM["13C"]]
                    owner = _owner_kind(min(near)[1], standards, names) if near else None
                height = peak.get("baseline_corrected_intensity", peak.get("intensity", 0.))
                items.append({"ppm": round(peak["ppm"], 2), "snr": round(height / noise, 1) if noise else None, "owner": owner})
            basis = "the spectrum's noise"
        elif experiment["dimension"] == 1 and isotopes in (["19F"], ["31P"]):
            reading = fluorine_evidence.read(store, experiment)
            for signal in reading["signals"]:
                items.append({"ppm": round(signal["ppm"], 2), "multiplicity": signal["pattern"], "couplings_hz": [round(j, 1) for j in signal["couplings_hz"]],
                              "share": round(signal.get("share") or 0., 4), "snr": round(signal["height_sn"], 1),
                              "owner": {"name": f"13C satellite of {signal['satellite_of']}", "kind": "satellite"} if signal["satellite_of"] else None})
            basis = "the spectrum's noise"
        elif experiment["dimension"] == 2:
            scan = scans.get(experiment["id"]) or next((scans[key] for key in ids if key in scans), None)
            axes = None
            if scan is None:
                axes = [store.read_array(axis["values_hash"]) for axis in experiment["axes"]]
                data = store.read_array(experiment["data_hash"])
                if isotopes == ["1H", "1H"]:
                    scan = scan_cosy(experiment, axes, data)
                elif set(isotopes) == {"1H", "13C"}:
                    try:
                        scan = scan_hc(experiment, axes, data, DEFAULT_TOLERANCES)
                    except ValueError:
                        scan = None
            if scan is None:
                continue
            typical = (scan.get("parameters") or {}).get("floor")
            typical = typical / 3. if typical else None   # the scan's floor is SNR_FLOOR (3) times the typical false maxima
            artefacts = set(scan.get("artifacts") or [])
            for peak in scan.get("peaks", []):
                magnitude = peak.get("magnitude", abs(peak.get("intensity", 0.)))
                items.append({"ppm": round(peak["positions"][0], 3), "ppm2": round(peak["positions"][1], 2 if isotopes != ["1H", "1H"] else 3),
                              "sign": "+" if peak.get("intensity", 0.) > 0 else "-", "snr": round(magnitude / typical, 1) if typical else None,
                              "owner": {"name": "map artefact", "kind": "artefact"} if peak.get("id") in artefacts else None})
            for peak in scan.get("dropped", []):
                items.append({"ppm": round(peak["positions"][0], 3), "ppm2": round(peak["positions"][1], 2), "sign": "+" if peak["intensity"] > 0 else "-",
                              "snr": round(peak["snr"], 1) if peak.get("snr") else None, "owner": {"name": peak["why"], "kind": "artefact"}})
            for ridge in (scan.get("parameters") or {}).get("ridges", []):   # its column's maxima, counted by the scan, as one item
                items.append({"ppm": round(ridge["proton_ppm"], 3), "ppm2": None, "sign": None, "snr": None,
                              "owner": {"name": f"t1 ridge of the dominant line at {ridge['proton_ppm']:.2f} / {ridge['carbon_ppm']:.1f}: "
                                                f"{ridge['peaks'] - 1} maxima along its column", "kind": "artefact"}})
            items.sort(key=lambda item: (-item["ppm"], -(item["ppm2"] if item["ppm2"] is not None else 1e9)))
            basis = "the map's typical false maxima (its noise measure)"
        else:
            continue
        letter = {"13C": "C", "19F": "F", "31P": "P"}.get(isotopes[0], "") if len(isotopes) == 1 else (
            "Y" if isotopes == ["1H", "1H"] else "B" if "HMBC" in kind.upper() else "Q")
        place = sum(1 for entry in found if entry["letter"] == letter)
        for number, item in enumerate(items, 1):
            item["id"] = f"{letter}{number}" if place == 0 else f"{letter}{place + 1}.{number}"
        found.append({"experiment_id": experiment["id"], "kind": kind, "isotopes": isotopes, "letter": letter,
                      "noise_basis": basis, "items": items})
    for entry in found:
        entry.pop("letter")
    return found


def _pieces(ppms, heights, mhz, width_ppm) -> list[tuple[list[int], bool]]:
    """One unresolved ("m") multiplet's lines cut into runs that can each be one multiplet: ``[(line indices, is a
    singlet)]``. The read chains every line within 18.5 Hz of the next, so in a crowded crude one "m" reached 93-216 Hz
    with 15-40 lines and held a 9 H singlet among other compounds' lines. Two rules, from the lines alone:

    - a line ``SINGLET_RATIO`` times taller than the nearest line on each side (past its shoulders, the lines within
      ``SHOULDER_WIDTHS`` typical widths at ``SHOULDER_SHARE`` of its height or less) is a singlet with those shoulders:
      within a first-order multiplet no line is more than twice its neighbors (a triplet's centre);
    - a run wider than ``MULTIPLET_HZ`` is cut at its largest gap until none is: a first-order multiplet spans the sum of
      its couplings, and couplings are 20 Hz or less (three of 20 Hz, or a nonet of 7 Hz, 56 Hz)."""
    count, reach = len(ppms), SHOULDER_WIDTHS * width_ppm
    singles = []
    for i in range(count):
        left, right = i - 1, i + 1
        while left >= 0 and ppms[i] - ppms[left] <= reach and heights[left] <= SHOULDER_SHARE * heights[i]:
            left -= 1
        while right < count and ppms[right] - ppms[i] <= reach and heights[right] <= SHOULDER_SHARE * heights[i]:
            right += 1
        if all(heights[j] * SINGLET_RATIO <= heights[i] for j in (left, right) if 0 <= j < count):
            singles.append(list(range(left + 1, right)))
    taken = {i for run in singles for i in run}
    runs = [[]]
    for i in range(count):
        if i in taken:
            runs.append([])
        else:
            runs[-1].append(i)

    def cut(run):
        if (ppms[run[-1]] - ppms[run[0]]) * mhz <= MULTIPLET_HZ:
            return [run]
        gap = max(range(len(run) - 1), key=lambda k: ppms[run[k + 1]] - ppms[run[k]])
        return cut(run[:gap + 1]) + cut(run[gap + 1:])
    return sorted([(run, True) for run in singles] + [(piece, False) for run in runs if run for piece in cut(run)], key=lambda piece: piece[0][0])


def _split(row, mhz, tolerance_hz, least=0.) -> list[dict]:
    """``row`` (a ``multiplets.read`` row) as one or more rows, each one multiplet (``_pieces``) whose tallest line is
    ``least`` or taller; the kept pieces share the row's whole area by their fitted line areas (a piece too small to be
    an item gives its area to them), and a piece is named again as ``multiplets.first_order`` reads it."""
    from .multiplets import first_order
    ppms, heights, areas = row["line_ppm"], row["line_height"], row["line_area"]
    if row["category"] != "m" or len(ppms) < 2:
        return [row]
    pad = ppms[0] - row["range_ppm"][0]   # the read's typical line width
    pieces = [(run, single) for run, single in _pieces(ppms, heights, mhz, pad) if max(heights[i] for i in run) >= least]
    if len(pieces) == 1 and not pieces[0][1] and len(pieces[0][0]) == len(ppms):
        return [row]
    whole = sum(areas[i] for run, _ in pieces for i in run) or 1.
    found = []
    for run, single in pieces:
        lines = [ppms[i] for i in run]
        tops = [heights[i] for i in run]
        category, couplings = ("s", []) if single else first_order([ppm * mhz for ppm in lines], tops, tolerance_hz)
        tallest = int(np.argmax(tops))
        centre = lines[tallest] if single else (lines[0] + lines[-1]) / 2 if category != "m" else float(
            np.average(lines, weights=[areas[i] for i in run]))
        found.append(dict(row, ppm=centre, range_ppm=[lines[0] - pad, lines[-1] + pad], category=category, couplings_hz=couplings,
                          integral=(row.get("integral") or 0.) * sum(areas[i] for i in run) / whole, height=tops[tallest],
                          line_ppm=lines, line_height=tops, line_area=[areas[i] for i in run]))
    return found


def items_of(store, experiment, place=0) -> tuple[list[dict], float, float]:
    """(the typed items of one 1H spectrum without their owners, digital resolution in Hz, noise): the table's items as
    ``build_table`` numbers them ("M3"; the timepoint's ``place``-th 1H spectrum from the second on: "M2.3"), each one
    multiplet (``_split``), with its lines ``[{ppm, height, area}]`` (height over the noise, fitted area). The claims (step 3) read their
    items here: they are made inside the comparison, before the table is written."""
    from . import fragments
    from .screening_workflow import focus, holding_picks
    from .spectral_screen import noise_sd
    rows, resolution = fragments.multiplets_of(store, experiment)
    noise = float(noise_sd(np.asarray(store.read_array(experiment["data_hash"]), float)))
    mhz = experiment["axes"][0].get("frequency_mhz")
    rows = [piece for row in rows for piece in _split(row, mhz, max(.4, 2 * resolution), fragments.LINE_SNR * noise)]
    picks = focus(store, experiment)
    if picks is not None:   # the chemist cleared the app's peaks: the pieces that hold a pick (``multiplets_of`` kept the whole)
        rows = holding_picks(rows, picks)
    found = []
    for number, row in enumerate(sorted(rows, key=lambda row: row["ppm"]), 1):
        low, high = row["range_ppm"]
        found.append({"id": f"M{number}" if place == 0 else f"M{place + 1}.{number}", "ppm": round(row["ppm"], 4),
                      "range_ppm": [round(low, 4), round(high, 4)], "multiplicity": row["category"],
                      "couplings_hz": [round(j, 2) for j in row.get("couplings_hz") or []],
                      "lines": [{"ppm": round(ppm, 4), "height": round(height / noise, 1) if noise else None, "area": area}
                                for ppm, height, area in zip(row["line_ppm"], row["line_height"], row["line_area"])],
                      "area": row.get("integral"), "snr": round(row["height"] / noise, 1) if noise else None})
    return found, resolution, noise


def table(store, sample_id) -> dict | None:
    """The timepoint's typed signal table as ``build_table`` saved it, or None."""
    return (store.list(TABLE, id=sample_id) or [None])[-1]


def _claimed(store, screen):
    """[(ppm, compound name)] of the 1H peaks the comparison gave a compound with a positive word."""
    from . import assignments, result_text
    names = {item["id"]: item.get("name") or item.get("smiles") for item in store.list("candidate")}
    positive = {row["candidate_id"] for row in (screen or {}).get("results", [])
                if result_text.result(row, None, screen.get("fragments"))[0] in ("found", "tentative")}
    return [(item["peak"]["ppm"], names.get(item["candidate_id"])) for item in assignments.from_screen(store, screen)
            if item["candidate_id"] in positive and item["peak"].get("ppm") is not None and item["peak"].get("ppm2") is None]


def _residue_hits(ppms, patterns, solvent):
    """Residue-table compounds whose measured 1H lines hold the group whole: every line of the compound on one of the
    group's multiplets within ``RESIDUE_PPM`` and every multiplet on a line; score the root mean square distance over
    ``RESIDUE_PPM``."""
    from .common_impurities import library
    found = []
    for compound in library()["compounds"]:
        lines = [(sum(signal["regions_ppm"][solvent]) / 2, str(signal.get("multiplicity") or "")) for signal in compound["signals"]
                 if signal["regions_ppm"].get(solvent) and signal["environment"] not in ("OH", "NH")]
        if not lines or len(lines) != len(ppms):
            continue
        pairs, free = [], list(range(len(ppms)))
        for ppm, shape in sorted(lines):
            best = min(free, key=lambda i: abs(ppms[i] - ppm), default=None)
            if best is None or abs(ppms[best] - ppm) > RESIDUE_PPM:
                break
            free.remove(best)
            pairs.append((abs(ppms[best] - ppm), shape[:1] == (patterns[best] or "")[:1] or patterns[best] in ("m", "br")))
        if len(pairs) == len(lines) and all(ok for _, ok in pairs) and np.sqrt(np.mean([d * d for d, _ in pairs])) <= RESIDUE_SCORE * RESIDUE_PPM:
            found.append({"name": compound["name"], "smiles": compound["smiles"], "source": "residue table",
                          "score": round(float(np.sqrt(np.mean([d * d for d, _ in pairs]))) / RESIDUE_PPM, 3),
                          "agrees": {"shifts": f"{len(pairs)} of {len(lines)}", "pattern": all(ok for _, ok in pairs), "ratio": None}})
    return sorted(found, key=lambda hit: hit["score"])


def _index_hits(ppms, hydrogens):
    """Shift-index molecules (``compound_lookup``) whose predicted protons hold the group whole by 1H alone: as many
    distinct C-H as the group has multiplets, each multiplet within ``INDEX_REACH`` nominal errors of its own predicted
    proton, and the molecule's hydrogens per distinct C-H in the group's ratio. Best ``INDEX_SHOWN`` by distance."""
    from rdkit import Chem
    from scipy.optimize import linear_sum_assignment
    from . import compound_lookup
    index = compound_lookup.library()
    group = np.asarray(ppms, dtype=float) / compound_lookup.UNITS[0]
    near = np.zeros(len(index["smiles"]), dtype=np.int64)
    for h in group:
        has = np.zeros(len(near), dtype=bool)
        has[index["owner"][np.abs(index["h"] - h) <= INDEX_REACH]] = True
        near += has
    found = []
    for place in np.flatnonzero((near == len(group)) & (index["signals"] == len(group))):
        span = slice(index["start"][place], index["start"][place + 1])
        cost = (group[:, None] - index["h"][span][None, :]) ** 2
        rows, columns = linear_sum_assignment(cost)
        if (cost[rows, columns] > INDEX_REACH ** 2).any():
            continue
        smiles = index["smiles"][place]
        molecule = Chem.MolFromSmiles(smiles)   # implicit hydrogens: GetTotalNumHs counts them; symmetry classes of the heavy atoms
        ranks = list(equivalence.ranks(molecule))
        per = {}
        for atom in molecule.GetAtoms():
            if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs():
                per[ranks[atom.GetIdx()]] = per.get(ranks[atom.GetIdx()], 0) + atom.GetTotalNumHs()
        ratio = sorted(per.values()) == sorted(hydrogens) if all(hydrogens) else None
        if ratio is False:
            continue
        found.append({"name": smiles, "smiles": smiles, "source": "shift index", "reactions": int(index["reactions"][place]),
                      "score": round(float(np.sqrt(cost[rows, columns].mean())), 3),
                      "agrees": {"shifts": f"{len(group)} of {len(group)}", "pattern": None, "ratio": ratio}})
    return sorted(found, key=lambda hit: (hit["score"], -hit["reactions"]))[:INDEX_SHOWN]


def lookup(ppms, multiplicities, hydrogens, solvent, snr=None) -> list[dict]:
    """Name a set of 1H signals taken as one compound, with no model: ``ppms`` (referenced shifts), ``multiplicities``
    ("s", "d", "t", "dd", "m", ...), ``hydrogens`` (whole numbers, None where unknown), ``solvent`` (the residue table's
    name of the NMR solvent, ``processing.normalize_solvent``: "chloroform", ...), ``snr`` (a lone line's height over the
    noise). Returns hits best first, each ``{name, smiles, source: "residue table" | "shift index", score, agrees:
    {shifts, pattern, ratio}}``: the residue table (measured 1H lines and multiplicities in that solvent, every line of
    the compound on one of the signals) and, for three signals or more with all their hydrogens known, the shift index
    (one predicted proton per distinct C-H of 91,378 patent molecules, CSP5q with no solvent input, the hydrogens per C-H
    from the structure). A lone
    signal is looked up only at ``LONE_SNR`` or taller. A hit is a proposal to compare, never a result."""
    if len(ppms) == 1 and (snr or 0.) < LONE_SNR:
        return []
    hits = _residue_hits(list(ppms), list(multiplicities), solvent)
    if len(ppms) >= INDEX_FEWEST and all(hydrogens):
        hits += _index_hits(list(ppms), list(hydrogens))
    return hits


def _claims(store, sample_id):
    """{item id: [candidate ids]} from the claims record (``claims.claimed``), or None where there is none."""
    try:
        from . import claims
    except ImportError:
        return None
    try:
        return claims.claimed(store, sample_id)
    except Exception:   # a claims record that cannot be read leaves the comparison's assignments to decide
        return None


def build_groups(store, sample_id, screen) -> dict | None:
    """The timepoint's unclaimed items grouped and looked up (see the module), saved and returned; None without a table.
    An item is claimed when the claims record says a listed compound claims it (by type and shift, shift alone, or as a
    collapsed pattern); without that record, when it holds a 1H peak the comparison gave a compound with a positive word."""
    from . import fragments
    record = table(store, sample_id)
    if record is None:
        return None
    by_claims = _claims(store, sample_id)
    claimed = [] if by_claims is not None else _claimed(store, screen)
    groups = []
    for spectrum in record["spectra"]:
        open_items = [item for item in spectrum["items"] if item["owner"] is None and item["multiplicity"] != "br"
                      and not (by_claims or {}).get(item["id"])
                      and not any(item["range_ppm"][0] - CLAIM_PPM <= ppm <= item["range_ppm"][1] + CLAIM_PPM for ppm, _ in claimed)]
        rows = [{"ppm": item["ppm"], "range_ppm": item["range_ppm"], "category": item["multiplicity"], "couplings_hz": item["couplings_hz"],
                 "integral": item["area"], "id": item["id"]} for item in open_items]
        tolerance = max(fragments.J_MATCH_HZ, 2 * (spectrum.get("resolution_hz") or 0.))   # as the open signals' fragments read couplings
        nodes = fragments.signals(rows, [], None)
        by_ppm = {round(item["ppm"], 4): item for item in open_items}
        seen = set()
        for system in fragments.spin_systems(nodes, [], tolerance):
            members = [by_ppm.get(round(nodes[i]["h"], 4)) for i in system["nodes"]]
            if any(member is None for member in members) or len(members) < 2:
                continue
            seen |= {member["id"] for member in members}
            counts = [system["counts"].get(i) for i in system["nodes"]]
            groups.append({"items": [member["id"] for member in members], "ppm": [member["ppm"] for member in members],
                           "multiplicity": [member["multiplicity"] for member in members], "hydrogens": counts,
                           "area_per_h": system.get("unit"), "couplings_hz": sorted({j for member in members for j in member["couplings_hz"]})})
        for item in open_items:   # a multiplet coupled to nothing among the open ones: a group of one
            if item["id"] not in seen:
                groups.append({"items": [item["id"]], "ppm": [item["ppm"]], "multiplicity": [item["multiplicity"]], "hydrogens": [None],
                               "area_per_h": None, "couplings_hz": item["couplings_hz"], "area": item["area"], "snr": item.get("snr")})
    unit = (record.get("unit") or {}).get("area_per_h")
    largest = max((item["area"] or 0. for spectrum in record["spectra"] for item in spectrum["items"] if item["owner"] is None), default=0.) or None
    solvent = record["spectra"][0]["solvent"]
    for number, group in enumerate(sorted(groups, key=lambda group: -((group.get("area_per_h") or 0.) * sum(c or 1 for c in group["hydrogens"]) or group.get("area") or 0.)), 1):
        group["id"] = f"G{number}"
        whole = group.get("area") or (group["area_per_h"] or 0.) * sum(c or 0 for c in group["hydrogens"])
        group["size"] = round(group["area_per_h"] / unit, 4) if unit and group.get("area_per_h") else None
        group["relative"] = round(whole / largest, 4) if largest and whole else None
        known = [c for c in group["hydrogens"] if c]
        divisor = min(known) if known else None
        group["ratio"] = ":".join(str(round(c / divisor)) for c in group["hydrogens"]) if divisor and len(known) == len(group["hydrogens"]) else None
        group["lookup"] = lookup(group["ppm"], group["multiplicity"], group["hydrogens"], solvent, group.get("snr"))
        group["proposed"] = None
    result = {"id": sample_id, "sample_id": sample_id, "method": GROUP_METHOD, "claimed_by": "claims" if by_claims is not None else "comparison",
              "groups": sorted(groups, key=lambda group: int(group["id"][1:]))}
    with store.transaction():
        store.put(GROUPS, result)
    return result


def groups(store, sample_id) -> dict | None:
    """The timepoint's unclaimed groups as ``build_groups`` saved them, or None."""
    return (store.list(GROUPS, id=sample_id) or [None])[-1]


def propose(store, controller, sample_id) -> list[dict]:
    """List the best lookup hit of each group of ``PROPOSE_FEWEST`` multiplets or more as a compound (origin "lookup",
    the group as evidence) when it is not listed yet; returns the candidates listed. They are compared like any other compound: never a result by themselves."""
    from .knowns import _canonical
    record = groups(store, sample_id)
    if record is None:
        return []
    have = {_canonical(item.get("smiles")) for item in store.list("candidate") if item.get("smiles")}
    listed = []
    for group in record["groups"]:
        hit = next(iter(group["lookup"]), None)
        if hit is None or len(group["items"]) < PROPOSE_FEWEST or _canonical(hit["smiles"]) in have:
            continue
        try:
            made = controller.add_structure(hit["smiles"], hit["name"] if hit["source"] == "residue table" else "", "smiles",
                                            source=f"lookup ({hit['source']}) for {group['id']}: " + ", ".join(f"{ppm:.3f}" for ppm in group["ppm"]))
        except Exception:   # a structure the bridge cannot read is not listed
            continue
        have.add(_canonical(hit["smiles"]))
        group["proposed"] = made["id"]
        listed.append(store.put("candidate", dict(made, included=True, origin="lookup", evidence={"group": group["id"], "items": group["items"]})))
    with store.transaction():
        store.put(GROUPS, record)
    return listed
