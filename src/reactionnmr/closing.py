"""The app's checks of a submitted report, and the merge of the parallel Analysis's worker
entries into one report (plan B5) with the app's draft of its mass balance (``balance_draft``).

Before: the first report kept got one reply about unused 1H regions, and the next submission was final; minor
compounds got no 2D follow-up although the evidence lay in the workspace, and a tert-butyl singlet on the flank of the
standard's line was given to the standard or left unowned in 3 of 5 runs. Now, when the first complete report is kept,
the app answers with one digest (``checks``): ``assign`` on every structure, the maps and other tubes at the signals
of each compound held possible and of each unknown, flags (an HSQC carbon far from every carbon of the compounds that
claim its 1H signal, a signal two found compounds claim without saying it is shared, a compound whose own signals give
amounts apart, a word that differs from the app's rule) and the 1H regions no entry uses. The run goes on
(``detailed.DetailedAnalysis._submit``) while an item from ``UNUSED_SNR`` times the noise or ``UNUSED_SHARE`` of the
free 1H area is open (``required``), until a round answers none (``answered``).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

UNUSED_SHARE, UNUSED_SNR = .02, 50.   # an item about a signal must be answered from this share of the free 1H area or this height
UNUSED_LCMS_SHARE = .05   # on chromatography/MS-only runs, an unclaimed peak >= 5% UV or TIC share holds the run
# An HSQC carbon this far from every carbon the compounds that claim its 1H signal assign is flagged. Both are measured on
# one sample, so they agree within the map's resolution (0.3-0.6 ppm); the plan's 3 ppm missed its own case: the
# tert-butyl ether singlet's carbon is 28.42, the standard's methyl carbon 31.4 (2.98 apart).
CARBON_PPM = 2.
OWNED_H, OWNED_C = .01, .3   # an owners key of a cross-peak covers the C-H table's row this close (its id prints 2 and 1 decimals)
SPREAD = .15        # a found compound whose own signals give amounts further apart than this, as a share of the lowest
MOST_REGIONS = 25   # unused 1H regions listed one by one; the rest are summed
MOST_COLUMNS = 15   # signals whose map columns digest part 2 prints, the largest
MOST_POSITION_LINES = 40   # lines of digest part 1
MOST_UNKNOWNS = 6   # unknowns the draft mass balance names one by one
MOST_PER_MAP = 3    # maxima per map in a signal's column (digest part 2): at 6, 41 signals of a crowded crude took 16,000 characters
FOUND = ("certain", "probable")
SIGNAL_KINDS = ("unused", "hsqc", "shared", "lcms")   # items about a signal: they hold the run while large; the others are said once
OWNER_WORDS = ("13C satellite", "artifact", "solvent")
HEAD = re.compile(r"^(C\d+) (\S+(?: x\d+)?) \(bonded to [^)]*\): predicted 13C ([\d.]+|none)(?:, 1H ([\d.]+))?(?:: (no .*))?$")
CANDIDATE = re.compile(r"^\s+HSQC ([\d.]+) / ([\d.]+)(?: \[(M\d+)\])?:")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def required(item: dict) -> bool:
    """Whether an item holds the run until it is answered: one about a signal, from ``UNUSED_SNR`` times the noise
    (scaled on high-SNR 1D-only spectra) or ``UNUSED_SHARE`` of the free 1H area, or ``UNUSED_LCMS_SHARE`` on
    chromatography/MS-only runs."""
    if item["kind"] == "lcms":
        return (item.get("share") or 0.) >= UNUSED_LCMS_SHARE
    min_snr = float(item.get("min_snr") or UNUSED_SNR)
    return item["kind"] in SIGNAL_KINDS and ((item.get("size") or 0.) >= min_snr or (item.get("share") or 0.) >= UNUSED_SHARE)


def answered(before: list[dict], after: list[dict]) -> list[dict]:
    """The items of an earlier round that hold the run (``required``) and that the new report answers: no item of the
    same kind stands at the same place in its checks (an unused region where the new one overlaps it)."""
    def same(one, other):
        if one["kind"] != other["kind"]:
            return False
        if one["kind"] == "unused":
            return one["ppm"][0] <= other["ppm"][1] and other["ppm"][0] <= one["ppm"][1]
        return one["id"] == other["id"]
    return [item for item in before if required(item) and not any(same(item, other) for other in after)]


def _entries(report: dict) -> list[tuple[str, dict]]:
    """(kind, entry) of each compound (absent ones left out), set and unknown of a report in the submitted form."""
    return [(kind, entry) for key, kind in (("compounds", "compound"), ("sets", "set"), ("unknowns", "unknown"))
            for entry in report.get(key) or [] if isinstance(entry, dict) and entry.get("confidence") != "absent"]


def _first(text) -> float | None:
    found = NUMBER.search(str(text or ""))
    return float(found.group()) if found else None


def _holds(entry: dict, items: dict) -> dict:
    """{table id: whether the entry says it is shared} of the 1H signals an entry holds: those it names, and for a 1H
    assignment that names none, the table entry nearest its shift within ``analysis_helper.NEAREST_PPM``."""
    from . import analysis_helper
    held = {key: False for key in analysis_helper._named(entry) & set(items)}
    for given in entry.get("assignments") or []:
        if not isinstance(given, dict) or "1H" not in str(given.get("nucleus")):
            continue
        key = str(given.get("signal") or "").strip().upper()
        if key not in items:
            shift = _first(given.get("shift"))
            near = min(items.values(), key=lambda item: abs(item["ppm"] - shift), default=None) if shift is not None else None
            key = near["id"] if near is not None and abs(near["ppm"] - shift) <= analysis_helper.NEAREST_PPM else ""
        if key:
            held[key] = held.get(key, False) or given.get("shared") is True
    return held


def _hydrogens(text) -> float | None:
    found = re.findall(r"(\d+(?:\.\d+)?)\s*H\b", str(text or ""))
    return float(found[-1]) if found else None


def _structures(report: dict) -> list[tuple[str, str]]:
    """(name, SMILES) of every structure the report holds present: each compound and each set's members."""
    made = []
    for kind, entry in _entries(report):
        if kind == "compound" and entry.get("smiles"):
            made.append((str(entry.get("name") or entry["smiles"]), str(entry["smiles"])))
        elif kind == "set":
            made += [(str(member.get("name") or member.get("smiles")), str(member["smiles"])) for member in entry.get("members") or []
                     if isinstance(member, dict) and member.get("smiles")]
    return made


def _positions(store, data, report: dict) -> list[str]:
    """Digest part 1: ``assign`` on every structure (the predicted shifts order the candidates): the positions the maps
    and the 13C show nothing near, and cross-peaks that are the nearest candidate of positions of two structures."""
    from . import analysis_helper, consult_tools
    lines, nearest, failed = [], {}, ""
    for kind, entry in _entries(report):
        said = analysis_helper._assigned(entry) if kind == "compound" else ""
        if said:
            lines.append(f"  {said} in the report")
    for name, smiles in _structures(report):
        try:
            text = consult_tools.assign(store, data, smiles, brief=True)
        except Exception as error:   # one structure the predictor will not take: said, the others go on
            lines.append(f"  {name}: assign failed ({error})")
            continue
        said = text.splitlines()
        if len(said) < 3:   # no prediction on this computer, no spectrum, or a structure it could not read
            failed = failed or text
            continue
        empty, position = [], None
        for line in said[2:]:
            head, candidate = HEAD.match(line), CANDIDATE.match(line)
            if head:
                position = head.group(1)
                if head.group(5):
                    hydrogen = f", 1H {head.group(4)}" if head.group(4) else ""
                    empty.append(f"{position} {head.group(2)} (13C {head.group(3)}{hydrogen} predicted)")
            elif candidate and position:
                nearest.setdefault((candidate.group(1), candidate.group(2), candidate.group(3) or ""), {}).setdefault(name, position)
                position = None   # the first candidate of a position only
        if empty:
            lines.append(f"  {name}: nothing measured near " + "; ".join(empty))
    for (h, c, signal), held in nearest.items():
        if len(held) > 1:
            lines.append(f"  HSQC {h} / {c}" + (f" [{signal}]" if signal else "") + " is the nearest cross-peak of "
                         + " and ".join(f"{name} {position}" for name, position in held.items()))
    if failed:
        lines.append(f"  assign: {failed}")
    if len(lines) > MOST_POSITION_LINES:   # a crude of twenty structures: the digest stays readable
        lines = lines[:MOST_POSITION_LINES] + [f"  and {len(lines) - MOST_POSITION_LINES} more lines: run assign on a structure for its own"]
    return lines


def _maps(folder, report: dict, items: dict) -> list[str]:
    """Digest part 2: every map's maxima in the 1H columns of the signals of each compound held possible and of each
    unknown, the ``MOST_COLUMNS`` largest, and the other tubes at their shifts (``app.open_pass``, run by the
    workspace's own Python)."""
    from . import consult_tools
    held = {key for kind, entry in _entries(report) if kind == "unknown" or entry.get("confidence") == "possible" for key in _holds(entry, items)}
    largest = sorted(held, key=lambda key: -(items[key].get("snr") or 0.))[:MOST_COLUMNS]
    wanted = sorted(largest, key=lambda key: -items[key]["ppm"])
    if not wanted:
        return []
    try:
        printed = consult_tools.run_code(folder, f"import app\nprint(app.open_pass({wanted!r}, most={MOST_PER_MAP}))")
    except ValueError as error:
        return [f"  open_pass failed: {error}"]
    left = len(held) - len(wanted)
    return (["  " + line for line in printed.splitlines() if not line.startswith("The code ran")]
            + ([f"  and {left} smaller signals: app.open_pass([...]) gives theirs"] if left else []))


def _flags(folder, report: dict, proton: dict) -> list[dict]:
    """Digest part 3, as items: HSQC carbons far from their compounds' carbons, double claims not marked shared,
    own-signal amounts apart, words that differ from the app's rule."""
    from . import analysis_helper, analysis_report, consult_tools
    items = {item["id"]: item for item in proton["items"]}
    entries = _entries(report)
    holds = [_holds(entry, items) for _, entry in entries]
    windows = [analysis_helper._claimed(entry, items, proton["mhz"])[1] for _, entry in entries]
    flags = []

    def size(key):
        return (items.get(key) or {}).get("snr")

    table = analysis_helper._read(folder, "ch_table.json") or {}
    # a cross-peak given an owner in report.json's owners, by the flag's id or as map_table prints it ("3.270 | 35.5")
    owned = [found for key in (report.get("owners") or {} if isinstance(report.get("owners"), dict) else {})
             if (found := analysis_helper._map_key(key))]
    for row in table.get("rows") or []:
        if row.get("c") is None or row.get("residue") or any(abs(row["h"] - h) <= OWNED_H and abs(row["c"] - c) <= OWNED_C for h, c in owned):
            continue
        claim = [place for place, (_, entry) in enumerate(entries) if row.get("signal") in holds[place]
                 or any(min(window) <= row["h"] <= max(window) for window in windows[place])]
        carbons = [(entries[place][1].get("name"), value) for place in claim for given in entries[place][1].get("assignments") or []
                   if isinstance(given, dict) and "13C" in str(given.get("nucleus")) and (value := _first(given.get("shift"))) is not None]
        if not carbons:
            continue
        gap = min(abs(row["c"] - value) for _, value in carbons)
        if gap > CARBON_PPM:
            names = list(dict.fromkeys(name for name, _ in carbons))
            tag = f" [{row['signal']}]" if row.get("signal") else ""
            flags.append({"id": f"hsqc {row['h']:.2f}/{row['c']:.1f}", "kind": "hsqc", "ppm": [round(row["h"], 3)] * 2, "size": size(row.get("signal")),
                          "text": f"HSQC {row['h']:.2f} / {row['c']:.1f}{tag} lies on a 1H signal of {' and '.join(names)}, but its carbon is "
                                  f"{gap:.1f} ppm from every carbon they assign: another compound's, or a carbon not yet assigned"})
    for key, item in items.items():
        claims = [(entries[place][1].get("name"), holds[place][key]) for place in range(len(entries))
                  if key in holds[place] and entries[place][0] in ("compound", "set") and entries[place][1].get("confidence") in FOUND]
        if len(claims) > 1 and not all(shared for _, shared in claims):
            flags.append({"id": f"shared {key}", "kind": "shared", "ppm": sorted(item["range_ppm"]), "size": item.get("snr"),
                          "text": f"{key} ({item['ppm']:.3f}) is claimed by {' and '.join(name for name, _ in claims)}; "
                                  + ("only " + ", ".join(name for name, shared in claims if shared) + " says" if any(shared for _, shared in claims)
                                     else "none says") + " it is shared"})
    # amounts as app.amounts gives them: the median of the three baselines on the measured array
    x = proton["x"]
    y = np.load(Path(folder) / f"{proton['label']}.npy")
    sigma = next(float(entry["noise"]) for entry in analysis_helper._read(folder, "spectra.json")["spectra"] if entry["label"] == proton["label"])
    for place, (kind, entry) in enumerate(entries):
        if kind != "compound" or entry.get("confidence") not in FOUND:
            continue
        own = {}
        for given in entry.get("assignments") or []:
            key = next(iter(_holds({"assignments": [given]}, items)), None) if isinstance(given, dict) else None
            hydrogens = _hydrogens(given.get("shift")) if key else None
            if (key and hydrogens and not holds[place][key] and not items[key].get("flank_of")   # a flank's integral is half wing
                    and not any(key in other for number, other in enumerate(holds) if number != place)):
                own[key] = own.get(key, 0.) + hydrogens
        if len(own) < 2:
            continue
        windows = [tuple(sorted(items[key]["range_ppm"])) for key in own]
        areas = np.median([[area for _, _, area, _ in consult_tools.window_areas(x, y, sigma, windows, baseline, proton["label"])]
                           for baseline in analysis_helper.BASELINES], axis=0)
        per = {key: float(area) / hydrogens for key, hydrogens, area in zip(own, own.values(), areas)}
        low = min(per.values())
        if low > 0 and max(per.values()) / low - 1 > SPREAD:
            middle = sorted(per.values())[len(per) // 2]
            flags.append({"id": f"spread {entry.get('name')}", "kind": "spread", "ppm": [min(items[key]["ppm"] for key in own), max(items[key]["ppm"] for key in own)],
                          "size": None, "text": f"{entry.get('name')}: its own signals give amounts {100 * (max(per.values()) / low - 1):.0f} % apart "
                                                f"(per hydrogen, the median of the three baselines, to the median signal: "
                                                + ", ".join(f"{key} {value / middle:.2f}" for key, value in per.items()) + ")"})
    for kind, entry in entries:
        if kind not in ("compound", "set") or entry.get("confidence") not in FOUND + ("possible",):
            continue
        word = analysis_report.rule_word(entry, report, {"spectra": [{"items": proton["items"]}]})
        if word != entry.get("confidence"):
            flags.append({"id": f"word {entry.get('name')}", "kind": "word", "ppm": None, "size": None,
                          "text": f"{entry.get('name')}: you hold it {entry.get('confidence')}, the app's rule gives {word} from its rests_on "
                                  f"({', '.join(entry.get('rests_on') or []) or 'none'}) and its own signals: add the evidence that is "
                                  "missing, or leave it"})
    return flags


def _lcms_unused(folder, report: dict) -> list[dict]:
    """Unclaimed non-background chromatography/MS components in lcms_*.json for MS-only closing checks."""
    import json
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    folder = Path(folder)
    files = sorted(folder.glob("lcms_*.json"))
    if not files:
        return []
    entries = _entries(report)
    owners = {str(k).strip().lower(): v for k, v in (report.get("owners") or {}).items()} if isinstance(report.get("owners"), dict) else {}
    claimed_rts: list[float] = []
    claimed_masses: list[float] = []
    for _, entry in entries:
        for a in entry.get("assignments") or []:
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
        for smi in ([entry.get("smiles")] + [mb.get("smiles") for mb in entry.get("members") or [] if isinstance(mb, dict)]):
            if smi:
                mol = Chem.MolFromSmiles(str(smi))
                if mol is not None:
                    claimed_masses.append(float(Descriptors.ExactMolWt(mol)))
    for key in owners:
        m = re.search(r"(\d+(?:\.\d+)?)", key)
        if m and ("lcms" in key or "gcms" in key or "min" in key or "chrom" in key):
            claimed_rts.append(float(m.group(1)))
    found = []
    try:
        doc = json.loads(files[0].read_text(encoding="utf-8"))
    except Exception:
        return []
    for c in doc.get("components") or []:
        if c.get("background") or c.get("contaminant"):
            continue
        rt = float(c.get("minutes") or 0.0)
        mass = c.get("neutral_mass")
        share = c.get("uv_share") if c.get("uv_share") is not None else c.get("tic_share")
        if any(abs(rt - crt) <= 0.06 for crt in claimed_rts):
            continue
        if isinstance(mass, (int, float)) and any(abs(float(mass) - cm) <= 0.4 for cm in claimed_masses):
            continue
        found.append({"id": f"lcms {rt:.2f}", "kind": "lcms", "ppm": None, "size": None,
                      "share": float(share or 0.0), "text": c.get("line") or f"{rt:.2f} min"})
    found.sort(key=lambda item: -(item.get("share") or 0.0))
    return found


def checks(folder, report: dict, store, data: dict | None = None, said=()) -> tuple[str, list[dict]]:
    """(the digest text sent to Claude, the open items) of a report in the submitted form, checked against the
    workspace in ``folder``. Each item ``{"id", "kind" ("unused", "hsqc", "shared", "spread", "word" or "lcms"), "ppm": [low,
    high] (None for a word/lcms), "size": height over the noise of its signal (None for a compound's flag), "share": of the
    free 1H area (unused regions) or UV/TIC area (lcms), "text"}``. ``data``: the experiment's packet (``consult.packet``) where the caller
    holds it; ``said``: ids of items said in an earlier round, of which those that never hold the run (``required``)
    are left out. Items that hold the run are marked "*" in the digest."""
    from . import analysis_helper, analysis_report
    if data is None:
        from . import consult
        data = consult.packet(store)
    proton = analysis_helper._proton_or_none(folder)
    if proton is None:
        # Chromatography / MS-only (or non-1H) workspace: run word checks + chromatography/MS peak coverage checks
        no_nmr = not bool(data.get("spectra"))
        table = {"spectra": [], "no_nmr": no_nmr}
        flags = []
        for kind, entry in _entries(report):
            if kind not in ("compound", "set") or entry.get("confidence") not in FOUND + ("possible",):
                continue
            word = analysis_report.rule_word(entry, report, table)
            if word != entry.get("confidence"):
                item = {"id": f"word {entry.get('name')}", "kind": "word", "ppm": None, "size": None,
                        "text": f"{entry.get('name')}: you hold it {entry.get('confidence')}, the app's rule gives {word} from its rests_on "
                                f"({', '.join(entry.get('rests_on') or []) or 'none'}) and its own signals: add the evidence that is "
                                "missing, or leave it"}
                if item["id"] not in set(said):
                    flags.append(item)
        found = _lcms_unused(folder, report)
        mark = lambda item: "* " if required(item) else "  "   # noqa: E731
        lines = ["The app's checks of report.json (chromatography / MS-only workspace):"]
        if report.get("unmerged"):
            lines += ["0. Entries the app could not take into the report (put each right in report.json):"]
            lines += [f"  {item.get('kind')} {(item.get('entry') or {}).get('name') or ''}: {item.get('why')}" for item in report["unmerged"]]
        lines += ["1. Flags:"] + ([f"{mark(item)}[{item['id']}] {item['text']}" for item in flags] or ["  none"])
        lines.append(f"2. Chromatography/MS components no entry uses ({len(found)}), largest first:")
        lines += [f"{mark(item)}[{item['id']}] {item['text']}" for item in found[:MOST_REGIONS]] or ["  none"]
        lines.append(f"Answer every item marked * (>= {100 * UNUSED_LCMS_SHARE:g} % UV or TIC share): under a compound/set "
                     "with its retention time & ions, as an unknown, or in report.json's \"owners\" as "
                     "{\"lcms <rt>\": \"solvent\" | \"artifact\" | \"residue\"}.")
        return "\n".join(lines), flags + found
    items = {item["id"]: item for item in proton["items"]}
    spectra = data.get("spectra") or []
    one_d_only = bool(spectra) and all((spec.get("dimension") or 1) == 1 and (spec.get("isotopes") or ["1H"]) == ["1H"] for spec in spectra)
    max_analyte_snr = max((float(item.get("height_snr") or 0.) for item in proton["items"]
                           if not item.get("solvent") and not item.get("satellite")), default=0.)
    eff_snr = min(500., max(UNUSED_SNR, 0.005 * max_analyte_snr)) if one_d_only else UNUSED_SNR
    x_min = float(proton["x"].min()) if len(proton["x"]) else -1.0
    regions, made = analysis_helper._unused(folder, report)
    found = [{"id": f"unused {region['ppm']:.3f}", "kind": "unused", "ppm": [region["low"], region["high"]], "size": region["height_snr"],
              "share": region["area_share"],
              "min_snr": 1e9 if (region["low"] <= x_min + 0.20 and region["high"] < -0.25 and region["area_share"] < 0.03 and not region["ids"]) else eff_snr,
              "text": f"{region['ppm']:.3f} ({region['low']:.3f}-{region['high']:.3f}): {region['height_snr']:.0f}x noise, "
                      f"{100 * region['area_share']:.2f} % [{', '.join(region['ids']) or 'no table entry'}]: "
                      + analysis_helper._why(region)}
             for region in regions]
    flags = [item for item in _flags(folder, report, proton) if required(item) or item["id"] not in set(said)]
    mark = lambda item: "* " if required(item) else "  "   # noqa: E731
    lines = ["The app's checks of report.json:"]
    if report.get("unmerged"):
        lines += ["0. Entries the app could not take into the report (put each right in report.json):"]
        lines += [f"  {item.get('kind')} {(item.get('entry') or {}).get('name') or ''}: {item.get('why')}" for item in report["unmerged"]]
    lines += ["1. assign on each structure:"] + (_positions(store, data, report) or ["  every position has a measured candidate"])
    shown = _maps(folder, report, items)
    if shown:
        lines += ["2. The maps and other tubes at the signals of the compounds held possible and of the unknowns:"] + shown
    lines += ["3. Flags:"] + ([f"{mark(item)}[{item['id']}] {item['text']}" for item in flags] or ["  none"])
    lines.append(f"4. 1H regions no entry uses ({len(regions)}, {100 * sum(region['area_share'] for region in regions):.1f} % of the free 1H area; "
                 f"{made['flanks']} slopes of lines held and {len(made['satellites'])} 13C satellites left out), largest first:")
    lines += [f"{mark(item)}[{item['id']}] {item['text']}" for item in found[:MOST_REGIONS]]
    if len(found) > MOST_REGIONS:
        rest = found[MOST_REGIONS:]
        lines.append(f"  and {len(rest)} smaller ({100 * sum(item['share'] for item in rest):.2f} % together)"
                     + (", " + ", ".join(f"[{item['id']}]" for item in rest if required(item)) + " marked" if any(required(item) for item in rest) else ""))
    lines.append(f"Answer every item marked * ({UNUSED_SNR:g}x the noise or {100 * UNUSED_SHARE:g} % of the free 1H area): under a found compound "
                 "with the new evidence, as an unknown with what was tried, or in report.json's \"owners\" as {\"<signal id, ppm or the "
                 "item's id as printed in brackets>\": "
                 f"\"{OWNER_WORDS[0]}\" | \"{OWNER_WORDS[1]}\" | \"{OWNER_WORDS[2]}\"}}. The others are for your judgment. The run ends when every "
                 "marked item is answered, or when a submission answers none.")
    return "\n".join(lines), flags + found


def _span(low: float, high: float) -> str:
    return f"{low:.2g}" if f"{low:.2g}" == f"{high:.2g}" else f"{low:.2g}-{high:.2g}"


def balance_draft(report: dict, store) -> str:
    """The app's draft of a merged report's ``mass_balance``, marked as the app's, "" where it has nothing to count:
    for each starting material of the scheme, the units of it that the report's compounds and sets with an amount hold
    (``consult_tools._units_held``, as the unit_ledger tool counts them: a compound that holds two counts twice; the
    unit and the solvents, standard and contaminants left out), summed over the ranges as given, and the share of the
    loading where the conditions give it and the standard's amount; then the unknowns' amounts, which no structure
    lets it count. Where the missing material went is left to the lead.

    Why: leads of the parallel Analysis spent minutes after the merge writing the mass balance and next
    experiments; their balances were these sums, worked out by hand. The app's
    next-experiment advice (``next_experiment``) answers what the spectra-only comparison left open before the
    Analysis, not the report's unknowns, sets and missing material (nothing on one of the three crudes), so
    ``next_experiments`` is not drafted."""
    from rdkit import Chem

    from . import consult_tools, detailed
    from .batch import loading_mmol, standard_mmol
    reaction = (store.list("reaction") or [{}])[-1]
    inputs = [text for text in dict.fromkeys(reaction.get("reactants") or []) if text and Chem.MolFromSmiles(text) is not None]
    unit = str(report.get("unit") or "").strip()
    counted = []   # (name, SMILES, low, high)
    for key in ("compounds", "sets"):
        for entry in report.get(key) or []:
            span = detailed.amount_range(entry.get("amount")) if isinstance(entry, dict) else None
            members = [member for member in entry.get("members") or [] if isinstance(member, dict)] if key == "sets" and span else []
            smiles = str((members[0] if members else entry).get("smiles") or "") if span else ""
            if (smiles and Chem.MolFromSmiles(smiles) is not None and entry.get("confidence") != "absent" and entry.get("role") != detailed.MEDIUM_ROLE
                    and str(entry.get("name") or "").strip().lower() != unit.lower()):
                counted.append((detailed._short(str(entry.get("name") or smiles)), smiles, *span))
    if not inputs or not counted:
        return ""
    names = {Chem.CanonSmiles(item["smiles"]): item.get("name") for item in store.list("candidate") if Chem.MolFromSmiles(item.get("smiles") or "") is not None}
    conditions = reaction.get("conditions") or ""
    standard, loading = standard_mmol(conditions), loading_mmol(conditions)
    parts = []
    for substrate in inputs:
        terms = [(name, low, high, count) for name, smiles, low, high in counted if (count := consult_tools._units_held(substrate, smiles, inputs))]
        name = detailed._short(names.get(Chem.CanonSmiles(substrate)) or substrate)
        if not terms:
            parts.append(f"{name} units: in no compound with an amount")
            continue
        low, high = sum(low * count for _, low, _, count in terms), sum(high * count for _, _, high, count in terms)
        share = (f", {_span(100 * low * standard / loading, 100 * high * standard / loading)} % of the {loading:g} mmol charged"
                 if standard and loading else "")
        parts.append(f"{name} units: " + " + ".join((f"{count} x " if count > 1 else "") + f"{term} ({_span(least, most)})" for term, least, most, count in terms)
                     + f" = {_span(low, high)}{share}")
    unknowns = [(detailed._short(str(entry.get("name") or "unknown")), span) for entry in report.get("unknowns") or []
                if isinstance(entry, dict) and (span := detailed.amount_range(entry.get("amount")))]
    left = ("Not counted, no structure: " + ", ".join(f"{name} ({_span(*span)})" for name, span in unknowns[:MOST_UNKNOWNS])
            + (f" and {len(unknowns) - MOST_UNKNOWNS} more" if len(unknowns) > MOST_UNKNOWNS else "") + ". ") if unknowns else ""
    return (f"App draft from the merged entries' amounts, mol per mol of {unit or 'the unit'}: " + "; ".join(parts) + ". " + left
            + "What is missing and where it went: not drafted.")


def merge(entries: list[dict], basis: dict, store) -> dict:
    """A report in the submitted form from the parallel Analysis's worker entries (``[{"kind", "entry", ...}]``, kind
    "compound", "set", "unknown" or "absent"), each read by ``analysis_report.read_entry``: ``unit`` and ``axis_note``
    from the lead's ``basis``; an entry the reader refuses, or a structure an earlier entry already holds, goes under
    ``unmerged`` with the reason (``checks`` says them first); ``app_rows`` names the rows the app keeps of its own
    (residual NMR solvent, water, TMS, grease: ``analysis_report._owned`` adds them when the report is kept)."""
    from . import analysis_report, detailed
    from .common_impurities import BACKGROUND_SOURCE
    report = {"unit": str(basis.get("unit") or "").strip(), "axis_note": str(basis.get("offsets") or "").strip(),
              "compounds": [], "sets": [], "unknowns": [], "absent": [], "unmerged": []}
    lists = {"compound": "compounds", "set": "sets", "unknown": "unknowns", "absent": "absent"}
    seen = {}
    for given in entries:
        kind = given.get("kind")
        if kind not in lists:
            report["unmerged"].append({"kind": kind, "entry": given.get("entry"), "why": f"no kind of entry {kind!r}"})
            continue
        made, why = analysis_report.read_entry(given.get("entry"), kind)
        if made is None:
            report["unmerged"].append({"kind": kind, "entry": given.get("entry"), "why": why})
            continue
        smiles = [made.get("smiles")] if kind in ("compound", "absent") else [member.get("smiles") for member in made.get("members") or []] if kind == "set" else []
        twice = next((seen[value] for value in smiles if value and value in seen), None)
        if twice:
            report["unmerged"].append({"kind": kind, "entry": made, "why": f"the same structure as {twice}, which the report holds"})
            continue
        seen.update({value: made.get("name") for value in smiles if value})
        report[lists[kind]].append(made)
    report["app_rows"] = [{"name": candidate.get("name") or candidate.get("smiles"), "smiles": detailed._canonical(candidate.get("smiles")) or candidate.get("smiles")}
                          for candidate in store.list("candidate") if str(candidate.get("source") or "").startswith(BACKGROUND_SOURCE)
                          and candidate.get("known_word") and candidate.get("included", True)]
    return report
