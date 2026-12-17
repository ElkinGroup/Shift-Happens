"""One evidence table per compound: what each technique of a timepoint says of it, and one sentence that names them.

The sentence names each technique, as in "Seen by LC-MS (five ions agree); 1H consistent at ~1 %; below the HSQC's
reach". The table reads what
the analysis saved; it decides nothing. The result word stays the comparison's (``result_text``); the sentence says
which techniques carry it and which are silent.

Each technique says one of:
- **supports**: a signal of the compound's own is seen (a peak no other listed compound explains), the ¹H fit
  needs it to explain the spectrum, its ¹⁹F or ³¹P signals are seen and it alone among the listed compounds explains
  them, or its mass is seen in the LC-MS run;
- **consistent**: its signals have peaks nearby but none is its own, or the ¹H fit explains the spectrum with or
  without it;
- **silent**: the spectrum cannot show it (no signal predicted there, or too little of it for the spectrum's reach,
  ``knowns.reach``), or no ion of it is seen (not every compound ionizes);
- **against**: a signal of its own is missing, the ¹H fit gives it under 5 %, or ¹⁹F (or ³¹P, no signal in the range of
  its phosphorus type) rules it out.
"""
from __future__ import annotations

# How well established a listed compound is before any spectrum is read (the principle "one measured signal, one
# owner"): signals are given out in this order, and a compound keeps a word above "not found" only with a signal or a
# mass that no better-established compound explains. The medium (reaction solvent) and the internal standard first;
# then what the scheme names or the chemist drew, together with what the app's rules and tables make of it (a
# consumed starting material shares nearly every signal with its rule-made product, and ranking the one above the
# other gave the starting material its product's peaks on real timepoints); then proposals of a consultation.
ORIGIN_RANK = {"medium": 0, "scheme": 1, "rules": 1, "consultation": 2}
SCHEME_ROLES = ("Starting material", "Intended product", "Unreacted reagent", "Catalyst")


def origin(candidate, known=None) -> str:
    """Which ``ORIGIN_RANK`` class a listed compound belongs to. ``known``: ``knowns.tube_knowns`` (canonical SMILES
    of the tube's standards, reaction solvents and what the scheme draws)."""
    from .knowns import _canonical

    key = _canonical(candidate.get("smiles") or "") if candidate.get("smiles") else None
    source = str(candidate.get("source") or "")
    marks = f"{candidate.get('origin') or ''} {source}".lower()
    role = source.split("·")[-1].strip() if "·" in source else ""
    if key and known and key in set(known.get("standards", ())) | set(known.get("solvents", ())) \
            or source == "Internal standard" or role == "Reaction solvent":
        return "medium"
    if "consultation" in marks or "detailed analysis" in marks or "suggested by the analysis" in marks:   # a model's proposal, by either route (``detailed.ORIGINS``)
        return "consultation"
    if role in SCHEME_ROLES or candidate.get("origin") == "drawn" \
            or source in ("bundle", "manual", "set in the workbench") or key and key in set((known or {}).get("scheme", ())):
        return "scheme"
    return "rules"


def ranks(candidates, known=None) -> dict:
    """``{candidate id: ORIGIN_RANK}`` of the listed compounds; an entry that stands for a dropped duplicate
    (``stereo_duplicates``) ranks as the better of the two."""
    found = {candidate["id"]: ORIGIN_RANK[origin(candidate, known)] for candidate in candidates}
    for candidate in candidates:
        for twin in candidate.get("duplicates") or ():
            found[candidate["id"]] = min(found[candidate["id"]], ORIGIN_RANK[origin(twin, known)])
    return found


def _mirror(mol) -> str:
    """The canonical SMILES of a molecule's mirror image (every tetrahedral centre inverted)."""
    from rdkit import Chem

    image = Chem.Mol(mol)
    for atom in image.GetAtoms():
        if atom.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif atom.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return Chem.MolToSmiles(image)


def stereo_duplicates(candidates) -> list:
    """The listed compounds with one entry per compound. An entry without stereo marks and
    an entry of the same constitution that specifies them are one compound entered twice (a checklist's enaminone
    and a consultation's (E)-enaminone): the unmarked one is set aside (``included`` False, ``duplicate_of``) and the
    marked one carries it (``duplicates``), so it ranks as the better-established of the two. Where two or more
    marked entries are listed (cis and trans), the unmarked one is set aside only when they are every stereoisomer it
    leaves open. Two marked entries that are mirror images are one compound too (an achiral solvent cannot tell them
    apart); two that differ otherwise stay two compounds. Returns new records; the store is not changed."""
    from rdkit import Chem
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers

    def keys(smiles):
        mol = Chem.MolFromSmiles(smiles or "")
        if mol is None:
            return None, None
        flat = Chem.Mol(mol)
        Chem.RemoveStereochemistry(flat)
        return Chem.MolToSmiles(mol), Chem.MolToSmiles(flat)

    records = [dict(candidate) for candidate in candidates]
    groups = {}
    for record in records:
        if record.get("included", True) and record.get("smiles"):
            full, flat = keys(record["smiles"])
            if flat:
                groups.setdefault(flat, []).append((full != flat, full, record))
    def merge(keeper, record):
        record.update(included=False, duplicate_of=keeper["id"])
        keeper["duplicates"] = list(keeper.get("duplicates") or ()) + [
            {key: record.get(key) for key in ("id", "name", "source", "sources", "origin", "smiles", "kept")}]

    for flat, members in groups.items():
        # mirror images are one compound to NMR in an achiral solvent: the two drawn enantiomers of a trans ring
        seen = {}
        for specified, full, record in members:
            if specified:
                image = _mirror(Chem.MolFromSmiles(full))
                twin = seen.get(full) or seen.get(image)
                if twin is not None:
                    merge(twin, record)
                else:
                    seen[full] = record
        members = [member for member in members if member[2].get("included", True)]
        marked = [record for specified, _, record in members if specified]
        plain = [record for specified, _, record in members if not specified]
        if not marked or not plain:
            continue
        if len({full for specified, full, _ in members if specified}) > 1:   # every isomer it leaves open, up to its mirror image
            listed = {full for specified, full, _ in members if specified}
            from .diastereomers import buildable   # an isomer that cannot be built is never listed, and not waited for
            if not all({Chem.MolToSmiles(mol), _mirror(mol)} & listed for mol in EnumerateStereoisomers(Chem.MolFromSmiles(flat))
                       if buildable(Chem.MolToSmiles(mol))):
                continue
        for record in plain:
            merge(marked[0], record)
    return records


def formulas(candidates) -> dict:
    """``{candidate id: {"formula", "flat"}}``: the molecular formula and the canonical SMILES without stereo of each
    listed compound with a structure (for isomer twins, ``screening_workflow._twins``)."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    found = {}
    for candidate in candidates:
        mol = Chem.MolFromSmiles(candidate.get("smiles") or "")
        if mol is None:
            continue
        flat = Chem.Mol(mol)
        Chem.RemoveStereochemistry(flat)
        found[candidate["id"]] = {"formula": CalcMolFormula(mol), "flat": Chem.MolToSmiles(flat)}
    return found


def families(candidates) -> dict:
    """``{candidate id: family key}``: a compound and its other forms in the flask (``form_of``, the parent's canonical
    SMILES: boroxine and boronate of a boronic acid, an azine's BF3 adduct, a conjugate acid) share one key. A family is
    one compound for the verdict: a signal any form owns is the compound's, and forms never compete with each other or
    with the parent."""
    from .knowns import _canonical

    return {candidate["id"]: candidate.get("form_of") or (_canonical(candidate["smiles"]) if candidate.get("smiles") else candidate["id"])
            for candidate in candidates}


NAMES = {"1H": "¹H", "13C": "¹³C", "HSQC": "HSQC", "HMQC": "HSQC", "COSY": "COSY", "HMBC": "HMBC", "19F": "¹⁹F", "31P": "³¹P",
         "LC-MS": "LC-MS"}
ORDER = ("supports", "consistent", "silent", "against")
SAYS = {"supports": "Seen by {technique}", "consistent": "{technique} consistent", "silent": "{technique} silent",
        "against": "{technique} against"}
CONSISTENT_SHARE = .75   # of its predicted signals with a peak nearby, for a spectrum to be consistent with a compound


def _places(items):
    from .screening_workflow import pattern_position
    return ", ".join(f"{pattern_position(item['kind'], item['position'])}" for item in items[:2]) + " ppm"


def _pattern(kind, match, distinct):
    """(says, detail) of an HSQC, ¹³C, COSY or HMBC spectrum from the found / not-found rule's signals of this kind."""
    def of(state):
        return [item for item in (distinct.get(state) or []) if NAMES.get(item.get("kind")) == NAMES[kind]]

    if of("seen") and distinct.get("status") == "indistinguishable":   # matched, but the same signal is predicted for others
        others = distinct.get("shares_with_names") or []
        return "consistent", (f"its signal at {_places(of('seen'))} is also predicted for " + ", ".join(others[:2])
                              + (f" and {len(others) - 2} more" if len(others) > 2 else ""))
    if of("seen"):
        return "supports", f"its own signal at {_places(of('seen'))}"
    if of("missing"):
        return "against", f"no peak at its own signal, {_places(of('missing'))}"
    if of("near"):
        return "consistent", f"a peak lies near its own signal, {_places(of('near'))}"
    if match and match.get("total"):
        share = match["matched"] / match["total"]
        detail = f"{match['matched']} of {match['total']} predicted signals have a peak nearby"
        return ("consistent" if share >= CONSISTENT_SHARE else "silent"), detail + ("" if share >= CONSISTENT_SHARE else ", none of them its own")
    return "silent", "no signal of it predicted in this spectrum"


def _proton(fit):
    """(says, detail) of the ¹H spectrum from the ¹H fit. Under 5 % of the fitted mixture is an amount, not an absence:
    a compound another spectrum sees can be that little of a solvent-rich crude, so the ¹H spectrum is then silent."""
    call = (fit or {}).get("call")
    share = f"{100 * fit['low']:.0f}–{100 * fit['high']:.0f} % of the fitted mixture" if fit and fit.get("low") is not None else ""
    if call == "present":
        return "supports", f"the fit needs it, at {share}" if share else "the fit needs it"
    if call == "undetermined":
        return "consistent", f"at {share}" if share else "the fit explains the spectrum with or without it"
    if call == "absent":
        return "silent", "under 5 % of the fitted mixture, too little for the ¹H fit to judge"
    return "silent", "the ¹H spectrum could not be fitted"


def _heteronucleus(verdict, label):
    """(says, detail) of the ¹⁹F or ³¹P spectrum from that evidence of the compound (``row["fluorine"]``,
    ``row["phosphorus"]``)."""
    first = (verdict.get("text") or "").split(". ")[0].rstrip(".")
    if verdict.get("found"):
        return "supports", first
    if verdict.get("status") in ("fits", "measured"):
        return "consistent", first
    if verdict.get("status") == "ruled_out":
        return "against", first
    return "silent", first or f"the {label} spectrum cannot judge it"


def _lcms(entry):
    """(says, detail) of the LC-MS run from ``lcms.combine``'s entry for the compound."""
    best = next((item for item in (entry or {}).get("seen") or [] if item.get("mass") and item.get("chosen", True)), None)
    if best is None:
        return "silent", "no ion of its mass family above the background; not every compound ionizes"
    when = f" at {best['retention_time_min']:.2f} min" if best.get("retention_time_min") is not None else ""
    together = best.get("together") or 1
    other = best.get("alternative")
    fragment = best.get("fragment")   # seen through a group's in-source fragment (lcms.in_source_fragment)
    return "supports", f"its mass{when}" + (f" as the fragment {fragment['adduct']}" if fragment else "") + ", " + (
        f"{together} ions agree" if together > 1 else "one ion") + (
        f", but those ions read as M {other['neutral_mass']:.1f} doubly charged as well" if other else "")


def build(row, names, fragments, kinds, lcms_entry=None, reaches=None) -> dict:
    """The table from saved pieces (pure): ``row`` the comparison's row of the compound (None when not compared),
    ``kinds`` {experiment id: kind} of the timepoint's spectra, ``lcms_entry`` its ``lcms.combine`` entry (None
    without a run; ``{}`` when the run shows none of it), ``reaches`` {experiment id: ``knowns.reach``} to say why a
    spectrum is silent. ``{"verdict", "by": [{"technique", "says", "detail"}], "sentence"}``."""
    from .result_text import WORDS, result
    state, _ = result(row, names, fragments)
    distinct, by = (row or {}).get("distinct") or {}, []
    for experiment_id, kind in kinds.items():
        if kind not in NAMES or not row or not row.get("eligible", True):
            continue
        if kind == "1H":
            says, detail = _proton(row.get("mixture_fit"))
        elif kind in ("19F", "31P"):
            verdict = row.get("fluorine" if kind == "19F" else "phosphorus")
            if not verdict:
                continue
            says, detail = _heteronucleus(verdict, NAMES[kind])
        else:
            match = (row.get("patterns") or {}).get(experiment_id)
            if not (match or {}).get("total") and not any(NAMES.get(item.get("kind")) == NAMES[kind]
                                                          for state in ("seen", "near", "missing") for item in distinct.get(state) or []):
                continue   # it predicts no signal in this spectrum: nothing to say
            says, detail = _pattern(kind, match, distinct)
        reach = (reaches or {}).get(experiment_id)
        if says == "silent" and kind != "1H" and reach and reach.get("least_fraction") is not None:
            detail += f"; {reach['sentence'][0].lower()}{reach['sentence'][1:].rstrip('.')}"
        by.append({"technique": NAMES[kind], "says": says, "detail": detail})
    if lcms_entry is not None:
        says, detail = _lcms(lcms_entry)
        by.append({"technique": "LC-MS", "says": says, "detail": detail})
    seen, kept = set(), []   # one line per technique: the one that says most for the compound
    for item in sorted(by, key=lambda item: ORDER.index(item["says"])):
        if item["technique"] not in seen:
            seen.add(item["technique"])
            kept.append(item)
    sentence = "; ".join(SAYS[item["says"]].format(technique=item["technique"]) + f" ({item['detail']})" for item in kept)
    return {"verdict": WORDS[state], "by": kept, "sentence": (sentence[0].upper() + sentence[1:] + ".") if sentence else ""}


def saved(store, sample_id) -> dict:
    """The comparison the evidence tables of one timepoint are read from: the last one an analysis saved for it, else the
    newest saved; {} before any."""
    from .headless import LAST_SCREEN
    pointer = next((record for record in store.list(LAST_SCREEN) if record["id"] == sample_id), None)
    return (store.last("spectral-screen", id=pointer["screen_id"]) if pointer else None) or store.last("spectral-screen") or {}


def table(store, candidate_id, sample_id, reach=True, screen=None) -> dict:
    """The evidence table of one listed compound in one timepoint, read from the analysis saved for it (``screen``:
    ``saved(store, sample_id)`` when the caller has it already, as megabytes are decoded to read it). ``reach`` False
    leaves out why a spectrum is silent (``knowns.reach``: over a second for an HSQC, the most of what this costs)."""
    from . import knowns
    from .headless import run_settings
    from .ions import polarity_setting
    from .lcms import combine
    from .providers import load_settings
    if screen is None:
        screen = saved(store, sample_id)
    candidates = {item["id"]: item for item in store.list("candidate")}
    names = {key: item.get("name") or key for key, item in candidates.items()}
    row = next((item for item in screen.get("results", []) if item["candidate_id"] == candidate_id), None)
    experiments = {item["id"]: item for item in store.list("experiment")}
    kinds = {}
    for scan in screen.get("scans", []):
        experiment = experiments.get(scan.get("experiment_id"), {})
        if experiment.get("sample_id", sample_id) == sample_id:
            kinds[experiment["id"]] = scan.get("kind") or (experiment.get("isotopes") or [None])[0]
    for experiment in experiments.values():   # a 19F or 31P spectrum takes no part in the scans
        if experiment.get("sample_id") == sample_id and experiment.get("isotopes") in (["19F"], ["31P"]):
            kinds.setdefault(experiment["id"], experiment["isotopes"][0])
    settings = load_settings(store)
    run = run_settings(store, sample_id, settings)
    entry = None
    if run and (run.get("lcms_peaks") or run.get("observed_mz")) and candidates.get(candidate_id, {}).get("smiles"):
        combined = combine([(candidate_id, names[candidate_id], candidates[candidate_id]["smiles"])], {}, run.get("observed_mz") or (),
                           float(run.get("mz_tolerance_da", .3)), run.get("lcms_peaks") or (), polarity_setting(run))
        entry = combined["tiers"].get(candidate_id) or {}
    reaches = {experiment_id: knowns.reach(store, experiment_id) for experiment_id, kind in kinds.items() if kind not in ("19F", "31P") and reach}
    return build(row, names, screen.get("fragments"), kinds, entry, {key: value for key, value in reaches.items() if value})


def alternative_line(item) -> str:
    """One line under a compound for a proposal that shares its signals and has none of its own (``consult.alternatives``):
    "An alternative that shares its signals: N-methyl... (shares 1H 2.55, HSQC 3.25/51.0); its own: m/z 330.2 [M+H]+
    at 5.00 min, M 329.21." It has no card and no word: the compound keeps its own."""
    shares = ", ".join(item.get("shares") or [])
    own = item.get("own") or {}
    mass = f"M {own['mass']:.2f}" if own.get("mass") is not None else ""
    lcms = own.get("lcms") or "no LC-MS peak of its own"
    return (f"An alternative that shares its signals: {item.get('name') or item.get('smiles')}" + (f" (shares {shares})" if shares else "")
            + f"; its own: {lcms}" + (f", {mass}" if mass else "") + ".")
