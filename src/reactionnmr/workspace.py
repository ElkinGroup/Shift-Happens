"""The Analysis's workspace and first message: what the app prepares before the model starts, with no conclusions.

``build`` writes one folder the model's code runs in (``consult_tools.run_code``): every spectrum of every timepoint
and reference tube as arrays on the axis the app compares on, with what the medium's subtraction left of each 1H and
13C spectrum (``consult_tools._code_folder``), the typed signal table, the C-H table of the 2D maps, each LC-MS run's
components and raw traces, the scheme with what was charged, the residue table in the sample's NMR solvent, and in a
file of its own the app's own no-model reading, labelled as its guess. ``app.py`` makes the app's readers importable
there (``analysis_helper``) and draws overview.png, the whole 1H for the first request. ``brief`` is the first message:
what the sample is, what was measured, the files and the helper's functions in a line each, and the tables every run
read in its first turns, in a line per entry.

The folder holds copies of the chemist's data and no path to the experiment; the run deletes it when it ends.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

SHIM = ('"""The app\'s library for this workspace: help(app) lists it."""\n'
        "from reactionnmr.analysis_helper import *  # noqa: F401,F403\n"
        "from reactionnmr.analysis_helper import __all__, __doc__  # noqa: F401\n")
GUESS = ("The app's own reading of this experiment, made with no model before the Analysis: its words and amounts for the "
         "listed compounds, the owners its rules gave signals, the compounds its peak picking matched, and what Quick "
         "analysis said if it ran. A guess to be checked against the data, never evidence.")
TARGET_CHARS = 30_000   # the first message's length the brief is built for (measured in tests): with the tables a run read in
                        # its first turns, 12,000 to 25,000 characters on four real crudes


def _timepoint(text) -> str:
    """"T2" of a packet's timepoint "T2 (reference: ...)"."""
    return str(text or "T1").split()[0]


def _write(folder: Path, name: str, value) -> bool:
    """Write ``name`` whole: a reader (the run's code, while ``add_comparison`` writes) never sees half a file. True
    when its content changed."""
    path, text = Path(folder) / name, json.dumps(value, indent=1, default=str)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return False
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
    return True


def _places(store, data) -> tuple[str | None, dict, dict, str]:
    """(the analyzed sample, {experiment id: sample}, {sample: "T2"}, the analyzed timepoint) of a packet."""
    sample = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    samples = {item["id"]: item.get("sample_id") for item in store.list("experiment")}
    timepoints = {samples.get(spectrum["experiment_id"]): _timepoint(spectrum["timepoint"]) for spectrum in data["spectra"]}
    timepoints.update({run["sample_id"]: _timepoint(run["timepoint"]) for run in data["lcms"]})
    return sample, samples, timepoints, timepoints.get(sample, "T1")


def _listed(store, data) -> dict:
    candidates = {item["id"]: item for item in store.list("candidate")}
    return {item["label"]: {"id": item["id"], "name": candidates[item["id"]].get("name") or "", "smiles": item["smiles"], "role": item["role"]}
            for item in data["listed"]}


def _has_metal(store, data: dict) -> bool:
    """Whether the scheme, listed compounds, or conditions mention a d-/f-block or main-group metal."""
    from rdkit import Chem
    from .adapters.structures import _ALL_METALS
    reaction = data.get("reaction") or {}
    smiles_all = [*(reaction.get("reactants") or []), *(reaction.get("reagents") or []), *(reaction.get("products") or []),
                  *(item.get("smiles") or "" for item in data.get("listed") or [])]
    for smi in smiles_all:
        if not smi:
            continue
        mol = Chem.MolFromSmiles(str(smi), sanitize=False)
        if mol is not None and any(a.GetAtomicNum() in _ALL_METALS for a in mol.GetAtoms()):
            return True
    import re
    # no metal: a lamp's power ("40 W"), a polymer's molar mass ("Mn 5000") and the drying agent of a workup
    cond = re.sub(r"\d\s?W\b(?!\()|\bMn(?:\s*[=~]\s*|\s+)\d{3}|\bMgSO4\b", " ", str(reaction.get("conditions") or ""))
    return bool(re.search(r"(?<![A-Za-z])(Ir|Ru|Pd|Ni|Cu|Co|Fe|Rh|Pt|Au|Ag|Mn|Cr|Zn|Sn|Mo|W|Ti|Zr|Li|Mg|Al)(?![a-z])", cond))


def _ch_table(store, sample, data, labels, has_metal: bool = False) -> dict:
    """The C-H table (``connectivity.read``) without rows no C-H group could make (``_possible``), its keys sorted as
    the store keeps them: a table read from the store and one just made write the same bytes."""
    from . import connectivity
    table = connectivity.read(store, sample, data, labels)
    dropped = [row for row in (table or {}).get("rows") or [] if not _possible(row, has_metal)]
    if dropped:
        table = dict(table, rows=[row for row in table["rows"] if _possible(row, has_metal)],
                     dropped=[f"{row['h']:.2f} / {row['c']:.1f}" for row in dropped])
    return json.loads(json.dumps(table or {}, sort_keys=True, default=str))


AHEAD_KEPT = 2   # experiments whose workspace made ahead is kept in the temporary folder (a crude's is about 400 MB)


def _ahead(store) -> Path:
    """Where the workspace made ahead of the experiment in ``store`` is kept: the temporary folder, one per experiment."""
    import hashlib
    import tempfile
    return Path(tempfile.gettempdir()) / "shift-happens-ahead" / hashlib.sha1(str(Path(store.path).resolve()).encode()).hexdigest()[:16]


def _made_by() -> str:
    """The code a workspace was made with (its folder and its newest file): one made by other code is not used."""
    package = Path(__file__).resolve().parent
    return f"{package} {max((path.stat().st_mtime_ns for path in package.rglob('*.py')), default=0)}"


def build_ahead(store) -> None:
    """Make, now, what the next Analysis and Quick analysis start on, kept in a folder beside the experiment with its
    state (``Store.state``): the Analysis's workspace (``build``; ``take_ahead``) and Quick analysis's packet and first
    question (``consult.quick_prepare``; ``quick_ahead``). Building them was the whole wait between a click and the
    first request when the app's analysis was up to date (5 to 16 s and 5 to 19 s on two crudes). Called in a process
    of its own after an analysis ended (``runner``); what it writes into the experiment is written before the state is
    taken. Only the newest ``AHEAD_KEPT`` experiments' are kept."""
    import os
    import pickle
    import shutil
    from . import consult
    from .analysis import AnalysisController
    place = _ahead(store)
    making = place.with_name(f"{place.name}.making-{os.getpid()}")
    shutil.rmtree(making, ignore_errors=True)
    quick = consult.quick_prepare(AnalysisController(store))
    built = build(store, making / "workspace")
    (making / "made.pickle").write_bytes(pickle.dumps({"state": store.state(), "by": _made_by(), "built": built, "quick": quick}))
    shutil.rmtree(place, ignore_errors=True)
    os.replace(making, place)
    others = sorted((path for path in place.parent.iterdir() if path != place and "." not in path.name), key=lambda path: path.stat().st_mtime, reverse=True)
    left = [path for path in place.parent.iterdir() if "." in path.name and time.time() - path.stat().st_mtime > 3600]   # a maker or taker that was stopped
    for path in others[AHEAD_KEPT - 1:] + left:
        shutil.rmtree(path, ignore_errors=True)


def quick_ahead(store) -> dict | None:
    """What ``build_ahead`` made (``consult.quick_prepare``: ``{"data", "view", "text", "images"}``) for Quick analysis, or None when none was made, it is being
    made, or the experiment changed since. Read, not taken: the Analysis may still take the workspace beside it."""
    import pickle
    try:
        made = pickle.loads((_ahead(store) / "made.pickle").read_bytes())
    except (OSError, pickle.UnpicklingError, EOFError):
        return None
    if made.get("state") != store.state() or made.get("by") != _made_by() or "quick" not in made:
        return None
    return made["quick"]


def take_ahead(store, folder) -> dict | None:
    """The workspace ``build_ahead`` made, moved to ``folder`` (which must not exist), as ``build`` returns it; None
    when none was made, it is being made, or the experiment changed since (its state differs): then ``build`` it. A
    workspace is taken once."""
    import os
    import pickle
    import shutil
    started = time.monotonic()
    place = _ahead(store)
    taken = place.with_name(f"{place.name}.taken-{os.getpid()}")
    try:
        os.replace(place, taken)   # one taker only; the maker never writes into a folder in place
    except OSError:
        return None
    try:
        made = pickle.loads((taken / "made.pickle").read_bytes())
        if made["state"] != store.state() or made["by"] != _made_by():
            return None
        os.replace(taken / "workspace", folder)
    except (OSError, pickle.UnpicklingError, EOFError, KeyError):
        return None
    finally:
        shutil.rmtree(taken, ignore_errors=True)
    built = made["built"]
    moved = lambda path: Path(folder) / Path(path).name if path else path   # noqa: E731
    built.update(folder=Path(folder), overview=moved(built.get("overview")), zoom_grid=moved(built.get("zoom_grid")),
                 seconds=round(time.monotonic() - started, 1))
    return built


def build(store, folder) -> dict:
    """Write the workspace of the experiment in ``store`` into ``folder`` and return what the run and its brief need:
    ``{"folder", "sample_id", "timepoint" (the analyzed one, "T1"), "spectra" (spectra.json's entries), "signals" ({id:
    item} of the analyzed timepoint's 1H signals, every one of which the report gives an owner), "listed" ({label:
    {"id", "name", "smiles", "role"}}), "lcms" (timepoints with a run), "batch" (the other vials' names), "data" (the
    packet), "files" ({name: one line}), "bytes", "seconds", "groups" (lines of the free signals' groups), "overview"
    (the path of overview.png: the whole 1H at a large vertical scale, for the first request; None without a 1H
    spectrum), "ch_rows", "charged" (the brief's tables)}``."""
    from . import analysis_helper, common_impurities, consult, consult_tools, sheet
    from .processing import normalize_solvent

    started = time.monotonic()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    from .adapters.combined import warm
    from .providers import load_settings
    has_nmr_targets = any(exp.get("role") == "target" and exp.get("dimension") for exp in store.list("experiment"))
    if has_nmr_targets:
        target_solv = next((exp.get("solvent") for exp in store.list("experiment") if exp.get("role") == "target" and exp.get("solvent")), None)
        warm(target_solv or load_settings(store).get("nmr_solvent"), providers=("CSP5",))
    from .processed_spectra import effective_experiment
    for exp in store.list("experiment"):
        if exp.get("role") == "target":
            try:
                effective_experiment(store, exp)
            except Exception:
                pass
    if has_nmr_targets:
        consult.pick_maps_beside(store.path)   # the maps' peaks, in a process of their own (2 s), while this thread reads the rest
    data = consult.packet(store, unexplained=False)
    sample, samples, timepoints, analyzed = _places(store, data)
    spectra = consult_tools._code_folder(store, data, folder, residual=True, assigned=False)
    files = {"spectra.json": "every spectrum: label, kind, isotopes, timepoint with its section, role (reaction, starting material, after workup, fraction or the chemist's reference tube), solvent, MHz, "
                             "noise, referencing (the offset the app's comparison adds and its anchor), acquisition (pulse angle, repetition time, "
                             "scans, how low a slowly relaxing proton reads), conditioning (the medium's lines subtracted, regions their "
                             "misfit hides), picked peaks",
             "<label>.npy, <label>.x.npy (and .y.npy for a map)": "values and axes: 1D ppm ascending; a map's values [f1, f2], the edited sign kept",
             "<label>.residual.npy": "a 1H or 13C spectrum after the app subtracted the medium's lines, on the same axis"}
    labels = sheet.labels(store)
    listed = _listed(store, data)
    signals, owners = _signals(store, data, folder, sample, samples, timepoints)
    required = {item["id"]: item for entry in signals for item in entry["items"] if entry["analyzed"] and entry["kind"] == "1H"}
    if required:
        needing = sum(1 for item in required.values() if item.get("needs_owner", True))
        files["signals.json"] = (f"the typed signal table of each timepoint, every signal from 5 times the noise: 1H multiplets (id, ppm, range, "
                                 f"multiplicity, couplings, area, hydrogens in the unit, snr, and owner where the app gave it to the solvent, water or a satellite; "
                                 f"flank_of and no size where it stands on a taller neighbor's flank), then 13C, 19F and 2D peaks; "
                                 f"{analyzed} has {len(required)} 1H signals, {len(required) - needing} of them owned by the app")
    hsqc = any(spectrum.get("kind") == "HSQC" for spectrum in data["spectra"])
    if hsqc:   # read last, while CSP5's worker starts (its sign check predicts); its line keeps this place in the list
        files["ch_table.json"] = None
    runs = _lcms(store, data, folder, timepoints)
    for timepoint in runs:
        files[f"lcms_{timepoint}.json"] = f"the LC-MS run of {timepoint} as the app reads it: components (time, UV share and maximum, neutral mass, agreeing ions)"
        if (folder / f"lcms_{timepoint}.traces.npz").is_file():
            files[f"lcms_{timepoint}.traces.npz"] = "its raw traces (mass spectra and diode array), read with app.lcms_run"
    _write(folder, "scheme.json", _scheme(store, data, listed, analyzed))
    files["scheme.json"] = "the reaction as drawn and its conditions, what was charged of each input, the listed compounds by label, the internal standard"
    solvents = {normalize_solvent(spectrum.get("solvent")) for spectrum in data["spectra"] if spectrum.get("solvent")}
    _write(folder, "residues.json", _residues(common_impurities.library(), solvents))
    files["residues.json"] = f"measured 1H and 13C shifts of {len(common_impurities.library()['compounds'])} common solvents and impurities in " + (", ".join(sorted(solvents)) or "the NMR solvent")
    if data.get("reported"):
        from . import reported
        _write(folder, "reported.json", {"note": reported.NOTE, "compounds": data["reported"]})
        files["reported.json"] = (f"shifts reported for {len(data['reported'])} of the listed compounds: measured spectra of nmrshiftdb2 and data "
                                  "the chemist pasted; app.reported(smiles) looks up any other structure")
    _write(folder, "app_guess.json", _guess(store, data, owners))
    files["app_guess.json"] = "the app's own no-model reading (words, amounts, signal owners): its guess, to check, never evidence"
    earlier = _earlier(store)
    if earlier:
        _write(folder, "earlier_report.json", earlier)
        files["earlier_report.json"] = "the report of the earlier Analysis of this experiment, made before spectra were added: " + earlier["added"]
    (folder / "app.py").write_text(SHIM, encoding="utf-8")
    try:
        groups = analysis_helper._groups_text(analysis_helper._groups(folder))
        overview = _overview(folder)
        zoom_grid = _zoom_grid(folder)
    except ValueError:   # no 1H spectrum of the analyzed timepoint: nothing to group or draw
        groups, overview, zoom_grid = [], None, None
    has_metal = _has_metal(store, data)
    table = _ch_table(store, sample, data, labels, has_metal=has_metal) if hsqc else {}
    if table:
        _write(folder, "ch_table.json", table)
        files["ch_table.json"] = ("the C-H table of the 2D maps of the analyzed timepoint: each HSQC cross-peak (1H / 13C, edited sign) with "
                                  "its 1H signal, COSY partners and HMBC carbons; 'claimed' and 'contradictions' are the app's comparison")
    else:
        files.pop("ch_table.json", None)
    from . import physical_extract
    try:
        physics = physical_extract.extract_proton_physics(folder)
    except Exception:
        physics = {}
    if physics:
        files["deconvolved_1h.json"] = ("tube line-shape kernel, separated broad exchangeable humps, hump-free sharp 1H integrals "
                                        "(<label>.sharp.npy), second-order AB/ABX3/AA'XX' spin systems, and stoichiometric clusters")
    try:
        leads = physical_extract.build_pool_leads(store, data, folder, physics)
    except Exception:
        leads = {}
    if leads and (leads.get("pool_count") or leads.get("hsqc_lookup_hits")):
        files["pool_leads.json"] = ("2-step reaction-pool and 91k patent-index leads matched to unassigned spin systems "
                                    "(with pool_index.json for app.search_pool); mechanical leads to test, never evidence")
    pre = _build_preassigned(store, data, listed, leads)
    if pre:
        _write(folder, "preassigned.json", pre)
        files["preassigned.json"] = ("full 1D and 2D assign output pre-computed for every listed compound (C1..) and "
                                     "top pool leads; read with app.preassigned() instead of calling assign one by one")
    physics_lines = physical_extract.brief_summary(physics, leads)
    has_roesy = any(str(entry.get("kind") or "").upper() in ("ROESY", "NOESY") and entry.get("role") == "reaction" and not entry.get("error")
                    for entry in spectra)
    roesy_lines = []
    if has_roesy:
        from . import roesy
        roesy_lines = roesy.roesy_brief_lines(folder)
    lcms_lines = _lcms_brief_lines(folder, runs)
    hetero_lines = _hetero_brief_lines(signals, table.get("rows") or [], spectra, analyzed)
    other_tube_lines = _other_tube_brief_lines(signals, spectra, analyzed)
    preassigned_lines = _preassigned_brief_lines(pre)
    size = sum(path.stat().st_size for path in folder.iterdir() if path.is_file())
    return {"folder": folder, "sample_id": sample, "timepoint": analyzed, "spectra": spectra, "signals": required, "listed": listed,
            "axes": _axes(store, data, analyzed, timepoints, samples), "owned": sum(1 for item in required.values() if not item.get("needs_owner", True)),
            "unit": next((entry.get("hydrogens_per") for entry in signals if entry.get("analyzed") and entry.get("hydrogens_per")), None),
            "lcms": runs, "batch": sorted(consult_tools._siblings(store)), "data": data, "files": files, "bytes": size,
            "seconds": round(time.monotonic() - started, 1), "continues": bool(earlier), "groups": groups, "overview": overview,
            "zoom_grid": zoom_grid, "ch_rows": table.get("rows") or [], "roesy_lines": roesy_lines, "charged": _scheme_lines(folder),
            "physics_lines": physics_lines, "lcms_lines": lcms_lines, "hetero_lines": hetero_lines,
            "other_tube_lines": other_tube_lines, "preassigned_lines": preassigned_lines}


def _lcms_brief_lines(folder: Path, runs: list[str], most: int = 12) -> list[str]:
    """Compact one-line-per-component LC-MS summary for Message 1 so Turn 1 never needs to dump lcms_*.json."""
    lines = []
    for tp in runs:
        p = Path(folder) / f"lcms_{tp}.json"
        if not p.is_file():
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        comps = doc.get("components") or []
        for idx, c in enumerate(comps[:most], 1):
            if c.get("line"):
                lines.append(f"- {tp} {c.get('id') or f'c{idx}'}: {str(c['line'])[:185]}")
                continue
            rt = c.get("minutes") if c.get("minutes") is not None else c.get("time_min")
            rt_s = f"{float(rt):.2f}min" if isinstance(rt, (int, float)) else "rt?"
            uv = c.get("uv_share")
            uv_s = f" UV {100 * float(uv):.1f}%" if isinstance(uv, (int, float)) else ""
            lmax = f" lmax {c['lambda_max_nm']:.0f}nm" if isinstance(c.get("lambda_max_nm"), (int, float)) else ""
            nm = f" M={c['neutral_mass']:.2f}" if isinstance(c.get("neutral_mass"), (int, float)) else ""
            ions = ", ".join(f"{ion.get('mz', 0):.1f}({ion.get('ion') or ion.get('label') or ''})" for ion in (c.get("ions") or [])[:3])
            fits = ", ".join(str(m.get("name") if isinstance(m, dict) else m) for m in (c.get("listed") or c.get("matches") or [])[:3])
            lines.append(f"- {tp} {c.get('id') or f'c{idx}'} {rt_s}{uv_s}{lmax}{nm}" + (f" ions[{ions}]" if ions else "") + (f" fits[{fits}]" if fits else ""))
    return lines


def _hetero_brief_lines(signals: list[dict], ch_rows: list[dict], spectra: list[dict] = (), analyzed: str = "T1") -> list[str]:
    """Compact summary of analyzed 13C (highlighting non-HSQC/quaternary lines) and 19F/31P/11B signals."""
    lines, seen_labels = [], set()
    hsqc_c = [float(r["c"]) for r in ch_rows if isinstance(r.get("c"), (int, float))]
    for entry in signals:
        if not entry.get("analyzed"):
            continue
        kind = str(entry.get("kind") or "")
        items = entry.get("items") or []
        if not items:
            continue
        seen_labels.add(entry.get("label"))
        if kind == "13C":
            quat, ch_c = [], []
            for it in items:
                ppm = float(it["ppm"])
                if hsqc_c and any(abs(ppm - hc) <= 0.6 for hc in hsqc_c):
                    ch_c.append(f"{ppm:.1f}")
                else:
                    quat.append(f"{ppm:.1f}")
            if quat:
                lines.append(f"- {entry['label']} 13C non-HSQC/quat ({len(quat)}): " + ", ".join(quat[:35]) + (" ..." if len(quat) > 35 else ""))
            if ch_c:
                lines.append(f"- {entry['label']} 13C HSQC-matched ({len(ch_c)}): " + ", ".join(ch_c[:25]) + (" ..." if len(ch_c) > 25 else ""))
        elif kind in ("19F", "31P", "11B", "15N"):
            desc = "; ".join(f"{it['id']} {float(it['ppm']):.2f} {it.get('multiplicity') or ''} ({it.get('snr') or 0:.0f}x)".strip() for it in items[:18])
            lines.append(f"- {entry['label']} {kind} ({len(items)}): {desc}")
    for sp in spectra or ():
        if sp.get("label") in seen_labels or _timepoint(sp.get("timepoint")) != analyzed:
            continue
        kind = str(sp.get("kind") or "")
        peaks = sp.get("peaks") or []
        if kind in ("19F", "31P", "11B", "15N", "13C") and peaks:
            top = sorted(peaks, key=lambda p: -(p.get("snr") or p.get("size") or 0))[:18]
            desc = ", ".join(f"{float(p['ppm']):.2f}" for p in top if isinstance(p.get("ppm"), (int, float)))
            if desc:
                lines.append(f"- {sp['label']} {kind} ({len(peaks)} peaks): {desc}")
    return lines


def _other_tube_brief_lines(signals: list[dict], spectra: list[dict] = (), analyzed: str = "T1") -> list[str]:
    """Compact summary of non-analyzed timepoints / reference tubes (e.g. before reaction) for Message 1."""
    lines, seen_labels = [], set()
    for entry in signals:
        if entry.get("analyzed") or entry.get("kind") != "1H":
            continue
        items = [it for it in (entry.get("items") or []) if it.get("needs_owner", True) and not it.get("flank_of")]
        if not items:
            continue
        seen_labels.add(entry.get("label"))
        top = sorted(items, key=lambda it: -(it.get("snr") or 0))[:14]
        top.sort(key=lambda it: -float(it["ppm"]))
        desc = ", ".join(f"{it['id']} {float(it['ppm']):.2f}({it.get('multiplicity') or ''})" for it in top)
        lines.append(f"- {entry['timepoint']} {entry['label']} 1H ({len(items)} free signals, top): {desc}")
    for sp in spectra or ():
        if sp.get("label") in seen_labels or sp.get("kind") != "1H" or _timepoint(sp.get("timepoint")) == analyzed:
            continue
        peaks = sp.get("peaks") or []
        if not peaks:
            continue
        top = sorted(peaks, key=lambda p: -(p.get("snr") or p.get("size") or 0))[:14]
        top.sort(key=lambda p: -float(p["ppm"]))
        desc = ", ".join(f"{float(p['ppm']):.2f}" for p in top if isinstance(p.get("ppm"), (int, float)))
        if desc:
            lines.append(f"- {sp.get('timepoint')} {sp['label']} 1H ({len(peaks)} peaks, top): {desc}")
    return lines


def _preassigned_brief_lines(pre: dict) -> list[str]:
    """One-line-per-listed-compound match index from preassigned.json so Turn 1 skips dumping app.preassigned(brief=True)."""
    lines = []
    for label, entry in (pre or {}).get("listed", {}).items():
        first = str(entry.get("brief") or "").splitlines()
        head = first[0].strip() if first else ""
        if head:
            lines.append(f"- {label} {entry.get('name') or ''}: {head[:130]}")
    return lines


def _build_preassigned(store, data: dict, listed: dict, leads: dict | None = None) -> dict:
    """Pre-compute full 1D/2D assign output for listed compounds and top pool leads."""
    from . import consult, consult_tools
    from .processing import normalize_solvent

    try:
        pre_listed, pre_leads = {}, {}
        from rdkit import Chem
        all_listed = [entry["smiles"] for entry in listed.values() if entry.get("smiles")]
        lead_smiles = [item["smiles"] for item in (leads or {}).get("top_leads") or [] if item.get("smiles")][:8]
        canon_all = []
        for s in all_listed + lead_smiles:
            m = Chem.MolFromSmiles(str(s))
            if m is not None:
                canon_all.append(Chem.MolToSmiles(m))
        batch_smiles = list(dict.fromkeys(canon_all))
        if batch_smiles:
            predict = consult._predictor()
            if predict is not None:
                solv_name = next((s.get("solvent") for s in data.get("spectra") or [] if s.get("solvent")), "chloroform")
                try:
                    predict(batch_smiles, normalize_solvent(solv_name))
                except Exception:
                    pass
            for label, entry in listed.items():
                smi = entry.get("smiles")
                if smi:
                    try:
                        pre_listed[label] = {"name": entry.get("name") or "", "smiles": smi,
                                             "assign": consult_tools.assign(store, data, smi, brief=False),
                                             "brief": consult_tools.assign(store, data, smi, brief=True)}
                    except Exception:
                        pass
            for smi in lead_smiles:
                if smi not in pre_leads:
                    try:
                        pre_leads[smi] = consult_tools.assign(store, data, smi, brief=False)
                    except Exception:
                        pass
        if pre_listed or pre_leads:
            return {"listed": pre_listed, "leads": pre_leads}
    except Exception:
        pass
    return {}


def add_comparison(store, built: dict) -> dict:
    """The app's comparison into a workspace ``build`` made before it was saved (the Analysis started on the measured
    data): call it once the analysis process has saved the comparison, on the run's thread (never the
    window's: the C-H table takes seconds). It rewrites what the comparison decides: app_guess.json (words, amounts,
    matched peaks), ch_table.json ("claimed", "contradictions"), scheme.json (the listed compounds), each LC-MS run's
    components (the listed compounds its ions fit), and signals.json
    with its groups and overview.png where the comparison rebuilt the signal table; a spectrum the comparison moved has
    its arrays and spectra.json written again. Each file is replaced whole, and only where its content changed, so the
    run's code may read meanwhile. It returns once all are written, and updates ``built`` to match:

    ``{"files": [names rewritten], "added": [{"label", "name", "smiles", "role"}] (listed compounds new since the build,
    labelled after the brief's), "relabeled": [brief labels now naming another compound], "moved": [labels of spectra
    whose axis moved], "seconds"}``."""
    from . import analysis_helper, consult, consult_tools, sheet

    started = time.monotonic()
    folder = Path(built["folder"])
    data = consult.packet(store, unexplained=False)
    sample, samples, timepoints, analyzed = _places(store, data)
    listed, labels, files = _listed(store, data), sheet.labels(store), []
    def referencing(found):   # as spectra.json has it (``consult_tools._code_folder``)
        reference = consult_tools._reference_entry(store, found)
        return {"offset_ppm": {isotope: value for isotope, value in (reference.get("offset_ppm") or {}).items() if value},
                "anchor": reference.get("anchor") or "none"}

    now = {found["label"]: referencing(found) for found in data["spectra"]}
    moved = [entry["label"] for entry in built["spectra"] if entry["label"] in now and now[entry["label"]] != entry.get("referencing")]
    if moved:
        built["spectra"] = consult_tools._code_folder(store, data, folder, residual=True, assigned=False)
        files.append("spectra.json")
    before = (folder / "signals.json").read_text(encoding="utf-8") if (folder / "signals.json").is_file() else None
    signals, owners = _signals(store, data, folder, sample, samples, timepoints)
    if (folder / "signals.json").read_text(encoding="utf-8") != before:
        files.append("signals.json")
        built["signals"] = {item["id"]: item for entry in signals for item in entry["items"] if entry["analyzed"] and entry["kind"] == "1H"}
        try:
            built["groups"] = analysis_helper._groups_text(analysis_helper._groups(folder))
            built["overview"] = _overview(folder)
            files.append("overview.png")
        except ValueError:   # no 1H spectrum of the analyzed timepoint
            pass
    files += [name for name, value in (("scheme.json", _scheme(store, data, listed, analyzed)),
                                       ("app_guess.json", _guess(store, data, owners))) if _write(folder, name, value)]
    runs = {path.name: path.read_text(encoding="utf-8") for path in folder.glob("lcms_*.json")}
    _lcms(store, data, folder, timepoints)   # its components name the listed compounds their ions fit
    files += [name for name, text in runs.items() if (folder / name).read_text(encoding="utf-8") != text]
    if "ch_table.json" in built["files"]:
        table = _ch_table(store, sample, data, labels)
        if _write(folder, "ch_table.json", table):
            files.append("ch_table.json")
        built["ch_rows"] = table.get("rows") or []
    if "preassigned.json" in built["files"]:
        leads_path = folder / "pool_leads.json"
        leads = json.loads(leads_path.read_text(encoding="utf-8")) if leads_path.is_file() else {}
        pre = _build_preassigned(store, data, listed, leads)
        if pre and _write(folder, "preassigned.json", pre):
            files.append("preassigned.json")
    added = [dict(entry, label=label) for label, entry in listed.items() if label not in built["listed"]]
    relabeled = [label for label, entry in built["listed"].items() if (listed.get(label) or {}).get("id") != entry["id"]]
    built.update(listed=listed, data=data, charged=_scheme_lines(folder))
    return {"files": files, "added": [{key: item[key] for key in ("label", "name", "smiles", "role")} for item in added],
            "relabeled": relabeled, "moved": moved, "seconds": round(time.monotonic() - started, 1)}


def _scheme_lines(folder) -> list[str]:
    """What was charged of each input and the internal standard, a line each, from scheme.json."""
    scheme = json.loads((Path(folder) / "scheme.json").read_text(encoding="utf-8"))
    lines = [f"{item['name']} ({item['role']}): " + (item["charged"]["text"] if item.get("charged") else "amount not given")
             for item in scheme.get("charged") or []]
    standard = scheme.get("internal_standard") or {}
    return lines + [f"internal standard: {standard['name']}" if standard.get("name") else "no internal standard named"]


def _overview(folder) -> Path:
    """overview.png: the analyzed 1H spectrum whole, in two halves, at a vertical scale that clips the tallest lines
    (small signals are what get missed), each table entry marked by its id, the app's own entries shaded and named."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from . import analysis_helper
    proton = analysis_helper._proton(folder)
    x, y, sigma, items = proton["x"], proton["y"] / proton["noise"], 1., proton["items"]
    shifts = [item["ppm"] for item in items] or [float(x.min()), float(x.max())]
    low, high = max(min(shifts) - .3, float(x.min())), min(max(shifts) + .3, float(x.max()))
    heights = sorted(item.get("snr") or 0 for item in items)
    top = max(20. * sigma, 2. * heights[len(heights) * 6 // 10] if heights else 0.)   # the tallest 40 % clipped
    middle = float(np.median(shifts))   # half the entries in each panel
    figure, axes = plt.subplots(2, 1, figsize=(16, 8), dpi=100)
    for axis, (left, right) in zip(axes, ((middle, high), (low, middle))):
        keep = (x >= left) & (x <= right)
        axis.plot(x[keep], np.minimum(y[keep], top * 1.02), lw=.6, color="k")
        for item in items:
            if not left <= item["ppm"] <= right:
                continue
            if item.get("needs_owner", True):
                axis.text(item["ppm"], min((item.get("snr") or 0) * 1.05, top * .93), item["id"], fontsize=6, ha="center", color="tab:blue")
            else:
                axis.axvspan(*item["range_ppm"], color="0.85", zorder=0)
                axis.text(item["ppm"], top * .99, str(item.get("owner", "")).split(": ")[-1][:18], fontsize=6, ha="center", va="top",
                          rotation=90, color="0.35")
        axis.set_xlim(right, left)
        axis.set_ylim(-.03 * top, top * 1.02)
        axis.set_ylabel("times the noise")
    axes[1].set_xlabel(f"{proton['label']} 1H ppm{' (the medium subtracted)' if proton['residual'] else ''}; lines above "
                       f"{top:.0f}x noise clipped; grey: the app's own entries")
    figure.tight_layout()
    path = Path(folder) / "overview.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def _possible(row, has_metal: bool = False) -> bool:
    """Whether a C-H table row's pair can be one C-H group: none has its hydrogen above 6 ppm on a carbon below 60 or
    below 3 ppm on a carbon above 100, or lies off the scales (a Mitsunobu crude: 9.89 / 1.1, 2.04 / 104.9, 1.58 / 152.7 were
    t1 noise or folded peaks). Widened for organometallic complexes (Cp, allyl, carbene, shielded/agostic C-H)."""
    h, c = row.get("h"), row.get("c")
    if h is None or c is None:
        return True
    if has_metal:
        return -15 <= h <= 25 and 0 < c <= 350 and not (h > 7 and c < 55) and not (h < 2 and c > 140)
    return -1 <= h <= 13 and 0 < c <= 230 and not (h > 6 and c < 60) and not (h < 3 and c > 100)


def _axes(store, data, analyzed, timepoints, samples) -> list[str]:
    """One line per nucleus of the analyzed timepoint's spectra: what referencing did to each axis, as processing saved
    it, naming the anchor it ended on and where that line was found (an anchor named wrongly misled the reading: a move
    onto the internal standard was said to be "on the residual solvent line", which then read 0.08 ppm off its table)."""
    from .consult_tools import _reference_entry
    from .processed_spectra import current_processing

    made = {}
    for spectrum in data["spectra"]:
        if timepoints.get(samples.get(spectrum["experiment_id"])) != analyzed:
            continue
        record = current_processing(store, spectrum["experiment_id"]) or {}
        alignment = (record.get("provenance") or {}).get("alignment") or {}
        shift = ((record.get("provenance") or {}).get("user_options") or {}).get("solvent_shift") or {}
        observed = alignment.get("observed_ppm")
        hc = record.get("carbon_alignment_ppm") is not None
        nuclei = ["13C" if spectrum["kind"] == "13C" else "1H"] + (["13C"] if hc else [])
        for axis, nucleus in enumerate(nuclei):
            move = record.get("carbon_alignment_ppm") if axis else record.get("alignment_ppm")
            if move is None:
                continue
            found = observed[axis] if isinstance(observed, list) else observed
            tube = ((record.get("provenance") or {}).get("user_options") or {}).get("tube_offsets") or {}
            if len(spectrum["isotopes"]) == 2 and (alignment.get("by") == "tube" or alignment.get("status") == "tube"
                                                    or nucleus == "1H" and alignment.get("proton_by") == "tube"):
                how = f"by the tube's 1D {nucleus} spectrum" if nucleus in tube else f"as the file has it (no 1D {nucleus} spectrum in the tube)"
            elif alignment.get("anchor") == "TMS":
                how = f"on TMS, found at {found:.3f}"
            elif isinstance(observed, list):
                how = f"on the residual solvent cross-peak, found at {found:.3f}"
            elif isinstance(found, (int, float)):
                how = (f"on the solvent's C-D multiplet, centre found at {found:.3f}" if nucleus == "13C" else
                       f"on the residual solvent line, {'picked' if alignment.get('status') == 'reviewed' else 'found'} at {found:.3f}")
            else:
                how = "as the file has it"
            extra = (shift.get("ppm") or [])[axis] if len(shift.get("ppm") or []) > axis else 0.
            if extra:   # the knowns' move after referencing: the scale ends on that anchor, not on the line above
                anchor = (_reference_entry(store, spectrum).get("anchors") or {}).get(nucleus) or ""
                onto = (f"onto {anchor} at its measured shifts" if anchor and not anchor.startswith("residual ") and anchor not in ("none", "TMS")
                        else "by the compounds found, all off their predictions by one amount")
                how = f"{how} ({move - extra:+.3f}), then {extra:+.3f} {onto}"
            if isinstance(found, (int, float)) and alignment.get("anchor") != "TMS" and "tube" not in how and move:
                # stated always: "found at" alone reads as the line's place on the corrected axis
                how += f"; the {'cross-peak' if isinstance(observed, list) else 'residual solvent line'} now reads {found + move:.3f}"
            made.setdefault(nucleus, []).append(f"{spectrum['label']} {spectrum['kind']} moved {move:+.3f} ppm {how}")
    return [f"{nucleus}: " + "; ".join(said) + ". Every array in the workspace is already on this corrected axis: do not move it again"
            for nucleus, said in made.items()]


def _signals(store, data, folder, sample, samples, timepoints) -> tuple[list[dict], dict]:
    """Write signals.json: the typed signal table of every timepoint that has one (``signal_table.table``), without the
    owners the app's rules gave (those go to the app's guess). Ids are the table's ("M3") for the analyzed timepoint and
    "T2:M3" for another. Returns (its entries, {id: the app's owner in words})."""
    from . import analysis_helper, signal_table

    labels = {spectrum["experiment_id"]: spectrum["label"] for spectrum in data["spectra"]}
    entries, owners = [], {}
    for place in dict.fromkeys(samples.get(spectrum["experiment_id"]) for spectrum in data["spectra"]):
        table = signal_table.table(store, place)
        if not table or place not in timepoints:
            continue
        # Auto-rebuild stale signal-table if its top 1H peak mismatches the current spectrum array by > 0.005 ppm
        try:
            import numpy as np
            for sp in table.get("spectra") or []:
                lbl = labels.get(sp.get("experiment_id"), "")
                xp, yp = Path(folder) / f"{lbl}.x.npy", Path(folder) / f"{lbl}.npy"
                if lbl and xp.exists() and yp.exists():
                    top_items = sorted((it for it in (sp.get("items") or []) if (it.get("snr") or 0) >= 30), key=lambda it: -(it.get("snr") or 0))
                    if top_items:
                        x_arr, y_arr = np.load(xp), np.load(yp)
                        p0 = float(top_items[0]["ppm"])
                        win = (x_arr >= p0 - 0.12) & (x_arr <= p0 + 0.12)
                        if win.any():
                            obs = float(x_arr[win][int(np.argmax(y_arr[win]))])
                            if abs(obs - p0) > 0.005:
                                rebuilt = signal_table.build_table(store, place)
                                if rebuilt:
                                    table = rebuilt
                                break
        except Exception:
            pass
        prefix = "" if place == sample else f"{timepoints[place]}:"
        unit = table.get("unit") or {}
        for spectrum in table.get("spectra") or []:
            items = []
            for item in spectrum.get("items") or []:
                identifier = prefix + item["id"]
                if item.get("owner"):
                    owners[identifier] = f"{item['owner'].get('kind')}: {item['owner'].get('name')}"
                # needs_owner: false where the app's rule already owns it (the solvent, water, a satellite: its owner is in
                # app_guess.json), so the report owns only the rest (the app's owner counts)
                items.append({"id": identifier, **{key: item.get(key) for key in ("ppm", "range_ppm", "multiplicity", "couplings_hz", "lines",
                                                                                   "area", "hydrogens", "relative", "snr")},
                              "needs_owner": not item.get("owner"), **({"owner": owners[identifier]} if item.get("owner") else {})})
            items = analysis_helper._sized(folder, labels.get(spectrum["experiment_id"], ""), items)
            entries.append({"label": labels.get(spectrum["experiment_id"], ""), "kind": "1H", "timepoint": timepoints[place],
                            "analyzed": place == sample, "noise": spectrum.get("noise"), "resolution_hz": spectrum.get("resolution_hz"),
                            "hydrogens_per": unit.get("name") and f"hydrogens per mole of {unit['name']} (the internal standard)", "items": items})
        for other in table.get("other_spectra") or []:
            items = []
            for item in other.get("items") or []:
                identifier = prefix + item["id"]
                if item.get("owner"):
                    owners[identifier] = f"{item['owner'].get('kind')}: {item['owner'].get('name')}"
                items.append({key: value for key, value in dict(item, id=identifier).items() if key != "owner"})
            entries.append({"label": labels.get(other["experiment_id"], ""), "kind": other.get("kind") or "/".join(other.get("isotopes") or []),
                            "timepoint": timepoints[place], "analyzed": place == sample, "noise_basis": other.get("noise_basis"), "items": items})
    _write(folder, "signals.json", {"note": "Every signal from 5 times its spectrum's noise; shifts on the arrays' axis.", "spectra": entries})
    return entries, owners


def _lcms(store, data, folder, timepoints) -> list[str]:
    """Write each LC-MS run's components (``lcms_table.table``) and its raw traces as the app keeps them; returns the
    timepoints written."""
    from . import headless, lcms_table
    from .providers import load_settings

    settings, written = load_settings(store), []
    for run in data["lcms"]:
        timepoint = _timepoint(run["timepoint"])
        try:
            components = lcms_table.table(store, run["sample_id"])
        except Exception as error:   # a run the app cannot read again: said in the file
            components = {"error": f"not read: {error}"}
        _write(folder, f"lcms_{timepoint}.json", dict(components, tolerance_da=run.get("tolerance_da"), polarity=run.get("polarity")))
        digest = (headless.run_settings(store, run["sample_id"], settings) or {}).get("lcms_traces")
        if digest:
            path, raw = folder / f"lcms_{timepoint}.traces.npz", store.read_artifact(digest)
            if not path.is_file() or path.read_bytes() != raw:   # written again (add_comparison) only where it changed
                path.write_bytes(raw)
        written.append(timepoint)
    return written


def _scheme(store, data, listed, analyzed) -> dict:
    from . import flask_balance
    from .providers import load_settings
    try:
        inputs = flask_balance.inputs(store)
    except Exception:   # a scheme the balance cannot read: the reaction as drawn still stands
        inputs = []
    return {"reaction": data["reaction"], "charged": inputs, "listed": listed, "analyzed_timepoint": analyzed,
            "internal_standard": load_settings(store).get("internal_standard")}


def _residues(table, solvents) -> dict:
    """The residue table in the sample's NMR solvents: each compound's 1H lines (the middle of the measured region,
    multiplicity, group) and 13C lines."""
    found = []
    for compound in table["compounds"]:
        protons = [{"ppm": round(sum(signal["regions_ppm"][solvent]) / 2, 3), "multiplicity": signal.get("multiplicity"),
                    "group": signal.get("environment"), "solvent": solvent}
                   for signal in compound.get("signals") or [] for solvent in solvents if signal["regions_ppm"].get(solvent)]
        carbons = [{"ppm": carbon["shifts_ppm"][solvent], "group": carbon.get("environment"), "solvent": solvent}
                   for carbon in compound.get("carbons") or [] for solvent in solvents if carbon.get("shifts_ppm", {}).get(solvent) is not None]
        if protons or carbons:
            found.append({"name": compound["name"], "smiles": compound.get("smiles"), "1H": protons, "13C": carbons})
    return {"solvents": sorted(solvents), "source": table.get("source"), "compounds": found}


def _guess(store, data, owners) -> dict:
    """The app's own reading (``GUESS``)."""
    from . import consult_tools, sheet
    try:
        amounts = consult_tools.amounts(store, data)
    except Exception as error:   # no amounts measured: said so
        amounts = f"not read: {error}"
    quick = next((item for item in sorted(store.list("consultation"), key=lambda item: item.get("created_at") or "", reverse=True)
                  if item.get("two_pass")), None)
    labels = {item["id"]: item["label"] for item in data["listed"]}
    return {"note": GUESS,
            "listed": [{"label": item["label"], "smiles": item["smiles"], "word": item["word"] or "not compared", "with": item["with"]}
                       for item in data["listed"]],
            "amounts": amounts, "signal_owners": owners,
            "peaks_matched": {spectrum["label"]: [{"ppm": peak["ppm"], **({"ppm2": peak["ppm2"]} if peak.get("ppm2") is not None else {}),
                                                   "compounds": peak["assigned"]} for peak in spectrum["peaks"] if peak.get("assigned")]
                              for spectrum in data["spectra"]},
            "suggested": [{key: item[key] for key in ("name", "smiles", "note")} for item in sheet.suggestions(store)],
            "quick_analysis": None if quick is None else {
                "words": [{"compound": labels.get(item.get("candidate_id"), item.get("label")), "word": item.get("word"), "amount": item.get("amount"),
                           "why": item.get("why")} for item in quick.get("judged") or []],
                "proposed": [{key: item.get(key) for key in ("name", "smiles", "explains")} for item in quick.get("structures") or []],
                "findings": quick.get("findings")}}


def _earlier(store) -> dict | None:
    """The earlier Analysis's report, for a run on an experiment that got spectra after it (``sheet.new_information``):
    ``{"added", "created_at", "report"}``; None otherwise."""
    from . import detailed, sheet
    record, info = detailed.latest(store), sheet.new_information(store)
    if record is None or not info["added"]:
        return None
    return {"added": "; ".join(f"{item['kind']} ({item['name']})" for item in info["added"]), "created_at": record.get("created_at"),
            "report": {key: value for key, value in (record.get("report") or {}).items() if key != "ledger"}}


def _spectrum_line(entry) -> str:
    reference, acquired = entry.get("referencing") or {}, entry.get("acquisition") or {}
    moved = ", ".join(f"{isotope} {value:+.3f}" for isotope, value in (reference.get("offset_ppm") or {}).items())
    return (f"{entry['label']} {entry['kind']} {_timepoint(entry.get('timepoint'))} {entry.get('role') or ''}"
            + (f" {entry['frequency_mhz']:.0f} MHz" if entry.get("frequency_mhz") else "")
            + (f" noise {entry['noise']:.4g}" if entry.get("noise") else "") + f" anchor {reference.get('anchor') or 'none'}"
            + (f" {acquired['pulse_degrees']}°" if acquired.get("pulse_degrees") else "")
            + (f" every {acquired['repetition_s']:g} s" if acquired.get("repetition_s") else "")
            + (f" {acquired['scans']} scans" if acquired.get("scans") else "")
            + (f" mixing {acquired['mixing_time_s'] * 1000:g} ms" if acquired.get("mixing_time_s") else "")
            + (f" offset {moved}" if moved else "") + (f" ({entry['error']})" if entry.get("error") else ""))


def _signal_line(item) -> str:
    low, high = sorted(item["range_ppm"])
    size = (f"flank of {item['flank_of']}" if item.get("flank_of") else
            f"{item['hydrogens']:.3g}H" if item.get("hydrogens") else f"area {item.get('area') or 0:.3g}")
    couplings = "/".join(f"{value:.1f}" for value in item.get("couplings_hz") or [])
    return (f"{item['id']} {item['ppm']:.3f} {item.get('multiplicity') or ''}{' ' + couplings if couplings else ''} [{low:.3f}-{high:.3f}] "
            f"{size} {item.get('snr') or 0:.0f}x" + (f" owner {item['owner']}" if item.get("owner") else ""))


def _row_line(row) -> str:
    partners = ",".join(str(partner).split()[0] for partner in row.get("cosy") or [])
    carbons = ",".join(f"{value:.1f}" for value in row.get("hmbc") or [])
    kind = str(row.get("kind") or "").replace(" or ", "/")
    return (f"{row['id']} {row['h']:.2f}/{row['c']:.1f} {kind}{row.get('sign') or ''}" + (f" [{row['signal']}]" if row.get("signal") else "")
            + (f" | COSY {partners}" if partners else "") + (f" | HMBC {carbons}" if carbons else "")
            + (" | residue?" if row.get("residue") else ""))


def helper_lines() -> list[str]:
    """One line per function of the helper: its call and the first sentence of what it gives."""
    import inspect

    from . import analysis_helper
    lines = []
    for name in analysis_helper.__all__:
        function = getattr(analysis_helper, name)
        first = " ".join((function.__doc__ or "").split()).split(". ")[0].rstrip(".")
        lines.append(f"- app.{name}{inspect.signature(function)}: {first}")
    return lines


def _zoom_grid(folder: Path) -> Path | None:
    """Render up to 6 crowded/informative 1H multiplet windows into zoom_grid.png for Message 1."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from . import analysis_helper

    try:
        proton = analysis_helper._proton(folder)
    except ValueError:
        return None
    items = [it for it in proton["items"] if it.get("needs_owner", True) and not it.get("flank_of")]
    if len(items) < 2:
        return None
    # Group signals into up to 6 non-overlapping ~0.6 ppm windows ordered by density/SNR
    windows = []
    for it in sorted(items, key=lambda r: -(r.get("snr") or 0.0)):
        ppm = float(it["ppm"])
        if any(lo <= ppm <= hi for lo, hi in windows):
            continue
        windows.append((round(ppm - 0.30, 3), round(ppm + 0.30, 3)))
        if len(windows) >= 6:
            break
    windows.sort(key=lambda w: -w[0])
    x, y, sigma = proton["x"], proton["y"], max(float(proton["noise"]), 1e-12)
    cols = min(3, len(windows))
    rows = -(-len(windows) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.8 * rows), dpi=95, squeeze=False)
    for ax in axes.flat[len(windows):]:
        ax.set_visible(False)
    for ax, (lo, hi) in zip(axes.flat, windows):
        keep = (x >= lo) & (x <= hi)
        if not keep.any():
            continue
        ax.plot(x[keep], y[keep] / sigma, lw=0.65, color="k")
        top = float(np.max(y[keep])) / sigma
        ax.set_ylim(-0.05 * top, 1.08 * top)
        for it in proton["items"]:
            if lo <= it["ppm"] <= hi:
                ax.text(it["ppm"], top * 0.98, it["id"], fontsize=6.5, ha="center", va="top", color="tab:blue")
        ax.set_xlim(hi, lo)
        ax.set_xlabel("1H ppm", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    out = Path(folder) / "zoom_grid.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def brief(built: dict) -> str:
    """The first message of a run (target under ``TARGET_CHARS``): the sample, what was measured, the workspace's files
    and the helper's functions, then what every run read in its first turns: the spectra, what was charged, the 1H
    signal table, the C-H table and the free signals' groups."""
    from . import consult
    data = built["data"]
    reaction = data["reaction"]
    listed = "; ".join(f"{label} {entry['name'] or entry['smiles']}" + (f" ({entry['role']})" if entry["role"] else "")
                       for label, entry in built["listed"].items()) or "none"
    drawn = "; ".join(f"{key}: {', '.join(reaction.get(key) or []) or 'none'}" for key in ("reactants", "reagents", "products"))
    spectra = {}
    for entry in built["spectra"]:
        said = f"{entry['label']} {entry['kind']}" + (f" {entry['frequency_mhz']:.0f} MHz" if entry.get("frequency_mhz") else "")
        spectra.setdefault(entry["timepoint"], []).append(said)   # "T2 (Clean reference)": its section
    measured = "; ".join(f"{timepoint}: {', '.join(said)}" for timepoint, said in spectra.items()) or "no NMR spectrum"
    solvents = sorted({str(entry.get("solvent")) for entry in built["spectra"] if entry.get("solvent")})
    measured += f"; NMR solvent {', '.join(solvents)}" if solvents else ""
    measured += "; LC-MS runs of " + ", ".join(built["lcms"]) if built["lcms"] else "; no LC-MS run"
    required = built["signals"]
    lines = [f"THE SAMPLE. The analyzed timepoint is {built['timepoint']}. Scheme: {drawn}.",
             f"Conditions: {reaction.get('conditions') or 'not given'}." + (f" Work-up: {reaction['workup']}." if reaction.get("workup") else "")
             + (f" The chemist's notes on the reaction: {reaction['notes']}" if reaction.get("notes") else ""),
             f"Listed compounds (labels for the report; scheme.json has their structures and what was charged): {listed}.",
             f"WHAT WAS MEASURED. {measured}.{consult.sections_said(data)}", ""]
    if not built["spectra"] and built["lcms"]:
        lines.insert(4, "NOTE: This experiment has NO NMR spectra — chromatography / mass spectrometry only. "
                        "Use app.components(), app.lcms_run(), app.mass_spectrum(), app.uv_spectrum() and app.search_pool(mass=...); "
                        "do NOT call NMR-only spectrum helpers.")
    from .adapters.structures import LABELED, isotope_labels
    if any(isotope_labels(entry["smiles"]) for entry in built["listed"].values()):
        lines[3:3] = [LABELED]
    if built["batch"]:
        lines += [f"This reaction is one of a screen with {len(built['batch'])} other vials ({', '.join(built['batch'])}): sibling, "
                  "ion_across_vials and signal_across_vials read them.", ""]
    if built["continues"]:
        lines += ["An earlier Analysis of this experiment exists (earlier_report.json); spectra were added since. Start from it: work the new "
                  "data first and say in what_changed what they settled, revised or contradicted.", ""]
    lines += ["THE WORKSPACE: run_python runs in this folder, one Python for every call: variables and files stay; numpy, scipy, "
              "matplotlib, rdkit and nmrglue import; save figure.png to see a plot."]
    lines += [f"- {name}: {said}" for name, said in built["files"].items() if name != "app_guess.json"]
    lines += ["", "THE APP'S LIBRARY: `import app` (the app's own readers, on these files; their dicts and lists print short, a "
              "list of dicts as one table: shared columns as key=value, then a header and a row per line, - for none):"] + helper_lines()
    prepared = [f"- Axes: {line}" for line in built.get("axes") or []]
    prepared += [f"- Acquisition of {entry['label']} {entry['kind']}: {entry['acquisition']['says']}" for entry in built["spectra"]
                 if entry["kind"] == "1H" and entry.get("role") == "reaction" and entry.get("acquisition")]
    if built.get("unit"):
        prepared.append(f"- Amounts: the hydrogens in signals.json are {built['unit']}.")
    if built.get("owned"):
        prepared.append(f"- Owned: {built['owned']} of the {len(required)} 1H signals of {built['timepoint']} the app gave to the NMR solvent, "
                        "water or a 13C satellite (owner in signals.json).")
    if prepared:
        lines += ["", "PREPARED BY THE APP (measured; check where a conclusion rests on it):"] + prepared
    lines += ["", "THE SPECTRA (label, kind, timepoint, MHz, noise, referencing, pulse and repetition time, scans):"] + [_spectrum_line(entry) for entry in built["spectra"]]
    lines += ["", "WHAT WAS CHARGED:"] + built.get("charged", [])
    if required:
        lines += ["", f"THE 1H SIGNAL TABLE of {built['timepoint']} (id ppm multiplicity J/Hz [range] hydrogens-in-the-unit or area (none on a flank), height "
                  "over the noise, the app's owner): a starting index from peak picking, which can merge two signals into one entry or "
                  "miss one. The arrays are the authority: coverage is measured on them, not on this table."]
        lines += [_signal_line(item) for item in required.values()]
    if built.get("ch_rows"):
        lines += ["", "THE C-H TABLE (row 1H/13C type sign [its 1H signal] | COSY partners | HMBC carbons):"] + [_row_line(row) for row in built["ch_rows"]]
    if built.get("groups"):
        lines += ["", "FREE SIGNALS GROUPED (places of the 1H spectrum linked by a mirrored COSY cross-peak or a coupling of 9 Hz or more "
                  "that exactly two multiplets share; app.groups() prints them again): a starting point, a group can join two compounds "
                  "or miss a signal."] + built["groups"]
    if built.get("roesy_lines"):
        rblock = ["", "THE ROESY/NOESY SUMMARY (calibrated against geminal CH2 = 1.78 A; app.roesy_distances() gives all restraints, "
                  "app.score_roesy(...) scores 3D diastereomers/conformers and resolves diastereotopic pairs):"] + built["roesy_lines"]
        if len("\n".join(lines + rblock)) < TARGET_CHARS - 500:
            lines += rblock
    if built.get("physics_lines"):
        block = ["", "DECONVOLVED 1H PHYSICS & SPIN SYSTEMS (from deconvolved_1h.json; check on the arrays where needed):"] + built["physics_lines"]
        if len("\n".join(lines + block)) < TARGET_CHARS - 500:
            lines += block
    for heading, key in (
        ("THE LC-MS SUMMARY (from lcms_*.json; app.components / app.lcms_run give full traces):", "lcms_lines"),
        ("PICKED 13C & HETERONUCLEAR SIGNALS (from signals.json):", "hetero_lines"),
        ("OTHER TUBES / TIMEPOINTS (from signals.json):", "other_tube_lines"),
        ("PREASSIGNED LISTED INDEX (from preassigned.json; app.preassigned('C1') gives full atom tables):", "preassigned_lines"),
    ):
        section = built.get(key) or []
        if section:
            block = ["", heading] + section
            if len("\n".join(lines + block)) < TARGET_CHARS - 500:
                lines += block
    if built.get("overview"):
        lines += ["", "The picture with this message is overview.png: the whole 1H at a large vertical scale, the tallest lines clipped, "
                  "table ids marked, the app's own entries shaded."]
    lines += ["", "The app's own no-model reading is in app_guess.json: a guess, never evidence; read it last, if at all."]
    return "\n".join(lines)
