"""One experiment as the workbench sees it: what every widget reads, and the only way a widget changes anything.

A widget takes the session as its only constructor argument, reads plain dicts and lists from it, asks for changes
through its methods and redraws when a signal says what changed. Nothing here polls: every write ends by emitting
``changed`` with the kind of record it touched. Every signal is emitted on the session's own thread, also when
the work behind it ran on a worker thread.

Words: an *experiment* is one reaction a chemist studies (one ``.rnmr`` project); a *timepoint* is one sample of it
(a clean starting material, the crude, the crude after workup) and holds spectra and LC-MS runs. In the store a
timepoint is a ``tube`` record plus the spectra that share its ``sample_id``; the list returned by ``experiments``
calls each spectrum or LC-MS run an experiment record, as the store does.

Peaks are ``{"ppm", "ppm2"}`` (``ppm2`` None in a 1D spectrum; in a 1H-13C map ``ppm`` is the 1H shift whatever
the file's axis order; in a COSY ``ppm >= ppm2``; a dragged region adds ``"range"``) or ``{"minutes", "mz"}``.
Atoms are places in the structure's molblock, counted from 0; a hydrogen is named by the atom that bears it.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
import copy
import logging
import re
import threading
import traceback
import time

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QObject, QThread, QTimer, Signal

from ...analysis import AnalysisController
from ...headless import SUGGESTION
from ...models import BridgeError, new_id, timestamp
from ...screening_workflow import PEAKS_CLEARED
from ...store import Store

ORIGINS = ("scheme", "drawn", "suggested by the app", "suggested by the consultation", "suggested by the Analysis",
           "suggested by the detailed analysis")   # the last: the Analysis under its earlier name (``detailed.ORIGINS``)
SCHEME_ROLES = {"reactant": "reactants", "reagent": "reagents", "solvent": "solvents", "product": "products"}   # role -> the reaction record's list
LC_INTEGRATION = "lc-integration"   # the chemist's integration of one LC trace (id "<run id>|<channel>")
LC_PICKED_PEAK = "lc-picked-peak"   # a peak the chemist picked on an LC-MS run's trace or mass spectrum (``lc_peaks``)
NMR_INTEGRATION = "nmr-integration"   # the chemist's integrals of one NMR spectrum (id: the spectrum's)
LCMS_ID = "lcms"   # the reaction timepoint's LC-MS run, whose masses the listed compounds are matched against


_REDRAWN = {}   # a stored molblock the app laid out with collisions -> the same structure laid out again


def _shown_molblock(molecule) -> str:
    """A molecule's drawing as the cards show it: a drawing the app made from a SMILES before ``structures.layout``
    (atoms piled on a metal) is laid out again when it
    collides; a chemist's own drawing (MOL, CDXML) is shown as drawn. The stored record is not changed."""
    molblock = molecule.get("molblock") or ""
    if molecule.get("source_format") != "smiles" or not molblock:
        return molblock
    if molblock not in _REDRAWN:
        from rdkit import Chem
        from ...adapters.structures import faults, layout
        mol = Chem.MolFromMolBlock(molblock, removeHs=False)
        if mol is not None and mol.GetNumConformers() and faults(mol):
            mol.RemoveAllConformers()
            layout(mol)
            mol.GetConformer().Set3D(False)   # a 2D drawing: its geometry is not read back as stereo
            _REDRAWN[molblock] = Chem.MolToMolBlock(mol)
        else:
            _REDRAWN[molblock] = molblock
    return _REDRAWN[molblock]


def _drawn_lead(found, candidate_id, tube, unit, name_of):
    """Where the chemist drew a window behind a ratio in this tube (``set_ratio_window``), the app's measurement leads
    over Claude's amount: for the compound whose
    window it is, and for every compound when it is the window of ``unit`` (``{"id", ...}``), the compound the row's
    amount is relative to. The app's ratio is put in that unit through the same tube's measurement of it, so the
    app's own unit cancels. Unchanged where the app has no amount for the compound, or none for the unit.
    ``name_of``: a compound's shown name, by id."""
    rows = {row["id"]: row for row in ((tube.get("measured") or {}).get("rows") or [])}
    drawn = {identifier for identifier, row in rows.items() if any(signal.get("set_by") == "chemist" for signal in row["signals"])}
    own, base = rows.get(candidate_id), rows.get((unit or {}).get("id"))
    if (found is None or not drawn & {candidate_id, (unit or {}).get("id")} or own is None or own["amount"] is None
            or base is None or not base["amount"]):
        return found
    low, ratio, high = (own[key] / base["amount"] for key in ("low", "amount", "high"))
    claude = found.get("ratio")
    lead = dict(found, ratio=ratio, low=low, high=high, ratio_by="drawn", at_most=None, ratio_reference=dict(unit),
                ratio_text=f"Measured by the app over the window you drew: {ratio:.2g} per mole of "
                           f"{name_of(unit['id']) or 'the reference compound'}" + (f"; the LLM's: {claude:.2g}." if claude is not None else "."))
    if lead.get("analysis") and lead["analysis"].get("covers") == 1:   # the flask reads the Analysis's amount here
        lead["analysis"] = dict(lead["analysis"], low=low, high=high)
    return lead


def _shown_name(candidate, told=None) -> str:
    """A listed compound's name on the screens: its own; one listed without a name reads as the name an Analysis gave
    it ("Mesitylene") where an Analysis recorded it alone, else as its formula (``result_text.label``)."""
    from ...result_text import AUTO_NAME, label
    own = (candidate.get("name") or "").strip()
    if told and told.get("name") and told["covers"] == 1 and (not own or AUTO_NAME.fullmatch(own)):
        return told["name"]
    return label(candidate)


QUESTION_BASIS = "question basis"   # ``first_read``'s entry: (store stamp, ``consult.question_basis``)
RESULT_READS = {"result", "candidates", "next steps", "next steps pending", "lookalikes", "evidence", "alternatives",
                "composition", "owners", "explained", "story", "peak table"}   # the last: the Peaks panel's rows
OWN_PPM = {"1H": .025, "13C": .3, "19F": .05, "31P": .05}   # a picked peak this close to a peak assigned to a compound is that compound's   # read from the results and the amounts
VIEW_ONLY = {"shown structures", "shown"}   # changes of what is drawn, not of anything read or measured
STARTS_SHOWN = ("Found", "Likely")   # the words whose compounds' marks are on the spectra until the chemist ticks otherwise
RUN_KEYS = ("lcms_source", "lcms_path", "lcms_trace", "lcms_peaks", "lcms_run", "lcms_traces", "observed_mz", "ms_polarity")   # what one run holds
NMR_SOLVENTS = ("CDCl3", "MeOD", "DMSO-d6", "Acetone-d6", "C6D6", "CD3CN", "D2O")   # offered first; any solvent's name is taken

# What "Clear the analysis" does with each kind of record, so that the chemist can start
# again. A test reads every kind the package writes and fails on one that is in none of these.
ANALYSIS_KINDS = (   # made by Automatically analyze, a consultation or a Detailed analysis: all of it goes
    "spectral-screen",   # the comparison, with the claims by signal type of a 1H-only timepoint inside it (claims)
    "timepoint-screen", "timepoint-reference", "scheme-check", "tube-amounts", "lcms-evidence",
    "signal-fragment", "balance", "batch-shared", "next-experiments", "solvent-shifts", "solvent-advice", "suggestion",
    "candidate-proposals", "generation", "consultation", "literature-reference", "signal-question", "detailed-analysis",
    "open-masses",       # what the second pass made of each open LC-MS mass
    "spectrum-quality",  # what each spectrum and LC-MS run can be trusted for, said above the results
    "sheet-measurements",   # the sheet's own measurements (upper bounds, multiplet fits), made once per analysis
    "connectivity",         # the C-H table of the 2D maps with the claims it contradicts, made once per store revision
    "consultation-credit",   # a reply's word that a signal is a listed compound's (consult.credit), contested ones too
    "flask-balance",     # the balance per input and per region (flask_balance), In the flask's first lines
    "imported-screen",   # the mark that an imported analysis is current for a timepoint: it goes with the analysis
    "signal-table", "signal-groups")   # each timepoint's typed 1H items and its unclaimed groups with their lookups
CACHE_KINDS = (      # worked out from their inputs and found again by them, shown by nothing on their own: kept, so
    # analyzing again does not predict or fit what it already has
    "prediction", "prediction-request", "coupling-prediction", "job", "job-result", "candidate-pool-predictions",
    "line-fit", "experimental-splitting", "common-impurity-screen", "spectrum-processing", "molecule", "structure-source",
    "conditioned-spectrum", "predicted-couplings")
CHEMIST_KINDS = (    # the data and the chemist's own work: kept
    "analysis", "experiment", "tube", "lcms-run", "reaction", "settings", "picked-peak", "assignment", LC_INTEGRATION,
    LC_PICKED_PEAK, NMR_INTEGRATION, "solvent-peak", "wider-tolerance", "imported-experiment",   # where an imported experiment came from
    PEAKS_CLEARED,   # a spectrum whose app peaks the chemist cleared
    "chat")          # a conversation in the pane "Ask the LLM" (chat.KIND): the chemist's words, kept like their notes
# Both at once: "candidate" (``_analysis_records`` says which structures go) and "comparison" (each spectrum's view and
# processing state, whose ``solvent_shift`` is the analysis's re-referencing and goes).
CLEARED = "cleared-analysis"   # id "last": what the last clear took out, for "Undo clear" until the next analysis
APP_SOURCES = ("suggested by", "reaction checklist", "internal standard", "residue table", "conditions", "pooled",
               "by mechanism", "consult", "claude", "proposed")   # how a structure's sources start when the app listed it


def example(folder: Path | None = None, name: str = "mitsunobu") -> "Session":
    """A session on one of the preloaded example analyses that ship with the app."""
    from ...example import example_path
    return Session(example_path(folder, name=name))



def _owners(store, experiment, timepoint, scan, explained, listed, assigned, led=False, named=()) -> tuple[list, list]:
    """``Session.signal_owners``' reading of the store, which touches no Qt object nor the session (a worker thread may
    run it): ``(the timepoint's knowns.explained, the owners)``; ``explained`` when the session has read it already.
    ``led``: a Quick or Full analysis judged this spectrum, so a line is a listed compound's only by an assignment (the
    analysis's or the chemist's): the app's table of known shifts names no compound there ("Claude's
    only"; benzaldehyde, which a Full analysis called Not found, kept six lines of the shipped example). ``named``:
    what the leading analysis's ledger called a signal that is no listed compound's (``Session._named``, of this
    spectrum): a peak nobody else owns takes it, a 1H multiplet whole."""
    from ... import knowns
    if explained is None:   # one read of the comparison for all the timepoint's spectra
        try:
            explained = knowns.explained(store, timepoint)
        except Exception:   # no comparison to read the knowns from
            explained = []
    own = {item["peak_id"]: item for item in explained if item["experiment_id"] == experiment["id"]}
    reach = [OWN_PPM.get(isotope, .03) for isotope in experiment.get("isotopes") or ["1H"]]
    # Whole multiplets (avoid partial-multiplet highlights; only the lines within OWN_PPM
    # of the one matched line were colored where no fitted multiplet held it). ``spans``: a signal assigned as a
    # range (an analysis's, or one the chemist dragged) is its compound's from end to end. ``windows``: a multiplet of
    # the spectrum (the typed table's, the fit's) that holds assigned lines; each of its lines goes to the compound
    # whose assigned line is nearest, so one compound takes it whole and two that overlap in it share it.
    spans, windows, told = [], [], [(item["ppm"] - reach[0], item["ppm"] + reach[0], item) for item in named]
    if experiment.get("isotopes") == ["1H"]:
        from ...assignments import multiplet_ranges
        spans = [(*sorted(peak["range"]), peak["ppm"], candidate) for peak, candidate in assigned if peak.get("range")]
        fitted = multiplet_ranges(store, experiment["id"], timepoint)
        told = [(*min((held for held in fitted if held[0] <= item["ppm"] <= held[1]), key=lambda held: held[1] - held[0],
                      default=(low, high)), item) for low, high, item in told]
        for low, high in fitted:
            inside = [(peak["ppm"], candidate) for peak, candidate in assigned if not peak.get("range") and low <= peak["ppm"] <= high]
            if inside:
                windows.append((low, high, inside))
    found = []
    for peak_id, position, height in knowns._peaks(scan):
        at = position[0]
        # by rank: inside an assigned range, inside a multiplet holding an assigned line, beside an assigned line
        near = [(0, abs(ppm - at), candidate) for low, high, ppm, candidate in spans if low <= at <= high]
        near += [(1, abs(ppm - at), candidate) for low, high, inside in windows if low <= at <= high for ppm, candidate in inside]
        near += [(2, abs(peak["ppm"] - at), candidate) for peak, candidate in assigned
                 if abs(peak["ppm"] - at) <= reach[0] and (len(position) < 2 or peak.get("ppm2") is None
                                                           or abs(peak["ppm2"] - position[1]) <= reach[-1])]
        known = own.get(peak_id)
        ranged = bool(near) and min(near)[0] == 0   # an assigned range leads the app's knowns, bar what is not a compound's
        if known and known["owner"] in listed and not ranged and not led:
            kind, owner, why = "compound", known["owner"], known["why"]
        elif known and known["owner"] not in listed:
            side = known["owner"].split(" ")[0] in ("satellite", "wing", "artifact")
            kind, owner, why = ("artifact" if side else "medium"), known["owner"], known["why"]
        elif near:
            rank, _, owner = min(near)
            kind, why = "compound", ("in a signal assigned to it", "in a multiplet with a peak assigned to it", "beside a peak assigned to it")[rank]
        elif any(low <= at <= high for low, high, _ in told):
            said = min((item for low, high, item in told if low <= at <= high), key=lambda item: abs(item["ppm"] - at))
            kind, owner, why = said["kind"], said["text"], "named by the analysis"
        else:
            kind, owner, why = "open", "", "no listed or known compound explains it"
        found.append({"position": list(position), "height": float(height), "kind": kind, "owner": owner, "why": why})
    return explained, found

def _peak_rows(store, experiment, timepoint, scan, picks, cleared) -> dict:
    """``Session.peak_table``'s reading of the store, which touches no Qt object nor the session (a worker thread runs it)."""
    from ...screening_workflow import PICK_REACH_PPM, chemist_peaks
    from ...signal_table import table
    saved = table(store, timepoint) or {}
    entry = next((spectrum for spectrum in saved.get("spectra", []) + saved.get("other_spectra", [])
                  if spectrum["experiment_id"] == experiment["id"]), None)
    if entry is None and experiment["isotopes"] == ["1H"]:   # the multiplets as the table reads them: the line fit is
        # saved with the experiment, so the analysis reads it again rather than fit it (seconds, once)
        from ...processed_spectra import effective_experiment
        from ...signal_table import items_of
        items = items_of(store, effective_experiment(store, store.get("experiment", experiment["id"])))[0]
        entry = {"items": items} if items else None
    app = []
    if entry is not None:   # what the analysis and Claude read: the typed items, a map's artefacts left out
        for item in entry["items"]:
            if (item.get("owner") or {}).get("kind") == "artefact" or item.get("ppm") is None:
                continue
            app.append({"id": item.get("id", ""), "ppm": item["ppm"], "ppm2": item.get("ppm2"),
                        "size": item.get("area", item.get("share")), "multiplicity": item.get("multiplicity") or "",
                        "couplings_hz": item.get("couplings_hz") or [], "snr": item.get("snr"), "range": item.get("range_ppm")})
    elif scan is not None:   # a timepoint with no signal table: the comparison's own peaks
        for peak in scan.get("peaks", []):
            if peak.get("subtracted") or str(peak.get("id", "")).startswith("chemist-"):
                continue
            at = peak.get("positions") or [peak["ppm"]]
            app.append({"id": peak.get("id", ""), "ppm": at[0], "ppm2": at[1] if len(at) > 1 else None, "size": None,
                        "multiplicity": "", "couplings_hz": [], "snr": peak.get("prominence_snr"), "range": None})
    largest = max((row["size"] or 0. for row in app), default=0.)
    for row in app:
        row.update(by="app", integral=100 * row["size"] / largest if row["size"] and largest else None)
    mine = []
    for pick in chemist_peaks(store, experiment, picks):
        at = pick["positions"]
        holders = [row for row in app if len(at) == 1 and row["range"]
                   and min(row["range"]) - PICK_REACH_PPM <= at[0] <= max(row["range"]) + PICK_REACH_PPM]
        holder = min(holders, key=lambda row: abs(row["ppm"] - at[0]), default=None)
        mine.append({"id": pick["id"], "ppm": at[0], "ppm2": at[1] if len(at) > 1 else None, "by": "chemist",
                     "integral": holder and holder["integral"], "multiplicity": holder["multiplicity"] if holder else "",
                     "couplings_hz": holder["couplings_hz"] if holder else [],
                     "snr": pick["snr"] if pick["snr"] is not None else holder and holder["snr"]})
    rows = mine if cleared else app + mine
    return {"rows": sorted(({key: row[key] for key in ("id", "ppm", "ppm2", "integral", "multiplicity", "couplings_hz", "snr", "by")}
                            for row in rows), key=lambda row: (-row["ppm"], -(row["ppm2"] or 0.))),
            "cleared": cleared, "listed": entry is not None or scan is not None}


class Session(QObject):
    # A widget listens with a method of its own, never a lambda: Qt cuts a method's connection when its widget is
    # deleted, while a lambda's stays for the session's life, is called into the deleted widget, and keeps the widget
    # and this session from ever being collected: each experiment left would stay in memory.
    changed = Signal(str)               # "timepoints", "shown", "spectra", "peaks", "structures", "results", "assignments", "settings"
    timepoint_selected = Signal(str)
    spectrum_selected = Signal(str)
    structure_selected = Signal(str)    # candidate id, "" for none
    atoms_highlighted = Signal(str, list)
    peak_selected = Signal(str, dict)
    selection_cleared = Signal()        # Esc in a viewer: no peak, no lit atoms, no atoms picked for an assignment
    focused = Signal(dict)              # show a compound's signals: {experiment id: [[low, high]] or [[low, high], [low2, high2]]}
    open_signal_stepped = Signal(str, dict, int, int)   # experiment id, peak, 0-based index, total open signals
    question_opened = Signal(str)       # a kept question about signals is to be shown again (its record id)
    progress = Signal(str, float)       # stage sentence and fraction; negative when unknown
    finished = Signal()
    failed = Signal(str)
    prepared = Signal(dict)             # an ``early`` analysis's data-first stage is saved: {"unsettled": [experiment ids]}
    settled = Signal(dict)              # and its last comparison: no scale moves after it, {"moved": [experiment ids]}
    proposed = Signal(list)            # the remarks of the search that runs after an Analyze with Claude showed its result
    imported = Signal(dict)             # what ``import_paths`` added, when its reading is done
    facts_changed = Signal()            # what is reported or known of a compound changed: no row, word or amount does
    _post = Signal(object)              # a call handed from a worker thread to the session's own thread

    example = staticmethod(example)

    def __init__(self, path: str | Path, parent: QObject | None = None):
        super().__init__(parent)
        self.store = Store(path)
        # The worker threads' reads go through a connection of their own: a read under ``Store.reading`` holds its
        # connection's lock for the whole snapshot, and on the window's connection every read the window made waited
        # for it (a pick click held 1 s on a large crude while the comparison was read again).
        self.reader = Store(path)
        self.controller = AnalysisController(self.store)
        self._timepoint = self.controller.analysis["sample_id"]
        self._spectrum = ""
        self._structure = ""
        self._shown = []
        self._runner = None
        self._compared = []   # ``when_compared``'s calls for the running early analysis
        self._remarks = []
        self._remeasured = set()
        self._lc_settings_read = False   # whether the LC viewer's earlier integrations were made records   # the amounts inputs (tubes.gather keys) already measured again in the background
        self._cache = {}   # derived reads, dropped on every change that can alter them
        self._generation = 0   # counts changes: a read made on a worker thread is kept only if none came since (``_recapture``)
        self._capturing = set()   # timepoints whose comparison inputs are being read again after a peak changed
        self._added = set()       # timepoints the last import made: none of their reads is kept yet
        self._measured = None     # (comparison id, amounts) read after the amounts were measured again (``_measure_amounts``)
        self._recapturing = -1    # the change the last of those reads started at
        self._pending, self._pending_lock = {}, threading.Lock()   # changes made on other threads, said once per turn
        self._rebalanced = set()   # (timepoint, Claude runs) whose balance is being or was made again (``_rebalance``)
        self._readers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="import")   # one import after another
        self._reads = ThreadPoolExecutor(max_workers=1, thread_name_prefix="read")   # ``_later``'s reads, not behind an import
        self._writes = ThreadPoolExecutor(max_workers=1, thread_name_prefix="write")   # ``_write``'s writes, in order
        self._picked, self._unpicked = {}, set()   # peaks picked and removed whose write is on its way (``_write``)
        self._clearing = {}   # spectrum: (mark, cleared) of a "Clear all peaks" or its undo whose write is on its way
        self._cosy = {}   # (structure, its 1H shifts): the predicted COSY cross-peaks (``predicted``)
        self._basis, self._basis_asked = None, None   # (store stamp, question basis) last read; the stamp last asked for
        self._imports = set()   # the imports asked for and not yet read: Analyze waits for them
        self._solvents, self._solvents_stop = None, threading.Event()   # the prediction in other NMR solvents, on demand
        self._solvents_busy = False   # whether that prediction is predicting (not only checking what is saved)
        self._post.connect(self._run_posted)
        self._known, self._known_asked = {}, set()   # SMILES -> PubChem's answer; the SMILES asked about in this session
        self._known_thread, self._known_stop = None, threading.Event()
        # the analysis that runs by itself once spectra, compounds or settings changed, in the
        # background: after the changes pause, checked and run in processes below normal priority (``_by_itself``)
        self._by_itself = QTimer(self, singleShot=True, interval=self.BY_ITSELF_MS)
        self._by_itself.timeout.connect(self._analyse_by_itself)
        first = self.experiments(self._timepoint)
        if first:
            self._spectrum = first[0]["id"]
        self._number_markers()

    def close(self) -> None:
        """Stop the workers and close the store; what unfinished work would have reported is dropped. A second call does nothing."""
        if self._readers._shutdown:
            return
        if self._runner is not None:   # its children are ended at once: what they would report is dropped
            self._runner.cancel(now=True)
        self._solvents_stop.set()
        self._known_stop.set()
        if self._solvents is not None:
            self._solvents.join()
        self._readers.shutdown(wait=True, cancel_futures=True)
        self._reads.shutdown(wait=True, cancel_futures=True)
        self._writes.shutdown(wait=True)   # every pick written before the store closes
        if self._runner is not None and self._runner.ident is not None:   # one still waiting for an import never starts
            self._runner.join()
            if self._runner.pool is not None:   # the search after its result, stopped by ``cancel``
                self._runner.pool.join()
        self._post.disconnect(self._run_posted)
        self.reader.close()
        self.store.close()

    def _run_posted(self, call):
        if not self._readers._shutdown:   # a call queued before close() still arrives after it: the store is closed
            call()

    @property
    def path(self) -> Path:
        return Path(self.store.path)

    @property
    def name(self) -> str:
        return self.controller.analysis.get("title") or self.path.stem

    @property
    def analysing(self) -> bool:
        return self._runner is not None and (self._runner.ident is None or self._runner.is_alive())

    def _make_way(self, refusal: str) -> None:
        """Before a change to the spectra or timepoints that a running analysis reads: an analysis the chemist asked for
        refuses it (``ValueError(refusal)``); the one that runs by itself (``_analyse_by_itself``) is stopped, its child
        processes ended at once, and waited for, and the change then starts it again. Without this, spectra
        could not be deleted just after an experiment opens: the analysis by itself starts soon after files are added.
        The wait lets the window paint but takes no clicks or keys, as an experiment's opening does."""
        if not self.analysing:
            return
        runner = self._runner
        if not runner.background:
            raise ValueError(refusal)
        runner.cancel(now=True)
        app = QCoreApplication.instance()
        while self.analysing and runner is self._runner:   # a runner still waiting for an import ends when it starts
            if runner.ident is None:
                time.sleep(.02)
            else:
                runner.join(.02)
            if app is not None:
                app.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        if app is not None:   # its report, said on its way out, ends its run in the runs list
            app.sendPostedEvents()

    def setting(self, name: str, default=None):
        """One value of this experiment's settings record (``mz_tolerance_da``, ``ms_polarity``, ``reduced_motion``...)."""
        from ...providers import load_settings
        return load_settings(self.store).get(name, default)

    def import_note(self) -> str:
        """The line shown once when an experiment imported from an exported file is first opened: which build analyzed
        it, when another than this one (``sharing.import_note``); "" otherwise."""
        from ... import sharing
        from .release import build_commit
        return sharing.import_note(self.store, build_commit)

    def set_setting(self, name: str, value) -> None:
        from ...providers import load_settings
        with self._writing():
            self.store.put("settings", dict(load_settings(self.store), **{name: value}))
            self.controller.change("Setting changed")
        self._changed("settings")

    def notes(self) -> str:
        """The chemist's notes on the reaction (the scheme panel's box), "" when none were written."""
        return str(self.setting("notes", "") or "")

    def set_notes(self, text: str) -> None:
        """Keep the chemist's notes with the experiment. They reach the LLM with the scheme (``consult.packet``) and
        change nothing the app compares or measures, so no result goes out of date and no analysis starts by itself."""
        from ...providers import load_settings
        if text == self.notes():
            return
        with self._writing():
            self.store.put("settings", dict(load_settings(self.store), notes=text))
            self.controller.change("Notes changed")
        self._changed("notes", keep="all")

    # the pause after the last change to the inputs before the analysis runs by itself; 0: never. Long enough for
    # the chemist to finish adding files: a pause of 2 s starts the analysis between one added file and the next, and
    # each start is then stopped and made again by the next file.
    BY_ITSELF_MS = 8000
    INPUTS = {"timepoints", "spectra", "structures", "peaks", "settings"}   # changes an analysis reads

    IDLE_S = 1.   # the pause in the chemist's input after which the analysis by itself shows its result
    INPUT_EVENTS = {QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.Wheel,
                    QEvent.Type.KeyPress, QEvent.Type.KeyRelease}

    def _wait_idle(self, cancelled) -> None:
        """On a worker thread: return once no mouse, wheel or key input has come for ``IDLE_S`` (or ``cancelled`` is
        set, or the session closes). Watched on the session's thread by an event filter set only while waited for."""
        ready = threading.Event()
        self._post.emit(lambda: self._watch_idle(ready, cancelled))
        while not ready.wait(.2):
            if cancelled.is_set() or self._readers._shutdown:
                return

    def _watch_idle(self, ready, cancelled) -> None:
        session = self

        class Watch(QObject):
            last = time.monotonic()

            def eventFilter(self, _watched, event):
                if event.type() in session.INPUT_EVENTS:
                    self.last = time.monotonic()
                return False

        app, watch, timer = QCoreApplication.instance(), Watch(self), QTimer(self, interval=200)
        app.installEventFilter(watch)

        def check():
            if time.monotonic() - watch.last >= self.IDLE_S or cancelled.is_set() or self._readers._shutdown:
                timer.stop()
                app.removeEventFilter(watch)
                watch.deleteLater()
                timer.deleteLater()
                ready.set()
        timer.timeout.connect(check)
        timer.start()

    def _analyse_by_itself(self):
        """Run the app's own analysis by itself when it does not cover the experiment as it is (``runner.up_to_date``,
        asked of a process of its own below normal priority, so the window spends no frame on it), the way Analyze
        does, below normal priority (the runs registry, with ``background``); a click on Analyze, Quick analysis
        or the Analysis stops it and takes its place. Waits while an analysis or an import runs, and while a dialog
        or a menu is open."""
        from . import runs
        from .runner import up_to_date
        if self._readers._shutdown or not self.BY_ITSELF_MS:
            return
        app = QCoreApplication.instance()
        if hasattr(app, "activeModalWidget") and (app.activeModalWidget() or app.activePopupWidget()):
            self._by_itself.start()   # a dialog or a menu is open (files being chosen, the scheme being drawn): not yet
            return
        if self.analysing or any(not future.done() for future in self._imports) or runs.registry().active(self):
            self._by_itself.start()
            return

        def check():
            try:
                current = up_to_date(self.store)
            except Exception:   # the chemist's own Analyze says what is wrong
                traceback.print_exc()
                return
            if not current:
                self._post.emit(lambda: None if self._readers._shutdown or self.analysing or runs.registry().active(self)
                                else runs.registry().analyse(self, consult=False, later=True, background=True))
        threading.Thread(target=check, name="up to date", daemon=True).start()

    def _changed(self, *kinds, keep=""):
        """Drop what the change made out of date and say what changed, on the session's thread whichever thread made
        the change. Each click should cost only what it changed:

        - "" (default): every derived read is dropped, except after ticks and the timepoints shown, which change
          nothing read or measured.
        - "list": a compound was dismissed or kept. The comparisons are kept and marked ``stale`` (none was made
          with this list), and so are what they read and the amounts, which are measured again in the background;
          only the app's assignments are read again.
        - "amounts": the amounts were measured again; nothing else changed.
        - "all": nothing derived changed (a waiting suggestion was dismissed, a compound marked kept).
        - "import": spectra or timepoints were added. As after a picked peak, the comparisons and the amounts are kept,
          marked stale, and every timepoint's is read again on a worker thread (a new timepoint's: none until then);
          the spectra read are kept. The read after an import held the window up to 1 s on a large crude.
        """
        if not QThread.isMainThread():
            # Gathered and said once on the session's thread: a consultation that added eight structures made the window
            # read the comparison again eight times (2.7 s held).
            with self._pending_lock:
                first = not self._pending
                self._pending.setdefault(keep, {}).update(dict.fromkeys(kinds))
            if first:
                self._post.emit(self._say_pending)
            return
        if set(kinds) != {"shown structures"}:   # a tick is written into the rows by ``set_shown``
            self._cache.pop("structures", None)   # rebuilt on the next read after any change
        self._generation += 1
        if keep != "all" and self.INPUTS & set(kinds) and self.BY_ITSELF_MS:
            self._by_itself.start()
        if set(kinds) == {"peaks"} and not keep:
            # A picked or removed peak is an input of the comparisons, so they are read again. The capture held the
            # window 1 to 2 s per pick on a large crude: until it is read again on a worker thread, the
            # comparisons are shown as they were, marked stale, as after a dismissed compound; then the exact read
            # replaces them and the pieces are told once more.
            for key, value in list(self._cache.items()):
                if isinstance(key, tuple) and key[0] == "screen" and value:
                    self._cache[key] = dict(value, stale=True)
            # The app's assignments are kept: they are read from those same comparisons (and the chemist's, which no
            # pick changes), and reading them again held each pick and "Clear all peaks" ~100 ms.
            self._drop(RESULT_READS)
            self._recapture()
        elif keep == "list":
            for key in [key for key in self._cache if isinstance(key, tuple) and key[0] == "captured"]:
                self._screen(key[1])   # read with the inputs as they were (cheap: they are cached), then marked
            for key, value in list(self._cache.items()):
                if isinstance(key, tuple) and key[0] == "screen" and value:
                    self._cache[key] = dict(value, stale=True)
            self._drop(RESULT_READS)
            self._cache.pop("assignments", None)
            own = self._screen(self.controller.analysis["sample_id"])
            if own and not self.analysing and self.store.list("tube-amounts"):
                self._measure_amounts(own)
        elif keep == "import":
            held = {key: dict(value, stale=True) if key[0] == "screen" and value else value for key, value in self._cache.items()
                    if isinstance(key, tuple) and key[0] in ("captured", "screen", "spectrum")}
            amounts = self._cache.get("amounts")
            self._clear()
            self._cache.update(held)
            if amounts is not None:
                self._cache["amounts"] = amounts
            self._recapture([item["id"] for item in self.timepoints()], told=("results",))
        elif keep == "amounts":
            self._cache.pop("amounts", None)
            measured, self._measured = self._measured, None
            own = self._cache.get(("screen", self.controller.analysis["sample_id"]))
            if measured is not None and own and own["id"] == measured[0]:   # read on the worker from this comparison
                self._cache["amounts"] = measured[1]
            self._drop(RESULT_READS)
        elif keep != "all" and not set(kinds) <= VIEW_ONLY:
            self._clear()
        if "results" in kinds and "assignments" not in kinds:   # the app's assignments are read from the results
            kinds = (*kinds, "assignments")
        if "structures" in kinds:
            self._number_markers()
        for kind in kinds:
            self.changed.emit(kind)

    def _say_pending(self):
        with self._pending_lock:
            pending, self._pending = self._pending, {}
        for keep, kinds in pending.items():
            self._changed(*kinds, keep=keep)

    # ---- timepoints and spectra -------------------------------------------------------------------------------

    def _clear(self) -> None:
        """Drop every derived read; a read still running on a worker thread (`_recapture`) is then not kept."""
        self._cache.clear()
        self._generation += 1
        self._capturing = set()

    def _drop_runs(self) -> None:
        """Drop the LC-MS runs read for display (``spectrum``); the NMR spectra read are kept."""
        for key in [key for key, value in self._cache.items()
                    if isinstance(key, tuple) and key[0] == "spectrum" and value.get("kind") == "LC-MS"]:
            del self._cache[key]

    def _drop(self, kinds) -> None:
        """Drop the kept reads whose key starts with one of ``kinds`` ("result", "next steps", ...)."""
        for key in [key for key in self._cache if (key[0] if isinstance(key, tuple) else key) in kinds]:
            del self._cache[key]

    def timepoints(self) -> list[dict]:
        """``[{id, name, role, section, order, experiment_ids, compound_id}]``: starting materials first, then the
        reaction, then after workup, then column fractions, until ``reorder_timepoints`` sets another order.
        ``section`` is what the role files it as, numbered ("Crude 2", ``tubes.section_names``). ``compound_id`` is the
        compound a "starting material" timepoint is a clean sample of, when the chemist has said (``set_timepoint_compound``).
        A reference tube (``tubes.REFERENCE_ROLE``) is no timepoint of the reaction: it is left out."""
        from ...tubes import REFERENCE_ROLE, placed, section_names
        own = self.controller.analysis["sample_id"]
        records = {record["sample_id"]: record for record in self.store.list("tube")}
        aside = {sample for sample, record in records.items() if record.get("role") == REFERENCE_ROLE}
        held = {}
        for experiment in self.store.list("experiment"):
            if experiment.get("role") == "target":
                held.setdefault(experiment.get("sample_id", own), []).append(experiment["id"])
        for run in self._lcms_runs():
            held.setdefault(run["sample_id"], []).append(run["id"])
        found = []
        for sample in dict.fromkeys([own, *records, *held]):
            if sample in aside:
                continue
            record = records.get(sample, {})
            role = record.get("role") or "reaction"
            found.append({"id": sample, "name": record.get("name") or ("Reaction mixture" if sample == own else sample),
                          "role": role, "experiment_ids": held.get(sample, []), "compound_id": record.get("compound_id"),
                          "_key": placed(record, role)})
        found.sort(key=lambda item: item.pop("_key"))
        return [dict(item, order=order, section=section)
                for order, (item, section) in enumerate(zip(found, section_names(item["role"] for item in found)))]

    def shown_timepoints(self) -> list[str]:
        """The timepoints the viewers stack or overlay, bottom first: the selected one alone until ``show_timepoints`` says otherwise."""
        return list(self._shown) or [self._timepoint]

    def show_timepoints(self, timepoint_ids) -> None:
        self._shown = list(dict.fromkeys(timepoint_ids))
        self.changed.emit("shown")

    def experiments(self, timepoint_id: str | None = None) -> list[dict]:
        """The spectra and LC-MS runs, of one timepoint or of all.

        A spectrum is its record as the store keeps it (``id, name, kind`` such as "1H" or "HSQC", ``dimension`` 1 or
        2, ``isotopes, solvent, axes[].frequency_mhz`` and the rest) with ``timepoint_id`` added. An LC-MS run is
        ``{id, name, kind: "LC-MS", dimension: 0, isotopes: [], solvent: None, axes: [], timepoint_id}``.
        Both carry ``source_name`` (the name the file's reader gave, such as "Run-1-30min/1" for experiment 1 of a
        sample folder, else the file's or folder's name) and ``source_path`` (the full path it was read from; "" for
        one read before paths were kept).
        """
        own = self.controller.analysis["sample_id"]
        chosen = {state["id"]: state.get("processing", {}) for state in self.store.list("comparison")}   # the chemist's own solvent, where set
        found = [dict(record, name=record.get("name") or record["kind"], timepoint_id=record.get("sample_id", own),
                      source_name=record.get("source_name") or (   # a reader's own name ("sample/1") before the path's last part
                          Path(record["source_path"]).name if record.get("source_path") else record.get("name") or record["kind"]),
                      source_path=record.get("source_path") or "",
                      solvent=(chosen.get(record["id"], {}).get("solvent_confirmed") and chosen[record["id"]].get("solvent_override"))
                      or record.get("solvent") or record.get("metadata", {}).get("solvent"))
                 for record in self.store.list("experiment") if record.get("role") == "target"]
        found += [{"id": run["id"], "name": run.get("lcms_source") or "LC-MS", "kind": "LC-MS", "dimension": 0, "isotopes": [],
                   "solvent": None, "axes": [], "timepoint_id": run["sample_id"], "source_name": run.get("lcms_source") or "LC-MS",
                   "source_path": run.get("lcms_path") or ""} for run in self._lcms_runs()]
        return [item for item in found if timepoint_id in (None, item["timepoint_id"])]

    def _lcms_runs(self) -> list[dict]:
        """Every saved LC-MS run: the reaction timepoint's from the settings (id ``LCMS_ID``), the others' own records.
        Read once while the store is unchanged (``Store.memo``): decoding the runs took 8 ms on a crude with LC-MS, and
        ``experiments`` and ``timepoints`` ask for them on every call. The records are shared: never change them."""
        from ...providers import load_settings
        own = self.controller.analysis["sample_id"]

        def read():
            settings = load_settings(self.store)
            runs = self.store.list("lcms-run")
            if settings.get("lcms_source"):
                runs.insert(0, dict(settings, id=LCMS_ID, sample_id=own))
            return runs
        return list(self.store.memo("session: LC-MS runs", read))

    def spectrum(self, experiment_id: str) -> dict:
        """The processed arrays of one spectrum or LC-MS run, for display. Safe to call from a worker thread.

        A spectrum: ``{experiment, axes, data, processing}``: ``experiment`` is the record as referenced, ``axes``
        ``[x]`` or ``[x, y]`` in ppm, ``data`` the intensities (``data[y, x]`` in 2D), ``processing`` how it was
        referenced (None for a 2D spectrum that has no rule for it).
        An LC-MS run: ``{kind: "LC-MS", source, trace, peaks, run, detectors, array}`` (``lcms.saved_run``;
        ``array`` holds the diode-array spectra, None for a run saved without them).
        Arrays are NumPy arrays shared between callers and must not be changed.
        """
        key = ("spectrum", experiment_id)
        found = self._cache.get(key)
        if found is None:
            run = next((run for run in self._lcms_runs() if run["id"] == experiment_id), None)
            found = self._cache[key] = self._read_lcms(run) if run else self._read_spectrum(experiment_id)
        return found

    def _read_spectrum(self, experiment_id):
        from ...processed_spectra import effective_experiment, ensure_processing
        from ...tubes import as_compared
        processing = ensure_processing(self.store, experiment_id)
        record = self.store.get("experiment", experiment_id)
        if record.get("sample_id") != self.controller.analysis["sample_id"]:   # every timepoint is compared in its own right
            record = as_compared(record)
        record = effective_experiment(self.store, record, processing=processing)
        return {"experiment": record, "axes": [self.store.read_array(axis["values_hash"]) for axis in record["axes"]],
                "data": self.store.read_array(record["data_hash"]), "processing": processing}

    def _read_lcms(self, run):
        from ...lcms import saved_run
        return saved_run(run, self.store.read_artifact(run["lcms_traces"]) if run.get("lcms_traces") else None)

    def solvent(self, experiment_id: str) -> dict:
        """The NMR solvent of one spectrum: ``{"solvent", "from_file", "chosen", "conflict", "warnings", "choices"}``.

        ``solvent`` is the one in use, ``from_file`` what the file says ("" when it says none), ``chosen`` whether
        the chemist set it; ``conflict`` is True when the file's own record and its name disagree and the chemist
        has not settled it (such a spectrum is not compared); ``warnings`` says so in sentences. ``choices`` are the
        solvents to offer first (``NMR_SOLVENTS``); ``set_solvent`` takes any name.
        """
        from ...comparison import load_state
        from ...processing import solvent_metadata_status
        record = self.store.get("experiment", experiment_id)
        options = load_state(self.store, experiment_id).get("processing", {})
        from_file = record.get("solvent") or record.get("metadata", {}).get("solvent") or ""
        chosen = bool(options.get("solvent_confirmed") and options.get("solvent_override"))
        in_use = options["solvent_override"] if chosen else from_file
        status = solvent_metadata_status(in_use, dict(record.get("metadata", {}), name=record.get("name", "")))
        return {"solvent": in_use, "from_file": from_file, "chosen": chosen, "conflict": status["status"] == "conflict" and not chosen,
                "warnings": list(status["warnings"]), "choices": list(NMR_SOLVENTS)}

    def set_solvent(self, experiment_id: str, solvent: str) -> None:
        """The chemist says which NMR solvent a spectrum was run in ("" goes back to what the file says).

        The spectrum is referenced again to that solvent's signal (a residual-solvent peak picked for the earlier
        solvent is dropped and picked anew), and its compounds are compared through predictions made for the new
        solvent at the next analysis: until then its results are ``stale``.
        """
        from ...comparison import load_state, save_state
        from ...headless import SOLVENT_PEAK, pick_solvent_peaks
        with self._writing():
            state = load_state(self.store, experiment_id)
            state["processing"] = dict(state.get("processing", {}), solvent_override=solvent.strip() or None,
                                       solvent_confirmed=bool(solvent.strip()), manual_peak_ppm=None, alignment=True)
            save_state(self.store, experiment_id, state)
            self.store.delete(SOLVENT_PEAK, experiment_id)
            self.controller.change("NMR solvent of a spectrum set", spectra=True)
            pick_solvent_peaks(self.store, [experiment_id])
        self._changed("spectra", "results")

    def phase(self, experiment_id: str) -> dict | None:
        """What a phase tool needs for one spectrum: ``{"zero", "first", "real", "imaginary"}``; None for a spectrum
        the app did not transform itself (it has no imaginary part) and for a 2D spectrum.

        ``zero`` and ``first`` are the chemist's correction in degrees, 0 and 0 when there is none, as
        ``processing.rephase`` means them (the first-order term turns about the tallest signal). ``real`` and
        ``imaginary`` are the spectrum as transformed, before that correction, the baseline and the referencing, in
        the order of ``spectrum(id)["axes"][0]``.
        """
        from ...comparison import load_state
        record = self.store.get("experiment", experiment_id)
        if record.get("dimension") != 1 or not record.get("imaginary_hash"):
            return None
        zero, first = load_state(self.store, experiment_id).get("processing", {}).get("phase_degrees") or (0., 0.)
        return {"zero": float(zero), "first": float(first), "real": self.store.read_array(record["data_hash"]),
                "imaginary": self.store.read_array(record["imaginary_hash"])}

    def set_phase(self, experiment_id: str, zero: float, first: float) -> None:
        """The chemist's phase correction of one spectrum, in degrees; 0 and 0 is the automatic phase again.

        The spectrum is processed again from its stored real and imaginary parts, so results that read the earlier
        trace are ``stale`` until the next analysis. ``ValueError`` for a spectrum ``phase`` gives None for.
        """
        from ...comparison import load_state, save_state
        if self.phase(experiment_id) is None:
            raise ValueError("This spectrum was not transformed here, so its phase cannot be changed.")
        with self._writing():
            state = load_state(self.store, experiment_id)
            state["processing"] = dict(state.get("processing", {}),
                                       phase_degrees=[float(zero), float(first)] if zero or first else None)
            save_state(self.store, experiment_id, state)
            self.controller.change("Phase adjusted", spectra=True)
        self._changed("spectra", "results")

    def tolerance_question(self) -> dict | None:
        """The Yes/No to put to the chemist after an analysis re-referenced a spectrum for a solvent shift and compounds
        stay open: ``{"experiment_ids", "text"}`` (``screening_workflow.tolerance_question``), None when there is none."""
        from ...screening_workflow import tolerance_question
        screen = self._screen()
        return tolerance_question(self.store, screen) if screen else None

    def answer_tolerance(self, yes: bool) -> None:
        """Keep the chemist's answer to ``tolerance_question`` with each experiment it named; a Yes is used by the next
        Analyze (looking 1.5 times further for each compound's signals). Announces ``changed("results")``."""
        from ...screening_workflow import answer_tolerance
        question = self.tolerance_question()
        if not question:
            return
        with self.controller.lock:
            answer_tolerance(self.store, question["experiment_ids"], yes, question["text"])
            self.controller.change("Answered whether to look further for signals")
        self._changed("results")

    def solvent_peak(self, experiment_id: str) -> dict | None:
        """The residual-solvent peak a 1H spectrum is referenced to, when the spectrum offered more than one way:
        ``{"ppm", "by", "expected_ppm", "choices"}``. ``ppm`` is the peak's position as acquired (None: the file's
        own scale is used), ``by`` "app" or "chemist", ``choices`` the peaks that were possible, each ``{"ppm",
        "lines", "snr", "offset_ppm"}``, nearest the literature shift first. None when there was nothing to choose.
        """
        from ...headless import SOLVENT_PEAK
        found = self.store.list(SOLVENT_PEAK, id=experiment_id)
        return {key: found[-1][key] for key in ("ppm", "by", "expected_ppm", "choices")} if found else None

    def set_solvent_peak(self, experiment_id: str, ppm: float | None) -> None:
        """The chemist's choice of the residual-solvent peak (its position as acquired); None: none of them, keep the file's scale."""
        from ...headless import SOLVENT_PEAK
        from ...processed_spectra import choose_solvent_peak, solvent_peak_choices
        with self._writing():
            earlier = (self.store.list(SOLVENT_PEAK, id=experiment_id) or [None])[-1]
            choices = earlier["choices"] if earlier else solvent_peak_choices(self.store, experiment_id)
            expected = earlier["expected_ppm"] if earlier else (choices[0]["ppm"] + choices[0]["offset_ppm"] if choices else None)
            choose_solvent_peak(self.store, experiment_id, ppm)
            self.store.put(SOLVENT_PEAK, {"id": experiment_id, "ppm": None if ppm is None else float(ppm), "by": "chemist",
                                          "expected_ppm": expected, "choices": choices})
            self.controller.change("Residual-solvent peak chosen", spectra=True)
        self._changed("spectra", "results", "assignments")

    def lc_integration(self, experiment_id: str, channel: str) -> dict | None:
        """The chemist's integration of one trace of one LC-MS run (``lc_integration``'s plain JSON state), None when
        the app's own is shown. ``channel`` is a recorded channel's name ("DAD1E") or "array 277 nm"."""
        self._lc_integrations_from_settings()
        found = self.store.list(LC_INTEGRATION, id=f"{experiment_id}|{channel}")
        return found[-1]["value"] if found else None

    def lc_integrations(self, experiment_id: str) -> dict:
        """Every trace of one LC-MS run that has the chemist's integration: ``{channel: value}``, {} when none has
        (a wavelength drawn from the diode array, "array 277 nm", included)."""
        self._lc_integrations_from_settings()
        return {record["channel"]: record["value"] for record in self.store.list(LC_INTEGRATION, experiment_id=experiment_id)}

    def set_lc_integration(self, experiment_id: str, channel: str, value: dict | None) -> None:
        """Keep the chemist's integration of one trace with the experiment, a record of its own (None: back to the
        app's). It outlasts a re-import of the run into the reaction timepoint (same id), goes with the run when it
        is moved and goes when the run is removed. Announces ``changed("lc integration")``; nothing read is dropped."""
        self._lc_integrations_from_settings()
        key = f"{experiment_id}|{channel}"
        with self._writing():
            if value is None:
                self.store.delete(LC_INTEGRATION, key)
            else:
                self.store.put(LC_INTEGRATION, {"id": key, "experiment_id": experiment_id, "channel": channel, "value": value})
        self._changed("lc integration", keep="all")

    def lc_peaks(self, experiment_id: str) -> list[dict]:
        """The peaks the chemist picked in one LC-MS run: ``[{id, experiment_id, trace, minutes, height, mz}]``.

        ``trace`` names what the peak was picked on: a UV trace by its channel as ``lc_integration`` names it ("DAD1E",
        "array 277 nm"), an ion trace as "+ total ion current" or "+ m/z 163.1" (polarity first), a mass spectrum as
        "+ mass spectrum". ``minutes`` is the peak's top (a mass spectrum's: the time selected when it was picked),
        ``height`` the trace's value there as recorded (mAU or counts), ``mz`` the ion's on a mass spectrum, else None."""
        return self.store.list(LC_PICKED_PEAK, experiment_id=experiment_id)

    def add_lc_peaks(self, experiment_id: str, peaks) -> list[str]:
        """Keep picked peaks (``lc_peaks``'s fields but the id) with the run, as one change; returns their ids. They go
        with the run when it is moved or removed. Announces ``changed("lc peaks")``; nothing read is dropped: the
        analysis does not read them."""
        records = [{"id": new_id(), "experiment_id": experiment_id, "created_at": timestamp(),
                    **{key: peak.get(key) for key in ("trace", "minutes", "height", "mz")}} for peak in peaks]
        if records:
            with self._writing():
                for record in records:
                    self.store.put(LC_PICKED_PEAK, record)
            self._changed("lc peaks", keep="all")
        return [record["id"] for record in records]

    def remove_lc_peaks(self, peak_ids) -> None:
        with self._writing():
            for peak_id in peak_ids:
                self.store.delete(LC_PICKED_PEAK, peak_id)
        self._changed("lc peaks", keep="all")

    def nmr_integrals(self, experiment_id: str) -> dict | None:
        """The chemist's integrals of one NMR spectrum, as the viewer keeps them (``{"regions": [{"low", "high"}],
        "reference": index, "value": number of H}``), None when none were drawn."""
        found = self.store.list(NMR_INTEGRATION, id=experiment_id)
        return found[-1]["value"] if found else None

    def set_nmr_integrals(self, experiment_id: str, value: dict | None) -> None:
        """Keep the chemist's integrals of one spectrum with the experiment (None or no regions: none). They go when
        the spectrum is removed. Announces ``changed("nmr integrals")``; nothing read is dropped."""
        with self._writing():
            if not value or not value.get("regions"):
                self.store.delete(NMR_INTEGRATION, experiment_id)
            else:
                self.store.put(NMR_INTEGRATION, {"id": experiment_id, "experiment_id": experiment_id, "value": value})
        self._changed("nmr integrals", keep="all")

    def _lc_integrations_from_settings(self) -> None:
        """Integrations kept by the LC viewer's stand-in (the setting ``lc_integration``, before these calls) become
        records once, so no chemist's edit is lost."""
        if self._lc_settings_read:
            return
        self._lc_settings_read = True
        from ...providers import load_settings
        settings = load_settings(self.store)
        if not settings.get("lc_integration"):
            return
        with self._writing():
            for experiment_id, channels in settings["lc_integration"].items():
                for channel, value in (channels or {}).items():
                    if value and not self.store.list(LC_INTEGRATION, id=f"{experiment_id}|{channel}"):
                        self.store.put(LC_INTEGRATION, {"id": f"{experiment_id}|{channel}", "experiment_id": experiment_id,
                                                        "channel": channel, "value": value})
            self.store.put("settings", {key: value for key, value in settings.items() if key != "lc_integration"})

    def peaks(self, experiment_id: str | None = None) -> list[dict]:
        """The peaks the chemist picked: ``[{id, experiment_id, peak}]``, with those still being written."""
        saved = [record for record in self.store.list("picked-peak") if record["id"] not in self._unpicked]
        held = {record["id"] for record in saved}
        return [{key: record[key] for key in ("id", "experiment_id", "peak")}
                for record in saved + [record for record in self._picked.values() if record["id"] not in held]
                if experiment_id in (None, record["experiment_id"])]

    def add_peak(self, experiment_id: str, peak: dict) -> str:
        return self.add_peaks(experiment_id, [peak])[0]

    def add_peaks(self, experiment_id: str, peaks) -> list[str]:
        """Pick several peaks as one change: a drag across a stretch picked each with a change of its own, and the
        pieces were read again after each (2 s held on a large crude). Shown at once; written on the
        writing thread (``_write``): the write held a pick's frame 250-330 ms."""
        if not peaks:
            return []
        records = [{"id": new_id(), "experiment_id": experiment_id, "peak": dict(peak), "created_at": timestamp()} for peak in peaks]
        self._picked.update((record["id"], record) for record in records)
        reason = "Peak picked" if len(records) == 1 else f"{len(records)} peaks picked"
        self._write(lambda store: [store.put("picked-peak", record) for record in records], reason,
                    lambda: [self._picked.pop(record["id"], None) for record in records])
        self._changed("peaks")
        return [record["id"] for record in records]

    def remove_peak(self, peak_id: str) -> None:
        self._unpicked.add(peak_id)
        self._write(lambda store: store.delete("picked-peak", peak_id), "Picked peak removed",
                    lambda: (self._unpicked.discard(peak_id), self._picked.pop(peak_id, None)))
        self._changed("peaks")

    def app_peaks_cleared(self, experiment_id: str) -> bool:
        """Whether the chemist cleared the app's peaks of this spectrum ("Clear all peaks"): every analysis then reads
        only the chemist's own picks there (``screening_workflow.focus``)."""
        with self._pending_lock:
            pending = self._clearing.get(experiment_id)
        if pending is not None:   # its write is on its way
            return pending[1]
        return bool(self.store.list(PEAKS_CLEARED, id=experiment_id))

    def nmr_spectrum(self, experiment_id: str) -> dict | None:
        """One NMR spectrum's record with ``name`` and ``timepoint_id`` as ``experiments()`` gives them, read alone;
        None for an LC-MS run or no spectrum. ``experiments()`` reads every LC-MS run too: 8 ms a call on a crude with
        one, four calls per spectrum selected for the Peaks panel."""
        try:
            record = self.store.get("experiment", experiment_id)
        except (KeyError, ValueError):   # an LC-MS run, a spectrum just removed, or none selected
            return None
        if record.get("role") != "target" or not record.get("dimension"):
            return None
        return dict(record, name=record.get("name") or record["kind"],
                    timepoint_id=record.get("sample_id", self.controller.analysis["sample_id"]))

    def peak_table(self, experiment_id: str, wait: bool = True) -> dict | None:
        """The Peaks panel's rows for one spectrum: ``{"rows", "cleared", "listed"}``. A row: ``{id, ppm, ppm2 (a map's
        second axis, else None), integral (1H, 19F and 31P: the largest of the app's = 100), multiplicity, couplings_hz, snr,
        by ("app" or "chemist")}``; ``id`` an app row's item in the signal table ("M3"), a pick's record id. The app's
        rows are the saved signal table's items of the spectrum (what the analysis and Claude read), else a 1H
        spectrum's multiplets as the table reads them (``signal_table.items_of``), else the saved comparison's peaks;
        ``listed`` is False when there is none of these (a 13C or a map before an analysis). A pick takes the
        multiplicity, coupling and integral of the app's multiplet it lies in. On a cleared spectrum
        (``app_peaks_cleared``) only the chemist's rows. With ``wait`` False, None while it is read on a worker
        thread, then ``changed("peak table")``."""
        if ("peak table", experiment_id) in self._cache:   # kept: its inputs are not read again
            return self._cache[("peak table", experiment_id)]
        experiment = self.nmr_spectrum(experiment_id)
        if experiment is None:
            return {"rows": [], "cleared": False, "listed": False}
        timepoint = experiment["timepoint_id"]
        screen = self._screen(timepoint)
        scan = next((item for item in (screen or {}).get("scans", []) if item.get("experiment_id") == experiment_id), None)
        inputs = (experiment, timepoint, scan, self.peaks(experiment_id), self.app_peaks_cleared(experiment_id))
        return self._later(("peak table", experiment_id), lambda: _peak_rows(self.reader, *inputs), "peak table", wait)

    def cleared_spectra(self) -> list[dict]:
        """The spectra whose app peaks are cleared, as ``experiments()`` gives them, each with ``picks``: how many
        peaks the chemist picked there."""
        with self._pending_lock:   # before the store: a write leaves the pending ones only once it is in the store
            pending = dict(self._clearing)
        cleared = {record["id"] for record in self.store.list(PEAKS_CLEARED)}
        return [dict(item, picks=len(self.peaks(item["id"]))) for item in self.experiments()
                if pending.get(item["id"], (None, item["id"] in cleared))[1]]

    def clear_app_peaks(self, experiment_id: str) -> None:
        """Set the app's peaks of one spectrum aside: from now on every analysis reads the chemist's picks there alone,
        until ``restore_app_peaks``. Announces ``changed("peaks")``, which marks the comparisons stale."""
        self._set_cleared(experiment_id, True, "App's peaks cleared")

    def restore_app_peaks(self, experiment_id: str) -> None:
        """Undo ``clear_app_peaks``: the app's peaks are read with the chemist's again."""
        self._set_cleared(experiment_id, False, "App's peaks included")

    def _set_cleared(self, experiment_id, cleared, reason) -> None:
        """Shown at once, written on the writing thread (``_write``), as a picked peak: the write held the click
        65-110 ms on the window's thread."""
        mark = (object(), cleared)
        with self._pending_lock:
            self._clearing[experiment_id] = mark   # the latest asked, until its write is done

        def write(store):
            if cleared:
                store.put(PEAKS_CLEARED, {"id": experiment_id, "experiment_id": experiment_id, "created_at": timestamp()})
            else:
                store.delete(PEAKS_CLEARED, experiment_id)

        def written():
            with self._pending_lock:
                if self._clearing.get(experiment_id) is mark:
                    del self._clearing[experiment_id]
        self._write(write, reason, written)
        self._changed("peaks")

    def _write(self, write, reason: str, written) -> None:
        """``write(store)`` and the change ``reason`` in one transaction on the writing thread, through the workers'
        connection, one after another in the order asked; then ``written()``, on that thread (it only drops what
        ``peaks`` held in memory: the store has it now, and a write that waits for ``_flush`` must find it dropped).
        A read that must see the writes waits for ``_flush``."""
        def work():
            try:
                with self.controller.lock, self.reader.transaction():
                    write(self.reader)
                    self.controller.change(reason, store=self.reader)
            except Exception:   # said, and what is shown is read from the store again
                traceback.print_exc()
            written()
        self._writes.submit(work)

    @contextmanager
    def _writing(self):
        """A write of the window's own, one transaction under the controller's lock, after the writes on their way
        (``_write``), so that it comes after them as it was asked after them."""
        self._flush()
        with self.controller.lock, self.store.transaction():
            yield

    def _flush(self) -> None:
        """Wait for the writes asked for so far (``_write``); at once when there are none."""
        if not self._writes._shutdown:
            self._writes.submit(lambda: None).result()

    # ---- structures and results -------------------------------------------------------------------------------

    def _roles(self) -> dict:
        """{canonical SMILES: role} for the compounds of the scheme. A compound drawn on both sides is a reactant; a
        solvent, which the record also keeps among the reagents, is a solvent."""
        from ...tubes import _canonical
        reaction = (self.store.list("reaction") or [{}])[-1]
        return {_canonical(smiles): role for role in ("product", "reagent", "solvent", "reactant")
                for smiles in reaction.get(SCHEME_ROLES[role]) or []}

    def _number_markers(self) -> None:
        from ...headless import number_markers
        number_markers(self.controller)

    def _suggestions(self) -> list[dict]:
        """The structures the last analysis suggests and the chemist has neither kept nor dismissed (``headless.suggest_structures``)."""
        return [record for record in self.store.list(SUGGESTION) if record["state"] == "waiting"]

    def structures(self) -> list[dict]:
        """``[{id, name, smiles, molblock, svg, role, origin, note, kept, listed, marker, number, background, result}]``: every listed
        compound, then the structures the last analysis suggests without listing them.

        ``role`` is what the scheme makes of it: "reactant", "reagent", "solvent", "product" or "" (not in the scheme).
        ``origin`` is one of ``ORIGINS``; ``note`` what a suggested structure would explain, "" when nothing was
        said; ``kept`` is False only for a suggested structure the chemist has not kept (``keep_structure``).
        ``listed`` is False for a suggestion that waits: the candidate pool's proposals for what the list leaves
        unexplained, then the checklist's less likely side products. Such a structure is not compared with the
        spectra and has no result until the chemist keeps it; ``remove_structure`` dismisses it for good.
        ``marker`` is the compound's number, from 0, which ``ui.theme.marker`` turns into its shape and colour; it
        stays with the structure when others come and go. ``number`` is the number the bank shows and the questions to
        a model label it by (``headless.bank_numbers``: never reused); ``background`` what of the tube's background it
        is (``knowns.BACKGROUND``), None for the reaction's own. ``result`` is ``result(id)`` for the selected timepoint,
        None before analysis. ``proposed_for`` is ``{"nmr": [labels], "mass": [labels]}``: the NMR signals and
        LC-MS masses a proposed structure was proposed to explain (``proposal_targets``), both empty for every other
        structure. ``shown`` says whether the compound's markers are drawn on the spectra: the chemist's
        tick (``set_shown``) where there is one, else the compounds the selected timepoint's analysis found (when it
        found none: those it calls tentative or cannot tell apart).
        """
        if "structures" not in self._cache:
            self._cache["structures"] = self._structures()
        return [dict(row) for row in self._cache["structures"]]

    def _structures(self) -> list[dict]:
        from ...evidence import stereo_duplicates
        from ...tubes import _canonical
        roles = self._roles()
        molecules = {record["id"]: record for record in self.store.list("molecule")}
        by_id, by_pool = proposal_targets(self.store)

        def targets(entries, role, pooled):
            """What the structure was proposed for; a scheme compound or one the app's rules list was proposed for nothing."""
            if role:
                return {"nmr": [], "mass": []}
            merged = {}
            for found in [*(by_id.get(entry.get("id")) for entry in entries), by_pool.get(pooled) if pooled else None]:
                for kind, labels in (found or {}).items():
                    merged.setdefault(kind, []).extend(label for label in labels if label not in merged[kind])
            return {"nmr": merged.get("nmr", []), "mass": merged.get("mass", [])}

        found = []
        # one row per compound: an entry without stereo marks beside the same compound drawn with them, or its mirror
        # image, is the comparison's one compound (evidence.stereo_duplicates); the row names where each came from
        for candidate in stereo_duplicates(self.store.list("candidate")):
            if not candidate.get("included", True):
                continue
            molecule = molecules.get(candidate.get("molecule_id"), {})
            role = roles.get(_canonical(candidate.get("smiles")), "")
            entries = [candidate, *(candidate.get("duplicates") or ())]
            origins = [entry.get("origin") or _origin(entry, role) for entry in entries]
            origin = "; ".join(dict.fromkeys(origins))
            told = (self.analysis_reading() or {}).get("by", {}).get(candidate["id"])
            found.append({"id": candidate["id"], "name": _shown_name(candidate, told), "smiles": candidate.get("smiles") or "",
                          "molblock": _shown_molblock(molecule), "svg": molecule.get("svg") or "", "role": role,
                          "origin": origin, "note": candidate.get("note") or "",
                          "kept": any(bool(entry.get("kept")) or not found_origin.startswith("suggested")
                                      for entry, found_origin in zip(entries, origins)), "listed": True,
                          "marker": candidate.get("marker", 0), "number": candidate.get("number"), "background": candidate.get("background"),
                          "result": self.result(candidate["id"]),
                          "shown": candidate.get("shown"),
                          # a kept pool suggestion keeps the pool's "Proposed for:" in its note (headless.suggest_structures)
                          "proposed_for": targets(entries, role, _canonical(candidate.get("smiles"))
                                                  if "Proposed for:" in (candidate.get("note") or "") else None)})
        # Until the chemist ticks or unticks a compound, the app decides: before an analysis every compound is shown;
        # after one, only those whose word is Found or Likely (every compound's marks at once
        # crowd the spectrum); the compound selected in the list adds its own marks while selected (viewer).
        # Analyzed from LC-MS alone, where no word is Found, every mass seen (alone or shared) is shown, as before.
        for row in found:
            if row["shown"] is None:
                result = row["result"]
                row["shown"] = (result is None or result.get("word") in STARTS_SHOWN
                                or bool(result.get("lcms_only")) and result.get("state") in ("tentative", "apart"))
        found += [{"id": record["id"], "name": record["name"], "smiles": record["smiles"], "molblock": record["molblock"],
                   "svg": record["svg"], "role": "", "origin": "suggested by the app", "note": record["note"], "kept": False,
                   "listed": False, "marker": record.get("marker", 0), "number": record.get("number"), "background": None,
                   "result": None, "shown": bool(record.get("shown")),
                   "proposed_for": targets((), "", _canonical(record["smiles"]) if record.get("source") == "candidate pool" else None)}
                  for record in self._suggestions()]
        return found

    def set_shown(self, candidate_ids, shown: bool) -> None:
        """The chemist ticks or unticks a compound, or several at once (one id or a list of ids): whether its markers
        are drawn on the spectra and it stands in the scheme strip. The choice is kept with the experiment and
        outlasts later analyses. ``changed("shown structures")`` is announced once, however many ids were given."""
        candidate_ids = [candidate_ids] if isinstance(candidate_ids, str) else list(candidate_ids)
        with self._writing():
            suggested = {record["id"] for record in self.store.list(SUGGESTION)}   # once, not once per compound
            for candidate_id in candidate_ids:
                kind = SUGGESTION if candidate_id in suggested else "candidate"
                self.store.put(kind, dict(self.store.get(kind, candidate_id), shown=bool(shown)))
        for row in self._cache.get("structures", ()):   # the rows stay: reading 48 compounds again held a click 0.1 s
            if row["id"] in candidate_ids:
                row["shown"] = bool(shown)
        self._changed("shown structures")
        if not shown and self._structure in candidate_ids:
            # The selected compound's marks are drawn whether it is ticked or not, so that a click shows an unticked one:
            # unticking the selected compound left its marks on the spectra. Taking it off the spectra unselects it.
            self.select_structure("")

    def scheme(self) -> dict | None:
        """How the reaction scheme is read: ``{"reactants", "reagents", "solvents", "products", "source"}``, each a
        list of SMILES as drawn and each compound under one of them; None when the experiment has no scheme."""
        reactions = self.store.list("reaction")
        if not reactions:
            return None
        read = {key: list(reactions[-1].get(key) or []) for key in SCHEME_ROLES.values()}
        read["reagents"] = [smiles for smiles in read["reagents"] if smiles not in read["solvents"]]   # the record keeps a solvent under both
        return {**read, "source": reactions[-1].get("source") or ""}

    def standard_line(self) -> str:
        """The scheme's optional internal-standard line as the conditions hold it ("mesitylene (0.05 mmol)"), "" without one."""
        reactions = self.store.list("reaction")
        part = next((piece.strip() for piece in re.split(r";|,\s", (reactions[-1].get("conditions") or "") if reactions else "")
                     if "standard" in piece.lower()), "")
        return re.sub(r"\s*internal\s+standard\s*", "", part, flags=re.I).strip()

    def set_standard(self, text: str) -> str:
        """The scheme's optional line (optional, never blocks): the internal standard and its
        amount ("mesitylene 0.05 mmol", "mesitylene 0.5 equiv"). The standard is chosen (``choose_standard``, as the
        amounts' standard) and its amount written into the conditions as "<name> (<amount>) internal standard", where
        the amounts and the balance read it; "" takes both away. The compound set to 1 stays the chemist's choice
        ("Amounts relative to"): it defaults to this standard. Returns what was set, in words. Raises ValueError for
        a name no table or listed structure holds."""
        from ... import flask_balance
        from ...reaction_candidates import INTERNAL_STANDARDS, choose_standard
        text = (text or "").strip()
        amount = flask_balance.AMOUNT.search(text)
        name = (text[:amount.start()] + text[amount.end():]).strip(" ,()") if amount else text
        smiles = ""
        if name:
            known = {title.lower(): (title, key) for title, key in INTERNAL_STANDARDS}
            listed = {(item.get("name") or "").lower(): item["smiles"] for item in self.store.list("candidate") if item.get("smiles")}
            name, smiles = known.get(name.lower(), (name, listed.get(name.lower()) or flask_balance._structure(name, {}) or ""))
            if not smiles:
                raise ValueError(f"{name} is not in the app's tables or among the listed structures: draw it, or type its full name.")
        with self._writing():
            reactions = self.store.list("reaction")
            reaction = reactions[-1] if reactions else {"conditions": "", "solvent": None, "reviewed": False,
                                                        "source": "set in the workbench", "created_at": timestamp()}
            parts = [piece.strip() for piece in re.split(r";|,\s", reaction.get("conditions") or "")
                     if piece.strip() and "standard" not in piece.lower()]
            if name:
                parts.append(f"{name} ({amount.group(0)}) internal standard" if amount else f"{name} internal standard")
            self.store.put("reaction", dict(reaction, conditions="; ".join(parts)))
        choose_standard(self.controller, name, smiles)
        self._changed("structures", "results")
        return (f"Internal standard: {name}" + (f", {amount.group(0)}" if amount else ", its amount not given: ratios only")) if name else (
            "No internal standard: the balance gives ratios only, and a yield needs the standard and its amount.")

    def set_structure_role(self, candidate_id: str, role: str) -> None:
        """The chemist says what a listed compound is in the scheme: "reactant" ("starting material" is taken as the
        same), "reagent", "solvent", "product", or "" to take it out of the scheme.

        The compound leaves every other role, also when it was drawn on both sides. A solvent becomes the reaction
        solvent, whose residual signal the amounts leave out; the record keeps it among the reagents as well, since
        it is still a species in the flask. An experiment without a scheme gets one.
        """
        from ... import common_impurities
        from ...tubes import _canonical
        role = "reactant" if role == "starting material" else role
        if role and role not in SCHEME_ROLES:
            raise ValueError(f"A role is one of: {', '.join(SCHEME_ROLES)}, or none.")
        with self._writing():
            if not self.store.list("candidate", id=candidate_id):
                raise ValueError("Keep the suggested structure first; then it can have a role.")
            smiles = self.store.get("candidate", candidate_id).get("smiles") or ""
            reactions = self.store.list("reaction")
            reaction = reactions[-1] if reactions else {"conditions": "", "solvent": None, "reviewed": False,
                                                        "source": "set in the workbench", "created_at": timestamp()}
            for key in SCHEME_ROLES.values():
                reaction[key] = [text for text in reaction.get(key) or [] if _canonical(text) != _canonical(smiles)]
            if role:
                reaction[SCHEME_ROLES[role]].append(smiles)
            if role == "solvent":
                reaction["reagents"].append(smiles)
            # The amounts and the measured library read the reaction solvent by name, as the residue table names it.
            reaction["reaction_solvent"] = (common_impurities.name_of(reaction["solvents"][0]) or reaction["solvents"][0]
                                            if reaction["solvents"] else reaction.get("solvent"))
            reaction["roles_reviewed"] = True
            self.store.put("reaction", reaction)
            self.controller.change("Role in the scheme changed", candidates=True)
        self._changed("structures", "results")

    def predicted(self, candidate_id: str, experiment_id: str) -> list[dict]:
        """One structure's predicted signals in one spectrum: ``[{"ppm", "ppm2", "atom_ids", "sd", "seen"}]``, [] when
        it has none.

        The shifts are the ones the comparison uses for that spectrum: predicted in its solvent, or measured when
        the compound is in the library of measured compounds. ``sd`` is the prediction's stated uncertainty, None
        when it gives none; cross-peaks carry None. ``seen`` is the measured peak (``{"ppm", "ppm2"}``) the
        timepoint's comparison matched to this signal in an HSQC, HMBC, COSY or 13C spectrum, None when it matched
        none, when the spectrum is a 1H spectrum (its matches are the app's assignments), or before analysis.

        A COSY cross-peak is predicted for each pair of hydrogens on carbon two or three bonds apart and more than
        0.1 ppm apart; longer-range couplings are left out, and a missing COSY cross-peak never counts against a
        compound.
        """
        from ...multispectral import cosy_signals, hc_kind, hc_signals, hmbc_carbon_signals
        try:
            timepoint = self.store.get("experiment", experiment_id).get("sample_id")
            captured = self._captured(timepoint)
        except KeyError:
            return []
        experiment = next((item for item in captured["experiments"] if item["id"] == experiment_id), None)
        source = captured["sources_by_experiment"].get(experiment_id, {}).get(candidate_id)
        candidate = next((item for item in captured["candidates"] if item["id"] == candidate_id), None)
        if experiment is None or source is None or candidate is None:
            return []
        molecule = captured["molecules"].get(candidate.get("molecule_id")) or {}
        places = {identifier: index for index, identifier in enumerate(molecule.get("atom_ids") or [])}

        def atoms(identifiers):
            found = [places.get(identifier, places.get(str(identifier).split(":generated-H-")[0])) for identifier in identifiers]
            return sorted({index for index in found if index is not None})

        screen = self._screen(timepoint)
        row = next((row for row in (screen or {}).get("results", []) if row["candidate_id"] == candidate_id), {})
        matched = (row.get("patterns") or {}).get(experiment_id, {}).get("assignments", [])   # [predicted position, peak]

        def seen(position):
            peak = next((peak for signal, peak in matched if len(signal) == len(position)
                         and all(abs(a - b) < 1e-6 for a, b in zip(signal, position))), None)
            return None if peak is None else {"ppm": float(peak[0]), "ppm2": float(peak[1]) if len(peak) > 1 else None}

        if experiment["dimension"] == 1:
            rows = source.get("bundle", {}).get("resonances", {}).get(experiment["isotopes"][0], [])
            return [{"ppm": float(row["shift_ppm"]), "ppm2": None, "atom_ids": atoms(row.get("atom_ids", [])),
                     "sd": row["uncertainty"] if isinstance(row.get("uncertainty"), (int, float)) else None,
                     "seen": seen([float(row["shift_ppm"])])}
                    for row in rows if isinstance(row.get("shift_ppm"), (int, float))]
        if experiment["isotopes"] == ["1H", "1H"]:
            # what ``cosy_signals`` reads: kept for the session, since the app's assignments in a COSY ask for these
            # again after every picked peak or comparison read (60-90 ms of the window's thread on a 3-COSY reaction)
            key = (molecule.get("molblock"), tuple(molecule.get("atom_ids") or ()), tuple(
                (row.get("shift_ppm"), tuple(row.get("atom_ids", []))) for row in source.get("bundle", {}).get("resonances", {}).get("1H", [])))
            if key not in self._cosy:
                self._cosy[key] = cosy_signals(molecule, source, atoms=True)
            signals = self._cosy[key]
        elif hc_kind(experiment) == "HMBC":
            signals = [(position, carbons) for position, carbons in hmbc_carbon_signals(molecule, source, atoms=True)]
        else:
            signals = [(position, carbons + hydrogens) for position, carbons, hydrogens in hc_signals(molecule, source, atoms=True)]
        return [{"ppm": float(position[0]), "ppm2": float(position[1]), "atom_ids": atoms(identifiers), "sd": None,
                 "seen": seen(position)} for position, identifiers in signals]

    def _captured(self, timepoint_id=None):
        """What the comparison of one timepoint reads (``capture_screen_inputs``), once per change."""
        timepoint_id = timepoint_id or self._timepoint
        key = ("captured", timepoint_id)
        if key not in self._cache:
            from ...screening_workflow import capture_screen_inputs
            self._cache[key] = capture_screen_inputs(self.store, sample_id=timepoint_id)
        return self._cache[key]

    def _screen(self, timepoint_id=None):
        """The saved comparison of one timepoint's spectra with the listed compounds, or None before analysis.

        When a compound or a spectrum changed since, the timepoint's last comparison is given with ``stale`` True:
        a chemist who adds a structure keeps seeing what was found until the next analysis.
        """
        from ...screening_workflow import saved_screen   # the amounts measure from the same one
        timepoint_id = timepoint_id or self._timepoint
        key = ("screen", timepoint_id)
        if key not in self._cache:   # with no comparison saved there is none to find: no capture (it scans the 2D maps)
            if timepoint_id in self._capturing and timepoint_id in self._added:
                return None   # a timepoint just imported: its comparison is being read on a worker thread (``_recapture``)
            screen = (saved_screen(self.store, timepoint_id, self._captured(timepoint_id)["key"])
                      if self.store.has("spectral-screen") else None)
            if screen and timepoint_id in self._capturing:   # read with the inputs before a peak changed (``_recapture``)
                screen = dict(screen, stale=True)
            self._cache[key] = screen
        return self._cache[key]

    def out_of_date(self) -> bool:
        """Whether the app's own analysis does not cover the experiment as it is now: a timepoint with an NMR spectrum
        has no comparison yet (its spectra were added since), or one made before its spectra or the compounds changed.
        Spectra the analysis has not read are not referenced and have no signal list. The rows an analysis listed after
        its comparison (the knowns' residual, water, grease) change nothing here (``screening_workflow.covered``)."""
        from ...screening_workflow import covered
        for timepoint in self.timepoints():
            if any(item.get("dimension") for item in self.experiments(timepoint["id"])):
                screen = self._screen(timepoint["id"])
                if screen is None or screen["stale"] and not covered(self.store, timepoint["id"], self._captured(timepoint["id"])):
                    return True
        return False

    @property
    def predicting_solvents(self) -> bool:
        """Whether the listed compounds are being predicted in other NMR solvents now (``predict_solvents``)."""
        return self._solvents_busy

    def predict_solvents(self, timepoint_id: str | None = None) -> None:
        """Predict the listed compounds' 1H shifts in every NMR solvent that has a model, for the advice "another NMR
        solvent" of ``next_steps``, on a thread of its own; ``changed("next steps")`` when it starts predicting and
        when the shifts are there.

        Asked for when the chemist opens the app's general advice, not by Analyze (it
        was about half a minute of every analysis). Predicts nothing when the timepoint leaves no compound open, when
        no solvent model is installed or when the shifts for the compounds listed now are saved; one at a time.
        """
        from ... import headless
        from ...adapters.csp5 import CSP5Cancelled
        from ...screening_workflow import capture_screen_inputs
        timepoint_id = timepoint_id or self._timepoint
        screen = self._screen(timepoint_id)
        if self._solvents is not None or self.analysing or screen is None or screen["stale"]:
            return

        def started():   # solvent_shifts found nothing saved and predicts: the panel says so
            self._solvents_busy = True
            self.changed.emit("next steps")

        def predict():
            shifts = None
            try:
                store = self.reader   # the workers' connection: the window's reads never wait for this one
                before = store.list(headless.SOLVENT_ADVICE, id="last")
                captured = capture_screen_inputs(store, sample_id=timepoint_id)
                shifts = headless.advise_solvents(store, [(captured, screen)], self._solvents_stop,
                                                  progress=lambda sentence: self._solvents_busy or self._post.emit(started))
            except CSP5Cancelled:   # the session is closing
                pass
            except Exception:   # the advice then has no solvent rows; the next opening asks again
                traceback.print_exc()
            new = shifts is not None and [shifts["id"]] != [pointer["shifts_id"] for pointer in before]

            def arrived():   # on the session's thread; the flag is down before the panel hears of it
                said = self._solvents_busy
                self._solvents, self._solvents_busy = None, False
                if new:
                    self._cache.pop(("next steps", timepoint_id), None)
                    self._cache.pop(("next steps pending", timepoint_id), None)
                if new or said:   # new rows, or the line saying it is predicting must go
                    self.changed.emit("next steps")
            self._post.emit(arrived)

        self._solvents = threading.Thread(target=predict, name="other-solvents", daemon=True)
        self._solvents.start()

    def next_steps(self, timepoint_id: str | None = None, wait: bool = True) -> list[dict]:
        """What the last analysis advises running next for one timepoint (default: the selected one); [] before analysis
        and when its comparison leaves nothing open.

        Reading it takes seconds on a real experiment with 2D maps (the solvent listing rebuilds molecules), so it is
        kept until something changes. With ``wait`` False (what a widget should pass) a call that finds nothing kept
        returns [] at once, reads it on a worker thread and announces ``changed("next steps")`` when it is there;
        with ``wait`` True (a report being saved, a test) it is read here.

        The advice is the app's own, from rules (``next_experiment``), and is read as saved: nothing is computed here.
        Each row is ``{kind, run, sentence, details, open, open_ids, compound_ids, signals, time, checked,
        timepoint_id, stale}``:

        - ``kind`` "experiment" (another NMR experiment), "solvent" (another NMR solvent), "other" (LC-MS, authentic
          material), "acquisition" (the same spectrum acquired differently) or "none" (nothing is predicted to help);
        - ``run`` what to run ("HSQC", "benzene-d₆", "LC-MS"), "" for "none";
        - ``sentence`` the one line to show; ``details`` further sentences, one per compound or signal;
        - ``open`` the sentence saying what is open, ``open_ids`` its compounds, ``compound_ids`` those of them the
          step is predicted to help;
        - ``signals`` the signals predicted to become a compound's own: ``{candidate_id, what, peak}`` with ``peak``
          as everywhere (None for a nucleus the app does not predict); an experiment's also carry ``margin`` (how
          far the nearest other compound's signal is, in prediction errors; None when no other has one) and
          ``nearest`` (``{candidate_id, what, peak}`` of that signal); a solvent's carry ``gap`` (ppm clear there)
          and ``now`` (``{ppm, gap, with: {candidate_id, what, ppm}}``: where it lies now and what lies beside it);
        - ``time`` how long such an experiment takes, ``checked`` what this kind of advice was tested on;
        - ``stale`` True when a structure or spectrum changed since the analysis the advice comes from.
        """
        from ... import next_experiment
        timepoint_id = timepoint_id or self._timepoint
        key, pending = ("next steps", timepoint_id), ("next steps pending", timepoint_id)
        if key in self._cache:
            return [dict(row) for row in self._cache[key]]
        screen = self._screen(timepoint_id)
        if screen is None:   # analyzed from the LC-MS run alone: its advice is what that analysis saved
            record = self.lcms_only(timepoint_id)
            return [dict(row, timepoint_id=timepoint_id, stale=record["stale"]) for row in record["advice"]] if record else []
        spectra = [item for item in self.experiments(timepoint_id) if item["dimension"]]
        measured = [tube for tube in (self._amounts() or {}).get("tubes", []) if tube["sample_id"] == timepoint_id]
        if wait:
            self._cache[key] = next_experiment.steps(self.store, screen, spectra, measured, timepoint_id)
            return [dict(row) for row in self._cache[key]]
        if pending not in self._cache:
            token = self._cache[pending] = object()   # gone when the cache is cleared: a late answer is then dropped

            def read():
                try:
                    rows = next_experiment.steps(self.reader, screen, spectra, measured, timepoint_id)
                except Exception:   # the panel stays empty; the next change asks again
                    rows = []

                def arrived():
                    if self._cache.get(pending) is token:
                        self._cache[key] = rows
                        self.changed.emit("next steps")
                self._post.emit(arrived)

            self._readers.submit(read)
        return []

    def _later(self, key, make, kind, wait):
        """The kept read ``key``; else, with ``wait``, ``make()`` here, and without, None at once while ``make()`` runs
        on the reading thread, kept when it is there and announced with ``changed(kind)``. A change that drops the read
        meanwhile drops its pending mark too, so a late answer is not kept and the next read asks again. ``make`` reads
        through ``reader`` and is given what it needs from the cache by the caller, read here."""
        if key in self._cache:
            return self._cache[key]
        if wait:
            self._cache[key] = make()
            return self._cache[key]
        pending = (key[0] if isinstance(key, tuple) else key, key, "pending")   # dropped with ``key`` by ``_drop``
        if pending not in self._cache:
            token = self._cache[pending] = object()

            def read():
                try:
                    value = make()
                except Exception:   # the store was closed with the session; else said, and nothing kept
                    if not self._reads._shutdown:
                        traceback.print_exc()
                    return

                def arrived():
                    if self._cache.get(pending) is token:
                        del self._cache[pending]
                        self._cache[key] = value
                        self.changed.emit(kind)
                self._post.emit(arrived)

            self._reads.submit(read)
        return None

    def story(self, wait: bool = True) -> list[dict] | None:
        """What happened in this reaction, in short sentences made from the saved results with no model
        (``batch.summarize``'s ``story``: ``[{text, kind, compounds: [ids], signals: [{experiment_id, ppm, ppm2}]}]``,
        cautions first); [] when it says nothing. Kept until something changes. Without ``wait`` (a widget), None
        while it is read on a worker thread, then ``changed("story")``: it held the window 2 s as a large crude opened."""
        from ... import batch
        from ...screening_workflow import saved_screen
        if "story" not in self._cache:
            screens = {item["id"]: self._screen(item["id"]) for item in self.timepoints()}   # the comparisons kept here
        store = self.store if wait else self.reader
        found = self._later("story", lambda: list(batch.summarize(store, lambda sample: screens[sample] if sample in screens
                                                                   else saved_screen(store, sample)).get("story") or []), "story", wait)
        return None if found is None else list(found)

    def composition(self, timepoint_id: str | None = None, wait: bool = True) -> dict | None:
        """What is in one timepoint's flask (``composition.build``), None before it is analyzed; its ``open_signals`` are
        the peaks no one owns (``signal_owners``, grouped by ``composition.open_signals``), the same the spectra colour,
        with the balance per group and the scheme check. Kept until something changes. Its inputs kept here are read
        here; the rest (the evidence tables without ``knowns.reach``, the balance, which measures the 2D maps) without
        ``wait`` (a widget) on a worker thread through ``reader``, None until ``changed("composition")``: the Overview's
        first showing held the window 2.6 s on a large crude."""
        from ... import composition, evidence, flask_balance, signal_table
        timepoint_id = timepoint_id or self._timepoint
        screen = self._screen(timepoint_id)
        if screen is None and self.lcms_only(timepoint_id) is None:
            return None
        key = ("composition", timepoint_id)
        if key not in self._cache:
            rows = self.structures()
            wanted = [row["id"] for row in rows if row["listed"] and (row["result"] or {}).get("state") in composition.IN_FLASK]
            standard, measured = self.internal_standard_id(), (self._amounts() or {}).get("tubes", [])
            spectra = [item for item in self.experiments(timepoint_id) if item.get("dimension")]
            # the kept ones, or what reads them; the flask reads the app's own owners whether or not they are drawn
            owners = {item["id"]: self._owner_inputs(item["id"], True) for item in spectra}
            told = self.analysis_reading() if timepoint_id == self.controller.analysis["sample_id"] else None
            amounts = bool(self._amounts())   # the balance measures nothing itself
            own = self._screen(self.controller.analysis["sample_id"]) if amounts else None
            store = self.store if wait else self.reader

            def make():
                read = evidence.saved(store, timepoint_id) if screen and wanted else {}   # once for all the tables
                tables = {identifier: evidence.table(store, identifier, timepoint_id, reach=False, screen=read) for identifier in wanted} if screen else {}
                found = composition.build(store, rows, timepoint_id, standard, tables, measured)
                owned = {key: kept if kept is not None else _owners(store, *inputs)[1] for key, (kept, inputs) in owners.items()}
                found["open_signals"] = composition.open_signals({item["id"]: (item["name"], item.get("kind") or "/".join(item["isotopes"]),
                                                                               item["isotopes"], owned[item["id"]]) for item in spectra})
                if told:   # what the Analysis explained is not open any more
                    from ... import detailed
                    found["open_signals"] = detailed.still_open(told["ledger"], found["open_signals"])
                factor = ((told or {}).get("unit") or {}).get("factor")
                found.update(analysis={"summary": told["summary"], "created_at": told["created_at"], "balance": told["balance"],
                                       # the medium the Analysis recorded and the app does not list, in the unit shown
                                       "unlisted": [dict(item, amount=None if item["amount"] is None or factor is None
                                                         else factor * (item["amount"][0] + item["amount"][1]) / 2) for item in told["unlisted"]]}
                             if told else None,
                             balance=composition.balance(store, timepoint_id, own) if amounts else [],
                             scheme_check=composition.scheme_check(store, timepoint_id),
                             ledger=flask_balance.read(store, timepoint_id),   # per input and region, as Analyze kept it
                             groups=signal_table.groups(store, timepoint_id))   # the open groups, under the balance
                # made before a Claude run: its words lead the balance, as they lead the cards (``_rebalance``, here)
                found["rebalance"] = found["ledger"] is not None and found["ledger"].get("claude") != flask_balance.claude_mark(store)
                return found
            if self._later(key, make, "composition", wait) is None:
                return None
        if self._cache[key].pop("rebalance", False):
            self._rebalance(timepoint_id)
        return dict(self._cache[key])

    def composition_due(self, timepoint_id: str | None = None) -> bool:
        """Whether the timepoint has a flask to read (``composition`` returns None only while it is read)."""
        timepoint_id = timepoint_id or self._timepoint
        return self._screen(timepoint_id) is not None or self.lcms_only(timepoint_id) is not None

    def _rebalance(self, timepoint_id: str) -> None:
        """Make the timepoint's balance again on a worker thread (under a second), once per Claude run, then read the
        flask again. Without current amounts (being measured again after the Analysis added structures) nothing is made
        and nothing said: the read after the amounts land tries again."""
        from ... import flask_balance
        mark = (timepoint_id, tuple(flask_balance.claude_mark(self.store)))
        if mark in self._rebalanced or self.analysing:
            return
        self._rebalanced.add(mark)

        def make():
            try:   # through the workers' connection: its reads held the window's store lock 0.3 s
                made = flask_balance.compute(self.reader, timepoint_id)
            except Exception:   # the kept balance stays; the next Analyze makes it again
                logging.getLogger(__name__).exception("The balance could not be made again after an analysis")
                return
            if made is None:
                self._rebalanced.discard(mark)
                return
            self._post.emit(lambda: self._changed("results", keep="amounts"))

        self._readers.submit(make)

    def signal_owners(self, experiment_id: str, wait: bool = True) -> list[dict] | None:
        """Whose each picked peak of an analyzed spectrum is: ``[{"position": [ppm] or [ppm, ppm2], "height", "kind",
        "owner", "why"}]``, ``kind`` "compound" (``owner`` its id: in a signal assigned to it as a range, in a 1H multiplet that holds a peak the app or the
        chemist assigned to it, else within ``OWN_PPM`` of one, so a multiplet's other lines are its too), "medium" (the NMR solvent, water, the reaction solvent,
        the standard: ``knowns.explained``), "artifact" (a 13C satellite, a wing, a map artifact) or "open" (no one's).
        [] for a spectrum the analysis did not compare. Until ``evidence.owners`` exists this reads ``knowns.explained``
        and the assignments.

        Kept until something changes. With ``wait`` False (what a widget should pass) a call that finds nothing kept
        returns None at once, works it out on a worker thread and announces ``changed("owners")`` when it is there:
        the map artifacts ``knowns.explained`` finds held the window 1 to 6 s after every change on a chemist's
        experiment with 2D maps.

        Until ``app_marks_shown``, only the chemist's assignments make owners: no "medium" or "artifact" peak and no
        compound of the app's comparison."""
        shown = self.app_marks_shown()
        key = ("owners", experiment_id, shown)
        kept, inputs = self._owner_inputs(experiment_id, shown)
        if kept is not None:
            return [dict(item) for item in kept]
        timepoint = inputs[1]
        if wait:
            explained, self._cache[key] = _owners(self.store, *inputs)
            if shown:
                self._cache["explained", timepoint] = explained
            return [dict(item) for item in self._cache[key]]
        pending = ("owners pending", experiment_id, shown)
        if pending not in self._cache:
            token = self._cache[pending] = object()   # gone when the cache is cleared: a late answer is then dropped

            def read():
                try:
                    explained, found = _owners(self.reader, *inputs)
                except Exception:   # nothing marked; the next change asks again
                    explained, found = None, []

                def arrived():
                    if self._cache.get(pending) is token:
                        self._cache[key] = found
                        if explained is not None and shown:
                            self._cache.setdefault(("explained", timepoint), explained)
                        self.changed.emit("owners")
                self._post.emit(arrived)

            self._readers.submit(read)
        return None

    def _owner_inputs(self, experiment_id: str, shown: bool) -> tuple[list | None, tuple | None]:
        """``(the kept owners, None)``, or ``(None, what _owners reads after the store)``, read here. ``shown``:
        ``app_marks_shown``; without it the knowns of the app's comparison are left out (an empty ``explained``)."""
        key = ("owners", experiment_id, shown)
        if key in self._cache:
            return self._cache[key], None
        experiment = next((item for item in self.experiments() if item["id"] == experiment_id), {})
        timepoint = experiment.get("timepoint_id")
        screen = self._screen(timepoint) if timepoint else None
        scan = next((item for item in (screen or {}).get("scans", []) if item.get("experiment_id") == experiment_id), None)
        if scan is None:
            self._cache[key] = []
            return [], None
        led = shown and self._analysis_ran() and timepoint == self._judged()
        return None, (experiment, timepoint, scan, self._cache.get(("explained", timepoint)) if shown else [],
                      {row["id"] for row in self.structures() if row["listed"]},
                      [(item["peak"], item["candidate_id"]) for item in self._assignments() if item["experiment_id"] == experiment_id
                       and "ppm" in item["peak"] and (shown or item["by"] == "chemist")],   # the analysis's too, once shown
                      led, [item for item in self._named() if item["experiment_id"] == experiment_id] if led else [])

    def _named(self) -> list[dict]:
        """What the analysis that leads the marks named that is no listed compound's: the Full analysis's ledger
        (``assignments.named_by_analysis``) when one is shown, else the Quick analysis's (``consult.named_signals``);
        kept until something changes."""
        if "named" not in self._cache:
            from ... import assignments, consult, detailed
            self._cache["named"] = (assignments.named_by_analysis(self.store) if detailed.reading(self.store) is not None
                                    else consult.named_signals(self.store))
        return self._cache["named"]

    def focus_signals(self, signals) -> None:
        """Show a set of signals in every viewer (a fragment built from open signals, H3): ``focused`` with each
        spectrum's span of them (``[{"experiment_id", "ppm", "ppm2"}]``)."""
        found = {}
        for signal in signals:
            found.setdefault(signal["experiment_id"], []).append(signal)
        self.focused.emit({experiment_id: [[min(item["ppm"] for item in items), max(item["ppm"] for item in items)]]
                           + ([[min(item["ppm2"] for item in items), max(item["ppm2"] for item in items)]]
                              if all(item.get("ppm2") is not None for item in items) else [])
                           for experiment_id, items in found.items()})

    def questions_asked(self) -> list[dict]:
        """The questions about signals kept with the experiment, newest first (``consult.questions_asked``)."""
        from ... import consult
        return consult.questions_asked(self.store, self._question_basis())

    def asked_peaks(self, experiment_id: str) -> list[dict]:
        """For the LC-MS viewer: the peaks of this run a kept question asked about, ``{minutes, record_id, text,
        stale}`` (``consult.asked_peaks``); "Show the answer" calls ``open_question``."""
        from ... import consult
        return consult.asked_peaks(self.store, experiment_id, self._question_basis())

    def asked_marks(self, experiment_id: str) -> list[dict]:
        """For the viewers: the signals of this spectrum a kept question asked about, ``{peak, record_id, text,
        stale}`` (``consult.asked_marks``); a click on one calls ``open_question``."""
        from ... import consult
        return consult.asked_marks(self.store, experiment_id, self._question_basis())

    def _question_basis(self) -> str:
        """``consult.question_basis`` of the store as it is now (``Store.stamp``), read on the reading thread: it reads
        every comparison input, 1.7-2.3 s on a chemist's crude with a kept question, and on the window's thread each
        change (a pick) made the next drawing of the marks wait for it. Until the read of the present store arrives,
        the last one read is given, so a kept question keeps its look for that moment; its arrival is said with
        ``changed("questions")`` when the basis differs. The first comes with ``first_read``; without one it is read
        here. "" with no question kept. Not from the inputs kept here (``_captured``): those are kept after a pick or
        an import until a worker reads them again."""
        from ... import consult
        if not self.store.has(consult.SIGNALS_KIND):
            return ""
        stamp = self.store.stamp()
        if self._basis is None:
            self._basis = (stamp, consult.question_basis(self.store))
        if self._basis[0] != stamp and self._basis_asked != stamp:
            self._basis_asked = stamp

            def read():
                value = consult.question_basis(self.reader)   # "" when the inputs cannot be read

                def arrived():
                    if self._basis_asked != stamp:   # a later change asked again: its read is the one to keep
                        return
                    before, self._basis = self._basis[1], (stamp, value)
                    if value != before:
                        self.changed.emit("questions")
                self._post.emit(arrived)
            self._reads.submit(read)
        return self._basis[1]

    def open_question(self, record_id: str) -> None:
        """Show a kept question again: its answer opens (the consultation panel listens to ``question_opened``) and
        its signals are selected in the viewers."""
        from ... import consult
        record = self.store.list(consult.SIGNALS_KIND, id=record_id)[-1]
        nmr = [dict(item["signal"], experiment_id=item["experiment_id"]) for item in record.get("chosen") or []
               if item.get("experiment_id") and item["signal"].get("ppm") is not None]
        if nmr:
            self.focus_signals(nmr)
            first = nmr[0]
            self.select_peak(first["experiment_id"], {key: value for key, value in first.items() if key != "experiment_id"})
        self.question_opened.emit(record_id)

    def focus(self, candidate_id: str) -> None:
        """Select a compound and show it everywhere: the viewers zoom to its signals in the selected
        timepoint's spectra (``focused``: {experiment id: ranges}, from its assignments), the LC-MS viewer selects its peak."""
        self.select_structure(candidate_id)
        ranges = {}
        experiments = {item["id"]: item for item in self.experiments(self._timepoint)}
        for item in self.assignments(candidate_id=candidate_id):
            if item["experiment_id"] in experiments and "ppm" in item["peak"]:
                ranges.setdefault(item["experiment_id"], []).append(item["peak"])
        found = {}
        for experiment_id, peaks in ranges.items():
            axes = [[min(peak["ppm"] for peak in peaks), max(peak["ppm"] for peak in peaks)]]
            if all(peak.get("ppm2") is not None for peak in peaks):
                axes.append([min(peak["ppm2"] for peak in peaks), max(peak["ppm2"] for peak in peaks)])
            found[experiment_id] = axes
        self.focused.emit(found)
        place = next((row.get("lc") for row in (self.composition() or {}).get("rows", []) if row["id"] == candidate_id), None)
        run = next((item["id"] for item in experiments.values() if item["kind"] == "LC-MS"), None)
        if place and run:
            self.select_peak(run, {"minutes": place["minutes"]})

    def _amounts(self):
        if "amounts" not in self._cache:
            from ... import tubes
            screen = self._screen(self.controller.analysis["sample_id"])   # the one the results are read from
            self._cache["amounts"] = tubes.current(self.store, screen)
            # Amounts measured before for other inputs (by an earlier version of the app, or before a compound was
            # dismissed or drawn) are measured again in the background, from the comparison the window shows, so
            # the ratios do not wait for a whole analysis. Once per set of inputs, so a failure is not repeated.
            if self._cache["amounts"] is None and not self.analysing and screen and self.store.list("tube-amounts"):
                key = tubes.gather(self.store, screen)["key"]
                if key not in self._remeasured:
                    self._remeasured.add(key)
                    self._measure_amounts(screen)
        return self._cache["amounts"]

    def _measure_amounts(self, screen=None) -> None:
        """Measure the amounts in a process of its own (``runner.measure_amounts``: 25 s on a real experiment, which
        on a thread here would hold the window) and announce ``changed("results")`` when they are there.
        ``screen``: the comparison the window shows, when known (else it is looked up there)."""
        from . import runner

        from ... import tubes

        def measure():
            try:
                runner.measure_amounts(self.store, screen["id"] if screen else None)
                # read here too, as ``_amounts`` would from the same comparison: 0.4 s on the window thread
                found = tubes.current(self.reader, screen) if screen else None
            except Exception:   # the ratios stay empty; the next analysis measures them again and says why it cannot
                return

            def arrived():
                self._measured = (screen["id"], found) if screen else None
                self._changed("results", keep="amounts")
            self._post.emit(arrived)

        self._readers.submit(measure)

    def result(self, candidate_id: str, timepoint_id: str | None = None) -> dict | None:
        """What one timepoint's spectra say of one compound, or None before that timepoint is analyzed.

        ``{word, state, reason, ratio, low, high, ratio_signals, ratio_text, ratio_reference, evidence, stale,
        keepable, kept_shifts}``: ``word`` is Found, Tentative, Cannot tell apart, Not found or Not checked
        (``result_text.WORDS``; ``state`` its key); ``reason`` one sentence;
        ``ratio``, ``low`` and ``high`` the amount against the compound whose ratio is 1, None when it has none;
        ``ratio_signals`` the ¹H signals it was integrated from (``{ppm, hydrogens, placed_by, second_carbon}``),
        ``ratio_reference`` which compound is 1 and why (``{id, by}``; ``by`` "chosen", "intended product", "largest
        found compound", "internal standard" or "largest scheme compound") and ``ratio_text`` both in one sentence;
        ``evidence`` a list of ``{kind, text}`` sentences ("NMR", "1H fit", "19F", "31P", "LC-MS", "fragments"); ``stale``
        True when a compound or spectrum changed after the analysis this result comes from (a compound added
        since is Not checked). ``timepoint_id`` None means the selected timepoint.
        """
        timepoint_id = timepoint_id or self._timepoint
        key = ("result", candidate_id, timepoint_id)
        if key not in self._cache:
            found = self._result(candidate_id, timepoint_id)
            if timepoint_id == self.controller.analysis["sample_id"]:   # the timepoint the consultation was asked about
                from ... import consult, detailed
                # Claude decides the undecided, and its amount leads where it gave one, in the table's unit
                tube = next((tube for tube in (self._amounts() or {}).get("tubes", []) if tube["sample_id"] == timepoint_id), None) or {}
                told = self.analysis_reading()   # and where an Analysis judged, the rows defer to it
                names = {item["id"]: item.get("name") or item.get("smiles") for item in self.store.list("candidate")}
                # the reply's own unit where the table's would drop its amounts (consult.reply_unit); an Analysis has its own
                unit, base = (tube.get("reference"), None) if told else self._reply_unit(timepoint_id, tube)
                if unit and unit.get("by") == "reply":
                    found = consult.in_reply_unit(found, base, unit, names.get(unit["id"]) or "the reference compound")
                found = consult.lead_result(self.store, candidate_id, found, unit, self._products(), names)
                if told:
                    found = detailed.lead_result(found, told["by"].get(candidate_id), told["unit"], told["names"], candidate_id)
                # unless the chemist drew a window behind the ratio: then the app's measurement over it leads
                found = _drawn_lead(found, candidate_id, tube, told["unit"] if told else unit,
                                    told["names"].get if told else lambda identifier: next(
                                        (_shown_name(item) for item in self.store.list("candidate") if item["id"] == identifier), None))
            stated = self.nmr_yield() if found and found.get("ratio") is not None and found.get("ratio_reference") else None
            if stated and stated["percent"]:   # an amount per mole of the declared standard is an NMR yield
                from ... import composition, tubes
                listed = {item["id"]: tubes._canonical(item.get("smiles")) for item in self.store.list("candidate")}
                if listed.get(found["ratio_reference"]["id"]) == stated["standard"] and candidate_id != found["ratio_reference"]["id"]:
                    percent, words = composition.yield_words(found["ratio"], stated, listed.get(candidate_id))
                    if words:
                        found = dict(found, percent=percent, percent_text=stated["sentence"], percent_words=words)
            self._cache[key] = found
        found = self._cache[key]
        return None if found is None else dict(found)

    def nmr_yield(self) -> dict | None:
        """What makes an amount per mole of the internal standard an NMR yield (``composition.nmr_yield``, with the
        standard's canonical SMILES as ``standard``); None unless the chemist stated the standard with its amount."""
        key = ("result", "nmr yield")
        if key not in self._cache:
            from ... import composition, tubes
            chosen = (self.setting("internal_standard") or {}).get("smiles")
            stated = composition.nmr_yield(self.store, self.internal_standard()) if chosen else None
            self._cache[key] = dict(stated, standard=tubes._canonical(chosen)) if stated else None
        return self._cache[key]

    def _reply_unit(self, timepoint_id: str, tube: dict) -> tuple[dict | None, float | None]:
        """The compound the rows' amounts are per mole of at the consulted timepoint (``consult.reply_unit``: the
        table's own, or the reply's where the table's would drop the reply's amounts), and, for the reply's, the app's
        own amount of that compound in the table's unit (None: not measured)."""
        key = ("result", "reply unit", timepoint_id)
        if key not in self._cache:
            from ... import consult
            unit = consult.reply_unit(self.store, tube.get("reference"), self._products())
            replied = bool(unit) and unit.get("by") == "reply"
            self._cache[key] = (unit, (self._result(unit["id"], timepoint_id) or {}).get("ratio") if replied else None)
        return self._cache[key]

    def _products(self) -> list[str]:
        """The candidate ids of the scheme's intended products (what a reply's amounts are per mole of)."""
        if "products" not in self._cache:
            from ...knowns import _canonical
            reaction = (self.store.list("reaction") or [{}])[-1]
            wanted = {_canonical(text) for text in reaction.get("products", [])} - {None, ""}
            self._cache["products"] = [item["id"] for item in self.store.list("candidate") if _canonical(item.get("smiles")) in wanted]
        return self._cache["products"]

    def analysis_reading(self) -> dict | None:
        """What the newest Analysis concluded of the listed compounds (``detailed.reading``), with ``unit`` (the compound
        its amounts are shown relative to: the chemist's choice or the declared internal standard where the Analysis
        measured it, else the compound the Analysis set to 1) and ``names``; None without an Analysis."""
        key = ("result", "analysis reading")
        if key not in self._cache:
            from ... import detailed, tubes
            told = detailed.reading(self.store)
            if told is not None:
                listed = self.store.list("candidate")
                # the declared standard by structure, read from the store: the rows themselves are being read here
                standard = (self.setting("internal_standard") or {}).get("smiles")
                standard = tubes._canonical(standard) if standard else None
                declared = next((item["id"] for item in listed if standard and item.get("included", True)
                                 and tubes._canonical(item.get("smiles")) == standard), None)
                wanted = [identifier for identifier in (tubes.options(self.store).get("standard_id"), declared) if identifier]
                names = {item["id"]: _shown_name(item, told["by"].get(item["id"])) for item in listed}
                told = dict(told, unit=detailed.unit(told, wanted), names=names)
            self._cache[key] = told
        return self._cache[key]

    def analysis_recorded(self) -> None:
        """An Analysis was saved with the experiment: the rows and the flask read its words and amounts."""
        self._changed("results")

    def app_marks_shown(self) -> bool:
        """Whether the app's own marks are drawn on the spectra: only once the chemist has run Quick analysis or Full
        analysis on this experiment (a consultation that answered, or a saved Analysis). Before that, the analysis that
        runs by itself still lists, compares and words the compounds, but its assignments were often wrong and they
        were the first thing a chemist saw. While this
        is False, ``assignments`` gives the chemist's own only, ``signal_owners`` colors only the peaks the chemist
        assigned, ``ratio_evidence`` gives None and the LC-MS viewer matches no masses (``lc_table.matches``' ``app``);
        the chemist's picks, assignments and integrals and the predicted positions show as always."""
        return self._analysis_ran()

    def _analysis_ran(self) -> bool:
        """Whether a Quick or Full analysis was run on this experiment: a consultation that answered, or a saved
        Analysis. From then on ``app_marks_shown``, and its assignments stand in place of the app's on the timepoint it
        judged (``assignments.led``, ``_owners``' ``led``). Read once per change of the store (``Store.memo``)."""
        from ... import detailed

        def read():
            return self.store.has(detailed.KIND) or any(
                record.get("status") in ("answered", "cut off") and "formation" not in record
                for record in self.store.list("consultation"))
        return bool(self.store.memo("session: app marks shown", read))

    def lcms_evidence(self, timepoint_id: str | None = None) -> dict | None:
        """What one timepoint's LC-MS run says of each listed compound (``headless.analyse_lcms``), or None before it was
        analyzed: ``{alone, results: {id: {word, state, kind, reason, evidence, uv, same_as}}, advice, unassigned,
        stale}``; ``alone`` when the timepoint had no NMR spectrum, ``stale`` when the compounds or the run changed."""
        from ...headless import LCMS_EVIDENCE, lcms_key, run_settings
        from ...providers import load_settings
        timepoint_id = timepoint_id or self._timepoint
        key = ("result", "lcms evidence", timepoint_id)
        if key not in self._cache:
            records = self.store.list(LCMS_EVIDENCE, id=timepoint_id)
            run = run_settings(self.store, timepoint_id, load_settings(self.store)) if records else None
            self._cache[key] = dict(records[-1], stale=run is None or records[-1]["input_hash"] != lcms_key(self.store, run)) if records else None
        return self._cache[key]

    def lcms_only(self, timepoint_id: str | None = None) -> dict | None:
        """``lcms_evidence`` when it is the timepoint's whole result: analyzed from its LC-MS run alone, with no NMR
        comparison; else None."""
        timepoint_id = timepoint_id or self._timepoint
        record = self.lcms_evidence(timepoint_id)
        return record if record is not None and record.get("alone") and self._screen(timepoint_id) is None else None

    def lcms_headline(self, timepoint_id: str | None = None) -> str | None:
        """The Finished line of an analysis made from the LC-MS run alone ("Finished, analyzed from LC-MS only: 1 mass
        seen, 2 sharing a mass with another compound, 1 mass not seen."), None when the timepoint has an NMR comparison."""
        record = self.lcms_only(timepoint_id)
        if record is None:
            return None
        kinds = [result["kind"] for result in record["results"].values()]
        counts = [f"{kinds.count(kind)} {said}" for kind, said in (("seen", "mass seen"), ("same", "sharing a mass with another compound"),
                                                                   ("not_seen", "mass not seen")) if kinds.count(kind)]
        return "Finished, analyzed from LC-MS only: " + (", ".join(counts) or "no compound listed") + "."

    def _lcms_result(self, candidate_id, timepoint_id):
        from ... import result_text
        from ...headless import uv_text
        record = self.lcms_only(timepoint_id)
        if record is None:
            return None
        found = record["results"].get(candidate_id)
        if found is None:   # listed after that analysis
            found = {"word": result_text.WORDS["not_checked"], "state": "not_checked", "evidence": [], "uv": None,
                     "reason": "Listed after the analysis from LC-MS only: analyze again to match its mass."}
        names = {item["id"]: item.get("name") or item["id"] for item in self.store.list("candidate")}
        uv = found.get("uv")
        return {"word": found["word"], "state": found["state"], "reason": found["reason"], "ratio": None, "low": None, "high": None,
                "ratio_signals": [], "ratio_text": uv_text(uv, names) if uv else "", "ratio_reference": None,
                "evidence": list(found["evidence"]), "stale": record["stale"] or candidate_id not in record["results"],
                "keepable": False, "kept_shifts": None, "lcms_only": True, "uv_share": uv["share"] if uv else None}

    def _result(self, candidate_id, timepoint_id):
        from ... import result_text
        from ...screening_workflow import mixture_fit_text, pattern_text
        screen = self._screen(timepoint_id)
        if screen is None:
            return self._lcms_result(candidate_id, timepoint_id)
        if "candidates" not in self._cache:
            self._cache["candidates"] = {item["id"]: item for item in self.store.list("candidate")}
        candidates = self._cache["candidates"]
        if candidate_id not in candidates:   # a suggestion that waits is not compared
            return None
        names = {key: item.get("name") or key for key, item in candidates.items()}
        row = next((row for row in screen["results"] if row["candidate_id"] == candidate_id), None)
        state, reason = result_text.result(row, names, screen.get("fragments"))
        known = candidates[candidate_id].get("known_word")
        if row is None and known:   # a row for what the knowns name: never compared, its word is the knowns'
            state, reason = known["state"], known["reason"]
        evidence = []
        if row:
            for kind, text in (("NMR", pattern_text(row)[1]), ("1H fit", mixture_fit_text(row, names)[1]),
                               ("19F", (row.get("fluorine") or {}).get("text", "")), ("31P", (row.get("phosphorus") or {}).get("text", ""))):
                if text:
                    evidence.append({"kind": kind, "text": text})
            ranked_by = (row.get("pattern") or {}).get("experiment_id")
            for experiment_id, match in (row.get("patterns") or {}).items():
                if experiment_id == ranked_by:   # said in the line above
                    continue
                what = {"13C": "¹³C signals", "COSY": "COSY cross-peaks"}.get(match["kind"], f"{match['kind']} cross-peaks")
                # "A peak nearby", not "seen": in a crowded map a compound that is not there has peaks near its
                # predicted cross-peaks too. Only a cross-peak no other listed compound predicts moves the result word.
                only_shows = (" A cross-peak missing from this spectrum does not count against a compound."
                              if match["kind"] in ("COSY", "HMBC") else "")
                evidence.append({"kind": match["kind"], "experiment_id": experiment_id,
                                 "text": f"{match['matched']} of {match['total']} predicted {what} have a peak nearby.{only_shows}"})
        by_mass = ((self.lcms_evidence(timepoint_id) or {}).get("results") or {}).get(candidate_id)
        if by_mass:   # the timepoint's LC-MS run, by the same step as without NMR; it changes no verdict
            evidence.append({"kind": "LC-MS", "text": " ".join([f"{by_mass['word']}.", *(item["text"] for item in by_mass["evidence"])])})
        if timepoint_id == self.controller.analysis["sample_id"]:
            from ...fragments import candidate_text
            text = candidate_text(screen.get("fragments"), candidate_id)
            if text:
                evidence.append({"kind": "fragments", "text": text})
        amount, reference = None, {}
        for tube in (self._amounts() or {}).get("tubes", []):
            if tube["sample_id"] == timepoint_id and tube.get("measured"):
                amount = next((item for item in tube["measured"]["rows"] if item["id"] == candidate_id), None)
                reference = tube.get("reference") or {}
        amount = amount if amount and amount.get("amount") is not None else {}
        used = [{"ppm": signal["observed_ppm"], "hydrogens": signal["hydrogens"], "placed_by": signal["located_by"],
                 "second_carbon": bool(signal.get("carbons_under")), "by": signal.get("by") or "integral"}
                for signal in amount.get("signals", []) if signal["used"]]
        ratio_text = ""
        if used and amount.get("basis") == "hydrogens":   # water and grease, named by the knowns: a count of hydrogens
            ratio_text = (f"About {amount['amount']:.2g} H against {names.get(reference.get('id'), 'the reference')} = 1, from the "
                          f"line{'s' if len(used) > 1 else ''} the knowns name at " + ", ".join(f"{signal['ppm']:.2f}" for signal in used[:3])
                          + " ppm: hydrogens, not moles (a water line holds exchanging OH too; grease has no one formula).")
            used = []
        if used:
            def listing(signals):
                return ", ".join(f"{signal['ppm']:.2f} ppm ({signal['hydrogens']:g} H)" for signal in signals[:3]) + (
                    f" and {len(signals) - 3} more" if len(signals) > 3 else "")
            integrated = [signal for signal in used if signal["by"] != "joint fit"]
            fitted = [signal for signal in used if signal["by"] == "joint fit"]   # a window another compound's signal shares
            against = {"chosen": "the compound you set to 1", "intended product": "the intended product",
                       "largest found compound": "the largest compound found", "internal standard": "the internal standard",
                       "largest scheme compound": "the largest scheme compound"}
            chosen_row = next((item for item in screen["results"] if item["candidate_id"] == reference.get("id")), None)
            chosen_state = result_text.result(chosen_row, names, screen.get("fragments"))[0]
            if reference.get("by") == "chosen" and chosen_state != "found":
                # A chemist may set the limiting reagent to 1 on purpose; the ratio then says what the analysis makes of it.
                against["chosen"] = f"the compound you set to 1, whose word in the analysis is {result_text.WORDS[chosen_state]}"
            shared = (f"its share of the ¹H window{'s' if len(fitted) > 1 else ''} at {listing(fitted)} by the ¹H fit "
                      "(another compound's signal is there too)")
            ratio_text = ((f"From its ¹H signal{'s' if len(integrated) > 1 else ''} at {listing(integrated)}, integrated per hydrogen against "
                           if not fitted else f"From its ¹H signal{'s' if len(integrated) > 1 else ''} at {listing(integrated)}, integrated, "
                           f"and {shared}, per hydrogen against " if integrated else f"From {shared}, per hydrogen against ")
                          + (f"{names.get(reference.get('id'), 'the reference')} = 1 ({against.get(reference.get('by'), 'the reference')})."
                             if reference.get("id") != candidate_id else "itself: this compound is the one whose ratio is 1.")
                          + (" The HSQC shows a second carbon at that proton shift, so another compound probably adds to it."
                             if any(signal["second_carbon"] for signal in used) else "") + " Ratios are not yields.")
        from ... import measured_library
        keepable = (timepoint_id == self.controller.analysis["sample_id"] and not screen["stale"]
                    and len(measured_library.storable(row)) >= measured_library.FEWEST)
        return {"word": result_text.WORDS[state], "state": state, "reason": reason, "ratio": amount.get("amount"),
                "low": amount.get("low"), "high": amount.get("high"), "ratio_signals": used, "ratio_text": ratio_text,
                "ratio_reference": dict(reference) if used else None, "evidence": evidence, "stale": screen["stale"],
                "keepable": keepable, "kept_shifts": (row or {}).get("library") or None,
                # False for a structure listed after the comparison: its "not checked" is no result yet
                "compared": row is not None or bool(known)}

    def alternatives(self) -> dict:
        """The consultation's proposals that share a listed compound's signals and have none of their own
        (``consult.alternatives``): {compound id: [{"id", "name", "smiles", "shares", "own", "from"}]}. Each is shown as a
        line under its compound; it has no card and no word."""
        if "alternatives" not in self._cache:
            from ... import consult
            self._cache["alternatives"] = consult.alternatives(self.store)
        return {key: [dict(item) for item in items] for key, items in self._cache["alternatives"].items()}

    def evidence_table(self, candidate_id: str, timepoint_id: str | None = None, wait: bool = True) -> dict | None:
        """What each technique of a timepoint says of one compound (``evidence.table``): ``{"verdict", "by": [{"technique",
        "says", "detail"}], "sentence"}``, None before the timepoint is analyzed. Kept until a result changes.

        With ``wait`` False (what a widget should pass) a call that finds nothing kept returns None at once, works it
        out on a worker thread and announces ``changed("evidence")`` when it is there: the detection reach of each
        spectrum it reads (``knowns.reach``) held the window 0.2 to 0.3 s at the first opening of a compound's details
        after an analysis (offscreen probe on a cluster node)."""
        timepoint_id = timepoint_id or self._timepoint
        key = ("evidence", candidate_id, timepoint_id)
        if key in self._cache:
            return self._cache[key]
        if not self._screen(timepoint_id):
            self._cache[key] = None
            return None
        from ... import evidence
        if wait:
            self._cache[key] = evidence.table(self.store, candidate_id, timepoint_id)
            return self._cache[key]
        pending = ("evidence pending", candidate_id, timepoint_id)
        if pending not in self._cache:
            token = self._cache[pending] = object()   # gone when the cache is cleared: a late answer is then dropped

            def read():
                try:
                    found = evidence.table(self.reader, candidate_id, timepoint_id)
                except Exception:   # no table shown; the next change asks again
                    found = None

                def arrived():
                    if self._cache.get(pending) is token:
                        self._cache[key] = found
                        self.changed.emit("evidence")
                self._post.emit(arrived)

            self._readers.submit(read)
        return None

    def lookalikes(self, timepoint_id: str | None = None) -> dict:
        """The compounds one timepoint's spectra cannot tell apart, gathered by the signals they share, and the model's
        proposals nothing speaks for (``lookalikes``): ``{"groups": [{"kind", "ids", "shared"}], "no_evidence": [ids]}``;
        ``shared`` says what the members share, for ``lookalikes.headline``. The listed stereoisomers one compound of the
        Full analysis stands for are a group of kind "stereo", with its own ``headline``, ``word`` and ``reason``.

        ``groups`` hold every listed compound whose word is Cannot tell apart and that is not in ``no_evidence``, in the
        order of ``structures()``; a group may have one member. A look-alike set of a 1H spectrum alone carries its own
        ``word`` and ``reason`` (``result_text.group_word``). Empty before the timepoint is analyzed."""
        timepoint_id = timepoint_id or self._timepoint
        key = ("lookalikes", timepoint_id)
        if key not in self._cache:
            self._cache[key] = self._lookalikes(timepoint_id)
        found = self._cache[key]
        return {"groups": [dict(group, ids=list(group["ids"])) for group in found["groups"]], "no_evidence": list(found["no_evidence"])}

    def _lookalikes(self, timepoint_id):
        from ... import lookalikes
        from ...ions import polarity_setting
        from ...providers import load_settings
        from ...reaction_candidates import mass_matches
        screen = self._screen(timepoint_id)
        if screen is None:
            return {"groups": [], "no_evidence": []}
        structures = [row for row in self.structures() if row["listed"]]
        results = {row["id"]: self.result(row["id"], timepoint_id) for row in structures}
        settings = load_settings(self.store)
        observed = settings.get("observed_mz", ())

        def fits_mass(smiles):   # as a result's LC-MS line reads the masses (``_result``)
            return bool(observed and smiles and mass_matches(smiles, observed, tolerance_da=settings.get("mz_tolerance_da", .3),
                                                             polarity=polarity_setting(settings), neutral=not settings.get("lcms_peaks")))

        idle = lookalikes.no_evidence(structures, results, fits_mass)
        apart = [row["id"] for row in structures if (results[row["id"]] or {}).get("state") == "apart" and row["id"] not in idle]
        rows = {row["candidate_id"]: row for row in screen["results"]}
        fluorine = screen.get("fluorine")
        from ... import result_text
        sets = {record["id"]: record for record in (screen.get("mixture_fit") or {}).get("groups") or []}
        names = {row["id"]: row["name"] for row in structures}
        found = []
        for group in lookalikes.groups(rows, apart):
            entry = {"kind": group["kind"], "ids": group["ids"], "shared": lookalikes.shared_text(group, fluorine)}
            if group["kind"] == "1H-set" and group["signals"][0] in sets:
                state, reason = result_text.group_word(sets[group["signals"][0]], names, listed=len(structures))
                entry.update(word=result_text.WORDS[state], state=state, reason=reason)
            found.append(entry)
        # One compound of the Full analysis that stands for several listed stereoisomers is one folded row too (four
        # diastereomers each read "Found" where the analysis had left the configuration open).
        together = {}
        for row in structures:
            told = (results[row["id"]] or {}).get("analysis") or {}
            if told.get("covers", 1) > 1:
                together.setdefault(told["key"], []).append(row["id"])
        for ids in together.values():
            result = results[ids[0]]
            found.append({"kind": "stereo", "ids": ids, "shared": "", "word": result["word"], "state": result["state"],
                          "headline": lookalikes.stereo_headline(result["analysis"]["name"], len(ids)),
                          "reason": lookalikes.STEREO_REASON})
        return {"groups": found, "no_evidence": idle}

    # ---- the compound set to 1, and the internal standard -----------------------------------------------------

    def internal_standards(self) -> list[dict]:
        """The internal standards the app offers: ``[{"name", "smiles"}]``."""
        from ...reaction_candidates import INTERNAL_STANDARDS
        return [{"name": name, "smiles": smiles} for name, smiles in INTERNAL_STANDARDS]

    def internal_standard(self) -> str:
        """The name of this experiment's internal standard, "" when none was chosen."""
        return (self.setting("internal_standard") or {}).get("name", "")

    def internal_standard_id(self) -> str | None:
        """The listed compound that is the internal standard, found by structure (a scheme's "TMB" is the list's
        1,3,5-trimethoxybenzene); None when no standard is chosen or it is not listed."""
        from ...tubes import _canonical
        chosen = (self.setting("internal_standard") or {}).get("smiles")
        wanted = _canonical(chosen) if chosen else None
        return next((row["id"] for row in self.structures() if wanted and row["listed"] and _canonical(row["smiles"]) == wanted), None)

    def set_internal_standard(self, name: str, smiles: str = "") -> str | None:
        """Choose the internal standard by its name in ``internal_standards()``, or any compound by its name and
        ``smiles`` (the Role menu's "Standard"); "" removes the choice.

        A chosen standard is listed as a structure at once and returned by its id, once: a compound listed already
        (TMB drawn in the scheme) is that structure. It is predicted and compared like any listed compound at the
        next analysis. Removing the choice leaves the structure on the list.
        """
        from ... import batch
        listed = batch.choose_standard(self.controller, name, smiles)
        self._changed("settings", "structures", "results")
        return listed

    def ratio_references(self, timepoint_id: str | None = None) -> dict:
        """The compounds the ratios can be made relative to, for a control "Amounts relative to: ...":
        ``{"current", "choices", "note"}``.

        ``current`` is ``{"id", "by"}``: the compound whose ratio is 1 in the timepoint (default: the selected one)
        and why (``by`` as in ``result()["ratio_reference"]``; "chosen" when the chemist set it), None before the
        amounts are measured. ``choices`` are ``[{id, name, group, word, measured}]`` in the order to offer them,
        ``group`` being "starting material", "reagent", "product", "found" (the other compounds the analysis
        found), "internal standard" (when one is set) or "other" (any other compound that has a ratio now, so the
        current one is always among the choices). ``word`` is the compound's result word (None before analysis)
        and ``measured`` whether it has a ratio in that timepoint now.

        Any of them may be chosen with ``set_ratio_standard``, found or not: a chemist sets the limiting reagent to
        1 on purpose, and the compound set to 1 is always measured, whatever the analysis says of it. ``note`` says
        what the chemist should know about that choice in this timepoint, "" when nothing: that the analysis does
        not call the chosen compound Found, what the measurement warns of its signals, or why it could not be used
        (then ``current`` is another compound).
        """
        from ... import tubes
        timepoint_id = timepoint_id or self._timepoint
        tube = next((tube for tube in (self._amounts() or {}).get("tubes", []) if tube["sample_id"] == timepoint_id), None) or {}
        measured = {row["id"] for row in (tube.get("plain") or {}).get("rows", []) if row["amount"] is not None}
        standard = self.internal_standard_id()
        rows = [row for row in self.structures() if row["listed"]]
        order = ["starting material", "reagent", "product", "found", "internal standard", "other"]
        choices = []
        for row in rows:
            group = ("internal standard" if row["id"] == standard else
                     {"reactant": "starting material", "reagent": "reagent", "product": "product"}.get(row["role"]) or
                     ("found" if (row["result"] or {}).get("state") == "found" else "other" if row["id"] in measured else None))
            if group:
                choices.append({"id": row["id"], "name": row["name"], "group": group, "word": (row["result"] or {}).get("word"),
                                "measured": row["id"] in measured})
        choices.sort(key=lambda item: order.index(item["group"]))
        chosen = next((row for row in rows if row["id"] == tubes.options(self.store).get("standard_id")), None)
        reference = tube.get("reference")
        said = []
        if chosen and reference and reference.get("by") != "chosen":
            other = next((row["name"] for row in rows if row["id"] == reference.get("id")), "another compound")
            said.append(f"{chosen['name']} could not be used as the compound set to 1 in this timepoint, so the ratios here are "
                        f"relative to {other}.")
            why = [text for text in tube.get("warnings", []) if text.startswith("The compound set to 1 has no signal")]
            # Without a reason from the measurement the compound was not among those measured: it has no predicted shifts.
            said += why[:1] or ["A compound added after the last analysis is measured after the next one."]
        elif chosen and reference:
            state = (chosen["result"] or {}).get("state")
            if state and state != "found":
                said.append(f"{chosen['name']} is set to 1; its word in the analysis is {chosen['result']['word']}.")
            said += [text for text in tube.get("warnings", []) if "the compound set to 1" in text]
        return {"current": dict(reference) if reference else None, "choices": choices, "note": " ".join(said)}

    def ratio_evidence(self, experiment_id: str) -> dict | None:
        """Where the ratios measured on a ¹H spectrum come from, for the viewer to draw; None when no amounts were
        measured on it.

        ``{"sample_id", "reference": {"id", "by"}, "compounds": [{"id", "ratio", "low", "high", "flagged", "signals": [...]}]}``
        holds the compounds that have a ratio. Each signal is ``{low, high, ppm, hydrogens, area, per_hydrogen, used,
        why, key, chemist}``: its window, its integral in hydrogens of the compound whose ratio is 1 (the integral divided by that
        compound's integral per hydrogen), so ``per_hydrogen`` is the ratio this one signal gives, whether the
        ratio used it (a ratio is the median over the used signals) or why not, the key ``set_ratio_window`` takes,
        and whether the chemist drew its window. None until ``app_marks_shown``: the windows are the app's marks.
        """
        if not self.app_marks_shown():
            return None
        tube = next((tube for tube in (self._amounts() or {}).get("tubes", [])
                     if tube.get("experiment_id") == experiment_id and tube.get("measured")), None)
        if tube is None:
            return None
        measured = tube["measured"]
        compounds = []
        for row in measured["rows"]:
            if row["amount"] is None:
                continue
            signals = [{"low": min(signal["range_ppm"]), "high": max(signal["range_ppm"]), "ppm": signal["observed_ppm"],
                        "hydrogens": signal["hydrogens"], "area": signal["area"] / measured["unit_area"],
                        "per_hydrogen": signal.get("amount"), "used": signal["used"], "why": signal.get("why"),
                        "key": signal.get("key"), "chemist": signal.get("set_by") == "chemist"}
                       for signal in row["signals"] if signal.get("range_ppm") and signal.get("area") is not None]
            compounds.append({"id": row["id"], "ratio": row["amount"], "low": row["low"], "high": row["high"],
                              "flagged": bool(row.get("flagged")), "signals": signals})   # a medium's row has none
        return {"sample_id": tube.get("sample_id"), "reference": dict(tube.get("reference") or {}), "compounds": compounds}

    def ratio_window(self, sample_id: str, candidate_id: str, key: str) -> list | None:
        """The window the chemist drew for one signal of a ratio (``[low, high]``), None when it is the app's."""
        from ... import tubes
        return ((tubes.options(self.store).get("signals") or {}).get(sample_id, {}).get(candidate_id, {}).get(key) or {}).get("range")

    def set_ratio_window(self, sample_id: str, candidate_id: str, key: str, window) -> None:
        """Integrate one signal of a ratio over the chemist's ``window`` (``[low, high]`` ppm; None: the app's own
        window again). The amounts are measured again in the background, as for ``set_ratio_standard``."""
        from ... import tubes
        signals = copy.deepcopy(tubes.options(self.store).get("signals") or {})
        choice = signals.setdefault(sample_id, {}).setdefault(candidate_id, {}).setdefault(key, {})
        if window:
            choice["range"] = sorted(float(value) for value in window)
        else:
            choice.pop("range", None)
        tubes.choose(self.controller, signals=signals)
        self._changed("settings", "results")
        self._measure_amounts()

    def ratio_standard(self) -> dict:
        """The compound whose amount is set to 1 for the ratios: ``{"id", "suggested_id"}``. ``id`` is None until the
        chemist chooses (each timepoint is then scaled to its own largest compound and timepoints cannot be
        compared); ``suggested_id`` is a compound whose signals neither move nor change between timepoints, when
        the last analysis found one."""
        from ... import tubes
        told = self.analysis_reading() or {}
        consulted = self.controller.analysis["sample_id"]
        tube = next((tube for tube in (self._amounts() or {}).get("tubes", []) if tube["sample_id"] == consulted), None) or {}
        replied = None if told else self._reply_unit(consulted, tube)[0]
        return {"id": tubes.options(self.store).get("standard_id"), "suggested_id": (self._amounts() or {}).get("suggested_standard_id"),
                "analysis_id": (told.get("unit") or {}).get("id"),   # the unit of an Analysis's amounts, shown until the chemist chooses
                "reply_id": replied["id"] if replied and replied.get("by") == "reply" else None}   # as much for a Quick analysis's (_reply_unit)

    def set_ratio_standard(self, candidate_id: str | None) -> None:
        """Set the compound whose amount is 1 (None or "": no compound). The amounts are measured again in the
        background; ``changed("results")`` is announced at once, with no ratios, and again when they are there."""
        from ... import tubes
        tubes.choose(self.controller, standard_id=candidate_id or None)
        self._changed("settings", "results")
        self._measure_amounts()

    # ---- what is reported and known of a compound (reported.py, known_compounds.py) ----------------------------

    def reported(self, candidate_id: str) -> dict | None:
        """The NMR data the chemist pasted for a listed structure, ``{"text", "source"}``: this experiment's, else
        what this computer keeps for the compound from an earlier one; None without either."""
        from ... import reported
        try:
            return reported.pasted(self.store.get("candidate", candidate_id))
        except KeyError:
            return None

    def set_reported(self, candidate_id: str, text: str, source: str = "") -> None:
        """Keep the data reported for a listed compound as the chemist pasted it (empty ``text``: remove it): with the
        structure in this experiment, and on this computer for the next experiment that lists the compound. Both
        Claude modes read it in their next run; no result word, amount or comparison reads it."""
        from ... import reported
        candidate = dict(self.store.get("candidate", candidate_id))
        entry = reported.keep(candidate.get("smiles") or "", text, source)
        candidate.pop("reported", None)
        with self._writing():
            self.store.put("candidate", candidate | ({"reported": entry} if entry else {}))
        self.facts_changed.emit()

    def known(self, smiles: str) -> dict | None:
        """PubChem's answer for a structure (``known_compounds``), None until it is there."""
        return self._known.get(smiles)

    def look_up_known(self) -> None:
        """Once an analysis has returned its results: find out which listed compounds are known, off the window's
        thread. An answer kept on this computer is read; any other structure's InChIKey is sent to PubChem unless
        the chemist switched that off (``release.lookups_on``). Each structure is asked once in a session, and the
        first request that fails ends the round. ``facts_changed`` says when answers are there."""
        from ... import known_compounds
        from . import release
        if self.analysing or self._known_thread is not None and self._known_thread.is_alive():
            return
        ask = release.lookups_on()
        if not ask and not known_compounds.folder().is_dir():
            return
        rows = self.structures()
        if not any(row["result"] for row in rows):
            return
        wanted = list(dict.fromkeys(row["smiles"] for row in rows if row["listed"] and row["smiles"] and row["smiles"] not in self._known_asked))
        if not wanted:
            return
        self._known_asked.update(wanted)
        stop = self._known_stop

        def work():
            from ...reported import key as inchikey
            found = {}
            for smiles in wanted:
                key = inchikey(smiles)
                answer = known_compounds.cached(key) if key else None
                if answer is None and key and ask:
                    if stop.is_set():
                        return
                    answer = known_compounds.look_up(key)
                    if answer is None:   # PubChem cannot be reached: no more is asked in this round
                        break
                    known_compounds.keep(key, answer)
                    time.sleep(known_compounds.PAUSE_S)
                if answer is not None:
                    found[smiles] = answer
            if found and not stop.is_set():
                try:
                    self._post.emit(lambda: (self._known.update(found), self.facts_changed.emit()))
                except RuntimeError:   # the session was closed while PubChem answered
                    pass

        self._known_thread = threading.Thread(target=work, name="known compounds", daemon=True)
        self._known_thread.start()

    # ---- compounds measured before (the library of kept shifts) -----------------------------------------------

    def keep_shifts(self, candidate_id: str) -> dict | None:
        """The chemist confirms a compound and keeps the shifts measured for it here, on this computer: later
        analyses in the same solvent look for it at these shifts in place of predicted ones.

        Returns the kept entry as ``kept_compounds`` lists it, or None when the comparison gave the compound fewer
        than two HSQC or ¹³C peaks (``result()["keepable"]`` says beforehand). An older entry for the same
        compound and solvent is replaced.
        """
        from ... import measured_library
        entry = measured_library.keep(self.store, candidate_id)
        if entry is None:
            return None
        self._changed("results")   # the compound is compared through its measured shifts from now on
        return next(item for item in self.kept_compounds() if item["id"] == entry["id"])

    def kept_compounds(self) -> list[dict]:
        """The compounds kept with their measured shifts on this computer, newest first: ``[{id, name, smiles,
        molblock, solvent, carried_solvent, carbons, hydrogens, from_analysis, from_spectra, stored_at,
        candidate_id}]``. ``carbons`` and ``hydrogens`` count the kept shifts; ``candidate_id`` is the listed
        structure of this experiment it belongs to, None when it is not listed here."""
        from ... import measured_library
        molecules = {record["id"]: record.get("identity_key") for record in self.store.list("molecule")}
        listed = {molecules.get(candidate.get("molecule_id")): candidate["id"] for candidate in self.store.list("candidate")
                  if candidate.get("included", True)}
        return [{"id": entry["id"], "name": entry.get("name") or "", "smiles": entry.get("smiles") or "", "molblock": entry.get("molblock") or "",
                 "solvent": entry.get("solvent"), "carried_solvent": entry.get("carried_solvent"), "carbons": len(entry.get("carbons", {})),
                 "hydrogens": sum(1 for values in entry.get("hydrogens", {}).values() for value in values if value is not None),
                 "from_analysis": entry.get("from_analysis") or "", "from_spectra": list(entry.get("from_spectra", [])),
                 "stored_at": entry.get("stored_at") or "", "candidate_id": listed.get(entry.get("identity_key"))}
                for entry in reversed(measured_library.read())]

    def forget_shifts(self, entry_id: str) -> None:
        """Remove one kept compound (its ``id`` in ``kept_compounds``) from this computer; it is compared through
        its prediction again."""
        from ... import measured_library
        measured_library.remove(entry_id)
        self._changed("results")

    # ---- assignments ------------------------------------------------------------------------------------------

    def assignments(self, experiment_id: str | None = None, candidate_id: str | None = None) -> list[dict]:
        """``[{id, experiment_id, peak, candidate_id, atom_ids, by, stale, isotopes}]`` (``assignments.listing``).

        ``by`` is "chemist" (stored), "app" (each predicted signal that a timepoint's comparison matched to a measured
        peak, for every analyzed timepoint) or "analysis" (what a Quick or Full analysis said of a signal, with no
        atoms numbered: ``assignments.from_analysis``). An app's match for atoms the chemist has assigned in that
        spectrum is left out, and every app's match until ``app_marks_shown``; from then on the analysis's stand in
        place of the app's on the timepoint it judged (``assignments.led``).
        """
        shown = self.app_marks_shown()
        return [item for item in self._assignments() if (shown or item["by"] == "chemist")
                and experiment_id in (None, item["experiment_id"]) and candidate_id in (None, item["candidate_id"])]

    def _assignments(self) -> list[dict]:
        """``assignments`` of every spectrum, the app's too whatever ``app_marks_shown`` says, kept until a change."""
        from ... import assignments
        if "assignments" not in self._cache:
            screens = [screen for screen in (self._screen(item["id"]) for item in self.timepoints()) if screen]
            found = assignments.listing(self.store, screen={})   # the chemist's
            taken = {(item["experiment_id"], item["candidate_id"], tuple(item["atom_ids"])) for item in found}
            for screen in screens:
                found += [item for item in assignments.from_screen(self.store, screen) + self._cosy_matches(screen)
                          if (item["experiment_id"], item["candidate_id"], tuple(item["atom_ids"])) not in taken]
            if self._analysis_ran():   # its assignments lead on its timepoint
                found = assignments.led(self.store, found, self._screen(self._judged()))
            self._cache["assignments"] = found
        return self._cache["assignments"]

    def _judged(self) -> str:
        """The timepoint whose spectra the analyses judged (``assignments.analyzed``): the reaction's own, or the first
        where that holds no spectrum. Kept until a change."""
        from ... import assignments
        if "judged" not in self._cache:
            self._cache["judged"] = assignments.analyzed(self.store)[0]
        return self._cache["judged"]

    def _cosy_matches(self, screen) -> list[dict]:
        """The app's assignments in COSY spectra: each predicted cross-peak the comparison matched to a measured one,
        on the two carbons whose hydrogens couple (``assignments.from_screen`` gives the 1H and 1H-13C ones)."""
        found = []
        for row in screen.get("results", []):
            for experiment_id, match in (row.get("patterns") or {}).items():
                if match["kind"] != "COSY":
                    continue
                predicted = {(round(item["ppm"], 6), round(item["ppm2"], 6)): item["atom_ids"]
                             for item in self.predicted(row["candidate_id"], experiment_id)}
                for place, (signal, peak) in enumerate(match["assignments"]):
                    atoms = predicted.get((round(signal[0], 6), round(signal[1], 6)))
                    if atoms:
                        found.append({"id": f"app:{row['candidate_id']}:cosy:{experiment_id}:{place}", "experiment_id": experiment_id,
                                      "candidate_id": row["candidate_id"], "peak": {"ppm": float(peak[0]), "ppm2": float(peak[1])},
                                      "atom_ids": atoms, "by": "app", "stale": False, "isotopes": ["1H", "1H"], "predicted": signal})
        return found

    def assign(self, experiment_id: str, peak: dict, candidate_id: str, atom_ids, by: str = "chemist") -> str:
        """The chemist says that a peak belongs to these atoms of a compound; returns the assignment's id.

        What cannot be assigned raises ``ValueError`` with a sentence (``assignments.assign``).
        """
        from ... import assignments
        with self._writing():
            record = assignments.assign(self.store, experiment_id, peak, candidate_id, atom_ids, by)
            self.controller.change("Peak assigned")
        self._changed("assignments")
        return record["id"]

    def unassign(self, assignment_id: str) -> None:
        from ... import assignments
        with self._writing():
            assignments.unassign(self.store, assignment_id)
            self.controller.change("Peak assignment removed")
        self._changed("assignments")

    # ---- what is selected -------------------------------------------------------------------------------------

    def selected_timepoint(self) -> str:
        return self._timepoint

    def selected_spectrum(self) -> str:
        return self._spectrum

    def selected_structure(self) -> str:
        return self._structure

    def select_timepoint(self, timepoint_id: str) -> None:
        """Show one timepoint; its first spectrum becomes the selected spectrum unless one of its own already is."""
        if timepoint_id == self._timepoint:
            return
        self._timepoint = timepoint_id
        # Every kept read names its timepoint or depends on none, so they stay: a switch changes no input; only the
        # list of structures carries the selected timepoint's results. Reading the comparisons' inputs again held
        # the window 0.5-0.7 s per switch on a large crude, the results, the flask and the owners again
        # 150-260 ms. Not while a read after a picked peak is on its way (``_recapture``): that one is then not kept.
        if self._capturing:
            self._clear()
        else:
            self._cache.pop("structures", None)
        if self._shown and timepoint_id not in self._shown:   # a timepoint outside the stack replaces the stack
            self._shown = []
            self.changed.emit("shown")
        self.timepoint_selected.emit(timepoint_id)
        held = [item["id"] for item in self.experiments(timepoint_id)]
        if self._spectrum not in held:
            self.select_spectrum(held[0] if held else "")
        self.changed.emit("results")   # every compound's result is the selected timepoint's

    def select_spectrum(self, experiment_id: str) -> None:
        if experiment_id != self._spectrum:
            self._spectrum = experiment_id
            self.spectrum_selected.emit(experiment_id)

    def select_structure(self, candidate_id: str) -> None:
        candidate_id = candidate_id or ""
        if candidate_id != self._structure:
            self._structure = candidate_id
            self.structure_selected.emit(candidate_id)

    def highlight_atoms(self, candidate_id: str, atoms) -> None:
        self.atoms_highlighted.emit(candidate_id or "", [int(atom) for atom in atoms])

    def select_peak(self, experiment_id: str, peak: dict) -> None:
        self.peak_selected.emit(experiment_id, dict(peak))

    def jump_to_signal(self, experiment_id: str, peak: dict) -> None:
        """Open the spectrum or chromatogram for ``experiment_id``, select ``peak`` and zoom into a focused window
        around it. Always emits ``spectrum_selected`` so a closed or tucked dock raises."""
        if not experiment_id:
            return
        target = None
        for tp in self.timepoints():
            found = next((exp for exp in self.experiments(tp["id"]) if exp["id"] == experiment_id), None)
            if found is not None:
                target = found
                if tp["id"] != self._timepoint:
                    self.select_timepoint(tp["id"])
                break
        self._spectrum = experiment_id
        self.spectrum_selected.emit(experiment_id)
        if target is not None and target.get("kind") == "LC-MS":
            self.select_peak(experiment_id, dict(peak, zoom=True))
            return
        ppm = peak.get("ppm")
        ppm2 = peak.get("ppm2")
        if ppm is not None:
            isotopes = (target or {}).get("isotopes") or ["1H"]
            if ppm2 is not None and len(isotopes) >= 2:
                half1 = 0.6 if isotopes[0] == "1H" else 6.0
                half2 = 0.6 if isotopes[1] == "1H" else 6.0
                self.focused.emit({experiment_id: [[float(ppm) - half1, float(ppm) + half1],
                                                   [float(ppm2) - half2, float(ppm2) + half2]]})
            else:
                half = 0.5 if isotopes[0] == "1H" else 5.0
                self.focused.emit({experiment_id: [[float(ppm) - half, float(ppm) + half]]})
        self.select_peak(experiment_id, peak)

    def clear_selection(self) -> None:
        """Esc in a viewer: no peak is selected (an empty peak, as a click on empty baseline says), and then
        ``selection_cleared`` asks the bank to drop the atoms picked for an assignment as well."""
        self.peak_selected.emit(self._spectrum, {})
        self.selection_cleared.emit()

    # ---- writes -----------------------------------------------------------------------------------------------

    def add_timepoint(self, name: str, role: str = "reaction") -> str:
        """A new, empty timepoint; returns its id."""
        from ...tubes import ROLES
        if role not in ROLES:
            raise ValueError(f"A timepoint is one of: {', '.join(ROLES)}.")
        from ... import tubes
        sample_id = tubes.new_timepoint(self.controller, name, role)
        self._changed("timepoints")
        return sample_id

    def split_by_solvent(self, groups: dict, timepoint_id: str) -> list[str]:
        """Give each NMR solvent of ``groups`` (``{solvent: [experiment ids]}``, as ``imported`` reports a folder that
        mixes them) a timepoint of its own: the solvent with the most spectra stays in ``timepoint_id``, each other one
        moves to a new timepoint of the same role named after it. Returns the new timepoints' ids."""
        timepoint = next(item for item in self.timepoints() if item["id"] == timepoint_id)
        kept = max(groups, key=lambda solvent: len(groups[solvent]))
        made = []
        for solvent, experiment_ids in groups.items():
            if solvent == kept:
                continue
            made.append(self.add_timepoint(f"{timepoint['name']} · {solvent}", timepoint["role"]))
            for experiment_id in experiment_ids:
                self.move_spectrum(experiment_id, made[-1])
        return made

    def _describe_timepoint(self, timepoint_id, **changes):
        from ... import tubes
        tubes.describe(self.controller, timepoint_id, **changes)

    def rename_timepoint(self, timepoint_id: str, name: str) -> None:
        if name.strip():
            self._describe_timepoint(timepoint_id, name=name.strip())
            self._changed("timepoints")

    def set_timepoint_role(self, timepoint_id: str, role: str) -> None:
        from ...tubes import ROLES
        if role not in ROLES:
            raise ValueError(f"A timepoint is one of: {', '.join(ROLES)}.")
        self._describe_timepoint(timepoint_id, role=role)
        self._changed("timepoints", "results")

    def move_spectrum(self, experiment_id: str, timepoint_id: str) -> str:
        """Put a spectrum or an LC-MS run into another timepoint; returns its id there (a run that moves into or out
        of the reaction timepoint gets a new id, a spectrum keeps its own).

        What was picked or assigned in it goes with it. The results of both timepoints read other spectra than
        before, so they are ``stale`` until the next analysis. ``ValueError`` when the timepoint is unknown, when it
        already has an LC-MS run and a second one is moved in, or while an analysis the chemist asked for runs (``_make_way``).
        """
        own = self.controller.analysis["sample_id"]
        if timepoint_id not in [item["id"] for item in self.timepoints()]:
            raise ValueError("There is no such timepoint.")
        self._make_way("Stop the analysis, or wait for it, before moving a spectrum.")
        moved = experiment_id
        with self._writing():
            run = next((run for run in self._lcms_runs() if run["id"] == experiment_id), None)
            if run is None:
                record = self.store.get("experiment", experiment_id)
                if record.get("sample_id", own) == timepoint_id:
                    return experiment_id
                referenced = all(axis.get("reference_convention") for axis in record["axes"])
                here = timepoint_id == own   # only the reaction timepoint's spectra are the analysis's own sample in the record
                self.store.put("experiment", dict(
                    record, sample_id=timepoint_id, sample_relation="same_sample" if here else "related_aliquot",
                    eligibility="scoring" if here and referenced else "annotation_only",
                    eligibility_reason="" if here and referenced else "Related aliquot or reference convention has not been established"))
            elif run["sample_id"] != timepoint_id:
                if any(other["sample_id"] == timepoint_id for other in self._lcms_runs()):
                    raise ValueError("That timepoint already has an LC-MS run. Remove it first, or keep the two apart.")
                from ...providers import load_settings
                settings = load_settings(self.store)
                if timepoint_id == own:   # the reaction timepoint's run lives in the settings, where mass matching reads it
                    self.store.put("settings", dict(settings, **{key: run[key] for key in RUN_KEYS if key in run}))
                    self.store.delete("lcms-run", run["id"])
                    moved = LCMS_ID
                elif run["id"] == LCMS_ID:
                    moved = self.store.put("lcms-run", {"id": new_id(), "sample_id": timepoint_id, "created_at": timestamp(),
                                                        **{key: settings[key] for key in RUN_KEYS if key in settings}})["id"]
                    self.store.put("settings", {key: value for key, value in settings.items() if key not in RUN_KEYS})
                else:
                    self.store.put("lcms-run", dict(run, sample_id=timepoint_id))
                for record in self.store.list(LC_INTEGRATION, experiment_id=experiment_id) if moved != experiment_id else ():
                    self.store.delete(LC_INTEGRATION, record["id"])   # the chemist's integrations go with the run's new id
                    self.store.put(LC_INTEGRATION, dict(record, id=f"{moved}|{record['channel']}", experiment_id=moved))
                for record in self.store.list(LC_PICKED_PEAK, experiment_id=experiment_id) if moved != experiment_id else ():
                    self.store.put(LC_PICKED_PEAK, dict(record, experiment_id=moved))   # and its picked peaks
            self.controller.change("Spectrum moved to another timepoint", spectra=True)
        self._clear()
        held = [item["id"] for item in self.experiments(self._timepoint)]
        if self._spectrum in (experiment_id, moved) or self._spectrum not in held:
            self._spectrum = ""   # what was selected left the selected timepoint (or changed its id): select anew
            self.select_spectrum(held[0] if held else "")
        self._changed("timepoints", "spectra", "results")
        return moved

    def _delete_spectra(self, gone) -> list:
        """Delete spectra (ids) and every record that rests on one of them; inside the caller's transaction.
        Returns what was deleted as ``[(kind, record)]``, which ``restore_spectrum`` puts back."""
        from ...headless import SOLVENT_PEAK
        deleted = []
        for kind in ("spectrum-processing", "experimental-splitting", "picked-peak", "assignment", "peak-annotation",
                     "common-impurity-screen", LC_INTEGRATION, LC_PICKED_PEAK, NMR_INTEGRATION):
            for record in self.store.list(kind):
                if record.get("experiment_id") in gone:
                    deleted.append((kind, record))
                    self.store.delete(kind, record["id"])
        for kind in ("comparison", SOLVENT_PEAK, PEAKS_CLEARED, "experiment"):   # kept under the spectrum's own id
            for experiment_id in gone:
                deleted += [(kind, record) for record in self.store.list(kind, id=experiment_id)]
                self.store.delete(kind, experiment_id)
        return deleted

    def remove_spectrum(self, experiment_id: str) -> dict:
        """Take one spectrum or LC-MS run out of the experiment, with what was processed, picked or assigned in it.
        The file it was read from is not touched. The timepoint's results are ``stale`` until the next analysis.

        Raises ``ValueError`` with one sentence while an analysis the chemist asked for runs (one that runs by itself is
        stopped first: ``_make_way``), and for the reaction timepoint's only NMR
        spectrum: an analysis needs one there, so the right spectrum is added first and this one removed after.
        When the removed one was selected, its neighbour in ``experiments()`` order is selected: the next one, else
        the one before, else none. Returns what was deleted, for ``restore_spectrum`` (the viewer's undo).
        """
        from ...providers import load_settings
        self._make_way("Stop the analysis, or wait for it, before removing a spectrum.")
        before = [item["id"] for item in self.experiments(self._timepoint)]
        own = self.controller.analysis["sample_id"]
        with self._writing():
            run = next((run for run in self._lcms_runs() if run["id"] == experiment_id), None)
            if run is not None and experiment_id == LCMS_ID:   # the reaction timepoint's run lives in the settings
                settings = load_settings(self.store)
                saved = {"settings": {key: settings[key] for key in RUN_KEYS if key in settings}}
                self.store.put("settings", {key: value for key, value in settings.items() if key not in RUN_KEYS})
                saved["records"] = self._delete_spectra({experiment_id})   # what was integrated in it
            elif run is not None:
                self.store.delete("lcms-run", experiment_id)
                saved = {"settings": None, "records": [("lcms-run", run)] + self._delete_spectra({experiment_id})}
            else:
                record = self.store.get("experiment", experiment_id)
                if record.get("sample_id", own) == own and not any(
                        other["id"] != experiment_id and other.get("sample_id", own) == own and other.get("role") == "target"
                        for other in self.store.list("experiment")):
                    raise ValueError("This is the reaction timepoint's only spectrum, and an analysis needs one there. "
                                     "Add the right spectrum first, then remove this one.")
                saved = {"settings": None, "records": self._delete_spectra({experiment_id})}
            self.controller.change("Spectrum removed", spectra=True)
        self._clear()
        if self._spectrum == experiment_id:
            place = before.index(experiment_id)
            neighbours = before[place + 1:] + before[:place][::-1]
            held = {item["id"] for item in self.experiments(self._timepoint)}
            self._spectrum = ""
            self.select_spectrum(next((item for item in neighbours if item in held), ""))
        self._changed("timepoints", "spectra", "results")
        return dict(saved, id=experiment_id)

    def restore_spectrum(self, saved: dict) -> None:
        """Put back a spectrum or LC-MS run that ``remove_spectrum`` took out, with everything it returned, and select
        it. Its arrays were never deleted (the store keeps them by content)."""
        from ...providers import load_settings
        self._make_way("Stop the analysis, or wait for it, before bringing a spectrum back.")
        with self._writing():
            if saved.get("settings"):
                self.store.put("settings", dict(load_settings(self.store), **saved["settings"]))
            for kind, record in saved["records"]:
                self.store.put(kind, record)
            self.controller.change("Spectrum brought back", spectra=True)
        self._clear()
        self._changed("timepoints", "spectra", "results")
        back = next((item for item in self.experiments() if item["id"] == saved["id"]), None)
        if back is not None:
            self.select_timepoint(back["timepoint_id"])
            self.select_spectrum(back["id"])

    def remove_timepoint(self, timepoint_id: str) -> None:
        """Take a timepoint out of the experiment: its record, the spectra and LC-MS run read into it, and what was
        picked, assigned or measured in them. The files they were read from are not touched.

        Raises ``ValueError`` for the reaction timepoint the experiment was made with, and while an analysis the chemist
        asked for runs (``_make_way``).
        """
        from ...headless import LAST_SCREEN
        from ...tubes import REFERENCE
        own = self.controller.analysis["sample_id"]
        if timepoint_id == own:
            raise ValueError("The reaction timepoint is the experiment's own and cannot be removed.")
        self._make_way("Stop the analysis, or wait for it, before removing a timepoint.")
        with self._writing():
            gone = {record["id"] for record in self.store.list("experiment") if record.get("sample_id") == timepoint_id}
            self._delete_spectra(gone)
            for kind in ("tube", "lcms-run", REFERENCE):
                for record in self.store.list(kind, sample_id=timepoint_id):
                    self.store.delete(kind, record["id"])
            self.store.delete(LAST_SCREEN, timepoint_id)
            self.controller.change("Timepoint removed", spectra=True)
        self._clear()
        if timepoint_id in self._shown:
            self._shown = [shown for shown in self._shown if shown != timepoint_id]
            self.changed.emit("shown")
        if self._timepoint == timepoint_id:
            self.select_timepoint(own)
        elif self._spectrum in gone:
            held = [item["id"] for item in self.experiments(self._timepoint)]
            self.select_spectrum(held[0] if held else "")
        self._changed("timepoints", "spectra", "results")

    def set_timepoint_compound(self, timepoint_id: str, candidate_id: str | None) -> None:
        """Say which compound a "starting material" timepoint is a clean sample of; None leaves it to the app, which
        takes the one compound charged in the scheme that the timepoint's own spectra find. The next analysis uses
        what that timepoint measures for the compound when it compares the other timepoints."""
        self._describe_timepoint(timepoint_id, compound_id=candidate_id)
        self._changed("timepoints", "results")

    def reorder_timepoints(self, timepoint_ids) -> None:
        """Put the timepoints in this order; ``timepoint_ids`` names every one of them once."""
        timepoint_ids = list(timepoint_ids)
        if sorted(timepoint_ids) != sorted(item["id"] for item in self.timepoints()):
            raise ValueError("The new order must name every timepoint once.")
        with self._writing():
            for order, timepoint_id in enumerate(timepoint_ids):
                self._describe_timepoint(timepoint_id, order=order)
        self._changed("timepoints")

    def import_paths(self, paths, timepoint_id: str | None = None, role: str | None = None) -> None:
        """Add what dropped or opened files and folders hold: spectra, a reaction scheme, an LC-MS run.

        Spectra and LC-MS runs go to ``timepoint_id``; with ``role`` and no timepoint a new timepoint of that role
        is made, named after the first path; with neither they go to the selected timepoint. A scheme belongs to
        the whole experiment. The files are read in the background, one call after another, and each call ends
        with ``imported(dict)``: ``{"timepoint_id", "experiment_ids", "candidate_ids", "reaction_id", "scheme":
        bool, "lcms": bool, "notes", "errors", "mixed_solvents"}``; ``mixed_solvents`` lists each path whose spectra
        are in more than one NMR solvent as ``{"name", "groups": {solvent: [experiment ids]}}`` (see
        ``split_by_solvent``). A path that could not be read gives one sentence in ``errors``
        (and, after the importer's own remarks, in ``notes``) and stops nothing.
        """
        paths = [Path(path) for path in paths]
        if timepoint_id is None and role is not None and paths:
            timepoint_id = self.add_timepoint(paths[0].stem if paths[0].is_file() else paths[0].name, role)
        timepoint_id = timepoint_id or self._timepoint

        def read():
            result = self._read_paths(paths, timepoint_id)
            self._post.emit(lambda: self._imported(result))

        future = self._readers.submit(read)
        self._imports = {item for item in self._imports if not item.done()} | {future}

    def _lcms_of(self, timepoint_id):
        """``(id, peaks)`` of the LC-MS run kept for a timepoint, or None; read from the store, on any thread."""
        from ...providers import load_settings
        if timepoint_id == self.controller.analysis["sample_id"]:
            settings = load_settings(self.store)
            return (LCMS_ID, settings.get("lcms_peaks")) if settings.get("lcms_source") else None
        run = self.store.last("lcms-run", sample_id=timepoint_id)
        return (run["id"], run.get("lcms_peaks")) if run else None

    def _read_paths(self, paths, timepoint_id):
        """The reading of ``import_paths``, on its worker thread; it emits nothing."""
        own = self.controller.analysis["sample_id"]
        result = {"timepoint_id": timepoint_id, "experiment_ids": [], "candidate_ids": [], "reaction_id": None,
                  "scheme": False, "lcms": False, "notes": [], "errors": [], "mixed_solvents": []}
        for path in paths:
            earlier = self._lcms_of(timepoint_id)
            try:
                added = self.controller.import_path(path, sample_id=None if timepoint_id == own else timepoint_id)
            except (BridgeError, ValueError, OSError) as error:
                result["errors"].append(str(error) or f"{path.name} could not be read.")
                continue
            except Exception as error:   # a file no reader expected: the chemist gets a sentence and the app keeps running
                result["errors"].append(f"{path.name} could not be read ({type(error).__name__}: {error}).")
                continue
            result["experiment_ids"] += added["experiment_ids"]
            result["candidate_ids"] += added["candidate_ids"]
            result["notes"] += added["notes"]
            result["reaction_id"] = added["reaction_id"] or result["reaction_id"]
            result["scheme"] = result["scheme"] or bool(added["reaction_id"] or added["candidate_ids"])
            result["lcms"] = result["lcms"] or bool(added["lcms"])
            if added["lcms"] and earlier and earlier != self._lcms_of(timepoint_id):
                # another run took the timepoint's place: the chemist's integration, picked peaks and assignments
                # were made on the run that is gone, and go with it (as when a run is removed)
                with self._writing():
                    self._delete_spectra({earlier[0]})
            if len(added.get("solvents", {})) > 1:
                result["mixed_solvents"].append({"name": path.name, "groups": added["solvents"]})
        from ...headless import list_drawn_compounds, pick_solvent_peaks
        result["notes"] += pick_solvent_peaks(self.store, result["experiment_ids"])
        if result["reaction_id"]:   # the scheme's own compounds are in the bank at once, before any analysis
            try:
                result["candidate_ids"] += list_drawn_compounds(self.controller)
            except ValueError as error:
                result["errors"].append(str(error))
        result["notes"] += result["errors"]
        return result

    def _imported(self, result):
        kinds = (["timepoints", "spectra"] if result["experiment_ids"] or result["lcms"] else []) + (["structures"] if result["scheme"] else [])
        if kinds:
            # a timepoint whose spectra are all this import's had no comparison: it has none until the read
            held = {item["id"] for item in self.experiments(result["timepoint_id"])}
            self._added = {result["timepoint_id"]} if held <= set(result["experiment_ids"]) else set()
            if result["lcms"]:   # a run read anew under the id of the one before it: the arrays kept are the old run's
                self._drop_runs()
            self._changed(*kinds, "results", keep="" if result["scheme"] else "import")
        if not self._spectrum:
            held = [item["id"] for item in self.experiments(self._timepoint)]
            if held:
                self.select_spectrum(held[0])
        self.imported.emit(result)

    def add_structure(self, text: str, name: str = "", origin: str = "drawn", note: str = "") -> str:
        """List a compound from SMILES, molblock or CDXML text; returns its id. A structure that cannot be read raises ``ValueError``.

        ``note`` says what a suggested structure would explain; it is kept with the structure.
        """
        identifier = self._add(text, name, origin, note)
        self._changed("structures", "results")
        return identifier

    def take_scheme_details(self, scheme: dict) -> list[dict]:
        """What a bundle's scheme.txt (as ``batch.read_scheme`` reads it) says beyond its reaction, once that is listed:
        the names the chemist wrote, on the listed structures over the names the app gave them, never over one the
        chemist typed (``batch.name_listed``); its conditions on the reaction; the internal standard it names
        (``batch.describe``). Returns the compounds to ask about (``{"name", "smiles"}``) when the standard is unclear."""
        from ... import batch
        batch.name_listed(self.store, {compound["smiles"]: compound["name"] for compound in scheme["compounds"]})
        with self.controller.lock:
            choices = batch.describe(self.controller, scheme, [])["choices"]
        self._changed("settings", "structures", "results")
        return choices

    def add_structures(self, items) -> list:
        """List several compounds at once, each ``{"text", "name", "origin", "note"}`` as ``add_structure`` takes them,
        and say so once; returns their ids, None in the place of one that cannot be read (the others are listed)."""
        identifiers = []
        for item in items:
            try:
                identifiers.append(self._add(item["text"], item.get("name", ""), item.get("origin", "drawn"), item.get("note", "")))
            except ValueError:
                identifiers.append(None)
        if any(identifiers):
            self._changed("structures", "results")
        return identifiers

    def _add(self, text, name, origin, note):
        if origin not in ORIGINS:
            raise ValueError(f"A structure's origin is one of: {', '.join(ORIGINS)}.")
        stripped = text.strip()
        format = "cdxml" if stripped.startswith("<") else "mol" if "M  END" in text or "\n" in stripped else "smiles"
        with self._writing():
            candidate = self.controller.add_structure(text if format == "mol" else stripped, name, format, source=origin)
            changes = {"included": True, "origin": candidate.get("origin") or origin}
            if note.strip():
                changes["note"] = note.strip()
            if name.strip() and not candidate.get("included", True):
                changes["name"] = name.strip()
            if any(candidate.get(key) != value for key, value in changes.items()):
                candidate = self.store.put("candidate", dict(candidate, **changes))
        return candidate["id"]

    def keep_structure(self, candidate_id: str) -> str:
        """The chemist keeps a suggested structure: it is theirs from now on (``kept`` True). Returns its id.

        A suggestion that waited joins the compound list here, under a new id, with its name, note and marker; it
        is compared with the spectra at the next analysis (every result is ``stale`` until then).
        """
        waiting = self.store.list(SUGGESTION, id=candidate_id)
        with self._writing():
            if waiting:
                suggestion = waiting[-1]
                candidate = self.controller.add_structure(suggestion["smiles"], suggestion["name"], source="suggested by the app")
                self.store.put("candidate", dict(candidate, included=True, origin="suggested by the app", kept=True,
                                                 note=suggestion["note"], marker=suggestion.get("marker"), number=suggestion.get("number")))
                self.store.put(SUGGESTION, dict(suggestion, state="kept"))
                kept = candidate["id"]
            else:
                self.store.put("candidate", dict(self.store.get("candidate", candidate_id), kept=True))
                self.controller.change("Suggested compound kept")
                kept = candidate_id
        if waiting and self._structure == candidate_id:
            self.select_structure(kept)
        self._changed("structures", *(["results"] if waiting else []), keep="list" if waiting else "all")
        return kept

    def remove_structure(self, candidate_id: str) -> None:
        """Take a compound off the list. Its predictions are kept, so adding it again costs nothing. A suggestion
        that waits is dismissed: no later analysis suggests it again."""
        self.remove_structures([candidate_id])

    def remove_structures(self, candidate_ids) -> None:
        """``remove_structure`` for several at once, announced once."""
        listed = False
        with self._writing():
            for candidate_id in candidate_ids:
                waiting = self.store.list(SUGGESTION, id=candidate_id)
                if waiting:
                    self.store.put(SUGGESTION, dict(waiting[-1], state="dismissed"))
                else:
                    self.store.put("candidate", dict(self.store.get("candidate", candidate_id), included=False))
                    listed = True
            if listed:
                self.controller.change("Compound removed from the list", candidates=True)
        if self._structure in candidate_ids:
            self.select_structure("")
        self._changed("structures", *(["results"] if listed else []), keep="list" if listed else "all")

    # ---- analyzing --------------------------------------------------------------------------------------------

    def when_compared(self, call) -> None:
        """Call ``call()`` once, on the analysis's own thread (never the window's), when the running ``early`` analysis
        has saved its comparison, amounts and balance: an Analysis started on its ``prepared`` stage adds them to its
        workspace then (``detailed.DetailedAnalysis.add_comparison``). Dropped when that analysis fails."""
        self._compared.append(call)

    def analyse(self, consult: bool = True, later: bool = False, early: bool = False, background: bool = False) -> None:
        """List, predict, compare every timepoint, measure and propose, in the background (``headless.analyze``).

        ``progress(sentence, fraction)`` reports while it runs; it ends with ``finished()`` or ``failed(sentence)``
        (``runner.STOPPED`` after ``cancel``). ``remarks()`` then holds what the chemist should be told. A second
        call while one analysis runs does nothing.

        When the chemist has stored an API key for the consultation (``consult_widgets.mode() == "key"``), the
        question goes to the model as the analysis starts, and the structures its answer suggests are listed,
        predicted and compared before ``finished``. ``consult`` False runs this analysis without the consultation
        whatever the setting (the chemist declined the spend once the monthly limit is passed). ``later``: the search for
        structures that explain what is left runs after ``finished``, as after Claude's analysis (``Runner``): the analysis
        an Analysis waits for. ``early`` (with ``later``): the chain's data-first stage first, said by ``prepared`` and
        ``settled``, for the Analysis to start on. ``background``: the analysis that runs
        by itself (``_analyse_by_itself``), below normal priority.

        With the consultation and the app's own analysis up to date (``out_of_date``), that analysis is not run again:
        Claude's starts on it at once ("skip when unchanged"; the signal groups' numbers and the
        waiting suggestions stay as they are).
        """
        from . import consult_widgets
        from .runner import Consulting, Runner
        self._flush()   # the analysis reads the picked peaks from the store
        if self.analysing:
            return
        self._compared = []
        with self._writing():   # a clear is undone only until the next analysis
            self.store.delete(CLEARED, "last")
        self._remarks = []
        consultation = (Consulting(self, consult_widgets.stored_key())
                        if consult and consult_widgets.mode() == "key" else None)
        previous = self._runner.pool if self._runner is not None else None
        if previous is not None:   # the last Analyze's search for structures is still running: it stops first
            self._runner.cancel()
        def report(kind, *values):   # on the runner's thread
            if kind == "finished" and early:
                for call in self._compared:
                    call()
            if kind in ("finished", "failed"):
                self._compared = []
            self._post.emit(lambda: self._reported(runner, kind, *values))

        def said(signal):   # the chain's data-first reports, from the runner's thread to the session's
            return lambda info: self._post.emit(lambda: runner is self._runner and signal.emit(dict(info)))

        stages = {"prepared": said(self.prepared), "settled": said(self.settled)} if early and later else {}
        runner = Runner(self.controller, report, consultation=consultation, after=previous, later=later, background=background,
                        idle=self._wait_idle if background else None,
                        analysed=consultation is not None and not self.out_of_date(), **stages)
        self._runner = runner
        self._analysis_started = time.monotonic()
        self.progress.emit("Starting", 0.)

        def start():   # on the session's thread, once every file added before the click is in the experiment
            if runner is self._runner and not self._readers._shutdown:   # not once the session is closed
                runner.read = self._read_after(sorted(item["id"] for item in self.timepoints()))
                runner.start()

        pending = [future for future in self._imports if not future.done()]
        if not pending:
            start()
            return
        # Files still being read (a Bruker folder takes seconds) would otherwise be missing from this analysis.
        self.progress.emit("Waiting for the files being added", -1.)
        threading.Thread(target=lambda: (wait(pending), self._post.emit(start)), name="analyse-wait", daemon=True).start()

    def _reported(self, runner, kind, *values):
        if runner is not self._runner:
            return
        if kind == "progress":
            self.progress.emit(*values)
            return
        if kind == "proposed":   # after the result: the suggestions are in the store now
            self._remarks += list(values[0])
            self._changed("structures", keep="all")
            self.proposed.emit(list(values[0]))
            return
        self._remarks = list(values[-1])
        runner.join()
        self._clear()
        self._cache.update(runner.ready)   # read on the runner's thread: the window rereads nothing at the end
        self._changed("structures", "results", "assignments", keep="all")   # also after a failure: compounds may have been listed
        if kind == "finished":
            from ...batch import remember_analysis
            remember_analysis(time.monotonic() - self._analysis_started)   # the next batch's estimate starts from it
            if runner.consultation is None:   # no model looked: say so and why (a consultation says what it brought itself)
                from .consult_widgets import proposals_line
                self._remarks.append(proposals_line(self.store))
            self.finished.emit()
            return
        from .runner import STOPPED as stopped
        if runner.background and values[0] == stopped:   # a click took its place: nobody waits on it to fail
            from . import runs
            runs.registry().replaced(self)
        else:
            self.failed.emit(values[0])

    def _read_after(self, timepoint_ids):
        """What the window reads first when an analysis ends (each timepoint's comparison inputs and comparison, the
        amounts), read by the runner's thread instead: on one experiment that first read held the window 0.5 to
        0.6 s. Reads through the workers' connection (``reader``) only; the entries go into the cache as they are."""
        from ... import tubes
        from ...screening_workflow import capture_screen_inputs, saved_screen
        own = self.controller.analysis["sample_id"]

        def read():
            found, store = {}, self.reader
            compared = store.has("spectral-screen")   # with none saved, no capture (``_screen``)
            for timepoint_id in timepoint_ids:
                if compared:
                    captured = found[("captured", timepoint_id)] = capture_screen_inputs(store, sample_id=timepoint_id)
                found[("screen", timepoint_id)] = saved_screen(store, timepoint_id, captured["key"]) if compared else None
            amounts = tubes.current(store, found.get(("screen", own)),   # the comparisons just read, not read again
                                    {timepoint_id: found[("screen", timepoint_id)] for timepoint_id in timepoint_ids if found.get(("screen", timepoint_id))})
            if amounts is not None:   # None is left to ``_amounts``, which then measures them again if needed
                found["amounts"] = amounts
            return found
        return read

    def _recapture(self, timepoints=None, told=("peaks",)) -> None:
        """Read again, on a worker thread, the comparison inputs and comparison of each timepoint whose were kept (or of
        ``timepoints``), and keep them if no other change came meanwhile, the amounts with them; then the pieces are
        told ``told`` once more. Until then ``_screen`` marks what it reads for those timepoints stale."""
        timepoints = sorted(timepoints or {key[1] for key in self._cache if isinstance(key, tuple) and key[0] in ("captured", "screen")})
        if not timepoints:
            return
        generation, read = self._generation, self._read_after(timepoints)
        self._capturing, self._recapturing = set(timepoints), generation

        def work():
            try:
                self._flush()   # the picked peaks it reads are written first
                found = read()
            except Exception:   # the store was closed with the session, or a later change will read again
                return
            self._post.emit(lambda: keep(found))

        def keep(found):
            if self._readers._shutdown:
                return
            if generation != self._generation:   # another change came while it read
                if self._recapturing == generation and self._capturing:   # none read since, and the old inputs are kept
                    self._recapture(sorted(self._capturing), told)
                return
            self._capturing = set()
            if "results" in told and "amounts" not in found:   # after an import: as ``_amounts`` makes them
                self._cache.pop("amounts", None)
            self._cache.update(found)
            self._drop(RESULT_READS)
            self._cache.pop("assignments", None)
            self._cache.pop("structures", None)
            for kind in told:
                self.changed.emit(kind)
        threading.Thread(target=work, name="recapture", daemon=True).start()

    def first_read(self):
        """What the pieces read first when the experiment opens (each timepoint's comparison and its inputs, the
        amounts), as ``_read_after`` reads it at the end of an analysis, and a kept question's basis
        (``_question_basis``): a callable for a worker thread, whose entries go into the cache with ``keep``. On a
        reaction with saved comparisons that read held the window 0.5 s; the basis held it 2.2 s on a crude with a
        kept question, as the viewer first drew its marks."""
        from ... import consult
        read, own = self._read_after(sorted(item["id"] for item in self.timepoints())), self.controller.analysis["sample_id"]
        asked, stamp = self.store.has(consult.SIGNALS_KIND), self.store.stamp()   # the stamp before anything is read

        def first():
            found = read()
            if asked:   # the basis is the key of the analysis's own timepoint's inputs, when they were read
                captured = found.get(("captured", own))
                found[QUESTION_BASIS] = (stamp, str(captured["key"]) if captured else consult.question_basis(self.reader))
            return found
        return first

    def keep(self, entries: dict) -> None:
        """Entries ``first_read`` read on another thread, into the cache as they are."""
        entries = dict(entries)
        if QUESTION_BASIS in entries:
            self._basis = entries.pop(QUESTION_BASIS)
        self._cache.update(entries)

    def remarks(self) -> list[str]:
        """What the last analysis has to tell the chemist: a residue it listed, a spectrum it left out, a step that failed."""
        return list(self._remarks)

    def cancel(self) -> None:
        """Stop the running analysis at its next step; it then ends with ``failed(runner.STOPPED)``."""
        if self._runner is not None:
            self._runner.cancel()

    # ---- clearing the analysis --------------------------------------------------------------------------------

    def _analysis_records(self) -> list[tuple[str, dict]]:
        """What "Clear the analysis" takes out, as ``[(kind, record)]``: every record of ``ANALYSIS_KINDS``, and each
        structure the app, the consultation or a detailed analysis listed that the chemist has not made theirs.

        A structure is the chemist's when they kept it, it is in the scheme, they assigned signals to it, it is the
        internal standard or the compound the amounts are relative to they chose, or one of its sources is theirs
        (drawn, typed, read from their file: a source that does not start with one of ``APP_SOURCES``). One compound
        is one record whoever listed it first, so a structure the consultation proposed and the chemist drew after
        is theirs by its second source."""
        return [(kind, record) for kind in ANALYSIS_KINDS for record in self.store.list(kind)] + [
            ("candidate", candidate) for candidate in self._app_listed()]

    def _app_listed(self) -> list[dict]:
        """The structures the app, the consultation or a detailed analysis listed that the chemist has not made theirs
        (``_analysis_records``)."""
        from ...providers import load_settings
        from ...tubes import _canonical, options
        found = []
        roles = self._roles()
        assigned = {record.get("candidate_id") for record in self.store.list("assignment")}
        standard = (load_settings(self.store).get("internal_standard") or {}).get("smiles")
        chosen = {_canonical(standard), options(self.store).get("standard_id")} - {None}
        for candidate in self.store.list("candidate"):
            smiles = _canonical(candidate.get("smiles"))
            sources = candidate.get("sources") or [candidate.get("source") or ""]
            if not (candidate.get("kept") or (smiles and (smiles in roles or smiles in chosen)) or candidate["id"] in assigned
                    or candidate["id"] in chosen or any(not str(source).lower().startswith(APP_SOURCES) for source in sources)):
                found.append(candidate)
        return found

    def _shifted(self) -> dict:
        """{spectrum id: its ``solvent_shift``}: the spectra an analysis re-referenced (``screening_workflow.re_reference``)."""
        return {record["id"]: record["processing"]["solvent_shift"] for record in self.store.list("comparison")
                if (record.get("processing") or {}).get("solvent_shift")}

    def can_clear(self) -> bool:
        """Whether "Clear the analysis" has anything to take out and may now (no analysis runs)."""
        return not self.analysing and bool(any(self.store.has(kind) for kind in ANALYSIS_KINDS) or self._app_listed() or self._shifted())

    def can_undo_clear(self) -> bool:
        """Whether "Undo clear" can put back what the last clear took out: no analysis has run, and none runs, since."""
        return (not self.analysing and bool(self.store.list(CLEARED, id="last"))
                and not any(self.store.has(kind) for kind in ANALYSIS_KINDS if kind != "generation"))   # a scheme dropped after the clear lists its compounds through a checklist run

    def clear_analysis(self) -> int:
        """Return the experiment to where it was before its first analysis, so the chemist can start again; returns
        how many records were taken out (0: nothing to clear).

        Goes: what ``_analysis_records`` names (results, amounts, the story and advice, suggestions, the structures
        the app or a model listed, consultations and detailed analyses, questions about signals and their answers)
        and the analysis's re-referencing of a spectrum. Stays: the spectra and LC-MS runs with the chemist's
        processing, picks, integrals and assignments, the scheme and its roles, the chemist's structures, the
        timepoints, settings and name, and the saved predictions (``CACHE_KINDS``). What went is kept beside the
        store until the next analysis, for ``undo_clear``. Raises ``ValueError`` while an analysis the chemist asked
        for runs; one that runs by itself is stopped first (``_make_way``)."""
        from ...comparison import load_state
        from ...processed_spectra import shift_reference
        self._make_way("Stop the analysis, or wait for it, before clearing it.")
        with self._writing():
            gone, shifted = self._analysis_records(), self._shifted()
            if not gone and not shifted:
                return 0
            for kind, record in gone:
                self.store.delete(kind, record["id"])
            moved = {}
            for experiment_id, shift in shifted.items():
                shift_reference(self.store, experiment_id, None, "")
                moved[experiment_id] = {"shift": shift, "after": load_state(self.store, experiment_id)["processing"]}
            self.store.put(CLEARED, {"id": "last", "records": [[kind, record] for kind, record in gone], "shifts": moved,
                                     "created_at": timestamp()})
            self.controller.change("Analysis cleared", candidates=True, spectra=bool(shifted))
        self._remarks = []
        self._clear()
        if self._structure and not self.store.list("candidate", id=self._structure):
            self.select_structure("")
        self._changed("structures", "results", "assignments", *(["spectra"] if shifted else []))
        return len(gone) + len(shifted)

    def undo_clear(self) -> None:
        """Put back what the last ``clear_analysis`` took out. A structure the chemist has listed again since stays
        theirs, and a spectrum they referenced again since keeps their reference. Raises ``ValueError`` when there
        is nothing to put back (``can_undo_clear``)."""
        from ...comparison import load_state
        from ...processed_spectra import shift_reference
        if not self.can_undo_clear():
            raise ValueError("There is no cleared analysis to bring back: an analysis has run since, or nothing was cleared.")
        with self._writing():
            saved = self.store.get(CLEARED, "last")
            listed = {record.get("molecule_id") for record in self.store.list("candidate")}
            for kind, record in saved["records"]:
                if not (kind == "candidate" and record.get("molecule_id") in listed):
                    self.store.put(kind, record)
            held = {record["id"] for record in self.store.list("experiment")}
            for experiment_id, moved in saved["shifts"].items():
                if experiment_id in held and load_state(self.store, experiment_id)["processing"] == moved["after"]:
                    shift_reference(self.store, experiment_id, moved["shift"]["ppm"], moved["shift"]["reason"])
            self.store.delete(CLEARED, "last")
            self.controller.change("Cleared analysis brought back", candidates=True, spectra=bool(saved["shifts"]))
        self._clear()
        self._changed("structures", "results", "assignments", *(["spectra"] if saved["shifts"] else []))


NMR_TECHNIQUES = {"1H", "13C", "19F", "31P", "COSY", "HSQC", "HMBC", "NOESY", "TOCSY"}   # a detailed analysis's evidence that is NMR
MECHANISM_MASS = re.compile(r"by mechanism for M ([0-9.]+)")      # headless.second_pass's source of a structure it made


def proposal_targets(store) -> tuple[dict, dict]:
    """What each proposed structure was proposed to explain, from the records that say so (the structure records
    themselves carry no such field). Returns ``(by_id, by_pool)``: ``by_id`` maps a candidate id to
    ``{"nmr": [labels], "mass": [labels]}``; ``by_pool`` maps a canonical SMILES the candidate pool proposed to the
    same, for the suggestions it made (waiting, or kept since). A label is a few words: "1H 5.82", "HSQC 3.25/51.0",
    "m/z 301.1", "M 300.1".

    - A consultation's or a signal question's structure (``by_candidate`` of "consultation" and "signal-question"
      records): the open items the app checked it explains (``evidence.explains``: "m/z ..." is a mass, the rest
      NMR), the LC-MS peaks the reply claimed and the run confirmed (``lc_peaks``), and for a signal question the
      chosen signals it was named for (``chosen``: a ``mz`` is a mass, a ``ppm`` an NMR signal). A reply the app
      could not check leaves its own phrase (``explains``), read for "m/z" or a shift.
    - A detailed analysis's structure: the techniques of its evidence (``by_candidate[id]["evidence"]``).
    - A structure made by mechanism: the open LC-MS mass in its source ("by mechanism for M 300.1 (...)").
    - The candidate pool's proposals ("candidate-proposals" records): a mass group is a mass, a family or a group of
      signals NMR.
    Pooled structures, checklist and residue-table compounds, and the scheme's carry nothing.
    """
    from ... import candidate_pool
    from ...tubes import _canonical

    def add(found, kind, label):
        labels = found.setdefault(kind, [])
        if label and label not in labels:
            labels.append(label)

    by_id = {}
    for record in store.list("consultation") + store.list("signal-question"):
        chosen = {entry["label"]: entry["signal"] for entry in record.get("chosen") or []}
        for identifier, item in (record.get("by_candidate") or {}).items():
            found = by_id.setdefault(identifier, {})
            for words in (item.get("evidence") or {}).get("explains") or []:
                add(found, "mass" if words.startswith("m/z") else "nmr", words)
            for claim in item.get("lc_peaks") or []:
                add(found, "mass", f"m/z {claim['mz']:.1f}")
            for signal in record.get("signals") or []:
                if chosen and item.get("smiles") in (signal.get("smiles") or []):
                    place = chosen.get(signal.get("signal")) or {}
                    if place.get("mz") is not None:
                        add(found, "mass", f"m/z {place['mz']:.1f}")
                    elif place.get("ppm") is not None:
                        add(found, "nmr", f"{place['ppm']:.2f}" + (f"/{place['ppm2']:.1f}" if place.get("ppm2") is not None else "") + " ppm")
            if not found:   # an unchecked reply: its own phrase
                phrase = str(item.get("explains") or "")
                if "m/z" in phrase:
                    add(found, "mass", "an LC-MS mass")
                if re.search(r"\bppm\b|1H|13C|19F|31P|HSQC|HMBC|COSY", phrase):
                    add(found, "nmr", "NMR signals")
    for record in store.list("detailed-analysis"):
        for identifier, compound in (record.get("by_candidate") or {}).items():
            for item in compound.get("evidence") or []:
                technique = str(item.get("technique") or "")
                kind = "mass" if technique == "LC-MS" else "nmr" if technique in NMR_TECHNIQUES else None
                if kind:
                    add(by_id.setdefault(identifier, {}), kind, f"{technique} {item.get('observed') or ''}".strip())
    for candidate in store.list("candidate"):
        for source in [candidate.get("source"), *(candidate.get("sources") or [])]:
            made = MECHANISM_MASS.match(str(source or ""))
            if made:
                add(by_id.setdefault(candidate["id"], {}), "mass", f"M {made.group(1)}")
    by_pool = {}
    for record in store.list(candidate_pool.KIND):
        for item in candidate_pool.proposals(record):
            add(by_pool.setdefault(_canonical(item["smiles"]), {}), "mass" if item["kind"] == "mass" else "nmr",
                item["group"] if item["kind"] == "mass" else "open NMR signals")
    return by_id, by_pool


def _origin(candidate, role):
    """Where a compound listed before the workbench came from, read from its recorded sources."""
    sources = " ".join(str(source).lower() for source in candidate.get("sources") or [candidate.get("source", "")])
    if role:
        return "scheme"
    if "manual" in sources or "drawn" in sources:
        return "drawn"
    if "claude" in sources or "consult" in sources:
        return "suggested by the consultation"
    if "checklist" in sources or "pool" in sources or "residue" in sources or "standard" in sources or "proposed" in sources:
        return "suggested by the app"
    return "scheme"   # a structure read from a scheme file, outside the reaction
