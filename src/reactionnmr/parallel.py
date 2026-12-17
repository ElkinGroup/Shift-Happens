"""The parallel Analysis: the conversation
of ``detailed`` is the lead; at the end of its overview it hands the compound work to 2 to 6 workers with one call of
``delegate``, each a group of related compounds and signals, and the app merges the entries they return.

Why: one conversation writes every token in sequence, about 104 a second, so a run of 95,000 output tokens takes 15
minutes whatever else is fixed. The overview is one chain of dependent steps; the work per compound is not. One worker
per entry cost 11,200 output tokens where the single conversation spends 2,800 (each re-oriented itself), and leads
that handed out work after assigning the main compounds had it done twice: so a task is a
group, and the lead hands out work before it assigns any compound in full, with what it established in the basis.

A worker is a continuation of the lead's conversation: its messages are the lead's whole history, the lead's
delegate call, and a tool result that holds this worker's task. A thinking block is bound to the system text, the
tools and every message before it, so the lead and every worker send the same system text and the same tools list
(``detailed.DetailedAnalysis._settings``); a call outside a conversation's role is refused in its tool result. Two
different continuations of one history holding
a thinking block and a tool call are both accepted, and each reads the shared part from the cache.

Before the workers start, one request of no output (``detailed.DetailedAnalysis._warm``) writes the cache of the
shared part, the lead's history to its delegate call, which carries an explicit cache breakpoint in the workers'
copies: each worker then reads it instead of writing it. Every
task has its worker at once. Each worker runs on a thread of its own, in a folder of its own that holds hard links to
the spectra's arrays and copies of the rest (``_linker``); its Python child starts the first time it runs code
(``consult_tools.run_code``). Its limits (``WORKER_LIMIT_S``, ``WORKER_TURNS``) end in last requests that accept only
return_entry; what it returns then is marked incomplete. Past ``WORKER_LIMIT_S`` + ``HARD_GRACE_S`` its open request is
closed. The app merges the entries (``closing.merge``) into the workspace's ``report.json``, runs the closing checks
(``closing.checks``) and answers the lead's delegate call with one line per entry and the items still open, at most
``HANDBACK_CHARS`` characters (the check runs handed back 41,000 and 102,000).

With ``KNOWNS_MODEL`` set, the listed knowns (the internal standard, the NMR solvent's residual and the residual
solvents, listed reagents and starting materials: ``known_task``) are not the lead's to hand out: their worker
(``Early``) starts with the lead's first request, on that model, from a fresh message whose basis is what the app
already knows (``known_basis``), and the lead's first message says so (``TOLD``). The lead's overview takes minutes
before any worker starts, and on two crudes an Opus knowns worker matched Fable's
entry by entry. Its entries are merged with the round's workers' (``delegate``), or, where no round runs, into
report.json at the lead's first submit_report, before that report is checked (``merge_early``).
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait

WORKER_LIMIT_S = 5 * 60 # of one worker, from its first request: past it, last requests for its entries
WORKER_TURNS = 12       # requests of one worker, the last ``LAST_CHANCES`` of them only for its entries
HARD_GRACE_S = 120.     # past its limit by this much, a worker's open request is closed and its task is not completed
LAST_CHANCES = 2        # requests after a limit that accept only return_entry
FEWEST_TASKS, MOST_TASKS = 2, 6   # tasks of one delegate call: groups, not entries
MOST_ROUNDS = 1         # delegate calls of one run: a second round costs as much again; the lead settles the rest
RETRIES = 5             # a request answered "rate limited" or "overloaded" waits and is sent again this many times
WAIT_S = 5.             # the first wait; it doubles, unless the reply says how long to wait
BUSY = (429, 529)       # rate limited, overloaded
POLL_S = .5             # how often the lead's thread looks at its workers
HANDBACK_CHARS = 12000  # the lead's answer to its delegate call: one line per entry, so it need not print report.json
LINE_CHARS = 420        # one line of it
MOST_ENTRIES = 8        # entries of one task, unless the call already has MOST_TASKS: the round lasts as long as its largest group
# Entries of all tasks below which a crude is assigned in the one conversation (provisional): at 22 the workers wrote
# 87k tokens against 63k for the whole single run and no time was gained; at 30 and 33 the run was 18-27 % faster.
# Refit from the delegations recorded as runs accumulate.
FEWEST_ENTRIES = 26
KNOWNS_MODEL = None     # the model of the worker of the task marked known (its entries all listed, with reference shifts);
                        # None: the run's model. Another model starts from a fresh message (the cache is per model). Set,
                        # the app builds that task itself and starts its worker with the lead (``Early``)
KNOWN_BACKGROUNDS = ("standard", "nmr solvent", "reaction solvent", "residue")   # ``knowns.BACKGROUND`` but water and grease, the lead's artifacts
KNOWN_ROLES = ("reagent", "starting material")
KNOWN_NAME = "The listed knowns"
ONLY_TASKS = None       # development harness: run only these task numbers, keep their records, merge nothing
ENTRIES_FILE = "worker_entries.json"   # the entries as returned, where the merge failed
TASK_KINDS = ("compound", "set", "unknown")
ENTRY_KINDS = TASK_KINDS + ("absent",)

_TEXT = {"type": "string"}
DELEGATE_TOOL = {
    "name": "delegate",
    "description": (
        f"Lead only. Hand the compound work to workers that run at the same time: {FEWEST_TASKS} to {MOST_TASKS} tasks, each a "
        "GROUP of related compounds and signals (a product with its isomers and by-products, the starting materials and "
        "reagents, the minor products of one pathway); a worker writes every entry "
        "of its group. A task holds whole molecules: fragments you have tied by HMBC, COSY or matching amounts go in one "
        "task, and a spin system or ring with no structure yet goes in the task of the structure it most likely completes "
        "(two fragments of equal amount that no 2D map separates are one candidate until shown otherwise), never in a "
        "group of its own region. "
        f"At most {MOST_ENTRIES} entries per task: the round lasts as long as its largest group, so balance "
        "them. Mark one task known when every entry of it is a listed compound with reference shifts (the internal "
        "standard, the NMR solvent and residual solvents, listed reagents and starting materials) and it holds no "
        "signal without a structure: that task may run on a cheaper model. Signals no listed structure explains never go "
        "in the known task. Call it as soon as referencing, the unit, the large signals' amounts and the artifact list are fixed "
        "and the candidates and signal groups are listed: before you assign any compound in full. Hand out work only when "
        f"the tasks hold at least {FEWEST_ENTRIES} entries in all: below that, splitting costs more than it saves, so assign "
        "them yourself. Each worker continues this conversation as it stands, so it knows what you know; "
        "put into basis everything you established, so that no worker measures it again. A worker has run_python (a new "
        "Python in a folder of its own with the workspace's files, not your variables), assign and predict_shifts, at most "
        f"{WORKER_TURNS} turns and {WORKER_LIMIT_S / 60:g} min. delegate must be the only tool call of its turn. The app "
        "merges the entries into report.json in the workspace with its own rows, runs the closing checks, and answers with "
        "one line per entry and the items still open. Then settle conflicts by editing report.json with run_python, write "
        "the mass balance and next experiments, and submit it by name. delegate is called once per run: settle what "
        "stays open yourself."),
    "input_schema": {"type": "object", "properties": {
        "basis": {"type": "object", "description": "What you established, which every worker takes as settled.", "properties": {
            "unit": {"type": "string", "description": "The compound every amount is moles per mole of."},
            "unit_integral": {"type": "string", "description": "The integral of one of the unit's hydrogens and how it was measured "
                                                                "(spectrum, window, baseline)."},
            "offsets": {"type": "string", "description": "The referencing offset of each spectrum, and that the arrays already carry it."},
            "amounts": {"type": "string", "description": "The large signals measured: id, window, hydrogens, mol per mol of the unit."},
            "artifacts": {"type": "string", "description": "The signals owned by the solvent, standard, water, grease, 13C satellites, "
                                                           "wings and t1 ridges, by id."},
            "established": {"type": "string", "description": "Everything else every task needs: fragments, spin systems, what is "
                                                             "settled or ruled out about each candidate."}},
            "required": ["unit", "unit_integral", "offsets", "amounts", "artifacts", "established"]},
        "tasks": {"type": "array", "description": f"One per worker, {FEWEST_TASKS} to {MOST_TASKS}.", "items": {"type": "object", "properties": {
            "name": {"type": "string", "description": "The group: \"the imidate and its hydrolysis products\"."},
            "entries": {"type": "array", "description": "The compounds, sets and unknowns the group is to end in, as far as known.",
                        "items": {"type": "object", "properties": {
                            "kind": {"type": "string", "enum": list(TASK_KINDS)}, "name": _TEXT,
                            "smiles": {"type": "string", "description": "Where there is one structure; \"\" for an unknown."}},
                            "required": ["kind", "name"]}},
            "signals": {"type": "array", "items": {"type": "string"},
                        "description": "The table's ids and shifts of the signals you tie to the group."},
            "question": {"type": "string", "description": "What to settle."},
            "known": {"type": "boolean", "description": "Every entry is a listed compound with reference shifts and no "
                                                            "signal lacks a structure (at most one task)."}},
            "required": ["name", "entries", "signals", "question"]}}},
        "required": ["basis", "tasks"]}}
RETURN_TOOL = {
    "name": "return_entry",
    "description": (
        "Worker only. Return the entries of your group: each is in the form of one item of submit_report's compounds, sets, "
        "unknowns or absent, as its kind says: the full assignment, the amount with its value per signal on the lead's "
        "basis, and rests_on. The app checks each: those it takes are kept, the others come back with what to put right "
        "(send only those again). Your work ends when every entry sent is taken. conflicts: signals you found that belong "
        "elsewhere, or a doubt about the lead's basis. The lead submits with submit_report instead."),
    "input_schema": {"type": "object", "properties": {
        "entries": {"type": "array", "items": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": list(ENTRY_KINDS)},
            "entry": {"type": "object"}},
            "required": ["kind", "entry"]}},
        "conflicts": {"type": "array", "items": {"type": "string"}}},
        "required": ["entries"]}}
TOOLS = [DELEGATE_TOOL, RETURN_TOOL]
NAMES = (DELEGATE_TOOL["name"], RETURN_TOOL["name"])

LEAD_RETURNS = "Not run: return_entry is a worker's. Put the entry into report.json with run_python and submit it by name."
NOT_ALONE = "Not run: delegate must be the only tool call of its turn. Call it again alone, once the other calls are answered."
WORKER_DELEGATES = "Not run: delegate is the lead's. Work out your group and call return_entry."
WORKER_SUBMITS = "Not run: submit_report is the lead's. Call return_entry with your group's entries."
ONLY_RETURN = "Not run: your limit is reached and only return_entry remains."
LIMIT = ("Your {reason} is reached: no more code can be run. Call return_entry now with what you have measured; the "
         "entries are marked incomplete.")
NO_ENTRY = "Your work ends with return_entry, and none was taken. Call it now with what you have."
WARMING = "(The app's cache-warming request: not answered.)"   # the delegate call's result in the request of no output
# The tool result of the delegate call in one worker's conversation. The task's JSON comes last, on a line of its own.
# A worker on KNOWNS_MODEL reads the run's first message, then FRESH and the brief in one message of its own.
FRESH = ("The lead of this Analysis has fixed the overview and handed out the compound work with delegate. What it "
         "established, which you take as settled:\n{basis}\n\nThe brief of your task follows; 'the delegate call above' is "
         "this message.\n\n")
# The knowns worker's (``Early``) in place of FRESH: it starts with the lead, before anything of the overview is fixed.
EARLY = ("The app started you with this Analysis, beside its lead, which does the overview meanwhile and leaves these "
         "compounds to you. In the brief below, 'the delegate call above' is this message and its basis is what the app "
         "prepared, not the lead's measurement: take the referencing as stated, measure the unit's integral yourself on its "
         "free, fully relaxed signal and say how in each amount_basis, and measure nothing else of the overview. What the "
         "app knows:\n{basis}\n\n")
# Said to the lead at the end of its first message when the knowns worker runs.
TOLD = ("A worker the app started with you assigns these listed knowns, and their entries come into report.json with your "
        "workers' or before your first report is checked: {names}. Do not assign them or put them in a delegate task; "
        "still measure the unit's integral you need.")
KNOWN_STARTED = ("Not run: the listed knowns are assigned by the worker the app started with you, so no task is marked "
                 "known. Leave them out and call delegate again.")
BRIEF = ("You are worker {number} of {of}, started by the delegate call above; this conversation is yours alone, and "
         "nobody reads its text: only what return_entry takes reaches the lead. The basis of the delegate call is settled: "
         "referencing, the unit and its integral, the large signals' amounts and the artifacts are measured; do not redo the "
         "overview or measure them again. Start at your group: assign each of its compounds in full with assign and "
         "run_python, measure its amounts on the lead's basis, work out its unknown signals, then call return_entry with "
         "every entry of the group. Your report must hold as much as one analyst working alone would write:\n"
         "- The task's list of entries is the lead's first guess. Every signal of your group ends in an entry of yours. A "
         "compound you identify among them that is not on the list is returned as a compound, with its structure and its "
         "word, never as an unknown.\n"
         "- Before you call signals unknown, test the near relatives of any structure that almost fits (another oxidation "
         "state, isomer, salt or adduct) with assign: an unknown is only for signals that no tested structure fits.\n"
         "- Give every signal of an entry its own line, with its id: exchangeable, satellite and flank lines too.\n"
         "- Where signals of your group seem to belong with signals outside it (an HMBC to a carbon of another group, "
         "amounts that would share one ring), name both sets in conflicts: the lead joins them.\n"
         "Your Python is a new one, in a folder of your own that holds the workspace's files as "
         "they were (the spectra's arrays are shared with the lead's: write new files under new names). You have {turns} turns "
         "and {minutes:g} min; at the limit, return what you have.\n"
         "Your task: {task}")


def lead_call(run, messages, content, block) -> tuple[str, bool]:
    """(what the lead is told, whether it failed) for the lead's call of delegate or return_entry. ``content``: the
    lead's turn, which must hold no other tool call beside delegate; ``messages``: its conversation, that turn last."""
    if block.name == RETURN_TOOL["name"]:
        return LEAD_RETURNS, True
    if sum(item.type == "tool_use" for item in content) > 1:
        return NOT_ALONE, True
    if len(run._delegations) >= MOST_ROUNDS:
        return ("Not run: delegate is called once per run. Settle what is open yourself and submit report.json."), True
    given = block.input if isinstance(block.input, dict) else {}
    basis, tasks = given.get("basis"), given.get("tasks")
    if not isinstance(basis, dict):
        return "Not run: basis is one object with unit, unit_integral, offsets, amounts, artifacts and established.", True
    if not isinstance(tasks, list) or not FEWEST_TASKS <= len(tasks) <= MOST_TASKS:
        return (f"Not run: tasks is a list of {FEWEST_TASKS} to {MOST_TASKS} groups of related compounds and signals; with "
                "one group, assign it yourself."), True
    for number, task in enumerate(tasks, 1):
        entries = task.get("entries") if isinstance(task, dict) else None
        if (not str((task or {}).get("name") or "").strip() or not isinstance(entries, list) or not entries
                or any(not isinstance(item, dict) or item.get("kind") not in TASK_KINDS or not str(item.get("name") or "").strip() for item in entries)):
            return (f"Not run: task {number} needs a name and its entries, each with a kind ({', '.join(TASK_KINDS)}) and a "
                    "name."), True
        if len(entries) > MOST_ENTRIES and len(tasks) < MOST_TASKS:
            return (f"Not run: task {number} holds {len(entries)} entries; at most {MOST_ENTRIES} per task while fewer than "
                    f"{MOST_TASKS} tasks are used. Split it."), True
        if task.get("known") and any(item.get("kind") == "unknown" for item in entries):
            return f"Not run: task {number} is marked known and holds an unknown. Move the unknown to another task.", True
    if run._early is not None and any(task.get("known") for task in tasks):
        return KNOWN_STARTED, True
    if sum(bool(task.get("known")) for task in tasks) > 1:
        return "Not run: at most one task is marked known.", True
    listed = sum(len(task["entries"]) for task in tasks)
    if listed < FEWEST_ENTRIES:   # a small crude: the lead goes on as the one conversation
        run._small = listed
        return (f"Not run: the tasks hold {listed} entries, fewer than {FEWEST_ENTRIES}; for a crude this size workers cost more "
                "than they save. Assign the compounds yourself, then submit the report."), True
    return delegate(run, messages, block.id, basis, tasks)


def _shared(messages) -> list:
    """The lead's history for its workers and the warming request: a copy whose last block (the delegate call) carries
    an explicit cache breakpoint, so the shared part is written once and read by every worker. The lead's own list is
    left as it is: its later requests read the same entry by the automatic breakpoint's lookback."""
    from .detailed import plain
    *before, last = messages[-1]["content"]
    return list(messages[:-1]) + [{"role": "assistant", "content": before + [dict(plain(last), cache_control={"type": "ephemeral"})]}]


def delegate(run, messages, use_id: str, basis: dict, tasks: list[dict]) -> tuple[str, bool]:
    """Warm the cache of the shared part, run one worker per task, all at once, wait for them all, merge their
    entries into the workspace's ``report.json`` and run the closing checks: (the lead's tool result, whether it
    failed). The run's record keeps under ``delegations`` each call's tasks, its seconds, the warming request and every
    worker's record (``Worker.record``)."""
    began, at = time.monotonic(), round(time.monotonic() - run._clock, 1)
    shared = _shared(messages)
    workers = [Worker(run, shared, use_id, number, task, len(tasks), len(run._delegations) + 1, basis) for number, task in enumerate(tasks, 1)
               if ONLY_TASKS is None or number in ONLY_TASKS]
    # the shared part is read only by workers that continue the lead's history: one on another model starts fresh
    warm = run._warm(shared, use_id) if any(worker.model is None for worker in workers) else None
    delegation = {"at_seconds": at, "basis": basis, "tasks": tasks, "warm": warm}
    delegation["workers"] = [worker.record for worker in workers]
    with run._lock:
        run._delegations.append(delegation)
        run._working = [len(workers), 0]
    run._say(f"{len(workers)} tasks handed to workers")
    with ThreadPoolExecutor(max_workers=len(workers), thread_name_prefix="analysis worker") as pool:
        pending = {pool.submit(worker.go) for worker in workers}
        while pending:
            done, pending = wait(pending, timeout=POLL_S)
            with run._lock:
                run._working[1] += len(done)
            for worker in workers:
                if run._cancel.is_set():
                    worker.stop()
                elif worker.overdue():
                    worker.stop(f"its request was closed {HARD_GRACE_S:g} s past its time limit")
    with run._lock:
        run._working = None
    delegation["seconds"] = round(time.monotonic() - began, 1)
    if run._cancel.is_set():
        return "Cancelled.", True
    if ONLY_TASKS is not None:   # development: the workers' records are the result
        run._cancel.set()
        return "Cancelled: only the named tasks were run.", True
    records = delegation["workers"]
    if run._early is not None and run._early.record["merged"] is None:   # the knowns worker's entries join the round's
        if not run._early.wait():
            return "Cancelled.", True
        run._early.record["merged"] = "with the round"
        records = records + [run._early.worker.record]
    answer, failed = _handed(run, basis, records, delegation)
    delegation["merge_seconds"] = round(time.monotonic() - began - delegation["seconds"], 1)
    if not failed:
        run._say(f"Workers returned {sum(len(record['entries']) for record in records)} entries for {len(records)} tasks; merged into the report")
    return answer, failed


def _handed(run, basis: dict, records: list[dict], kept: dict) -> tuple[str, bool]:
    """(the lead's tool result, whether it failed) for the entries of ``records`` merged by ``_merged``; ``kept`` (the
    delegation's record, or the knowns worker's) gets ``open_items``, or ``merge_error`` where the merge failed: then
    the entries as returned are in ``ENTRIES_FILE`` for the lead."""
    try:
        answer, kept["open_items"] = _merged(run, basis, records)
        return answer, False
    except Exception as error:   # a fault of the app's merge must not lose what the workers returned
        import traceback
        traceback.print_exc()
        kept["merge_error"] = str(error)[:300]
        returned = [dict(item, task=record["task"]["name"], conflicts=record["conflicts"]) for record in records for item in record["entries"]]
        (run.folder / ENTRIES_FILE).write_text(json.dumps(returned, indent=1, ensure_ascii=False), encoding="utf-8")
        return (f"The app could not merge the entries ({str(error)[:200]}). The {len(returned)} entries the workers returned are in "
                f"{ENTRIES_FILE} in the workspace ([{{\"kind\", \"entry\", \"incomplete\", \"task\", \"conflicts\"}}]): put them into "
                "report.json with run_python and submit it by name (submit_report with file \"report.json\")."), True


def known_task(run) -> dict | None:
    """The knowns worker's task, built from the workspace (``run._built``) before the lead has read anything: one
    compound entry per listed compound that is the tube's standard, NMR solvent residual, reaction solvent or residue
    (``knowns.background``) or a listed reagent or starting material, and the internal standard of the settings
    (scheme.json) where it is not listed; None when there is none."""
    from .detailed import _canonical
    built = run._built
    entries = [{"kind": "compound", "name": built["listed"].get(item["label"], {}).get("name") or item["smiles"], "smiles": item["smiles"]}
               for item in built["data"]["listed"]
               if item.get("smiles") and (item.get("background") in KNOWN_BACKGROUNDS or item.get("role") in KNOWN_ROLES)]
    standard = _standard(run)
    if standard and _canonical(standard.get("smiles")) not in {_canonical(item["smiles"]) for item in built["data"]["listed"]}:
        entries.insert(0, {"kind": "compound", "name": standard.get("name") or standard["smiles"], "smiles": standard["smiles"]})
    if not entries:
        return None
    return {"name": KNOWN_NAME, "entries": entries, "signals": [], "known": True,
            "question": ("Find each listed known's signals (solvents and residues: residues.json; the standard and the listed "
                         "structures: scheme.json), assign it in full and measure its amount; one not seen is returned absent "
                         "with its detection limit.")}


def _standard(run) -> dict | None:
    """The internal standard as scheme.json names it (``{"name", "smiles"}``), else a listed compound the app marked
    the standard, else None."""
    try:
        named = json.loads((run.folder / "scheme.json").read_text(encoding="utf-8")).get("internal_standard")
    except (OSError, ValueError, AttributeError):
        named = None
    if isinstance(named, dict) and named.get("smiles"):
        return named
    item = next((item for item in run._built["data"]["listed"] if item.get("background") == "standard" and item.get("smiles")), None)
    return item and {"name": run._built["listed"].get(item["label"], {}).get("name") or item["smiles"], "smiles": item["smiles"]}


def known_basis(run) -> dict:
    """What the app knows before the overview, in the form of delegate's basis: the standard named as the unit (if
    there is one) and each spectrum's referencing offset from spectra.json; the rest said to be not yet measured."""
    standard = _standard(run)
    moved = []
    for entry in run._built["spectra"]:
        reference = entry.get("referencing") or {}
        if reference.get("offset_ppm"):
            moved.append(f"{entry['label']} {entry['kind']} " + ", ".join(f"{isotope} {value:+.3f}" for isotope, value in reference["offset_ppm"].items())
                         + f" on {reference.get('anchor') or 'none'}")
    return {"unit": standard["name"] if standard else "",
            "unit_integral": ("Not measured: measure it yourself on the standard's free, fully relaxed signal." if standard else
                              "No internal standard is named: give each amount per mol of a compound you name in its amount_basis; "
                              "the lead rescales it to its unit."),
            "offsets": ("The arrays are as processing referenced them on the NMR solvent; the app's comparison adds these offsets "
                        "(spectra.json, referencing) to put its anchor on its measured shifts: " + "; ".join(moved)) if moved else
                       "The arrays are as processing referenced them on the NMR solvent; spectra.json gives no further offset.",
            "amounts": "Not measured yet.", "artifacts": "Not settled yet; the app's owners are in signals.json.",
            "established": "Nothing yet: the lead does the overview while you work."}


class Early:
    """The knowns worker, started with the lead's first request (``begin``) on a thread of its own: ``record`` is
    ``{"at_seconds", "basis", "worker" (``Worker.record``), "merged" (None, "with the round" or "at the first report"),
    "open_items" or "merge_error" once merged}``. Its watcher stops it at a cancel or past its hard limit."""

    def __init__(self, run, task):
        self.run, basis = run, known_basis(run)
        self.worker = Worker(run, None, None, 1, task, 1, 0, basis, opening=EARLY)
        self.worker.who = "Knowns worker: "
        self.record = {"at_seconds": round(time.monotonic() - run._clock, 1), "basis": basis, "worker": self.worker.record, "merged": None}
        self.thread = threading.Thread(target=self._watch, name="analysis knowns worker", daemon=True)
        self.thread.start()

    def _watch(self):
        working = threading.Thread(target=self.worker.go, name="analysis knowns worker's requests", daemon=True)
        working.start()
        while working.is_alive():
            working.join(POLL_S)
            if self.run._cancel.is_set():
                self.worker.stop()
            elif self.worker.overdue():
                self.worker.stop(f"its request was closed {HARD_GRACE_S:g} s past its time limit")

    def wait(self) -> bool:
        """Wait for the worker's end; False when the run was cancelled meanwhile."""
        while self.thread.is_alive() and not self.run._cancel.is_set():
            self.thread.join(POLL_S)
        return not self.run._cancel.is_set()


def begin(run, messages) -> None:
    """With ``KNOWNS_MODEL`` set and a known to assign, start the knowns worker (``run._early``) and add ``TOLD`` to the
    lead's first message. A run resumed from a saved point starts it again only where its saved first message holds
    ``TOLD``: the lead was told of it."""
    task = known_task(run) if KNOWNS_MODEL else None
    if task is None:
        return
    told = TOLD.format(names="; ".join(entry["name"] for entry in task["entries"]))
    content = messages[0]["content"]
    if run._resume:
        if told not in json.dumps(content, ensure_ascii=False):
            return
    else:
        messages[0] = dict(messages[0], content=([{"type": "text", "text": content}] if isinstance(content, str) else list(content))
                           + [{"type": "text", "text": told}])
    run._early = Early(run, task)
    run._say(f"Knowns worker started with the lead: {len(task['entries'])} listed knowns")


def merge_early(run, given) -> tuple[str, bool] | None:
    """At the lead's submit_report while the knowns worker's entries are not merged (no delegate call merged them):
    the report submitted is written to report.json, the worker is waited for and its entries are merged into it, and
    the lead is told so instead of the report being kept and checked (it submits report.json again, as after a round).
    None where the submission cannot be read: the submit's own refusal says why."""
    report = run._read(given)[0]
    if report is None:
        return None
    if not run._early.wait():
        return "Cancelled.", True
    run._early.record["merged"] = "at the first report"
    basis = {"unit": report.get("unit") or "", "offsets": report.get("axis_note") or ""}   # the lead's, kept by the merge
    answer, failed = _handed(run, basis, [run._early.worker.record], run._early.record)
    run._say("The knowns worker's entries were merged into the report before its checks")
    return ("Not kept yet: before your report is checked, the app merged into report.json the entries of the worker it started "
            "with you on the listed knowns. Submit report.json again once it holds them as you want.\n\n" + answer), failed


def _cut(text: str, most: int = LINE_CHARS) -> str:
    return text if len(text) <= most else text[:most - 1] + "…"


def _merged(run, basis: dict, records: list[dict]) -> tuple[str, int]:
    """(the lead's tool result, the number of open items): the returned entries merged by ``closing.merge`` into the
    workspace's ``report.json`` (an entry of a second call replaces the earlier entry of its name), its empty
    ``mass_balance`` filled with the app's draft (``closing.balance_draft``), then ``closing.checks`` on it; one line
    per entry (name, kind, the rule's word, amount, flags), the entries the merge left out and the open items, those
    that hold the run first, at most ``HANDBACK_CHARS`` characters in all."""
    from . import analysis_helper, analysis_report, closing
    from .store import Store

    path = run.folder / "report.json"
    entries = [dict(item, conflicts=record["conflicts"], task=record["task"]) for record in records for item in record["entries"]]
    with Store(run._path) as store:
        report = closing.merge(entries, basis, store)
        try:
            earlier = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        except ValueError:   # the lead's own draft, unreadable: the merge stands alone
            earlier = None
        if isinstance(earlier, dict):
            report = _over(earlier, report)
        draft = ""
        if not str(report.get("mass_balance") or "").strip():   # a balance the lead wrote stays as it is
            try:
                draft = closing.balance_draft(report, store)
            except Exception:   # a draft the app cannot make: the lead writes the balance, the merge stands
                import traceback
                traceback.print_exc()
            if draft:
                report["mass_balance"] = draft
        path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        _, items = closing.checks(run.folder, report, store, data=run._built["data"], said=run._said)
    table = {"spectra": [{"items": analysis_helper._proton(run.folder)["items"]}]}   # the typed 1H signals, as rule_word reads them
    lines = []
    for record in records:
        if not record["entries"]:
            lines.append(_cut(f"- {record['task'].get('name')}: no entry ({record['status']}" + (f": {record['error']}" if record.get("error") else "") + ")"))
        for item in record["entries"]:
            entry, kind = item["entry"], item["kind"]
            name, own = str(entry.get("name") or entry.get("fragment") or ""), entry.get("confidence")
            merged = next((one for key in LISTS for one in report.get(key) or []
                           if isinstance(one, dict) and str(one.get("name") or "").lower() == name.lower()), entry)   # as the report holds it
            word = analysis_report.rule_word(merged, report, table) if kind in ("compound", "set") else ""
            said = (f"{word} by the rule" + (f" (worker: {own})" if own and own != word else "") if word else str(own or kind))
            rests = ", ".join(entry.get("rests_on") or []) if isinstance(entry.get("rests_on"), list) else ""
            lines.append(_cut(f"- {name} ({kind}, {entry.get('smiles') or entry.get('fragment') or ''}): {said}; amount "
                              f"{entry.get('amount') or 'none'}" + (f"; rests on {rests}" if rests else "")
                              + f"; signals {', '.join(map(str, entry.get('signals') or [])) or 'none'}"
                              + ("; incomplete, returned at its limit" if item["incomplete"] else "")))
    lines += [_cut(f"- not merged: {(item.get('entry') or {}).get('name') or item.get('kind')}: {item.get('why')}") for item in report.get("unmerged") or []]
    head = (f"{len(entries)} entries from {len(records)} tasks. report.json in the workspace now holds the merged report with the "
            "app's rows: put right what follows and write the " + (
                "next experiments. Its mass_balance is the app's draft (each starting material's units in the entries' amounts): "
                "check and edit it, adding where the missing material went, rather than rewrite it. " if draft else
                "mass balance and next experiments. ") + analysis_report.EDIT_REPORT)
    clashes = [f"- {record['task'].get('name')}: {_cut(str(text), 3 * LINE_CHARS)}" for record in records for text in record["conflicts"]]
    if clashes:   # workers saw only their group: a molecule split across two groups shows here first
        head += ("\n\nClashes the workers found between groups: settle each in report.json before you submit, joining "
                 "entries that are one molecule, and say how in decisions:\n" + "\n".join(clashes))
    held = sorted(items, key=lambda item: not closing.required(item))
    shown = [_cut(("* " if closing.required(item) else "  ") + f"[{item['id']}] {item['text']}") for item in held]
    tail = "Open items (* holds the run until answered; submit report.json for the full checks):"
    return _capped(head, lines, tail, shown), len(items)


def _capped(head: str, lines: list[str], tail: str, items: list[str]) -> str:
    """head, the entry lines, tail and the items, cut to ``HANDBACK_CHARS``: entry lines keep at least half, items the
    rest; what is cut is counted."""
    def fit(rows, room, what):
        kept, used = [], 0
        for row in rows:
            if used + len(row) + 1 > room:
                return kept + [f"  and {len(rows) - len(kept)} more {what}"]
            kept.append(row)
            used += len(row) + 1
        return kept
    room = HANDBACK_CHARS - len(head) - len(tail) - 80
    entries = fit(lines, max(room // 2, room - sum(len(row) + 1 for row in items)), "entry lines: read report.json")
    rest = room - sum(len(row) + 1 for row in entries)
    return "\n".join([head, *entries, "", tail, *(fit(items, rest, "items") if items else ["  none"])])


LISTS = ("compounds", "sets", "unknowns", "absent")


def _over(earlier: dict, new: dict) -> dict:
    """``earlier`` (the report.json of a first delegate call, or the lead's draft) with ``new``'s entries put in: an
    entry of a name the earlier report holds, under any list, replaces it; another field is the new report's where it
    has one, else the earlier report's (its mass balance and next experiments); ``unmerged`` and ``app_rows`` are always
    the new report's, which says what is left now, also when nothing is."""
    named = {str(item.get("name") or "").strip().lower() for key in LISTS for item in new.get(key) or [] if isinstance(item, dict)}
    merged = dict(earlier, **{key: value for key, value in new.items() if value not in (None, "", []) or key in ("unmerged", "app_rows")})
    for key in LISTS:
        kept = [item for item in earlier.get(key) or [] if not (isinstance(item, dict) and str(item.get("name") or "").strip().lower() in named)]
        merged[key] = kept + list(new.get(key) or [])
    return merged


def _linker(folder):
    """The copy function of a worker's folder: a hard link for the spectra's arrays (``<label>.npy``,
    ``<label>.x.npy``, ``.y.npy``, ``.residual.npy``: large, read only), a copy of its own for every other file. A link
    to any large file let a worker's np.save over a shared scratch file truncate the lead's."""
    from pathlib import Path
    try:
        labels = [entry["label"] for entry in json.loads((Path(folder) / "spectra.json").read_text(encoding="utf-8"))["spectra"]]
    except (OSError, ValueError, KeyError, TypeError):   # no spectra listed: every file is copied
        labels = []

    def link(source, target):
        name = Path(source).name
        if name.endswith(".npy") and any(name.startswith(label + ".") for label in labels):
            try:
                os.link(source, target)
                return target
            except OSError:   # another drive or a file system without links: a copy
                pass
        return shutil.copy2(source, target)
    return link


class Worker:
    """One task's conversation on a thread of the pool. ``record``: ``{"number", "task", "status" ("waiting",
    "working", "returned", "not completed", "cancelled", "failed"), "entries" ([{"kind", "entry", "incomplete"}] as
    taken; a worker stopped before all were taken keeps those it had), "conflicts", "limit" (which, where one was
    reached), "calls" (per request, as the lead's), "requests" (per data request, as the lead's), "waits" (rate-limit
    waits), "wait_seconds", "seconds", "dollars", "error"}``."""

    def __init__(self, run, messages, use_id, number, task, of, round_, basis=None, opening=FRESH):
        self.run, self.number, self.round, self.halt, self.streams, self.started = run, number, round_, threading.Event(), set(), None
        brief = BRIEF.format(number=number, of=of, turns=WORKER_TURNS, minutes=WORKER_LIMIT_S / 60, task=json.dumps(task, ensure_ascii=False))
        self.model = KNOWNS_MODEL if task.get("known") else None
        if self.model:   # a fresh conversation: the run's first message, then the basis (``opening``) and the brief
            first = run._first()
            first = [{"type": "text", "text": first}] if isinstance(first, str) else list(first)
            fresh = opening.format(basis=json.dumps(basis or {}, ensure_ascii=False, indent=1))
            self.messages = [{"role": "user", "content": first + [{"type": "text", "text": fresh + brief}]}]
        else:
            self.messages = list(messages) + [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": use_id, "content": brief}]}]
        self.record = {"number": number, "task": task, "status": "waiting", "entries": [], "conflicts": [], "limit": "",
                       "calls": [], "requests": [], "waits": 0, "wait_seconds": 0., "seconds": 0., "dollars": 0., "error": None,
                       "model": self.model}
        self.who, self.why = f"Worker {number}: ", ""

    def stop(self, why: str = ""):
        """Stop at once: its open request is closed. ``why``: a limit, for a task not completed; "" for a cancel."""
        self.why = self.why or why
        self.halt.set()
        with self.run._lock:
            streams = list(self.streams)
        for stream in streams:
            try:
                stream.close()
            except Exception:   # it ended meanwhile
                pass

    def overdue(self) -> bool:
        return self.started is not None and time.monotonic() - self.started > WORKER_LIMIT_S + HARD_GRACE_S

    def go(self) -> dict:
        """Run the task to its entries, in a folder of its own that is removed at the end with its Python child."""
        from . import consult_tools
        if self.halt.is_set() or self.run._cancel.is_set():
            self.record["status"] = "cancelled"
            return self.record
        self.started = time.monotonic()
        self.record["status"] = "working"
        folder = self.run.folder.parent / f"{self.run.folder.name}-r{self.round}w{self.number}"
        try:
            shutil.copytree(self.run.folder, folder, copy_function=_linker(self.run.folder))
            self._converse(folder)
        except Exception as error:   # a closed stream after a stop, or a failed request: the task is not completed
            stopped = self.halt.is_set() or self.run._cancel.is_set()
            self.record["status"] = "not completed" if self.why else "cancelled" if stopped else "failed"
            self.record["error"] = self.why or (None if stopped else str(getattr(error, "message", "") or error)[:300])
        finally:
            consult_tools.stop_code(folder)   # its Python child first, so nothing writes into the folder being removed
            shutil.rmtree(folder, ignore_errors=True)
            self.record["seconds"] = round(time.monotonic() - self.started, 1)
            self.record["dollars"] = round(sum(call["dollars"] for call in self.record["calls"]), 4)
            self.run._say(f"{self.who}{self.record['task'].get('name')}: {self.record['status']}")
        return self.record

    def _reached(self) -> str:
        """Which of the worker's limits is reached ("limit of 8 turns"), "" while it may go on."""
        if len(self.record["calls"]) >= WORKER_TURNS - LAST_CHANCES:
            return f"limit of {WORKER_TURNS} turns"
        if time.monotonic() - self.started > WORKER_LIMIT_S:
            return f"time limit of {WORKER_LIMIT_S / 60:g} min"
        return ""

    def _ask(self):
        """One request, waited for and sent again while the API says it is rate limited or overloaded."""
        for attempt in range(RETRIES + 1):
            try:
                return self.run._stream(self.messages, self.streams, self.model)
            except Exception as error:
                if getattr(error, "status_code", None) not in BUSY or attempt == RETRIES or self.halt.is_set():
                    raise
                headers = getattr(getattr(error, "response", None), "headers", None) or {}
                try:
                    pause = float(headers.get("retry-after"))
                except (TypeError, ValueError):
                    pause = WAIT_S * 2 ** attempt
                self.record["waits"] += 1
                self.record["wait_seconds"] = round(self.record["wait_seconds"] + pause, 1)
                if self.halt.wait(pause):
                    raise

    def _converse(self, folder):
        run, told, last, asked = self.run, False, 0, False
        while True:
            if self.halt.is_set() or run._cancel.is_set():
                self.record.update(status="not completed" if self.why else "cancelled", error=self.why or None)
                return
            if told:
                last += 1
                if last > LAST_CHANCES:
                    self.record["status"] = "not completed"
                    return
            final, call, _ = self._ask()
            self.record["calls"].append(call)
            content = run._content(final)
            self.messages.append({"role": "assistant", "content": content})
            if final.stop_reason != "tool_use":
                if final.stop_reason == "end_turn" and not asked:
                    asked = True
                    self.messages.append({"role": "user", "content": NO_ENTRY})
                    continue
                self.record["status"] = "not completed"
                self.record["error"] = f"its reply ended: {final.stop_reason}"
                return
            results = []
            for block in content:
                if block.type != "tool_use":
                    continue
                if self.halt.is_set() or run._cancel.is_set():
                    self.record.update(status="not completed" if self.why else "cancelled", error=self.why or None)
                    return
                picture = None
                if block.name == RETURN_TOOL["name"]:
                    answer, failed = self._returned(block.input, told)
                    if not failed:
                        return
                elif block.name == DELEGATE_TOOL["name"]:
                    answer, failed = WORKER_DELEGATES, True
                elif block.name == "submit_report":
                    answer, failed = WORKER_SUBMITS, True
                elif told:
                    answer, failed = ONLY_RETURN, True
                else:
                    answer, failed, picture = run._answer(block, run._offered, folder, self.record["requests"], self.who)
                results.append({"type": "tool_result", "tool_use_id": block.id, **({"is_error": True} if failed else {}),
                                "content": [{"type": "text", "text": answer}, {"type": "image", "source": {
                                    "type": "base64", "media_type": "image/png", "data": base64.b64encode(picture).decode()}}]
                                if picture is not None else answer})
            reason = "" if told else self._reached()
            if reason:
                told = True
                self.record["limit"] = reason
                results.append({"type": "text", "text": LIMIT.format(reason=reason)})
            self.messages.append({"role": "user", "content": results})

    def _returned(self, given, late: bool) -> tuple[str, bool]:
        """("", False) when every entry sent is taken, which ends the worker; else (what was taken and each refusal,
        True). An entry taken replaces one taken earlier of its name."""
        from . import analysis_report
        given = given if isinstance(given, dict) else {}
        sent, conflicts = given.get("entries"), given.get("conflicts") or []
        if not isinstance(sent, list) or not sent:
            return f"Not taken: entries is a list of {{kind, entry}}, kind one of {', '.join(ENTRY_KINDS)}, entry in the report's form.", True
        self.record["conflicts"] += [str(item) for item in conflicts] if isinstance(conflicts, list) else [str(conflicts)]
        taken, refused = [], []
        for place, item in enumerate(sent, 1):
            item = item if isinstance(item, dict) else {}
            kind, entry = item.get("kind"), item.get("entry")
            label = str((entry or {}).get("name") or f"entry {place}") if isinstance(entry, dict) else f"entry {place}"
            if kind not in ENTRY_KINDS or not isinstance(entry, dict):
                refused.append(f"{label}: kind is one of {', '.join(ENTRY_KINDS)} and entry one object in the report's form")
                continue
            read, refusal = analysis_report.read_entry(entry, kind)
            if read is None:
                refused.append(refusal.rstrip(".") if refusal.startswith(label) else f"{label}: {refusal.rstrip('.')}")
                continue
            name = str(entry.get("name") or entry.get("fragment") or "").strip().lower()
            self.record["entries"] = [one for one in self.record["entries"]
                                      if str(one["entry"].get("name") or one["entry"].get("fragment") or "").strip().lower() != name]
            self.record["entries"].append({"kind": kind, "entry": entry, "incomplete": late})
            taken.append(label)
        if not refused:
            self.record["status"] = "returned"
            return "", False
        return ((f"Taken: {', '.join(taken)}. " if taken else "") + "Not taken: " + "; ".join(refused)
                + ". Call return_entry again with only these, put right."), True
