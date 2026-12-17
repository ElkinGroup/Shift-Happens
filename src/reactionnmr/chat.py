"""A conversation with the LLM about one experiment: the pane "Ask the LLM" when a key is stored.

The pane works as a chat does in a coding assistant's desktop app. The choices: the model may read the experiment's data with the app's tools between its sentences, it may search
the web for literature and must cite what it found (with an Anthropic key; elsewhere it answers from memory and says
so), a structure it proposes gets a Keep button, and without a key the pane keeps its single question by copy and paste.

One ``Chat`` is one conversation. ``send`` starts a turn on a thread of its own and returns at once; ``events`` gives
what happened since it was last read, for a window that must not block. Nothing here touches a widget.
"""
from __future__ import annotations

import base64
import hashlib
import json
import queue
import threading

from . import ai_services, consult, consult_tools, detailed

ROLE = "chat"              # the part of the app whose model and effort it asks (``ai_services.ROLES``)
EFFORT = "high"            # the chat runs on Opus 5.5 at high effort, or an equivalent
KIND = "chat"              # the record kind: one conversation, saved after every turn
COST_KIND = "chat"         # in this computer's ledger of calls (``consult.KINDS``)
MAX_TOKENS = 64000         # of one request, thinking included; every request streams
REQUEST_LIMIT_S = 300      # one streamed request
MOST_REQUESTS = 30         # requests one message of the chemist may take; the last is told to answer from what it has
MOST_PAUSES = 5            # times one paused web-search turn is resumed
MOST_SEARCHES = 8          # web searches one message may run
SEARCH_USD = .01           # one web search, by Anthropic's price list
MOST_STRUCTURES = 6        # structures one propose_structures call may bring
LEFT_OUT = ("run_python", "sibling", "ion_across_vials", "signal_across_vials")   # the workspace's, and a screen's other vials
# Called directly, not from the provider's code execution (this version's default, which filters results with code the
# model writes): a search and its results are then plain blocks of the reply, with no container to carry between requests.
WEB_TOOL = {"type": "web_search_20260318", "name": "web_search", "max_uses": MOST_SEARCHES, "allowed_callers": ["direct"]}
PROPOSE = {"name": "propose_structures", "eager_input_streaming": True,
           "description": "Show the chemist compounds that are not listed yet: the app draws each under your reply with a Keep "
                          "button and lists it as a suggestion. Call it whenever you suggest a structure; name it in your text too. "
                          f"At most {MOST_STRUCTURES} in one call.",
           "input_schema": {"type": "object", "additionalProperties": False, "required": ["structures"], "properties": {
               "structures": {"type": "array", "items": {
                   "type": "object", "additionalProperties": False, "required": ["name", "smiles", "explains"], "properties": {
                       "name": {"type": "string"}, "smiles": {"type": "string"},
                       "explains": {"type": "string", "description": "What it would explain, as one short phrase."}}}}}}}
LAST_REQUEST = "No more data can be read for this message. Answer now, from what you have."

METHOD = """\
You are talking with a chemist about one crude reaction mixture, inside the desktop app they use to read its NMR and \
LC-MS data. The first message holds what the app knows: the reaction as drawn and its conditions, the listed \
compounds with the app's word for each, every measured signal and mass, and the conclusions of the app's analyses \
where they have been run. The chemist sees the same compounds, spectra and conclusions on screen.

Answer what was asked, the answer first. Write as one chemist to another: plain sentences, each number with what was \
measured (shift, multiplicity, area per hydrogen, m/z, retention time). Be as short as the question allows. Markdown \
is rendered; use a list or a small table only where it carries the content.

The data tools read this experiment's spectra and LC-MS runs. Before you state something a spectrum shows that the \
first message does not already give, read it: do not guess a shift, a coupling or an area you could measure. Send \
calls that do not wait on each other in one turn. Say what the data cannot decide, and the one measurement that would.

When you suggest a compound that is not listed, call propose_structures with it. Suggest only structures the data \
support.

An amount is a mole ratio unless the conditions state an internal standard and the starting material: do not call a \
ratio a yield. What the chemist pastes (a procedure, a notebook entry, a reported spectrum) is theirs to use: work \
from it.
"""
WITH_SEARCH = """
For a question about the literature (precedent for a reaction or a compound, reported shifts, a known procedure), \
search the web and answer from what the search returned, with its sources. Give a reference only when a search result \
shows it, and say plainly when a search finds nothing relevant. Search with chemical terms (names, reaction types, \
classes of reagent); never put the chemist's notebook codes or file names into a search.
"""
WITHOUT_SEARCH = """
You cannot search the literature here. When asked for precedent or references, say first that what follows is recalled \
and not looked up, give no author, year, volume, page or DOI you are not sure of, and give the search terms that \
would find it.
"""
SENT = ("Sends to your LLM provider, under your key: the reaction scheme, its conditions and your notes, the listed structures, the "
        "measured signals and masses, what the model asks to read of the spectra and runs (numbers, and a picture of each region "
        "it asks to look at), and your messages.")
SENT_SEARCH = " With web search on, the words the model searches with go to the provider's search service."
# what a step of the model's reads as in the conversation; a tool without an entry reads as its name
STEP_WORDS = {"inventory": "Listed the spectra and runs", "read_trace": "Read a stretch of a spectrum", "list_peaks": "Listed peaks",
              "read_map": "Read a 2D map", "integrate": "Integrated", "amount": "Measured an amount", "fit_lines": "Fitted lines",
              "fit_multiplet": "Fitted a multiplet", "view": "Looked at a region", "predict_shifts": "Predicted shifts",
              "assign": "Assigned a structure to the spectra", "list_components": "Listed the LC-MS components",
              "mass_spectrum": "Read a mass spectrum", "uv_trace": "Read the UV trace", "uv_spectrum": "Read a UV spectrum",
              "extract_ion_trace": "Extracted an ion trace", "isotope_pattern": "Read an isotope pattern",
              "explain_mass": "Explained a mass", "cross_peak_at": "Looked for a cross-peak", "partners_of": "Read a signal's partners",
              "find_coupling": "Looked for a coupling", "amounts": "Read the amounts", "lookup_signals": "Looked up reported signals",
              "amount_bounds": "Bounded the amounts", "map_partners": "Read a signal's 2D partners", "subtracted": "Read what was subtracted",
              "difference": "Subtracted one spectrum from another", "component_spectrum": "Read an LC-MS component",
              "mass_differences": "Compared the components' masses", "hydrogens_in_window": "Counted the hydrogens in a window",
              "upper_bound": "Bounded what a window could hide", "unit_ledger": "Balanced the amounts", "check_candidate": "Checked a candidate",
              "pick_window": "Picked a window's peaks again", "map_table": "Read the C-H table", "stack_1h": "Compared the 1H spectra",
              "open_fragments": "Read the unexplained fragments"}
# where a step looked, from the call's own input: the spectrum, run or compound, then the place
STEP_NAMES = ("spectrum", "timepoint", "compound", "smiles")
STEP_PLACES = (("ppm", "{:g} ppm"), ("h_ppm", "1H {:g} ppm"), ("c_ppm", "13C {:g} ppm"), ("retention_time_min", "{:g} min"), ("mz", "m/z {:g}"),
               ("neutral_mass", "mass {:g}"), ("hz", "{:g} Hz"), ("wavelength_nm", "{:g} nm"))
# The questions of the pane name an unlisted compound "name (new)" and the app puts its bank number there; a chat's
# reply is read as it is written, so here an unlisted compound goes by its name alone
NAMING = ("Each line: label = name (number in the chemist's structure bank): SMILES. Name a listed compound by its name with its "
          "bank number in parentheses, as \"ethyl acetate (5)\", never by its label alone; a compound that is not listed has no "
          "number, so name it by its name alone.")


def method(web: bool) -> str:
    return METHOD + (WITH_SEARCH if web else WITHOUT_SEARCH)


def tools(web: bool) -> list[dict]:
    """The tools of every request of a chat: the app's data tools that answer from the experiment itself, the
    proposal of structures, and the provider's web search when the chat has it. One list for the chat's whole life."""
    return ([tool for tool in consult_tools.DETAILED_TOOLS if tool["name"] not in LEFT_OUT and tool["name"] in consult_tools.RUN]
            + [PROPOSE] + ([WEB_TOOL] if web else []))


def can_search(chosen: dict | None = None) -> bool:
    """Whether the chosen service runs the web search: Anthropic's own API does; another service's chat does not."""
    return (chosen or ai_services.current())["provider"] == "anthropic"


def concluded(store) -> list[str]:
    """The newest Full analysis's conclusions as lines for the first message: its summary, each compound with its
    confidence and amount, what it ruled out and its notes. Without one, a line that says so."""
    report = ((detailed.latest(store) or {}).get("report")) or {}
    if not report:
        return ["", "NO FULL ANALYSIS HAS BEEN RUN: the word beside each listed compound is the app's own comparison or its quick analysis."]
    lines = ["", "THE FULL ANALYSIS OF THIS EXPERIMENT CONCLUDED (its report, which the chemist can read)"]
    if report.get("summary"):
        lines.append(report["summary"])
    for entry in (report.get("compounds") or []) + (report.get("sets") or []):
        amount = f", amount {entry['amount']}" + (f" ({entry['amount_basis']})" if entry.get("amount_basis") else "") if entry.get("amount") else ""
        lines.append(f"- {entry.get('name')}" + (f" [{entry['smiles']}]" if entry.get("smiles") else "") + f": {entry.get('confidence')}{amount}"
                     + (f"; {entry['reason']}" if entry.get("reason") else "") + (f" {detailed.configuration_text(entry)}" if entry.get("configuration") else ""))
    for entry in report.get("absent") or []:
        lines.append(f"- {entry.get('name')}: not found" + (f", at most {entry['at_most']}" if entry.get("at_most") else ""))
    for heading, notes in (report.get("notes") or {}).items():
        said = [note["text"] for note in notes or [] if note.get("text")]
        if said and heading != "mass balance":   # the summary already holds it
            lines.append(f"{heading[:1].upper()}{heading[1:]}: " + " ".join(said))
    return lines


def experiment_text(store) -> tuple[str, dict]:
    """What a chat's first message tells of the experiment (the packet every question sends, then the Full analysis's
    conclusions), and the packet it was built from."""
    data = consult.packet(store)
    told = [NAMING if line == consult.NAMING else line for line in consult._told(data)]
    lines = ["WHAT THE APP KNOWS OF THIS EXPERIMENT", consult._given(data).strip(), *told, *concluded(store)]
    return "\n".join(lines), data


def step_words(name: str, given) -> str:
    """One step of the model's as the conversation shows it: "Read a stretch of a spectrum (S1, 7.2 to 7.6 ppm)". Of
    the call's input only where it looked is said; its settings (a baseline, a threshold) are not."""
    given = given if isinstance(given, dict) else {}

    def window(item) -> str:
        ends = [item.get(key) for key in ("low_ppm", "high_ppm")] if isinstance(item, dict) else []
        return "{:g} to {:g} ppm".format(*ends) if len(ends) == 2 and all(type(end) in (int, float) for end in ends) else ""

    said = [given[key] for key in STEP_NAMES if isinstance(given.get(key), str) and given[key]]
    windows = given.get("windows") if isinstance(given.get("windows"), list) else []
    said += [words for words in [window(given), window({key[3:]: value for key, value in given.items() if key.startswith("f2_")}),
                                 *map(window, windows[:2])] if words]
    said += ["..."] if len(windows) > 2 else []
    said += [form.format(given[key]) for key, form in STEP_PLACES if type(given.get(key)) in (int, float)]
    said = ", ".join(said)[:70]
    return STEP_WORDS.get(name, name.replace("_", " ").capitalize()) + (f" ({said})" if said else "")


def _canonical(smiles):
    from .tubes import _canonical as canonical
    return canonical(smiles) if isinstance(smiles, str) and smiles.strip() else None


class Chat:
    """One conversation about the experiment of ``controller``. ``turns`` is what the window shows:
    ``[{"role": "user", "text", "signals": [names], "about"}, {"role": "assistant", "parts": [{"kind": "text", "text"} |
    {"kind": "step", "text"} | {"kind": "structures", "items": [{name, smiles, explains}]}], "sources": [{url, title}],
    "status", "message", "dollars"}]``; an assistant turn's ``status`` is "answering" while it runs, then "answered",
    "cancelled", "declined", "cut off", "stopped" (at ``MOST_REQUESTS``) or "failed" (``message`` says why).

    ``web``: let the model search the web, where the service can (``can_search``); fixed with the first message, since
    a model's thinking is bound to its tools. ``record``: a saved chat to continue (``keep`` made it). The key is used
    for the requests and kept nowhere.
    """

    def __init__(self, controller, key=None, client=None, web: bool = True, about: dict | None = None, record: dict | None = None):
        from .models import new_id
        self._controller, self._path, self._key, self._given_client = controller, controller.store.path, key, client
        self._chosen = ai_services.current()
        picked = ai_services.pick(ROLE, EFFORT, self._chosen)
        self._model, self._effort = picked["model"], picked["effort"]
        self.name = ai_services.name(self._chosen, self._model)
        self.model = self._model   # for the pane's cost line: a model without prices states no cost
        self.id, self.about, self.turns, self.dollars, self.title = new_id(), about, [], 0., ""
        self.web = bool(web) and can_search(self._chosen)
        self._messages, self._basis, self._created = [], None, None
        self._events, self._lock, self._cancel = queue.Queue(), threading.Lock(), threading.Event()
        self._thread, self._stream, self._client, self._packets, self._searches, self._running = None, None, None, {}, 0, False
        if record:
            self.id, self.about, self.turns, self.dollars = record["id"], record.get("about"), list(record.get("turns") or []), record.get("dollars") or 0.
            self.title, self._created = record.get("title") or "", record.get("created_at")
            self.web = bool(record.get("web")) and can_search(self._chosen)
            if record.get("signature") == self._signature():   # the same text, tools and model: its thinking can be continued
                self._messages, self._basis = list(record.get("messages") or []), record.get("basis")

    # ---- what a request holds ---------------------------------------------------------------------------------

    def _settings(self) -> dict:
        # A declined request goes on with another model at Anthropic's own API, and the chemist is told:
        # Opus 5.5 by the API's default routing, Fable 5.2 by the Full analysis's named list.
        continued = {consult.QUICK_MODEL: "default", consult.MODEL: detailed.FALLBACKS}.get(ai_services.base(self._model))
        fallbacks = ({"fallbacks": continued, "betas": [detailed.FALLBACK_BETA]}
                     if continued and self._chosen["provider"] == "anthropic" else {})
        return {"model": self._model, "max_tokens": MAX_TOKENS, "output_config": {"effort": self._effort}, "thinking": detailed.THINKING,
                "system": [{"type": "text", "text": method(self.web), "cache_control": {"type": "ephemeral"}}],
                "tools": tools(self.web), "tool_choice": {"type": "auto"}, "cache_control": {"type": "ephemeral"}, **fallbacks}

    def _signature(self) -> str:
        """What a model's thinking in this chat is bound to: the system text, the tools and the model."""
        return hashlib.sha256(json.dumps([method(self.web), tools(self.web), self._model], sort_keys=True).encode()).hexdigest()[:16]

    def busy(self) -> bool:
        """Whether a reply is being written: from ``send`` until its "done" event is there to be read."""
        return self._running

    def events(self) -> list[dict]:
        """What happened since the last call, oldest first: ``{"type": "text", "text"}`` (a piece of the reply),
        ``{"type": "step", "text"}``, ``{"type": "structures", "items"}``, ``{"type": "sources", "items"}``,
        ``{"type": "cost", "dollars"}`` and, last of a turn, ``{"type": "done", "status", "message"}``."""
        found = []
        while True:
            try:
                found.append(self._events.get_nowait())
            except queue.Empty:
                return found

    # ---- a turn ---------------------------------------------------------------------------------------------

    def send(self, text: str, signals=()) -> bool:
        """Start the reply to the chemist's message; False when one is still running or there is nothing to send.
        ``signals``: ``[{"experiment_id", "signal", "name"}]``, the signals chosen in the viewers for this message."""
        text, signals = (text or "").strip(), list(signals)
        if self.busy() or not (text or signals):
            return False
        self._cancel.clear()
        self._running = True
        self.title = self.title or " ".join(text.split())[:60] or "Signals"
        with self._lock:
            self.turns.append({"role": "user", "text": text, "signals": [item.get("name") or "" for item in signals],
                               "about": (self.about or {}).get("title") if not self._messages else None})
            self.turns.append({"role": "assistant", "parts": [], "sources": [], "status": "answering", "message": "", "dollars": 0.})
        self._thread = threading.Thread(target=self._turn, args=(text, signals), name="chat", daemon=True)
        self._thread.start()
        return True

    def cancel(self) -> None:
        """Stop the running reply at once; what it wrote so far stays in the conversation."""
        self._cancel.set()
        stream = self._stream
        if stream is not None:
            try:
                stream.close()
            except Exception:   # a stream already ended
                pass

    def _emit(self, kind: str, **fields) -> None:
        turn = self.turns[-1]
        with self._lock:
            if kind == "text":
                if turn["parts"] and turn["parts"][-1]["kind"] == "text":
                    turn["parts"][-1]["text"] += fields["text"]
                else:
                    turn["parts"].append({"kind": "text", "text": fields["text"]})
            elif kind == "step":
                turn["parts"].append({"kind": "step", "text": fields["text"]})
            elif kind == "structures":
                turn["parts"].append({"kind": "structures", "items": fields["items"]})
            elif kind == "sources":
                turn["sources"] = fields["items"]
            elif kind == "done":
                turn["status"], turn["message"] = fields["status"], fields["message"]
        self._events.put({"type": kind, **fields})

    def _user_content(self, text: str, signals) -> list[dict]:
        """The chemist's message as the request holds it. The first carries the experiment (cached) before it; a later
        one says so when the experiment changed since, since the tools read it as it is now."""
        from .store import Store
        with Store(self._path) as store:
            first, basis = not self._messages, _basis(store)
            if first or basis != self._basis or signals:
                told, data = experiment_text(store)
            lines = []
            if not first and basis != self._basis:
                listed = "; ".join(f"{item['label']} = {item.get('name') or item['smiles']} [{item['smiles']}]" + (f" ({item['word']})" if item.get("word") else "")
                                   for item in data["listed"])
                lines += ["NOTE FROM THE APP: the experiment changed since the first message (structures, spectra or an analysis). "
                          "The tools read it as it is now. The listed compounds now: " + listed, *concluded(store), ""]
            if first and self.about and (self.about.get("text") or "").strip():
                lines += [f"THE QUESTION IS ABOUT {self.about.get('title') or ''}".rstrip(), self.about["text"].strip(), ""]
            if signals:
                lines += ["THE SIGNALS THE CHEMIST CHOSE FOR THIS MESSAGE", *consult.signal_lines(store, data, signals), ""]
        self._basis = basis
        said = {"type": "text", "text": "\n".join(lines + [text or "What are these signals?"])}
        return [{"type": "text", "text": told, "cache_control": {"type": "ephemeral"}}, said] if first else [said]

    def _turn(self, text: str, signals) -> None:
        status, message, spent, usage, before = "answered", "", 0., [0, 0], len(self._messages)
        try:
            if not self._messages and self.turns[:-2]:   # a saved chat whose thinking cannot be continued: its words go along as text
                earlier = "\n\n".join(_as_text(turn) for turn in self.turns[:-2])
                text = f"EARLIER IN THIS CONVERSATION (as text)\n{earlier}\n\nTHE CHEMIST NOW ASKS\n{text}"
            self._messages.append({"role": "user", "content": self._user_content(text, signals)})
            if self._client is None:
                if self._given_client is None and not self._key:
                    raise ai_services.Missing("no key")
                self._client = self._given_client or ai_services.client(self._key, REQUEST_LIMIT_S, chosen=self._chosen, model_=self._model)
            sources, pauses, self._searches = [], 0, 0
            for number in range(1, MOST_REQUESTS + 1):
                final = self._request(first=len(self._messages) == 1)
                dollars, counts = self._price(final)
                spent, usage = spent + dollars, [usage[0] + counts[0], usage[1] + counts[1]]
                self.dollars += dollars
                self._events.put({"type": "cost", "dollars": self.dollars})
                content = _kept(final)
                if any(block.type == "fallback" for block in final.content):
                    self._emit("step", text=f"{ai_services.first(self.name)} declined a request: a fallback model continues the reply")
                self._messages.append({"role": "assistant", "content": content})   # its thinking and search results go back as they came
                for block in content:
                    for cited in getattr(block, "citations", None) or [] if block.type == "text" else []:
                        entry = {"url": getattr(cited, "url", ""), "title": getattr(cited, "title", "") or getattr(cited, "url", "")}
                        if entry["url"] and entry not in sources:
                            sources.append(entry)
                if sources:
                    self._emit("sources", items=list(sources))
                stop = final.stop_reason
                if self._cancel.is_set():
                    status = "cancelled"
                    break
                if stop == "pause_turn" and pauses < MOST_PAUSES:   # a long search turn: sent back unchanged, the provider goes on
                    pauses += 1
                    continue
                if stop != "tool_use":
                    status, message = {"end_turn": ("answered", ""), "refusal": ("declined", f"{ai_services.first(self.name)} declined this message."),
                                       "max_tokens": ("cut off", "The reply was cut off at its length limit.")}.get(stop, ("answered", ""))
                    break
                results = [self._answer(block) for block in content if block.type == "tool_use"]
                if number == MOST_REQUESTS - 1:
                    results.append({"type": "text", "text": LAST_REQUEST})
                self._messages.append({"role": "user", "content": results})   # every result of one turn in one message
            else:
                status, message = "stopped", f"Stopped after {MOST_REQUESTS} requests for one message."
        except Exception as error:   # said in the conversation, never raised into the window
            if self._cancel.is_set():
                status = "cancelled"
            else:
                status, message = "failed", _reason(error)
        finally:
            self._stream = None
            if status != "answered":   # a turn that did not end leaves calls without results: the next request starts before it
                del self._messages[before:]
            with self._lock:
                self.turns[-1]["dollars"] = round(spent, 4)
            if usage[0] or usage[1]:
                consult._record_cost({"input_tokens": usage[0], "output_tokens": usage[1], "model": self._model, "dollars": spent}, text, COST_KIND)
            with self._lock:
                self.turns[-1]["status"], self.turns[-1]["message"] = status, message
            try:
                self.keep()
            except Exception:   # the conversation stays on screen; a store that cannot be written is said by the app elsewhere
                pass
            self._running = False
            self._emit("done", status=status, message=message)   # last: whoever reads it finds the chat saved and free

    def _request(self, first: bool):
        """One streamed request; its text goes to the conversation piece by piece, and a web search as a step when it
        starts. A first request refused because the organization turned web search off is sent again without it."""
        try:
            return self._stream_once()
        except Exception as error:
            said = str(getattr(error, "message", "") or error).lower()
            if not (first and self.web and "web search" in said and getattr(error, "status_code", None) == 400):
                raise
            self.web = False
            self._emit("step", text="Web search is turned off for this key's organization: answering without it")
            return self._stream_once()

    def _stream_once(self):
        with self._client.beta.messages.stream(**self._settings(), messages=self._messages) as stream:
            self._stream = stream
            if hasattr(type(stream), "__iter__"):   # Anthropic's stream: its events say when a search starts
                for event in stream:
                    kind = getattr(event, "type", "")
                    if kind == "text":
                        self._emit("text", text=event.text)
                    elif kind == "content_block_stop":
                        block = getattr(event, "content_block", None)
                        if getattr(block, "type", "") == "server_tool_use" and getattr(block, "name", "") == "web_search":
                            self._searches += 1
                            query = (getattr(block, "input", None) or {}).get("query") if isinstance(getattr(block, "input", None), dict) else ""
                            self._emit("step", text="Searched the web" + (f": {query}" if query else ""))
            else:
                for piece in stream.text_stream:
                    self._emit("text", text=piece)
            return stream.get_final_message()

    def _answer(self, block) -> dict:
        """The result of one tool call: a proposal is shown to the chemist, a data tool answers from the experiment."""
        if block.name == PROPOSE["name"]:
            answer, failed, picture = *self._propose(block.input), None
        else:
            self._emit("step", text=step_words(block.name, block.input))
            answer, failed = consult_tools.answer(self._path, block.name, block.input, consult_tools.MOST_DETAILED, self._packets)
            picture = consult_tools.take_picture() if block.name == "view" and not failed else None
        return {"type": "tool_result", "tool_use_id": block.id, **({"is_error": True} if failed else {}),
                "content": [{"type": "text", "text": answer}, {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": base64.b64encode(picture).decode()}}] if picture is not None else answer}

    def _propose(self, given) -> tuple[str, bool]:
        """Check each proposed structure (the input is not validated by the provider when it streams early): one that
        reads as a structure and is not listed yet is shown; the model is told what became of each."""
        from .store import Store
        items = given.get("structures") if isinstance(given, dict) else None
        if not isinstance(items, list) or not items:
            return "The arguments could not be read: structures is a list of {name, smiles, explains}.", True
        with Store(self._path) as store:
            listed = {_canonical(item.get("smiles")): item.get("name") or item.get("smiles") for item in store.list("candidate") if item.get("smiles")}
        shown, said = [], []
        for item in items[:MOST_STRUCTURES]:
            name, smiles = (str(item.get(key) or "").strip() if isinstance(item, dict) else "" for key in ("name", "smiles"))
            name = name.removesuffix("(new)").strip()   # the pane's other questions ask for that mark; a card shows the name
            key = _canonical(smiles)
            if key is None:
                said.append(f"{name or smiles or 'one entry'}: not shown, its SMILES could not be read")
            elif key in listed:
                said.append(f"{name}: already listed as {listed[key]}")
            else:
                shown.append({"name": name or smiles, "smiles": smiles, "explains": str(item.get("explains") or "").strip()})
                said.append(f"{name or smiles}: shown to the chemist with a Keep button")
        if shown:
            self._emit("structures", items=shown)
        return "; ".join(said) + ".", not shown and not any("already listed" in line for line in said)

    def _price(self, final) -> tuple[float, tuple[int, int]]:
        """One request's dollars (each attempt at the prices of the model that ran it, as ``DetailedAnalysis._count``,
        and its web searches) and its tokens (read, written)."""
        usage = getattr(final, "usage", None)
        attempts = [item for item in getattr(usage, "iterations", None) or [] if getattr(item, "type", "") in ("message", "fallback_message")]
        dollars, read, written = 0., 0, 0
        for item in attempts or [usage]:
            counts = [getattr(item, name, 0) or 0 for name in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")]
            model = getattr(item, "model", None) or getattr(final, "model", None) or self._model
            cost = consult.price(counts[0], counts[1], model, counts[2], counts[3])
            if cost is None:
                cost = consult.price(counts[0], counts[1], self._model, counts[2], counts[3]) or 0.
            dollars, read, written = dollars + cost, read + counts[0] + counts[2] + counts[3], written + counts[1]
        searches = getattr(getattr(usage, "server_tool_use", None), "web_search_requests", 0) or 0
        return dollars + SEARCH_USD * searches, (read, written)

    # ---- kept with the experiment -----------------------------------------------------------------------------

    def keep(self) -> str:
        """Save the conversation with the experiment (kind ``KIND``), as shown and as sent, so that it can be read
        again and continued; never the key. Returns the record's id."""
        from .models import timestamp
        self._created = self._created or timestamp()
        with self._lock:
            record = {"id": self.id, "created_at": self._created, "updated_at": timestamp(), "title": self.title, "about": self.about,
                      "turns": json.loads(json.dumps(self.turns)), "messages": detailed.plain(self._messages), "web": self.web,
                      "signature": self._signature(), "basis": self._basis, "model": self._model, "dollars": round(self.dollars, 4)}
        with self._controller.lock, self._controller.store.transaction():
            self._controller.store.put(KIND, record)
        return self.id


def kept(store) -> list[dict]:
    """The experiment's saved chats, newest first: ``{"id", "title", "updated_at", "dollars"}``."""
    return sorted(({"id": record["id"], "title": record.get("title") or "Chat", "updated_at": record.get("updated_at") or "",
                    "dollars": record.get("dollars") or 0.} for record in store.list(KIND)), key=lambda item: item["updated_at"], reverse=True)


def _basis(store) -> str:
    """What the first message's account of the experiment rests on: the comparison's inputs (spectra and listed
    structures, ``consult.question_basis``) and the newest Full analysis. A saved chat does not change it."""
    return f"{consult.question_basis(store)}:{(detailed.latest(store) or {}).get('id', '')}"


def _kept(final) -> list:
    """The reply's blocks as they go back into the conversation: after a fallback took over a declined request, what
    the first model wrote before the hand-over is not sent back (``DetailedAnalysis._content``)."""
    marks = [index for index, block in enumerate(final.content) if block.type == "fallback"]
    return [block for index, block in enumerate(final.content)
            if not marks or index >= marks[-1] or block.type not in ("thinking", "redacted_thinking", "tool_use")]


def _as_text(turn: dict) -> str:
    if turn["role"] == "user":
        return "CHEMIST: " + turn.get("text", "")
    return "YOU: " + "".join(part["text"] for part in turn.get("parts") or [] if part["kind"] == "text").strip()


def _reason(error) -> str:
    """Why a request failed, in one sentence for the conversation."""
    if isinstance(error, ai_services.Missing):
        return ("No key is stored: add one under Set up the LLM on the start screen, or under Key and what is sent… in an "
                "experiment's API key / Copy and paste menu.")
    said = " ".join(str(getattr(error, "message", "") or error).split())[:300]
    return f"The request failed: {said}" if said else f"The request failed ({type(error).__name__})."
