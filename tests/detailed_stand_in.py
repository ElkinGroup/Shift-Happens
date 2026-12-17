"""A stand-in for Anthropic's client in tests of the Analysis: scripted turns, no request leaves this computer."""
import json
import threading
from types import SimpleNamespace


def block(kind, **fields):
    return SimpleNamespace(type=kind, **fields)


def ask(identifier, tool, **given):
    return block("tool_use", id=identifier, name=tool, input=given)


class Turn:
    """One streamed request: its text pieces and its final message. ``usage``: input, output, cache write, cache read.
    ``wait``: the request never answers until it is closed."""

    def __init__(self, content, stop_reason, usage=(1000, 200, 0, 0), wait=False, model="claude-fable-5-2", iterations=None):
        self.final = SimpleNamespace(content=content, stop_reason=stop_reason, model=model, usage=SimpleNamespace(
            input_tokens=usage[0], output_tokens=usage[1], cache_creation_input_tokens=usage[2], cache_read_input_tokens=usage[3],
            iterations=iterations))
        self.pieces, self.request_id, self.wait, self.closed = [item.text for item in content if item.type == "text"], "req", wait, threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def text_stream(self):
        yield from self.pieces
        if self.wait:
            self.closed.wait(30)
            raise ConnectionError("closed")

    def get_final_message(self):
        return self.final

    def close(self):
        self.closed.set()


class Client:
    """``turns`` are answered in the order the requests come; after them ``then(request)`` answers, when given."""

    def __init__(self, turns, then=None):
        self.requests, self.warmed, self._turns, self._then, self._lock = [], [], list(turns), then, threading.Lock()
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self.stream, create=self.create))   # the run asks through the beta surface

    def stream(self, **request):
        sent = json.loads(json.dumps(request, default=lambda value: vars(value)))   # as sent then
        with self._lock:
            self.requests.append(sent)
            return self._turns.pop(0) if self._turns else self._then(sent)


    def create(self, **request):
        """A request of no output (the parallel run's cache warming): kept apart from ``requests``; it writes 500 tokens."""
        assert request["max_tokens"] == 0 and "stream" not in request
        with self._lock:
            self.warmed.append(json.loads(json.dumps(request, default=lambda value: vars(value))))
        return SimpleNamespace(content=[], stop_reason="max_tokens", model="claude-fable-5-2", usage=SimpleNamespace(
            input_tokens=0, output_tokens=0, cache_creation_input_tokens=500, cache_read_input_tokens=0, iterations=None))


TASK = "\nYour task: "   # where a worker's task begins in the tool result that starts its conversation (``parallel.BRIEF``)


def task_of(request):
    """The task of the worker whose request this is (``{"kind", "name", ...}``) and how many turns it has had, or
    (None, the lead's turns) for the lead's."""
    messages = request["messages"]
    for place, message in enumerate(messages):
        content = message["content"] if isinstance(message["content"], list) else []
        for item in content:
            text = item.get("content") if item.get("type") == "tool_result" else item.get("text")   # a worker on its own model: a text block
            if isinstance(text, str) and TASK in text:
                return json.loads(text.rsplit(TASK, 1)[1]), sum(later["role"] == "assistant" for later in messages[place:])
    return None, sum(message["role"] == "assistant" for message in messages)


class Conversations(Client):
    """Answers each request by the conversation it continues, not by the order requests come (workers ask at the same
    time): the lead's turns in the order of its own turns, a worker's from ``workers[its task's name]`` in the order
    of its own. A turn may be a function of the request. Past a conversation's script, ``then(request)`` answers."""

    def __init__(self, lead, workers, then=None):
        super().__init__([], then=self._answer)
        self.lead, self.workers, self.after = list(lead), {name: list(turns) for name, turns in workers.items()}, then

    def _answer(self, request):
        task, done = task_of(request)
        turns = self.lead if task is None else self.workers[task["name"]]
        if done >= len(turns):
            return self.after(request)
        made = turns[done]
        return made(request) if callable(made) else made


COMPOUND = {"name": "Ethyl acetate", "smiles": "CCOC(C)=O", "role": "reagent or its by-product", "amount": "0.31",
            "amount_basis": "mol per mol of C2, from the 1H integrals of its OCH2 quartet", "confidence": "certain",
            "rests_on": ["own_1h_multiplets", "h_ratio"], "forms_by": "Left from the column.",
            "assignments": [{"atoms": "OCH2", "nucleus": "1H", "shift": "4.12 q, J 7.1, 2 H"}, {"atoms": "CH3C=O", "nucleus": "1H", "shift": "2.05 s, 3 H"},
                            {"atoms": "CH3", "nucleus": "1H", "shift": "1.26 t, J 7.1, 3 H"}]}
SUMMARY = "The sample is a column fraction of two chalcone-type isomers with ethyl acetate left from the column."
REPORT = {"mass_balance": SUMMARY, "compounds": [COMPOUND]}


def submits(identifier="report", usage=(1000, 200, 0, 0), **report):
    """A turn that submits a report (``REPORT`` when none is given)."""
    return Turn([ask(identifier, "submit_report", **(report or REPORT))], "tool_use", usage)


def closes(request):
    """What a model with nothing more to ask replies, at no cost: it submits the report."""
    return submits(usage=(0, 0, 0, 0))
