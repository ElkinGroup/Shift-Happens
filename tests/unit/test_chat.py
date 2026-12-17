"""The chat about one experiment (chat.Chat), driven by a stand-in client: no request leaves this computer."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from reactionnmr import ai_services, chat, consult, detailed
from reactionnmr.analysis import AnalysisController
from reactionnmr.example import unpack_example
from reactionnmr.store import Store

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detailed_stand_in import Client, ask, block  # noqa: E402
from detailed_stand_in import Turn as Answer  # noqa: E402

OPUS = "claude-opus-5-5"   # the chat's model


class Turn(Answer):
    """A stand-in reply from the chat's own model."""

    def __init__(self, content, stop_reason, **fields):
        super().__init__(content, stop_reason, **{"model": OPUS, **fields})


@pytest.fixture
def tarragon(tmp_path):
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        yield store


class Events(Turn):
    """A request answered as Anthropic's stream answers: events to iterate, a web search among them."""

    def __iter__(self):
        for item in self.final.content:
            if item.type == "text":
                yield SimpleNamespace(type="text", text=item.text)
            yield SimpleNamespace(type="content_block_stop", content_block=item)


def said(text, **fields):
    return block("text", text=text, **fields)


def talk(store, turns, **options):
    client = Client(turns)
    return chat.Chat(AnalysisController(store), "key", client=client, **options), client


def reply(conversation, text, signals=()):
    """Send one message and wait for its reply; the events it made."""
    assert conversation.send(text, signals)
    conversation._thread.join(60)
    assert not conversation.busy()
    return conversation.events()


def texts(message):
    return [item["text"] for item in message["content"] if item.get("type") == "text"]


def test_a_message_goes_with_the_experiment_and_its_reply_is_kept(tarragon):
    conversation, client = talk(tarragon, [Turn([said("Estragole is the main compound.")], "end_turn", usage=(4000, 100, 3000, 0))])
    events = reply(conversation, "What is the main compound?")
    request = client.requests[0]
    first, question = texts(request["messages"][0])
    assert first.startswith("WHAT THE APP KNOWS OF THIS EXPERIMENT") and "LISTED COMPOUNDS" in first and "SPECTRUM S1" in first
    assert "NO FULL ANALYSIS HAS BEEN RUN" in first and question == "What is the main compound?"
    assert request["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}   # the experiment is read from the cache in later requests
    assert request["system"][0]["text"] == chat.method(True) and "search the web" in request["system"][0]["text"]
    names = [tool["name"] for tool in request["tools"]]
    assert {"read_trace", "list_peaks", "mass_spectrum", "propose_structures", "web_search"} <= set(names)
    assert not set(chat.LEFT_OUT) & set(names)   # nothing that runs code, nothing that reads another experiment
    assert request["tool_choice"] == {"type": "auto"} and request["thinking"]["type"] == "adaptive" and request["max_tokens"] == chat.MAX_TOKENS
    assert request["model"] == OPUS and request["output_config"] == {"effort": "high"}   # Opus 5.5 at high effort, or an equivalent
    assert request["fallbacks"] == "default" and request["betas"] == ["server-side-fallback-2026-07-01"]   # a declined request goes on
    assert [event["type"] for event in events] == ["text", "cost", "done"] and events[-1]["status"] == "answered"
    assert conversation.turns == [
        {"role": "user", "text": "What is the main compound?", "signals": [], "about": None},
        {"role": "assistant", "parts": [{"kind": "text", "text": "Estragole is the main compound."}], "sources": [], "status": "answered",
         "message": "", "dollars": pytest.approx(conversation.dollars, abs=1e-4)}]
    assert conversation.dollars == pytest.approx(consult.price(4000, 100, OPUS, 3000, 0))
    assert consult.spent()["by_kind"]["chat"]["calls"] == 1 and consult.spent()["dollars"] == pytest.approx(conversation.dollars)
    record, = tarragon.list(chat.KIND)   # saved with the experiment, as shown and as sent; never the key
    assert record["title"] == "What is the main compound?" and record["turns"] == conversation.turns and len(record["messages"]) == 2
    assert "key" not in str(record) and chat.kept(tarragon)[0]["id"] == conversation.id


def test_the_model_reads_the_data_between_its_sentences(tarragon):
    conversation, client = talk(tarragon, [
        Turn([said("I will read the spectrum."), ask("a", "inventory"), ask("b", "no_such_tool")], "tool_use"),
        Turn([said("There is one 1H spectrum.")], "end_turn")])
    events = reply(conversation, "What data is there?")
    results = client.requests[1]["messages"][2]["content"]   # every result of the turn in one message
    assert [item["tool_use_id"] for item in results] == ["a", "b"] and "is_error" not in results[0] and results[1]["is_error"]
    assert "1H" in str(results[0]["content"])
    assert [part["kind"] for part in conversation.turns[1]["parts"]] == ["text", "step", "step", "text"]
    assert conversation.turns[1]["parts"][1]["text"] == "Listed the spectra and runs"
    assert [event["type"] for event in events].count("step") == 2 and events[-1]["status"] == "answered"
    assert len(tarragon.list(chat.KIND)[0]["messages"]) == 4


def test_a_proposed_structure_is_checked_then_shown(tarragon):
    listed = next(item for item in tarragon.list("candidate") if item.get("smiles"))
    conversation, client = talk(tarragon, [
        Turn([ask("p", "propose_structures", structures=[
            {"name": "Anethole", "smiles": "COc1ccc(/C=C/C)cc1", "explains": "the doublet at 1.86"},
            {"name": "Again", "smiles": listed["smiles"], "explains": ""}, {"name": "Broken", "smiles": "C1CC", "explains": ""}])], "tool_use"),
        Turn([said("Anethole would explain it.")], "end_turn")])
    reply(conversation, "What is at 1.86?")
    result = client.requests[1]["messages"][2]["content"][0]
    assert "Anethole: shown to the chemist with a Keep button" in result["content"] and "Again: already listed as" in result["content"]
    assert "Broken: not shown, its SMILES could not be read" in result["content"] and "is_error" not in result
    shown, = [part for part in conversation.turns[1]["parts"] if part["kind"] == "structures"]
    assert shown["items"] == [{"name": "Anethole", "smiles": "COc1ccc(/C=C/C)cc1", "explains": "the doublet at 1.86"}]


def test_a_later_message_continues_the_conversation(tarragon):
    conversation, client = talk(tarragon, [Turn([block("thinking", thinking="", signature="s"), said("One.")], "end_turn"),
                                           Turn([said("Two.")], "end_turn")])
    reply(conversation, "First?")
    reply(conversation, "Second?")
    messages = client.requests[1]["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "s"}   # its thinking goes back as it came
    assert texts(messages[2]) == ["Second?"]   # the experiment is said once
    assert client.requests[1]["messages"][0] == client.requests[0]["messages"][0]
    assert len(conversation.turns) == 4 and conversation.title == "First?"
    assert consult.spent()["by_kind"]["chat"]["calls"] == 2


def test_a_change_to_the_experiment_is_said_with_the_next_message(tarragon):
    conversation, client = talk(tarragon, [Turn([said("One.")], "end_turn"), Turn([said("Two.")], "end_turn")])
    reply(conversation, "First?")
    tarragon.put(detailed.KIND, {"id": "run", "created_at": "2026-12-13T10:00:00", "report": {
        "summary": "Estragole is unchanged.", "compounds": [{"name": "Estragole", "smiles": "C=CCc1ccc(OC)cc1", "confidence": "certain", "amount": "1"}],
        "absent": [{"name": "Anethole", "at_most": "0.02"}], "notes": {"open question": [{"text": "The base may be wet."}]}}})
    reply(conversation, "Second?")
    note, = texts(client.requests[1]["messages"][2])
    assert note.startswith("NOTE FROM THE APP: the experiment changed since the first message") and "C1 = " in note and note.endswith("Second?")
    assert "THE FULL ANALYSIS OF THIS EXPERIMENT CONCLUDED" in note and "- Estragole [C=CCc1ccc(OC)cc1]: certain, amount 1" in note
    assert "- Anethole: not found, at most 0.02" in note and "Open question: The base may be wet." in note


def test_a_web_search_is_a_step_and_its_sources_are_listed(tarragon):
    cited = SimpleNamespace(type="web_search_result_location", url="https://example.org/paper", title="Estragole isomerization", cited_text="...")
    search = block("server_tool_use", id="s1", name="web_search", input={"query": "estragole isomerization to anethole base"})
    found = block("web_search_tool_result", tool_use_id="s1", content=[])
    usage = SimpleNamespace(input_tokens=5000, output_tokens=300, cache_creation_input_tokens=0, cache_read_input_tokens=0, iterations=None,
                            server_tool_use=SimpleNamespace(web_search_requests=2))
    paused, answered = Events([search, found], "pause_turn"), Events([said("It is known", citations=[cited]), said(".")], "end_turn")
    answered.final.usage = usage
    conversation, client = talk(tarragon, [paused, answered])
    events = reply(conversation, "Is the isomerization to anethole known?")
    assert len(client.requests) == 2 and len(client.requests[1]["messages"]) == 2   # the paused turn went back unchanged, nothing added
    assert client.requests[1]["messages"][1]["content"][0]["type"] == "server_tool_use"
    turn = conversation.turns[1]
    assert turn["parts"][0] == {"kind": "step", "text": "Searched the web: estragole isomerization to anethole base"}
    assert turn["sources"] == [{"url": "https://example.org/paper", "title": "Estragole isomerization"}]
    assert {"type": "sources", "items": turn["sources"]} in events
    tokens = consult.price(1000, 200, OPUS, 0, 0) + consult.price(5000, 300, OPUS, 0, 0)
    assert conversation.dollars == pytest.approx(tokens + 2 * chat.SEARCH_USD)   # the searches are billed with the tokens


def test_another_service_answers_from_memory_and_says_so(tarragon, monkeypatch):
    monkeypatch.setattr(ai_services, "current", lambda: {"provider": "openai", "name": "OpenAI", "base_url": "https://api.openai.com/v1"})
    conversation, client = talk(tarragon, [Turn([said("Recalled, not looked up: ...")], "end_turn", model="gpt-6.2-sol")])
    reply(conversation, "Any precedent?")
    request = client.requests[0]
    assert request["model"] == "gpt-6.2-sol" and request["output_config"] == {"effort": "high"}   # Opus 5.5's equal there, at high
    assert not conversation.web and "web_search" not in [tool["name"] for tool in request["tools"]]
    assert "You cannot search the literature here" in request["system"][0]["text"] and "fallbacks" not in request


def test_the_chemists_own_model_and_effort_for_the_chat_win(tarragon, monkeypatch):
    own = {("chat", "model"): "claude-fable-5-2", ("chat", "effort"): "low"}
    monkeypatch.setattr(ai_services, "_own", lambda role, what: own.get((role, what), ""))
    conversation, client = talk(tarragon, [Turn([said("One.")], "end_turn", model="claude-fable-5-2")])
    reply(conversation, "First?")
    request = client.requests[0]
    assert request["model"] == "claude-fable-5-2" and request["output_config"] == {"effort": "low"}
    assert [item["model"] for item in request["fallbacks"]] == ["claude-opus-5", "claude-opus-4-8"]   # the Full analysis's list


def test_a_declined_request_that_a_fallback_answered_is_said(tarragon):
    conversation, client = talk(tarragon, [Turn([block("thinking", thinking="", signature="s"), block("fallback", model="claude-opus-5"),
                                                 said("From the other model.")], "end_turn")])
    reply(conversation, "First?")
    parts = conversation.turns[1]["parts"]
    assert parts[1] == {"kind": "step", "text": "The LLM declined a request: a fallback model continues the reply"}
    assert [item.type for item in conversation._messages[1]["content"]] == ["fallback", "text"]   # the first model's thinking is not sent back


def test_a_key_whose_organization_turned_search_off_still_answers(tarragon):
    class Refused(Exception):
        status_code, message = 400, "Web search is not enabled for this organization."

    answers = [Refused(), Turn([said("From memory.")], "end_turn")]

    def then(request):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    client = Client([], then)
    conversation = chat.Chat(AnalysisController(tarragon), "key", client=client)
    reply(conversation, "Any precedent?")
    assert "web_search" in [tool["name"] for tool in client.requests[0]["tools"]]
    assert "web_search" not in [tool["name"] for tool in client.requests[1]["tools"]] and not conversation.web
    turn = conversation.turns[1]
    assert turn["status"] == "answered" and turn["parts"][0]["kind"] == "step" and "turned off" in turn["parts"][0]["text"]


def test_a_failed_request_is_said_and_the_next_message_starts_clean(tarragon):
    def then(request):
        if len(client.requests) == 1:
            raise RuntimeError("the service is down")
        return Turn([said("Now it works.")], "end_turn")
    client = Client([], then)
    conversation = chat.Chat(AnalysisController(tarragon), "key", client=client)
    events = reply(conversation, "First?")
    assert events[-1] == {"type": "done", "status": "failed", "message": "The request failed: the service is down"}
    reply(conversation, "Again?")
    messages = client.requests[1]["messages"]
    assert len(messages) == 1 and texts(messages[0])[0].startswith("WHAT THE APP KNOWS") and texts(messages[0])[1].endswith("Again?")
    assert [turn.get("status") for turn in conversation.turns] == [None, "failed", None, "answered"]


def test_a_reply_can_be_stopped(tarragon):
    waiting = Turn([said("Part of the reply")], "end_turn", wait=True)
    conversation, client = talk(tarragon, [waiting, Turn([said("Second.")], "end_turn")])
    assert conversation.send("First?")
    for _ in range(600):
        if conversation.turns[1]["parts"]:
            break
        waiting.closed.wait(.05)
    assert not conversation.send("Too early")   # one reply at a time
    conversation.cancel()
    conversation._thread.join(30)
    assert conversation.turns[1]["status"] == "cancelled" and conversation.turns[1]["parts"][0]["text"] == "Part of the reply"
    reply(conversation, "Second?")
    assert len(client.requests[1]["messages"]) == 1   # the stopped turn is not sent again


def test_a_saved_chat_is_continued(tarragon):
    conversation, client = talk(tarragon, [Turn([said("One.")], "end_turn")])
    reply(conversation, "First?")
    record, = tarragon.list(chat.KIND)
    again, client = talk(tarragon, [Turn([said("Two.")], "end_turn")], record=record)
    assert again.id == conversation.id and again.turns == conversation.turns and again.dollars == conversation.dollars
    reply(again, "Second?")
    assert [message["role"] for message in client.requests[0]["messages"]] == ["user", "assistant", "user"]
    assert len(tarragon.list(chat.KIND)) == 1 and len(tarragon.list(chat.KIND)[0]["turns"]) == 4


def test_a_saved_chat_of_other_settings_goes_on_as_text(tarragon, monkeypatch):
    conversation, client = talk(tarragon, [Turn([said("One.")], "end_turn")])
    reply(conversation, "First?")
    record, = tarragon.list(chat.KIND)
    monkeypatch.setattr(ai_services, "current", lambda: {"provider": "openai", "name": "OpenAI", "base_url": "https://api.openai.com/v1"})
    again, client = talk(tarragon, [Turn([said("Two.")], "end_turn", model="gpt-5")], record=record)
    reply(again, "Second?")
    message, = client.requests[0]["messages"]   # another model cannot take the first one's thinking: the words go along
    assert "EARLIER IN THIS CONVERSATION (as text)\nCHEMIST: First?\n\nYOU: One." in texts(message)[1] and texts(message)[1].endswith("Second?")


def test_the_last_request_is_told_to_answer(tarragon, monkeypatch):
    monkeypatch.setattr(chat, "MOST_REQUESTS", 3)
    conversation, client = talk(tarragon, [Turn([ask(str(number), "inventory")], "tool_use") for number in range(3)])
    events = reply(conversation, "Loop?")
    assert len(client.requests) == 3 and client.requests[2]["messages"][-1]["content"][-1] == {"type": "text", "text": chat.LAST_REQUEST}
    assert events[-1]["status"] == "stopped" and "3 requests" in events[-1]["message"]


def test_the_chosen_signals_go_with_the_message(tarragon):
    experiment = next(item for item in tarragon.list("experiment") if item.get("nucleus") in ("1H", None))
    conversation, client = talk(tarragon, [Turn([said("A methoxy group.")], "end_turn")])
    reply(conversation, "", [{"experiment_id": experiment["id"], "signal": {"ppm": 3.79, "ppm2": None}, "name": "¹H 3.79"}])
    question = texts(client.requests[0]["messages"][0])[1]
    assert question.startswith("THE SIGNALS THE CHEMIST CHOSE FOR THIS MESSAGE\nQ1") and question.endswith("What are these signals?")
    assert conversation.turns[0]["signals"] == ["¹H 3.79"] and conversation.title == "Signals"


def test_a_step_says_where_the_model_looked_and_not_its_settings():
    assert chat.step_words("read_trace", {"spectrum": "S1", "low_ppm": 3.62, "high_ppm": 3.74, "residual": False}) == "Read a stretch of a spectrum (S1, 3.62 to 3.74 ppm)"
    windows = [{"low_ppm": 6.4, "high_ppm": 6.48}, {"low_ppm": 5.9, "high_ppm": 5.98}, {"low_ppm": 3.6, "high_ppm": 3.7}]
    assert chat.step_words("integrate", {"spectrum": "S1", "windows": windows, "baseline": "local"}) == "Integrated (S1, 6.4 to 6.48 ppm, 5.9 to 5.98 ppm, ...)"
    assert chat.step_words("mass_spectrum", {"timepoint": "t1", "retention_time_min": 3.42, "polarity": "+", "background": True}) == "Read a mass spectrum (t1, 3.42 min)"
    assert chat.step_words("inventory", None) == "Listed the spectra and runs"
    assert all(tool["name"] in chat.STEP_WORDS for tool in chat.tools(False) if tool is not chat.PROPOSE)   # every data tool has its words


def test_an_unlisted_compound_goes_by_its_name_alone(tarragon):
    text, _packet = chat.experiment_text(tarragon)
    assert chat.NAMING in text and "(new)" not in text   # the pane's other questions ask for "(new)", which a chat would show as written
    conversation, client = talk(tarragon, [Turn([ask("p1", "propose_structures", structures=[{"name": "Benzoic acid (new)", "smiles": "OC(=O)c1ccccc1"}])], "tool_use"),
                                           Turn([said("Shown.")], "end_turn")])
    events = reply(conversation, "Any side product?")
    assert [item["name"] for event in events if event["type"] == "structures" for item in event["items"]] == ["Benzoic acid"]
