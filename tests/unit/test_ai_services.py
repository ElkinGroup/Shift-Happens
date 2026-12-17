"""Other AI services through the OpenAI-compatible route: requests translated, replies read back, a tool loop and a
Quick-analysis question round-trip against a local stand-in server (no real service is called)."""
import json
from types import SimpleNamespace
import sys
from pathlib import Path

import pytest

from reactionnmr import consult, ai_services

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fake_service import Fake, chunks, messages_reply  # noqa: E402


OPENAI = {"provider": "openai", "name": "OpenAI", "base_url": ""}


@pytest.fixture
def chosen(monkeypatch):
    def use(url):
        picked = dict(OPENAI, base_url=url)
        monkeypatch.setattr(ai_services, "current", lambda: picked)
        return picked
    return use


def test_a_request_with_tools_results_and_a_picture_becomes_chat_completions():
    request = {"model": "gpt-5.5", "max_tokens": 900, "output_config": {"effort": "low"}, "thinking": {"type": "adaptive"},
               "system": [{"type": "text", "text": "Method.", "cache_control": {"type": "ephemeral"}}],
               "tools": [{"name": "run_python", "description": "Runs code.", "input_schema": {"type": "object", "properties": {}}}],
               "tool_choice": {"type": "auto"}, "fallbacks": ["x"], "betas": ["y"],
               "messages": [{"role": "user", "content": "Analyze."},
                            {"role": "assistant", "content": [{"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "Running."},
                                                              {"type": "tool_use", "id": "t1", "name": "run_python", "input": {"code": "1"}}]},
                            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
                                {"type": "text", "text": "1"}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QQ=="}}]},
                                {"type": "text", "text": "Go on."}]}]}
    body = ai_services.translate(request, ai_services.PRESETS["openai"])
    assert body["messages"][0] == {"role": "system", "content": "Method."}
    assert body["messages"][2] == {"role": "assistant", "content": "Running.", "tool_calls": [
        {"id": "t1", "type": "function", "function": {"name": "run_python", "arguments": '{"code": "1"}'}}]}
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "t1", "content": "1"}
    assert body["messages"][4]["content"] == [{"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}},
                                              {"type": "text", "text": "Go on."}]
    assert body["tools"][0]["function"]["parameters"] == {"type": "object", "properties": {}} and body["tool_choice"] == "auto"
    assert body["max_completion_tokens"] == 900 and body["reasoning_effort"] == "low"
    assert not {"thinking", "fallbacks", "betas", "system", "output_config"} & set(body)


def test_a_tool_loop_round_trips_through_the_openai_route():
    fake = Fake([chunks("Measuring now.", [("run_python", '{"code": "print(2)"}')], "tool_calls"), chunks("Done: 2.")])
    try:
        client = ai_services.OpenAICompatible("sk-test", fake.url, 30, ai_services.PRESETS["openai"], "OpenAI")
        messages = [{"role": "user", "content": "What is 1+1?"}]
        tools = [{"name": "run_python", "description": "Runs code.", "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}}}]
        with client.beta.messages.stream(model="gpt-5.5", max_tokens=100, tools=tools, messages=messages) as stream:
            said = "".join(stream.text_stream)
            final = stream.get_final_message()
        assert said == "Measuring now." and final.stop_reason == "tool_use"
        call = next(block for block in final.content if block.type == "tool_use")
        assert (call.id, call.name, call.input) == ("call_run_python", "run_python", {"code": "print(2)"})
        assert (final.usage.input_tokens, final.usage.cache_read_input_tokens, final.usage.output_tokens) == (200, 1000, 80)
        messages += [{"role": "assistant", "content": final.content},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": "2"}]}]
        final = client.beta.messages.create(model="gpt-5.5", max_tokens=100, tools=tools, messages=messages)
        assert final.stop_reason == "end_turn" and final.content[0].text == "Done: 2."
        sent = fake.bodies[1]["messages"]
        assert sent[1]["tool_calls"][0]["id"] == "call_run_python" and sent[2] == {"role": "tool", "tool_call_id": "call_run_python", "content": "2"}
        assert fake.headers[0]["Authorization"] == "Bearer sk-test" and fake.bodies[0]["stream"] is True
    finally:
        fake.close()


def test_quick_analysis_asks_the_chosen_model_and_reads_its_reply(chosen):
    fake = Fake([chunks('{"structures": [], "experiments": []}', usage={"prompt_tokens": 3000, "completion_tokens": 400},
                        model="gpt-6.2-sol")])
    try:
        chosen(fake.url)
        asked = consult.Consultation("Which compounds?", "sk-test", time_limit=120, model=consult.QUICK_MODEL)   # a busy laptop took over 30 s
        outcome = asked.result()
        assert outcome["status"] == "answered", outcome["message"]
        # no list of the key's models yet: Opus 5.5's equal of OpenAI's family, at the effort the code asked
        assert outcome["message"].startswith("gpt-6.2-sol (OpenAI) answered")
        assert fake.bodies[0]["model"] == "gpt-6.2-sol" and outcome["input_tokens"] == 3000
        assert fake.bodies[0]["reasoning_effort"] == consult.EFFORT
        assert consult.price(outcome["input_tokens"], outcome["output_tokens"], outcome["model"]) == pytest.approx((3000 * 2 + 400 * 10) / 1e6)
    finally:
        fake.close()


def test_a_refused_key_is_said_in_one_sentence(chosen):
    fake = Fake([(401, "Invalid API key format.")])
    try:
        chosen(fake.url)
        outcome = consult.Consultation("Which compounds?", "sk-bad", time_limit=30).result()
        assert outcome["status"] == "failed"
        assert outcome["message"].startswith("OpenAI did not accept the API key")
    finally:
        fake.close()


def test_the_choice_names_models_notes_claude_and_prices_what_it_knows(monkeypatch):
    monkeypatch.setattr(ai_services, "current", lambda: {"provider": "anthropic", "name": "Anthropic", "base_url": ""})
    monkeypatch.setattr(ai_services, "listed", lambda chosen=None: None)
    assert ai_services.model(consult.MODEL) == consult.MODEL and ai_services.note() == ""
    parley = {"provider": "parley", "name": "MIT Parley", "base_url": "https://parley.api.mit.edu/v1"}
    assert ai_services.model(consult.MODEL, parley) == consult.MODEL and ai_services.note(parley) == ""
    assert isinstance(ai_services.client("sk-parley-v1-x", 10, chosen=parley), ai_services._Native)   # Parley's own Messages endpoint
    assert ai_services.note(parley, "google/gemini-4-neon") == ai_services.MEASURED
    assert isinstance(ai_services.client("k", 10, chosen=parley, model_="google/gemini-4-neon"), ai_services.OpenAICompatible)
    monkeypatch.setattr(ai_services, "listed", lambda chosen=None: ["some-new-model"])
    monkeypatch.setattr(ai_services, "newest", lambda ids: ids[0])
    monkeypatch.setattr(ai_services, "current", lambda: dict(OPENAI, provider="custom", base_url="https://x.example/v1"))
    assert consult.estimate("question " * 100)["words"] == "an unknown amount"


def test_a_key_says_its_service_or_nothing():
    said = {key: ai_services.service_for(key) for key in (
        "sk-ant-api03-x", "sk-parley-v1-x", "sk-or-v1-x", "sk-proj-x", "sk-svcacct-x", "sk-abcT3BlbkFJdef", "AIzaX", "xai-x",
        "sk-0123456789abcdef", "token")}
    assert said == {"sk-ant-api03-x": "anthropic", "sk-parley-v1-x": "parley", "sk-or-v1-x": "openrouter", "sk-proj-x": "openai",
                    "sk-svcacct-x": "openai", "sk-abcT3BlbkFJdef": "openai", "AIzaX": "gemini", "xai-x": "xai",
                    "sk-0123456789abcdef": None, "token": None}   # a bare sk- of another service, a key with no prefix


def test_each_role_takes_the_first_equal_the_key_may_use(monkeypatch):
    """The Full analysis on a frontier model, warned of (never refused) without one; Quick analysis
    and pictures on Opus 5.5 or its equal; the service's names (a maker in front, a date behind) are matched."""
    openai, parley = dict(OPENAI), {"provider": "parley", "name": "MIT Parley", "base_url": "https://parley.api.mit.edu/v1"}
    held = {}
    monkeypatch.setattr(ai_services, "_own", lambda role, what: held.get((role, what), ""))
    listed = ["gpt-6.2-astra-2026-11-17", "gpt-6.2-astra", "gpt-6.2-sol", "text-embedding-4", "gpt-5.5"]
    monkeypatch.setattr(ai_services, "listed", lambda chosen=None: listed)
    assert ai_services.pick("full", "high", openai) == {"model": "gpt-6.2-astra", "effort": "high", "own": False,
                                                        "frontier": True, "tested": True}
    assert ai_services.pick("quick", "low", openai)["model"] == ai_services.pick("picture", "low", openai)["model"] == "gpt-6.2-sol"
    listed = ["anthropic/claude-opus-5-5", "openai/gpt-6.2-sol", "google/gemini-4-neon"]   # no frontier model
    full = ai_services.pick("full", "high", parley)
    assert full["model"] == "anthropic/claude-opus-5-5" and not full["frontier"] and full["tested"]
    held[("full", "model")], held[("full", "effort")] = "openai/gpt-6.2-sol", "medium"   # the chemist's own
    assert ai_services.pick("full", "high", parley)["model"] == "openai/gpt-6.2-sol" and ai_services.pick("full", "high", parley)["effort"] == "medium"
    held[("full", "model")] = "gone-model"   # no longer listed: the app's choice again
    assert ai_services.pick("full", "high", parley)["model"] == "anthropic/claude-opus-5-5"
    assert ai_services.base("models/gemini-4-carbon-preview") == "gemini-4-carbon"
    assert ai_services.base("claude-opus-5-5-20261101") == "claude-opus-5-5"


def test_a_service_the_table_does_not_know_takes_its_newest_chat_model(monkeypatch):
    """The newest-looking model, said as untested. Models that cannot chat are never chosen; sizes in a
    name are not versions; a small kind ranks below the full model of its version."""
    assert ai_services.newest(["text-embedding-4", "whisper-1", "tts-1", "dall-e-3", "omni-moderation-latest"]) is None
    assert ai_services.newest(["grok-4.6", "grok-4.7-mini", "grok-4.7", "grok-imagine-image"]) == "grok-4.7"
    assert ai_services.newest(["llama-3.3-70b-instruct", "llama-4-scout-17b"]) == "llama-4-scout-17b"
    assert ai_services.newest(["mistral-small-latest", "mistral-large-latest"]) == "mistral-large-latest"
    assert ai_services.newest(["gemini-2.5-flash", "gemini-2.5-pro"]) == "gemini-2.5-pro"
    monkeypatch.setattr(ai_services, "_own", lambda role, what: "")
    monkeypatch.setattr(ai_services, "listed", lambda chosen=None: ["grok-4.6", "grok-4.7"])
    xai = {"provider": "xai", "name": "xAI", "base_url": "https://api.x.ai/v1"}
    assert ai_services.pick("full", "high", xai) == {"model": "grok-4.7", "effort": "high", "own": False,
                                                     "frontier": False, "tested": False}


@pytest.fixture
def example_store(tmp_path):
    from reactionnmr.example import unpack_example
    from reactionnmr.store import Store
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        yield store


def test_ask_claude_runs_on_another_service(chosen, example_store):
    """Ask Claude (a question about chosen signals) on an OpenAI-compatible service."""
    from reactionnmr.analysis import AnalysisController
    fake = Fake([chunks('{"signals": [], "answer": "A methyl ester.", "structures": []}')])
    try:
        chosen(fake.url)
        outcome = consult.ask_signals(AnalysisController(example_store), [], "What is the singlet at 3.7?", "sk-test", time_limit=30).result()
        assert outcome["status"] == "answered", outcome["message"]
        assert fake.paths == ["/v1/chat/completions"] and "3.7" in json.dumps(fake.bodies[0]["messages"])
    finally:
        fake.close()


def test_a_feature_the_service_refuses_is_dropped_and_the_request_goes_once_more(chosen):
    """Any service's key runs every mode. A 400 to a request with effort or a reply schema: the same
    request without them, and every later one too; the start is never blocked."""
    fake = Fake([(400, "Unknown parameter: reasoning_effort."), chunks('{"structures": []}'), chunks('{"structures": []}')])
    try:
        chosen(fake.url)
        client = ai_services.client("sk-test", 30)
        for _ in range(2):
            final = client.messages.create(model="gpt-5.5", max_tokens=100, output_config={"effort": "low"},
                                           messages=[{"role": "user", "content": "Which?"}])
            assert final.content[0].text == '{"structures": []}'
        assert "reasoning_effort" in fake.bodies[0] and len(fake.bodies) == 3
        # only the field the service named is left out, from then on; usage at the stream's end is still asked for
        assert all("reasoning_effort" not in body and "stream_options" in body for body in fake.bodies[1:])
    finally:
        fake.close()


def test_parleys_messages_endpoint_drops_thinking_and_caching_once_refused():
    """A Claude model on Parley goes to its native /v1/messages, without Anthropic's server-side fallbacks; a refusal
    takes thinking, effort and the cache mark out of that request and every later one."""
    fake = Fake([(400, "thinking.display: Extra inputs are not permitted"), messages_reply("Ethyl acetate."), messages_reply("Again.")])
    try:
        parley = {"provider": "parley", "name": "MIT Parley", "model": "claude-opus-5-5", "base_url": fake.url}
        client = ai_services.client("sk-parley-v1-test", 30, chosen=parley)
        request = {"model": "claude-opus-5-5", "max_tokens": 100, "thinking": {"type": "adaptive", "display": "summarized"},
                   "output_config": {"effort": "high"}, "cache_control": {"type": "ephemeral"}, "fallbacks": [{"model": "x"}],
                   "betas": ["y"], "messages": [{"role": "user", "content": "Which?"}]}
        with client.beta.messages.stream(**request) as stream:
            said = "".join(stream.text_stream)
        assert said == "Ethyl acetate." and fake.paths == ["/v1/messages"] * 2
        assert {"thinking", "cache_control"} <= set(fake.bodies[0]) and not {"fallbacks", "betas"} & set(fake.bodies[0])
        assert not {"thinking", "output_config", "cache_control"} & set(fake.bodies[1])
        with client.messages.stream(**request) as stream:
            assert stream.get_final_message().content[-1].text == "Again." and "thinking" not in fake.bodies[2]
        assert "sk-parley-v1-test" in json.dumps(fake.headers[0])   # the key goes in a header, as Parley takes it
    finally:
        fake.close()


PARLEY = {"provider": "parley", "name": "MIT Parley", "model": "claude-opus-5-5"}


def test_quick_analysis_and_ask_claude_read_parleys_stream_with_its_stray_signature(monkeypatch, example_store):
    """Parley strips Opus 5.5's thinking but sends its signature_delta at index -1, which the
    anthropic SDK read as content[-1] of an empty list; the IndexError was then said as "No API key is stored"."""
    from reactionnmr.analysis import AnalysisController
    fake = Fake([messages_reply('{"structures": [], "experiments": []}', parley=True),
                 messages_reply('{"signals": [], "answer": "A methyl ester.", "structures": []}', parley=True)])
    try:
        monkeypatch.setattr(ai_services, "current", lambda: dict(PARLEY, base_url=fake.url))
        quick = consult.Consultation(consult.quick_prepare(AnalysisController(example_store))["text"], "sk-parley-v1-test", time_limit=30,
                                     model=consult.QUICK_MODEL, effort="low").result()
        assert quick["status"] == "answered", quick["message"]
        asked = consult.ask_signals(AnalysisController(example_store), [], "What is the singlet at 3.7?", "sk-parley-v1-test",
                                    time_limit=30).result()
        assert asked["status"] == "answered" and asked["answer"] == "A methyl ester.", asked["message"]
        assert fake.paths == ["/v1/messages"] * 2 and fake.bodies[0]["output_config"]["effort"] == "low"   # effort kept
    finally:
        fake.close()


def test_a_reply_the_app_cannot_read_is_said_as_that_never_as_a_missing_key():
    class Broken:
        def __enter__(self):
            raise IndexError("list index out of range")

        def __exit__(self, *exc):
            return False

    client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **request: Broken()))
    outcome = consult.Consultation("Which compounds?", "sk-parley-v1-test", time_limit=30, client=client).result()
    assert outcome["status"] == "failed" and "No API key" not in outcome["message"]
    assert outcome["message"].startswith("Anthropic sent a reply the app could not read (IndexError: list index out of range).")
    assert consult.Consultation("Which compounds?", None, time_limit=30).result()["message"].startswith("No API key is stored")
