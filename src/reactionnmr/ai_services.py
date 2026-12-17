"""Which AI service the Claude modes (Quick analysis, the Analysis, Ask Claude, pictures) send their requests to.

Anthropic's own API stays the default. Any service that speaks OpenAI's chat-completions format (MIT Parley, OpenAI,
Google Gemini, OpenRouter, or one at a typed address) is reached through ``OpenAICompatible``, a client with the
surface of the anthropic SDK that the app uses (``messages.stream`` / ``messages.create``, also under ``beta``): each
request is translated to chat completions and each reply back to Anthropic-shaped blocks, so the app's conversations
and its agent loop stay one code path. Claude models through Parley use Parley's native Messages endpoint instead (as
Claude Code does), which keeps prompt caching and thinking. The requests go through httpx, which the anthropic
package already brings.

Any key works and runs every mode, though the modes are tuned for Claude Fable. So the key
names its service where its start says which (``service_for``), and a request a service refuses (HTTP 400) is sent
once more without the features another service may lack (thinking, effort, prompt caching, a reply schema); from then
on that client leaves them out. Nothing of this stops a run from starting.

The key alone says the service, and the app picks each part's model from what the key may use: the Full analysis
a frontier model (with a warning, and the run allowed, where the key has none), the pictures and Quick analysis
Opus 5.5 or its equal, the reasoning efforts their equals, and the chemist may change any of it. So each part of
the app is a role (``ROLES``) with the
Claude model its results were measured on; ``EQUALS`` names each measured model's equals at other services, best
first; the key's service lists the models the key may use (``verify_key`` keeps the list), and ``pick`` takes the
first equal on that list, or the chemist's own choice. Efforts keep the names the app asks for (low, medium, high),
which each service takes as its own setting (``translate``).
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

from . import APP_NAME

ANTHROPIC_URL = "https://api.anthropic.com"

# name: shown as, its short name (on the route's button), base URL, the model asked while the key's list of models is
# not known ("": the measured Claude model itself, which Anthropic and Parley take by that name), the key's start,
# which field caps the reply
PRESETS = {
    "anthropic": {"name": "Anthropic", "short": "Anthropic", "base_url": "", "model": "", "key_start": "sk-ant-"},
    "openai": {"name": "OpenAI", "short": "OpenAI", "base_url": "https://api.openai.com/v1", "model": "gpt-6.2-astra", "key_start": "sk-",
               "max_field": "max_completion_tokens"},
    "gemini": {"name": "Google Gemini", "short": "Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "model": "gemini-4-carbon", "key_start": "AIza"},
    "openrouter": {"name": "OpenRouter", "short": "OpenRouter", "base_url": "https://openrouter.ai/api/v1",
                   "model": "anthropic/claude-fable-5-2", "key_start": "sk-or-"},
    "parley": {"name": "MIT Parley", "short": "Parley", "base_url": "https://parley.api.mit.edu/v1", "model": "",
               "key_start": "sk-parley-v1-"},
    "xai": {"name": "xAI", "short": "xAI", "base_url": "https://api.x.ai/v1", "model": "grok-4.7", "key_start": "xai-"},
    "custom": {"name": "Another OpenAI-compatible service", "short": "other", "base_url": "", "model": "", "key_start": ""},
}
# Each part of the app that asks a model: what Settings calls it, and the Claude model its results were measured on.
ROLES = {"full": ("Full analysis", "claude-fable-5-2"), "quick": ("Quick analysis", "claude-opus-5-5"),
         "picture": ("Reading pictures", "claude-opus-5-5"), "ask": ("Questions and explanations", "claude-fable-5-2"),
         "chat": ("Chat", "claude-opus-5-5")}   # the chat runs on Opus 5.5 at high effort, or an equivalent
# Each measured model and the models of other services taken as its equal, best first; the first list is the frontier.
# Proposed from public rankings and each maker's own tiers;
# measured on Claude only.
EQUALS = {"claude-fable-5-2": ("claude-fable-5-2", "gpt-6.2-astra", "gemini-4-carbon"),
          "claude-opus-5-5": ("claude-opus-5-5", "gpt-6.2-sol", "gemini-4-neon")}
FRONTIER = frozenset(EQUALS["claude-fable-5-2"])
EFFORTS = ("low", "medium", "high")   # the names the app asks with; each service takes them as its own setting
# Said in Settings and before a Full analysis whose model is not a frontier one; the run is never refused for it
NO_FRONTIER = ("This key has no frontier model, so the Full analysis runs on {model}. Its results were measured on "
               "Claude Fable 5.2, and this model may find less. You can still run it.")
UNKNOWN_KEY = "This key does not say which service it is for. Choose the service, then Save again."
PREFIX = "consultation/"
MEASURED = "Results were measured with Anthropic's models"   # said beside any model that is not Claude
LLM = "the LLM"   # the model asked, as the window names it (users can use many API keys)


def _settings():
    from PySide6.QtCore import QSettings
    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, APP_NAME, APP_NAME)


def current() -> dict:
    """``{"provider", "name", "base_url"}`` as chosen on this computer; Anthropic until another is chosen."""
    try:
        settings = _settings()
        provider = str(settings.value(PREFIX + "provider", "anthropic") or "anthropic")
        base = str(settings.value(PREFIX + "base_url", "") or "")
    except Exception:   # no Qt: a script or a test outside the app
        provider, base = "anthropic", ""
    preset = PRESETS.get(provider, PRESETS["anthropic"])
    provider = provider if provider in PRESETS else "anthropic"
    return {"provider": provider, "name": preset["name"],
            "base_url": (base.strip() if provider == "custom" else preset["base_url"]).rstrip("/")}


def choose(provider: str, base_url: str = "") -> None:
    """Record the service and (``custom``) its address; a new address forgets the models listed at the old one."""
    if provider not in PRESETS:
        raise ValueError(f"A provider is one of: {', '.join(PRESETS)}.")
    settings = _settings()
    if provider == "custom" and base_url.strip() != str(settings.value(PREFIX + "base_url", "") or ""):
        settings.remove(PREFIX + "listed/custom")
    settings.setValue(PREFIX + "provider", provider)
    settings.setValue(PREFIX + "base_url", base_url.strip())


def clean_key(raw: str) -> str:
    """Strip whitespace, surrounding quotes, accidental 'Bearer ' or 'ENV_KEY=' prefixes from a pasted API key."""
    text = (raw or "").strip()
    text = re.sub(r"^[A-Za-z0-9_]*KEY\s*=\s*", "", text)
    text = text.strip(" \t\r\n\"'\u201c\u201d\u2018\u2019")
    if text.lower().startswith("bearer "):
        text = text[7:].strip()
    return text.strip(" \t\r\n\"'\u201c\u201d\u2018\u2019")


def mask_key(key: str) -> str:
    """A safe display fingerprint of a stored API key (e.g. sk-ant-…9xQ2)."""
    key = (key or "").strip()
    if len(key) >= 14:
        return f"{key[:7]}…{key[-4:]}"
    if len(key) >= 4:
        return f"••••{key[-2:]}"
    return "••••"


def service_for(key: str) -> str | None:
    """The service a key belongs to, as its start says, most particular first; None when the key does not say (a
    bare sk- key of another service, or a key with no prefix), and the chemist then chooses the service."""
    for name, starts in (("anthropic", ("sk-ant-",)), ("parley", ("sk-parley-",)), ("openrouter", ("sk-or-",)),
                         ("openai", ("sk-proj-", "sk-svcacct-")), ("gemini", ("AIza",)), ("xai", ("xai-",))):
        if key.startswith(starts):
            return name
    # OpenAI's older keys are a bare sk- with "OpenAI" in base64 inside; other services' bare sk- keys lack it
    return "openai" if key.startswith("sk-") and "T3BlbkFJ" in key else None


def verify_key(key: str, chosen: dict | None = None, timeout: float = 8.0) -> tuple[bool, str]:
    """Verify an API key with a $0.00 / 0-token GET /models request, and keep the models it lists (``listed``), from
    which ``pick`` chooses. Returns ``(ok, one_sentence)``."""
    chosen = chosen or current()
    key = clean_key(key)
    if not key:
        return False, "Paste an API key first."
    provider = chosen["provider"]
    if provider == "anthropic":
        url = f"{ANTHROPIC_URL.rstrip('/')}/v1/models?limit=1000"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    else:
        base = (chosen.get("base_url") or "").rstrip("/")
        if not base:
            return False, "Type the service's address above (https://…/v1) first."
        url = f"{base}/models"
        headers = {"Authorization": f"Bearer {key}"}
    import httpx2 as httpx
    local = any(h in url for h in ("127.0.0.1", "localhost"))
    try:
        with httpx.Client(timeout=timeout, trust_env=not local) as http:
            response = http.get(url, headers=headers)
    except httpx.TimeoutException:
        return False, f"{chosen['name']} did not answer in time."
    except httpx.TransportError:
        return False, f"{chosen['name']} could not be reached; check the internet connection."
    if 200 <= response.status_code < 300:
        try:
            ids = [str(item["id"]) for item in response.json()["data"]]
        except (ValueError, KeyError, TypeError):
            ids = None
        if ids:
            try:
                _settings().setValue(PREFIX + "listed/" + provider, json.dumps(sorted(set(ids))))
            except Exception:   # no Qt: a script outside the app
                pass
        return True, f"Verified with {chosen['name']}." + (f" It may use {len(ids)} models." if ids else "")
    if provider == "custom" and response.status_code == 404:
        return True, "Key saved (this custom server does not list /models; it will be checked on first run)."
    return False, failure(ProviderError(chosen["name"], response.status_code, response.text[:300]), name(chosen))


def key_name(provider: str | None = None) -> str:
    """The name its key is kept under in the credential store; Anthropic's is the one the app always used."""
    return provider or current()["provider"]


def is_claude(model: str) -> bool:
    return model.split("/")[-1].startswith("claude")


def base(model: str) -> str:
    """A listed model's own name: without its maker in front ("anthropic/", "models/") or a date or channel behind."""
    return re.sub(r"-(\d{8}|\d{4}-\d{2}-\d{2}|latest|preview)$", "", (model or "").split("/")[-1])


def listed(chosen: dict | None = None) -> list[str] | None:
    """The models the service's key may use, as its last ``verify_key`` listed them; None when not known."""
    chosen = chosen or current()
    try:
        return json.loads(str(_settings().value(PREFIX + "listed/" + chosen["provider"], "") or "null"))
    except Exception:   # no Qt, or a list written by hand
        return None


def _own(role: str, what: str) -> str:
    try:
        return str(_settings().value(f"{PREFIX}role/{role}/{what}", "") or "")
    except Exception:
        return ""


def set_own(role: str, model: str = "", effort: str = "") -> None:
    """The chemist's own model and effort for a role; "" for the app's recommendation."""
    settings = _settings()
    settings.setValue(f"{PREFIX}role/{role}/model", model)
    settings.setValue(f"{PREFIX}role/{role}/effort", effort)


NOT_CHAT = re.compile(r"embed|whisper|tts|audio|speech|transcri|image|dall-e|imagen|moderation|realtime|rerank|sora|veo|babbage|davinci")
SMALL = re.compile(r"\b(mini|nano|lite|flash|small|tiny)\b")   # "gemini" holds no "mini": no word boundary inside it


def newest(ids: list[str]) -> str | None:
    """Of a service's models none of which the app knows, the one that looks newest and most capable: the default of
    every role there, said as untested. None when no listed model can answer a chat. Newest is the highest version
    in the name, sizes ("70b") left out; at one version a small kind ("mini", "flash") ranks below the full model."""
    def rank(item: str) -> tuple:
        name = base(item).lower()
        version = tuple(int(number) for number in re.findall(r"\d+", re.sub(r"\d+(\.\d+)?[bkm]\b", "", name)))
        return version, not SMALL.search(name), item
    return max((item for item in ids if not NOT_CHAT.search(item.lower())), key=rank, default=None)


def recommended(role: str, ids: list[str] | None, chosen: dict) -> str:
    """The role's model on this key: the first of the measured model's equals the key may use, then the other
    measured model's equals (a Full analysis without a frontier model takes the Opus 5.5 class, and says so), then
    ``newest``. While the key's list is not known, the model the service is known to take."""
    measured = ROLES[role][1]
    if ids is None:   # the equal of this service's own family ("gpt-", "gemini-"), else the service's one model
        if chosen["provider"] == "openrouter":
            return "anthropic/" + measured
        family = PRESETS[chosen["provider"]]["model"].split("-")[0] + "-"
        return next((name for name in EQUALS[measured] if name.startswith(family)), PRESETS[chosen["provider"]]["model"] or measured)
    for wanted in EQUALS[measured] + tuple(name for names in EQUALS.values() for name in names if name not in EQUALS[measured]):
        found = [item for item in ids if base(item) == wanted]
        if found:   # the plain name where the service lists one, else its latest dated release
            return next((item for item in found if item.split("/")[-1] == wanted), max(found))
    return newest(ids) or measured


def pick(role: str, effort: str, chosen: dict | None = None) -> dict:
    """What a role asks on this computer: ``{"model", "effort", "own", "frontier", "tested"}``. ``effort`` is what
    the code asks; the chemist's own model (while the key still lists it) and effort win over the recommendation.
    ``tested``: a model of ``EQUALS`` (measured, or proposed as an equal); ``frontier``: one of ``FRONTIER``."""
    chosen = chosen or current()
    ids, own = listed(chosen), _own(role, "model")
    model = own if own and (ids is None or own in ids) else recommended(role, ids, chosen)
    return {"model": model, "effort": _own(role, "effort") or effort, "own": model == own, "frontier": base(model) in FRONTIER,
            "tested": any(base(model) in names for names in EQUALS.values())}


def model(default: str, chosen: dict | None = None, role: str | None = None) -> str:
    """The model a request asks for in place of ``default`` (the Claude model its role was measured on)."""
    return pick(role or ("quick" if default == ROLES["quick"][1] else "ask"), "", chosen)["model"]


def name(chosen: dict | None = None, model_: str | None = None) -> str:
    """The model as the window names it: "the LLM" at Anthropic, else the model asked and its service, "gpt-6.2-sol
    (OpenAI)"; without ``model_``, the Full analysis's."""
    chosen = chosen or current()
    return LLM if chosen["provider"] == "anthropic" else f"{model_ or pick('full', '', chosen)['model']} ({chosen['name']})"


def first(said: str) -> str:
    """``name`` at the start of a sentence: "The LLM", a model's own id as it is ("gpt-5.5 (OpenAI)")."""
    return said[:1].upper() + said[1:] if said.startswith("the ") else said


def note(chosen: dict | None = None, model_: str | None = None) -> str:
    """``MEASURED`` for any model that is not Claude, else ""; without ``model_``, of the Full analysis's."""
    chosen = chosen or current()
    return "" if is_claude(model_ or pick("full", "", chosen)["model"]) else MEASURED


def client(key: str, timeout: float, max_retries: int = 0, chosen: dict | None = None, model_: str = ""):
    """A client for the chosen service with the anthropic SDK's surface; ``model_``: the model it will ask (a Claude
    model at Parley goes to Parley's own Messages endpoint)."""
    chosen = chosen or current()
    import anthropic
    if chosen["provider"] == "anthropic":
        return anthropic.Anthropic(api_key=key, max_retries=max_retries, timeout=timeout)
    if chosen["provider"] == "parley" and is_claude(model_ or pick("full", "", chosen)["model"]):
        # Parley's /v1/messages; the API's server-side fallbacks (a beta of Anthropic's own) are not asked for there
        import httpx2 as httpx
        return _Native(anthropic.Anthropic(api_key=key, base_url=chosen["base_url"].removesuffix("/v1"), max_retries=max_retries,
                                           timeout=timeout, http_client=httpx.Client(transport=_Filtered(), timeout=timeout)))
    if not chosen["base_url"]:
        raise Missing("no address")
    return OpenAICompatible(key, chosen["base_url"], timeout, PRESETS[chosen["provider"]], chosen["name"])


class Missing(Exception):
    """What the app itself lacks to send a request: "no key" (none stored) or "no address" (a service at a typed address
    without one). The only failure said as a missing setting; any other is the service's or the app's."""


def _kept(event: bytes) -> bool:
    """Whether one server-sent event of Parley's stream is passed on: not one with a negative ``index``. Parley strips
    Opus 5.5's thinking block but still sends its signature_delta, at index -1 before any block started, which the
    anthropic SDK reads as ``content[-1]`` of an empty list (IndexError)."""
    for line in event.splitlines():
        if line.startswith(b"data:"):
            try:
                index = json.loads(line[5:]).get("index")
            except (ValueError, AttributeError):
                return True
            return not (isinstance(index, int) and index < 0)
    return True


class _FilteredStream:
    """A reply's bytes with ``_kept``'s events only, event by event across the chunks they arrive in."""

    def __init__(self, inner):
        self._inner = inner

    def __iter__(self):
        held = b""
        for chunk in self._inner:
            held += chunk.replace(b"\r\n", b"\n")
            *events, held = held.split(b"\n\n")
            for event in events:
                if _kept(event):
                    yield event + b"\n\n"
        if held and _kept(held):
            yield held

    def close(self):
        self._inner.close()


def _Filtered():
    """An httpx transport whose streamed replies (text/event-stream) pass through ``_FilteredStream``."""
    import httpx2 as httpx

    class Filtered(httpx.HTTPTransport):
        def handle_request(self, request):
            response = super().handle_request(request)
            if not response.headers.get("content-type", "").startswith("text/event-stream"):
                return response
            inner = response.stream
            stream = _FilteredStream(inner)

            class Bytes(httpx.SyncByteStream):
                def __iter__(self):
                    return iter(stream)

                def close(self):
                    inner.close()
            return httpx.Response(response.status_code, headers=response.headers, stream=Bytes(),
                                  extensions=response.extensions, request=request)
    return Filtered()


OPTIONAL = ("thinking", "output_config", "cache_control", "context_management")   # what a Messages request can do without


class _Native:
    """An anthropic client for another service's Messages endpoint: the server-side fallbacks (Anthropic's own beta)
    are never asked for, and once the service refuses a request (HTTP 400) it is sent again without ``OPTIONAL``, as
    is every later request of this client."""

    def __init__(self, inner):
        self._inner, self._dropped = inner, {"fallbacks", "betas"}
        self.messages = self
        self.beta = SimpleNamespace(messages=self)

    def _sent(self, request):
        out = {k: v for k, v in request.items() if k not in self._dropped}
        if "cache_control" in self._dropped:
            def _strip(blocks):
                if not isinstance(blocks, list):
                    return blocks
                return [{k: v for k, v in b.items() if k != "cache_control"} if isinstance(b, dict) else b for b in blocks]
            if isinstance(out.get("system"), list):
                out["system"] = _strip(out["system"])
            if isinstance(out.get("messages"), list):
                out["messages"] = [dict(m, content=_strip(m.get("content"))) if isinstance(m, dict) and isinstance(m.get("content"), list) else m
                                   for m in out["messages"]]
        return out

    def _again(self, error) -> bool:
        import anthropic
        if not isinstance(error, anthropic.BadRequestError) or set(OPTIONAL) <= self._dropped:
            return False
        self._dropped |= set(OPTIONAL)
        return True

    def stream(self, **request):
        return _Retried(self, request)

    def create(self, **request):
        try:
            return self._inner.messages.create(**self._sent(request))
        except Exception as error:
            if not self._again(error):
                raise
        return self._inner.messages.create(**self._sent(request))


class _Retried:
    """``_Native.stream``: the anthropic stream, opened once more without the optional features after a refusal."""

    def __init__(self, owner, request):
        self._owner, self._request, self._manager = owner, request, None

    def __enter__(self):
        try:
            self._manager = self._owner._inner.messages.stream(**self._owner._sent(self._request))
            return self._manager.__enter__()
        except Exception as error:
            if not self._owner._again(error):
                raise
        self._manager = self._owner._inner.messages.stream(**self._owner._sent(self._request))
        return self._manager.__enter__()

    def __exit__(self, *exc):
        return self._manager.__exit__(*exc)


class ProviderError(Exception):
    """A request the service refused or did not answer: ``status`` (HTTP status, or None when it was not reached)."""

    def __init__(self, service: str, status: int | None, message: str, timed_out: bool = False):
        super().__init__(message)
        self.service, self.status, self.message, self.timed_out = service, status, message, timed_out


def failure(error: ProviderError, name_: str) -> str:
    """One sentence for a failed request, as consult._failure says it for Anthropic's."""
    who, said = error.service, error.message.lower()
    if error.timed_out:
        return f"{who} did not answer in time."
    if error.status is None:
        return f"{who} could not be reached; check the internet connection."
    if error.status == 401:
        return f"{who} did not accept the API key (it may be mistyped, disabled or expired)."
    if error.status == 402 or "credit" in said or "quota" in said or "balance" in said:
        if who == "Anthropic":
            return ("The Anthropic account of this key has no prepaid API credit left "
                    "(add credits at platform.claude.com/settings/billing; chat plans are billed separately).")
        return f"The {who} account of this key has no credit left."
    if error.status == 403:
        return f"This API key may not use {name_}."
    if error.status == 404:
        return f"{first(name_)} is not available to this API key."
    if error.status == 429:
        return f"{who}'s rate limit for this key was reached."
    busy = error.status >= 500
    return f"{who}'s service {'is busy or unavailable' if busy else 'rejected the request'} (HTTP {error.status})."


def _get(block, field, default=None):
    return block.get(field, default) if isinstance(block, dict) else getattr(block, field, default)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n\n".join(_get(block, "text", "") for block in content if _get(block, "type") == "text")


def _image(block) -> dict:
    source = _get(block, "source")
    return {"type": "image_url", "image_url": {"url": f"data:{_get(source, 'media_type')};base64,{_get(source, 'data')}"}}


def translate(request: dict, preset: dict) -> dict:
    """An Anthropic Messages request as an OpenAI chat-completions body: system text first, assistant tool_use blocks
    as tool_calls, user tool_result blocks as "tool" messages (a picture in a result follows as a user message, which
    a tool message cannot hold), tools as functions; thinking, cache marks and Anthropic-only fields are left out."""
    messages = []
    if request.get("system"):
        messages.append({"role": "system", "content": _text(request["system"])})
    for message in request["messages"]:
        content = message["content"]
        if isinstance(content, str):
            messages.append({"role": message["role"], "content": content})
            continue
        if message["role"] == "assistant":
            calls = [{"id": _get(block, "id"), "type": "function",
                      "function": {"name": _get(block, "name"), "arguments": json.dumps(_get(block, "input") or {})}}
                     for block in content if _get(block, "type") == "tool_use"]
            said = _text(content)
            messages.append({"role": "assistant", "content": said or None, **({"tool_calls": calls} if calls else {})})
            continue
        parts = []
        for block in content:
            kind = _get(block, "type")
            if kind == "tool_result":
                inner = _get(block, "content")
                messages.append({"role": "tool", "tool_call_id": _get(block, "tool_use_id"),
                                 "content": (_text(inner) or "") if not isinstance(inner, str) else inner})
                if not isinstance(inner, str):
                    parts += [_image(item) for item in inner if _get(item, "type") == "image"]
            elif kind == "text":
                parts.append({"type": "text", "text": _get(block, "text")})
            elif kind == "image":
                parts.append(_image(block))
        if parts:
            messages.append({"role": "user", "content": parts})
    body = {"model": request["model"], "messages": messages, preset.get("max_field", "max_tokens"): request.get("max_tokens")}
    if request.get("tools"):   # never a forced choice: Opus and Sonnet 5.5 refuse one (Parley's tool-calling page)
        body["tools"] = [{"type": "function", "function": {"name": tool["name"], "description": tool.get("description", ""),
                                                           "parameters": tool["input_schema"]}} for tool in request["tools"]]
        body["tool_choice"] = "auto"
    config = request.get("output_config") or {}
    if config.get("effort") in EFFORTS:   # OpenAI's and Gemini's (as its thinking level) and OpenRouter's name for it
        body["reasoning_effort"] = config["effort"]
    if (config.get("format") or {}).get("type") == "json_schema":
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": config["format"]["schema"]}}
    return body


STOPS = {"stop": "end_turn", "tool_calls": "tool_use", "function_call": "tool_use", "length": "max_tokens",
         "content_filter": "refusal"}


class _Block(SimpleNamespace):
    """A reply's block with the attributes the app reads of an anthropic one; ``vars`` gives it as the request sends it."""


def message(text: str, calls: list, finish, usage: dict | None, model_: str):
    """The pieces of a chat-completions reply as an Anthropic-shaped message. ``input_tokens`` leaves out what was
    read from the cache, as Anthropic counts them, so the app's prices apply unchanged."""
    content = ([_Block(type="text", text=text)] if text else []) + [
        _Block(type="tool_use", id=call["id"], name=call["name"], input=json.loads(call["arguments"] or "{}")) for call in calls]
    usage = usage or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    prompt = usage.get("prompt_tokens")
    counted = SimpleNamespace(input_tokens=None if prompt is None else prompt - cached, output_tokens=usage.get("completion_tokens"),
                              cache_creation_input_tokens=0, cache_read_input_tokens=cached)
    return SimpleNamespace(content=content, stop_reason=STOPS.get(finish, "end_turn") if finish else None, usage=counted, model=model_)


class _Stream:
    """One streamed chat completion with the anthropic stream's surface: ``text_stream``, ``get_final_message``,
    ``request_id``, ``close`` (which ends the request from another thread, as a cancel does)."""

    def __init__(self, owner, request):
        self._owner, self._body = owner, dict(translate(request, owner.preset), stream=True,
                                              stream_options={"include_usage": True})
        for field in owner.dropped:
            self._body.pop(field, None)
        self._response = self._context = None
        self._text, self._calls, self._finish, self._usage, self._model = [], {}, None, None, request["model"]
        self.request_id, self._read = None, False

    def __enter__(self):
        while True:
            try:
                return self._open()
            except ProviderError as error:   # refused: again without what the service named, else all it may not know
                left = [field for field in OPTIONAL_FIELDS if field in self._body]
                if error.status != 400 or not left:
                    raise
                named = [field for field in left if field in error.message] or left
                self._owner.dropped |= set(named)
                for field in named:
                    self._body.pop(field)

    def _open(self):
        import httpx2 as httpx
        local = any(h in self._owner.url for h in ("127.0.0.1", "localhost"))
        self._http = httpx.Client(timeout=self._owner.timeout, trust_env=not local)
        try:
            self._context = self._http.stream("POST", self._owner.url, json=self._body, headers=self._owner.headers)
            self._response = self._context.__enter__()
        except httpx.TimeoutException:
            raise ProviderError(self._owner.service, None, "timed out", timed_out=True) from None
        except httpx.TransportError as error:
            raise ProviderError(self._owner.service, None, str(error)) from None
        if self._response.status_code >= 400:
            said = self._response.read().decode("utf-8", "replace")
            self.close()
            raise ProviderError(self._owner.service, self._response.status_code, _said(said))
        self.request_id = self._response.headers.get("x-request-id")
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    @property
    def text_stream(self):
        import httpx2 as httpx
        if self._read:
            return
        self._read = True
        try:
            for line in self._response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                self._model = chunk.get("model") or self._model
                self._usage = chunk.get("usage") or self._usage
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    for call in delta.get("tool_calls") or []:
                        held = self._calls.setdefault(call.get("index", len(self._calls)), {"id": "", "name": "", "arguments": ""})
                        held["id"] = call.get("id") or held["id"]
                        function = call.get("function") or {}
                        held["name"] += function.get("name") or ""
                        held["arguments"] += function.get("arguments") or ""
                    self._finish = choice.get("finish_reason") or self._finish
                    if delta.get("content"):
                        self._text.append(delta["content"])
                        yield delta["content"]
        except httpx.TimeoutException:
            raise ProviderError(self._owner.service, None, "timed out", timed_out=True) from None
        except httpx.TransportError as error:
            raise ProviderError(self._owner.service, None, str(error)) from None

    def get_final_message(self):
        for _ in self.text_stream:   # whatever was not read yet
            pass
        calls = [dict(call, id=call["id"] or f"call_{index}") for index, call in sorted(self._calls.items())]
        return message("".join(self._text), calls, self._finish, self._usage, self._model)

    def close(self):
        for closing in (self._context, getattr(self, "_http", None)):
            try:
                if closing is self._context and closing is not None:
                    closing.__exit__(None, None, None)
                elif closing is not None:
                    closing.close()
            except Exception:
                pass
        self._context = None


def _said(body: str) -> str:
    try:
        return str(json.loads(body)["error"]["message"])[:300]
    except Exception:
        return body[:300]


# what a chat-completions request can do without: effort, a reply schema, the usage at the stream's end
OPTIONAL_FIELDS = ("reasoning_effort", "response_format", "stream_options")


class OpenAICompatible:
    """A chat-completions service behind the anthropic SDK's surface (see the module's text). ``dropped``: the
    optional fields this service refused once, left out of every later request."""

    def __init__(self, key: str, base_url: str, timeout: float, preset: dict, service: str):
        self.url, self.timeout, self.preset, self.service = base_url.rstrip("/") + "/chat/completions", timeout, preset, service
        self.dropped = set()
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.messages = self
        self.beta = SimpleNamespace(messages=self)

    def stream(self, **request):
        return _Stream(self, request)

    def create(self, **request):
        with _Stream(self, request) as stream:
            return stream.get_final_message()
