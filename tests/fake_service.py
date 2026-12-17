"""Stand-in AI services on localhost for tests of the provider routes: no request leaves this computer.

``Fake`` answers OpenAI chat completions (``replies`` of ``chunks``) or, with ``anthropic=True``, Anthropic Messages
(``replies`` of ``messages_reply``), as MIT Parley's native /v1/messages does for Claude models. Each POST takes the
next reply, or ``then(body)`` once they run out; bodies, paths and headers are kept."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Fake:
    def __init__(self, replies, then=None):
        self.replies, self.then, self.bodies, self.paths, self.headers = list(replies), then, [], [], []
        self._lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fake._lock:
                    fake.bodies.append(body)
                    fake.paths.append(self.path)
                    fake.headers.append(dict(self.headers))
                    status, events = fake.replies.pop(0) if fake.replies else fake.then(body)
                self.send_response(status)
                if status >= 400:
                    data = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": events}}).encode()
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in events:
                    name = f"event: {event['type']}\n" if "type" in event else ""   # Anthropic's events are named
                    self.wfile.write(f"{name}data: {json.dumps(event)}\n\n".encode())
                if not any("type" in event for event in events):
                    self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self):
        self.server.shutdown()


def chunks(text="", calls=(), finish="stop", usage=None, model="gpt-5.5"):
    """A streamed chat completion: ``text``, then tool ``calls`` ((name, JSON arguments), each in two pieces)."""
    events = [{"model": model, "choices": [{"index": 0, "delta": {"content": piece}}]} for piece in ([text[:5], text[5:]] if text else [])]
    for index, (name, arguments) in enumerate(calls):
        events.append({"model": model, "choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": index, "id": f"call_{name}", "function": {"name": name, "arguments": arguments[:4]}}]}}]})
        events.append({"model": model, "choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": index, "function": {"arguments": arguments[4:]}}]}}]})
    events.append({"model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    events.append({"model": model, "choices": [], "usage": usage or {"prompt_tokens": 1200, "completion_tokens": 80,
                                                                       "prompt_tokens_details": {"cached_tokens": 1000}}})
    return 200, events


def messages_reply(text="", calls=(), stop="end_turn", model="claude-opus-5-5", parley=False):
    """A streamed Anthropic Messages reply: a summarized thinking block, ``text``, then tool ``calls`` ((id, name, input)).
    ``parley``: as MIT Parley streams it (seen live, 2026-12-01): the thinking block stripped, but its signature_delta
    still sent, at index -1, before any block started."""
    events = [{"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": model,
                                                    "content": [], "stop_reason": None, "stop_sequence": None,
                                                    "usage": {"input_tokens": 900, "output_tokens": 1,
                                                              "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}},
              {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
              {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Looking."}},
              {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
              {"type": "content_block_stop", "index": 0}]
    if parley:
        events[1:] = [{"type": "content_block_delta", "index": -1, "delta": {"type": "signature_delta", "signature": "sig"}}]
    index = 0 if parley else 1
    if text:
        events += [{"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}},
                   {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}},
                   {"type": "content_block_stop", "index": index}]
        index += 1
    for identifier, name, given in calls:
        events += [{"type": "content_block_start", "index": index, "content_block": {"type": "tool_use", "id": identifier, "name": name, "input": {}}},
                   {"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": json.dumps(given)}},
                   {"type": "content_block_stop", "index": index}]
        index += 1
    events += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 120}},
               {"type": "message_stop"}]
    return 200, events
