"""The real Ollama client against a small HTTP stub (OPS-10), so the request body it sends and the way it reads
answers and errors are tested, not only the router's use of them. Error bodies are copied from Ollama 0.32.1."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gateway.upstream import GenParams, Ollama, UpstreamError


class Stub:
    def __init__(self):
        self.routes: dict[str, tuple] = {}  # path -> (status, body text, delay s)
        self.requests: list[tuple[str, str, dict | None]] = []

    def answer(self, path, status=200, body=None, delay=0.0):
        self.routes[path] = (status, body if isinstance(body, str) else json.dumps(body or {}), delay)


@pytest.fixture
def stub():
    s = Stub()

    class Handler(BaseHTTPRequestHandler):
        def _reply(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            s.requests.append((self.command, self.path, json.loads(raw) if raw else None))
            status, body, delay = s.routes.get(self.path, (404, '{"error": "no route"}', 0))
            time.sleep(delay)
            data = body.encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass  # the client gave up

        do_GET = do_POST = _reply

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    s.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield s
    server.shutdown()
    server.server_close()


MSGS = [{"role": "user", "content": "hi"}]
OK = {"model": "m", "message": {"role": "assistant", "content": "5", "thinking": "2 + 3 is 5"},
      "done_reason": "stop", "prompt_eval_count": 12, "eval_count": 192, "load_duration": 3_700_000_000,
      "prompt_eval_duration": 100_000_000, "eval_duration": 1_900_000_000, "total_duration": 6_000_000_000}


def test_the_request_body_carries_every_option_and_refuses_truncation(stub):
    stub.answer("/api/chat", body=OK)
    params = GenParams(max_tokens=50, temperature=0.2, top_p=0.9, top_k=20, seed=3, stop=("END",), format="json",
                       think=False)
    Ollama(stub.url).chat("m", MSGS, params, timeout_s=5, num_ctx=4096)
    _, path, body = stub.requests[0]
    assert path == "/api/chat"
    assert body == {"model": "m", "messages": MSGS, "stream": False, "truncate": False, "think": False,
                    "format": "json", "options": {"num_predict": 50, "num_ctx": 4096, "temperature": 0.2,
                                                  "top_p": 0.9, "top_k": 20, "seed": 3, "stop": ["END"]}}
    assert "shift" not in body  # a runner flag: a mismatch with other clients restarts the runner


def test_unset_options_are_left_out(stub):
    stub.answer("/api/chat", body=OK)
    Ollama(stub.url).chat("m", MSGS, GenParams(max_tokens=5), timeout_s=5)
    body = stub.requests[0][2]
    assert body["options"] == {"num_predict": 5} and "think" not in body and "format" not in body


def test_the_answer_is_read_with_thinking_and_durations_in_seconds(stub):
    stub.answer("/api/chat", body=OK)
    c = Ollama(stub.url).chat("m", MSGS, GenParams(max_tokens=200), timeout_s=5)
    assert (c.content, c.thinking, c.done_reason) == ("5", "2 + 3 is 5", "stop")
    assert (c.prompt_tokens, c.completion_tokens) == (12, 192)
    assert (c.load_s, c.prompt_eval_s, c.eval_s, c.total_s) == (3.7, 0.1, 1.9, 6.0)
    assert c.queue_s == pytest.approx(0.3)
    assert c.usage_estimated is False


def test_with_format_the_thinking_tokens_move_from_prompt_to_completion(stub):
    thinking = "x" * 400  # about 100 tokens
    stub.answer("/api/chat", body={**OK, "message": {"content": "{}", "thinking": thinking},
                                   "prompt_eval_count": 130, "eval_count": 8})
    c = Ollama(stub.url).chat("m", MSGS, GenParams(max_tokens=200, format="json"), timeout_s=5)
    assert (c.prompt_tokens, c.completion_tokens, c.usage_estimated) == (30, 108, True)


@pytest.mark.parametrize("status,body,kind", [
    (400, {"error": '{"error":{"code":400,"message":"request (18918 tokens) exceeds the available context size '
                    '(4096 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":18918,'
                    '"n_ctx":4096}}'}, "too_long"),
    (400, {"error": '"qwen2.5:1.5b" does not support thinking'}, "no_think"),
    (400, {"error": '"qwen2.5:1.5b" does not support insert'}, "unsupported"),
    (400, {"error": "json: cannot unmarshal array into Go struct field"}, "bad_request"),
    (404, {"error": "model 'nope:1b' not found"}, "not_found"),
    (503, {"error": "server busy, please try again.  maximum pending requests exceeded"}, "busy"),
    (500, {"error": "llama runner process has terminated"}, "error"),
    (200, "this is not json", "error"),
    (200, '{"message": {"content": ["not", "text"]}}', "error"),
])
def test_errors_are_sorted_by_cause(stub, status, body, kind):
    stub.answer("/api/chat", status=status, body=body)
    with pytest.raises(UpstreamError) as e:
        Ollama(stub.url).chat("m", MSGS, GenParams(max_tokens=5), timeout_s=5)
    assert e.value.kind == kind
    if kind == "too_long":
        assert (e.value.n_prompt_tokens, e.value.n_ctx) == (18918, 4096)
    if kind == "bad_request":
        assert "cannot unmarshal" in str(e.value)


def test_a_slow_answer_is_a_timeout(stub):
    stub.answer("/api/chat", body=OK, delay=1.0)
    with pytest.raises(UpstreamError) as e:
        Ollama(stub.url).chat("m", MSGS, GenParams(max_tokens=5), timeout_s=0.2)
    assert e.value.kind == "timeout"


def test_an_unreachable_ollama_is_an_error():
    with pytest.raises(UpstreamError) as e:
        Ollama("http://127.0.0.1:1").chat("m", MSGS, GenParams(max_tokens=5), timeout_s=1)
    assert e.value.kind == "error"


def test_a_request_that_cannot_be_encoded_is_the_gateways_fault_not_the_models(stub):
    with pytest.raises(UpstreamError) as e:
        Ollama(stub.url).chat("m", MSGS, GenParams(max_tokens=5, temperature=float("nan")), timeout_s=1)
    assert e.value.kind == "bad_request" and stub.requests == []


def test_show_tags_ps_and_warm(stub):
    o = Ollama(stub.url)
    stub.answer("/api/show", body={"capabilities": ["completion", "thinking"]})
    assert o.show("m") == ["completion", "thinking"]
    stub.answer("/api/show", status=404, body={"error": "not found"})
    assert o.show("m") is None
    stub.answer("/api/tags", body={"models": [{"name": "qwen3:8b", "model": "qwen3:8b"}]})
    assert o.tags() == ["qwen3:8b"]
    stub.answer("/api/ps", body={"models": []})
    assert o.ps() == []
    stub.answer("/api/chat", body={"done": True}, delay=0.2)
    took = o.warm("m", 4096)
    assert took is not None and 0.2 <= took < 2  # the load time, so the router can feed the cold average
    assert stub.requests[-1][2] == {"model": "m", "messages": [], "stream": False, "options": {"num_ctx": 4096}}
    stub.answer("/api/chat", status=500, body={"error": "load failed"})
    assert o.warm("m", 4096) is None
    assert Ollama("http://127.0.0.1:1").tags() is None and Ollama("http://127.0.0.1:1").ps() is None


def test_the_connection_pool_holds_as_many_connections_as_threads():
    o = Ollama("http://127.0.0.1:1", pool_size=32)
    assert o.session.get_adapter("http://x")._pool_maxsize == 32


def test_a_stale_loaded_list_is_never_answered_from_while_it_is_refreshed():
    """After an idle spell, callers that arrive while the first one refreshes /api/ps must get the new list, not
    the old one (a burst once sent four calls to a model the old list still showed as loaded)."""
    import threading
    import time as _time

    from gateway.catalog import Catalog

    class SlowPs:
        def __init__(self):
            self.calls = 0
            self.loaded = ["qwen3:32b"]

        def ps(self, timeout_s):
            self.calls += 1
            _time.sleep(0.2)
            return list(self.loaded)

    now = [0.0]
    up = SlowPs()
    cat = Catalog(up, clock_s=lambda: now[0])
    assert cat.resident("qwen3:32b") is True
    up.loaded = ["qwen3:8b"]  # the model was unloaded while the gateway sat idle
    now[0] = 3600.0
    seen = []
    threads = [threading.Thread(target=lambda: seen.append(cat.resident("qwen3:32b"))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == [False] * 8
    assert up.calls == 2  # one fetch at start, one refresh for all eight callers


def test_a_forget_during_a_fetch_of_the_loaded_list_is_not_lost():
    """forget_resident() while /api/ps is being fetched means that answer may predate a load or a swap: the next
    caller asks again instead of trusting it for 2 s."""
    import threading

    from gateway.catalog import Catalog

    class SlowPs:
        def __init__(self):
            self.calls = 0
            self.answers = [["qwen3:8b"], ["qwen3:32b"]]
            self.fetching = threading.Event()
            self.go_on = threading.Event()

        def ps(self, timeout_s):
            self.calls += 1
            if self.calls == 1:
                self.fetching.set()
                self.go_on.wait(5)
            return self.answers[self.calls - 1]

    up = SlowPs()
    cat = Catalog(up, clock_s=lambda: 0.0)  # a frozen clock: the list never gets old on its own
    t = threading.Thread(target=cat.resident, args=("qwen3:32b",))
    t.start()
    assert up.fetching.wait(5)
    cat.forget_resident()  # a call just loaded qwen3:32b while the first fetch was out
    up.go_on.set()
    t.join()
    assert cat.resident("qwen3:32b") is True
    assert up.calls == 2


def test_a_failed_refresh_keeps_the_last_model_list():
    from gateway.catalog import Catalog

    class Up:
        tags_list = ["qwen3:8b", "extra:7b"]

        def tags(self, timeout_s):
            return self.tags_list

    now = [0.0]
    up = Up()
    cat = Catalog(up, clock_s=lambda: now[0])
    assert cat.tags(fresh=True) == ["qwen3:8b", "extra:7b"]
    up.tags_list = None
    assert cat.tags(fresh=True) is None  # /healthz sees Ollama down
    assert cat.tags() == ["qwen3:8b", "extra:7b"]  # /v1/models keeps the last list
    now[0] = 10.0
    assert cat.resolve("extra:7b") == "extra:7b"
    assert cat.resolve("missing") is None  # the refresh on a miss fails: 404 from the last list, not 502
