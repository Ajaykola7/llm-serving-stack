import asyncio
import http.client
import json
import socket
import threading
import time
import unittest
from unittest import mock

import torch

from serving import http as web
from serving.engine import Engine
from serving.metrics import Metrics
from serving.model import GPT, Config
from serving.scheduler import Request, Scheduler, choose
from serving.tokenizer import Tokenizer

TEXT = "Once upon a time there was a little girl named Lily. She liked to play in the park with her dog. " * 20
TOKENIZER = Tokenizer.train(TEXT, 300)


def sharp(context=64, seed=0):
    """A random model with opinions: large weights, so what it predicts depends on what it has read."""
    torch.manual_seed(seed)
    model = GPT(Config(vocab=TOKENIZER.size, width=32, layers=2, heads=4, context=context, hidden=48)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                p.normal_(0, 1.0 if name == "embed.weight" else 0.35)
    return model


MODEL = sharp()


def alone(prompt, count, model=MODEL):
    """What the plain model writes greedily after a prompt, with no cache and no batch, up to `count` tokens or the
    end token: the reference answer."""
    tokens = list(prompt)
    with torch.no_grad():
        for _ in range(count):
            chosen = int(model(torch.tensor([tokens]))[0][0, -1].argmax())
            if chosen == TOKENIZER.end:
                break
            tokens.append(chosen)
    return tokens[len(prompt):]


def always_seven(*_):
    """In place of the model's choice, for tests that count tokens: never the end token."""
    return 7


def prompt(text):
    return [TOKENIZER.end] + TOKENIZER.encode(text)


def drain(scheduler, limit=2000):
    for _ in range(limit):
        if not scheduler.step():
            return
    raise AssertionError("the scheduler did not finish")


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Scheduling(unittest.TestCase):
    def test_one_request_gets_the_models_own_answer(self):
        scheduler = Scheduler(MODEL, TOKENIZER.end, slots=2)
        request = Request(prompt("Once upon"), max_tokens=12, temperature=0)
        self.assertTrue(scheduler.submit(request))
        drain(scheduler)
        self.assertEqual(request.tokens, alone(request.prompt, 12))
        self.assertEqual((request.reason, request.slot, scheduler.depth()), ("length" if len(request.tokens) == 12 else "stop", None, (0, 0)))

    def test_batching_never_changes_an_answer(self):
        texts = ["Once upon", "She liked to", "the park", "Lily", "a little girl named", "play in", "her dog. She", "time there was"]
        for slots in (1, 3, 8):
            scheduler = Scheduler(MODEL, TOKENIZER.end, slots=slots)
            requests = [Request(prompt(t), max_tokens=5 + 2 * i, temperature=0) for i, t in enumerate(texts)]
            for request in requests:
                scheduler.submit(request)
            drain(scheduler)
            for i, request in enumerate(requests):
                self.assertEqual(request.tokens, alone(request.prompt, 5 + 2 * i), (slots, i))

    @mock.patch("serving.scheduler.choose", always_seven)
    def test_waiting_requests_start_in_order_as_slots_free(self):
        clock = Clock()
        scheduler = Scheduler(MODEL, TOKENIZER.end, slots=2, clock=clock)
        requests = [Request(prompt("Once"), max_tokens=n, temperature=0) for n in (3, 9, 4, 4)]
        for request in requests:
            scheduler.submit(request)
        while scheduler.step():
            clock.now += 1.0
        started = [r.started for r in requests]
        self.assertEqual(started[:2], [0.0, 0.0])                                # two slots: two start at once
        self.assertEqual(started[2], requests[0].finished)                       # the third takes the first free slot, at once
        self.assertLess(started[2], started[3])
        self.assertLess(started[3], requests[1].finished)                        # the fourth does not wait for the long one

    def test_stopping_at_the_end_token(self):
        chosen = iter([7, 8, TOKENIZER.end, 9])
        with mock.patch("serving.scheduler.choose", lambda *a: next(chosen)):
            scheduler = Scheduler(MODEL, TOKENIZER.end, slots=1)
            request = Request(prompt("Once"), max_tokens=20)
            scheduler.submit(request)
            drain(scheduler)
        self.assertEqual((request.tokens, request.reason), ([7, 8], "stop"))     # the end token itself is not part of the answer

    @mock.patch("serving.scheduler.choose", always_seven)
    def test_cancelling(self):
        seen = []
        scheduler = Scheduler(MODEL, TOKENIZER.end, slots=1)
        first = Request(prompt("Once"), max_tokens=50, temperature=0, sink=lambda kind, value: seen.append((kind, value)))
        second, third = Request(prompt("Lily"), max_tokens=3, temperature=0), Request(prompt("Lily"), max_tokens=3, temperature=0)
        for request in (first, second, third):
            scheduler.submit(request)
        scheduler.step()
        scheduler.step()
        scheduler.cancel(first)                                                  # running: its slot goes to the next in line
        scheduler.cancel(third)                                                  # waiting: it never gets a slot
        scheduler.step()
        self.assertEqual((first.reason, third.reason, third.tokens), ("cancelled", "cancelled", []))
        self.assertEqual(len(first.tokens), 2)
        self.assertEqual(seen[-1], ("done", "cancelled"))
        self.assertIsNotNone(second.started)
        drain(scheduler)
        self.assertEqual((second.tokens, second.reason), ([7, 7, 7], "length"))

    def test_a_reused_slot_holds_nothing_of_the_old_request(self):
        scheduler = Scheduler(MODEL, TOKENIZER.end, slots=1)
        first, second = Request(prompt("Once upon a time"), max_tokens=6, temperature=0), Request(prompt("Lily"), max_tokens=8, temperature=0)
        scheduler.submit(first)
        scheduler.submit(second)
        drain(scheduler)
        self.assertEqual(second.tokens, alone(second.prompt, 8))

    @mock.patch("serving.scheduler.choose", always_seven)
    def test_timeouts(self):
        clock = Clock()
        scheduler = Scheduler(MODEL, TOKENIZER.end, slots=1, clock=clock)
        slow, queued = Request(prompt("Once"), max_tokens=50, temperature=0, timeout=2.5), Request(prompt("Lily"), max_tokens=2, timeout=1.5)
        scheduler.submit(slow)
        scheduler.submit(queued)
        for _ in range(6):
            scheduler.step()
            clock.now += 1.0
        self.assertEqual((slow.reason, queued.reason), ("timeout", "timeout"))
        self.assertEqual(len(slow.tokens), 3)                                    # it got tokens until its time was up
        self.assertEqual(queued.tokens, [])

    def test_a_full_line_refuses(self):
        metrics = Metrics()
        scheduler = Scheduler(MODEL, TOKENIZER.end, slots=1, max_queue=2, metrics=metrics)
        accepted = [scheduler.submit(Request(prompt("Once"), max_tokens=2)) for _ in range(4)]
        self.assertEqual(accepted, [True, True, False, False])
        self.assertEqual(metrics.count("rejected"), 2)
        drain(scheduler)
        self.assertTrue(scheduler.submit(Request(prompt("Once"), max_tokens=2)))

    def test_a_seed_fixes_the_answer_whatever_else_is_running(self):
        def run(seed, others):
            scheduler = Scheduler(MODEL, TOKENIZER.end, slots=4)
            request = Request(prompt("Once upon"), max_tokens=15, temperature=1.0, top_k=20, seed=seed)
            for other in others:
                scheduler.submit(Request(prompt(other), max_tokens=10, temperature=1.0, seed=99))
            scheduler.submit(request)
            drain(scheduler)
            return request.tokens
        self.assertEqual(run(5, []), run(5, ["Lily", "the park", "She"]))
        self.assertNotEqual(run(5, []), run(6, []))

    @mock.patch("serving.scheduler.choose", always_seven)
    def test_a_prompt_that_fills_the_context(self):
        for length, written in ((64, 1), (63, 2), (60, 5)):                      # the model reads 64 positions
            scheduler = Scheduler(MODEL, TOKENIZER.end, slots=1)
            request = Request(list(range(length)), max_tokens=10)
            scheduler.submit(request)
            drain(scheduler)
            self.assertEqual((len(request.tokens), request.reason), (written, "length"))

    def test_choosing(self):
        logits = torch.tensor([1.0, 5.0, 3.0, 4.0])
        self.assertEqual(choose(logits, Request([], temperature=0), None), 1)
        g = torch.Generator().manual_seed(0)
        drawn = {choose(logits, Request([], temperature=1.0, top_k=2), g) for _ in range(200)}
        self.assertEqual(drawn, {1, 3})                                          # only the two likeliest can be drawn

    def test_the_engine_matches_the_plain_model(self):
        x = torch.randint(0, TOKENIZER.size, (3, 20), generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            full = MODEL(x)[0]
        engine = Engine(MODEL, 3)
        parts = [engine.forward(x[:, :7]), engine.forward(x[:, 7:8]), engine.forward(x[:, 8:])]
        torch.testing.assert_close(torch.cat(parts, 1), full, atol=1e-4, rtol=1e-4)


class Parsing(unittest.TestCase):
    def read(self, data):
        async def go():
            reader = asyncio.StreamReader()
            reader.feed_data(data)
            reader.feed_eof()
            return await web.read_request(reader, max_body=100)
        return asyncio.run(go())

    def test_a_request(self):
        method, path, headers, body = self.read(b"POST /v1/completions?x=1 HTTP/1.1\r\nHost: a\r\nContent-Length: 4\r\n\r\nabcd")
        self.assertEqual((method, path, headers["content-length"], body), ("POST", "/v1/completions", "4", b"abcd"))
        self.assertEqual(self.read(b"GET /healthz HTTP/1.1\r\n\r\n")[3], b"")

    def test_bad_requests(self):
        for data, status in ((b"GET /healthz HTTP/1.1\r\n", 400), (b"nonsense\r\n\r\n", 400), (b"POST / HTTP/1.1\r\nContent-Length: x\r\n\r\n", 400),
                             (b"POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n", 400), (b"POST / HTTP/1.1\r\nContent-Length: 500\r\n\r\n", 413),
                             (b"POST / HTTP/1.1\r\nContent-Length: 9\r\n\r\nabc", 400)):
            with self.assertRaises(web.BadRequest) as caught:
                self.read(data)
            self.assertEqual(caught.exception.status, status, data)

    def test_completion_fields(self):
        fields = web.parse_completion(b'{"prompt": "hi"}')
        self.assertEqual((fields["max_tokens"], fields["temperature"], fields["top_k"], fields["seed"], fields["stream"]), (64, 0.8, 40, None, False))
        self.assertEqual(web.parse_completion(b'{"prompt": "", "temperature": 0, "seed": 3, "stream": true, "timeout": 2}')["timeout"], 2)
        for body in (b"not json", b"[1]", b'{"prompt": 5}', b'{"prompt": "x", "max_tokens": 0}', b'{"prompt": "x", "max_tokens": 2.5}', b'{"prompt": "x", "max_tokens": true}',
                     b'{"prompt": "x", "temperature": -1}', b'{"prompt": "x", "top_k": 0}', b'{"prompt": "x", "seed": -1}', b'{"prompt": "x", "seed": 1.5}',
                     b'{"prompt": "x", "stream": "yes"}', b'{"prompt": "x", "timeout": 0}', b"\xff\xfe"):
            with self.assertRaises(web.BadRequest, msg=body):
                web.parse_completion(body)

    def test_deeply_nested_body_is_a_400(self):
        with self.assertRaises(web.BadRequest) as caught:
            web.parse_completion(b"[" * 60000)                           # under the 64 KB body limit
        self.assertEqual(caught.exception.status, 400)

    def test_framing(self):
        data = web.response(429, {"error": "full"}, extra=("Retry-After: 1",))
        head, _, body = data.partition(b"\r\n\r\n")
        self.assertTrue(head.startswith(b"HTTP/1.1 429 Too Many Requests\r\n"))
        self.assertIn(b"Content-Length: %d" % len(body), head)
        self.assertIn(b"Retry-After: 1", head)
        self.assertEqual(json.loads(body), {"error": "full"})
        self.assertEqual(web.event({"a": 1}), b'data: {"a": 1}\n\n')
        self.assertEqual(web.event(b"[DONE]"), b"data: [DONE]\n\n")

    def test_metrics_text(self):
        metrics = Metrics()
        metrics.add("tokens", 3)
        metrics.add("tokens")
        for seconds in (0.004, 0.2, 40.0):
            metrics.observe("first_token_seconds", seconds)
        metrics.gauge("waiting", lambda: 7)
        text = metrics.render()
        self.assertIn("llm_tokens_total 4\n", text)
        self.assertIn("llm_waiting 7\n", text)
        self.assertIn('llm_first_token_seconds_bucket{le="0.005"} 1\n', text)
        self.assertIn('llm_first_token_seconds_bucket{le="0.25"} 2\n', text)      # buckets count everything up to their limit
        self.assertIn('llm_first_token_seconds_bucket{le="+Inf"} 3\n', text)
        self.assertIn("llm_first_token_seconds_count 3\n", text)


def call(port, method="POST", path="/v1/completions", body=None):
    """(status, body bytes) of one request."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    connection.request(method, path, None if body is None else (body if isinstance(body, bytes) else json.dumps(body)))
    answer = connection.getresponse()
    data = answer.read()
    connection.close()
    return answer.status, data


def events(data):
    return [line[len(b"data: "):] for line in data.split(b"\n\n") if line.startswith(b"data: ")]


class OverSockets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.running = web.Running(MODEL, TOKENIZER, slots=4)

    @classmethod
    def tearDownClass(cls):
        cls.running.stop()

    def test_a_completion_is_the_models_own_answer(self):
        status, data = call(self.running.port, body={"prompt": "Once upon", "max_tokens": 10, "temperature": 0})
        answer, wanted = json.loads(data), alone(prompt("Once upon"), 10)
        self.assertEqual(status, 200)
        self.assertEqual(answer["choices"][0]["text"], TOKENIZER.decode(wanted))
        self.assertEqual(answer["usage"], {"prompt_tokens": len(prompt("Once upon")), "completion_tokens": len(wanted)})
        self.assertEqual(answer["choices"][0]["finish_reason"], "length" if len(wanted) == 10 else "stop")
        self.assertGreaterEqual(answer["timings"]["total_seconds"], answer["timings"]["first_token_seconds"])

    def test_streaming_sends_the_same_text_piece_by_piece(self):
        body = {"prompt": "She liked to", "max_tokens": 12, "temperature": 0}
        whole = json.loads(call(self.running.port, body=body)[1])["choices"][0]["text"]
        status, data = call(self.running.port, body={**body, "stream": True})
        sent = events(data)
        self.assertEqual((status, sent[-1]), (200, b"[DONE]"))
        pieces = [json.loads(e) for e in sent[:-1]]
        self.assertEqual("".join(p["choices"][0]["text"] for p in pieces), whole)
        written = len(alone(prompt("She liked to"), 12))
        self.assertTrue(2 <= len(pieces) <= written + 1)                         # an event for each token that completes some text, and a closing one
        self.assertEqual(pieces[-1]["usage"]["completion_tokens"], written)
        self.assertIn(pieces[-1]["choices"][0]["finish_reason"], ("length", "stop"))

    def test_many_clients_at_once_each_get_their_own_answer(self):
        texts = ["Once upon", "She liked to", "the park", "Lily", "a little girl named", "play in", "her dog. She", "time there was", "Once", "named Lily."]
        answers = {}

        def ask(text):
            answers[text] = json.loads(call(self.running.port, body={"prompt": text, "max_tokens": 14, "temperature": 0})[1])["choices"][0]["text"]
        threads = [threading.Thread(target=ask, args=(t,)) for t in texts]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        for text in texts:
            self.assertEqual(answers[text], TOKENIZER.decode(alone(prompt(text), 14)), text)

    def test_refusals(self):
        port = self.running.port
        self.assertEqual(call(port, "GET", "/nowhere")[0], 404)
        self.assertEqual(call(port, "GET", "/v1/completions")[0], 405)
        self.assertEqual(call(port, body=b"{not json")[0], 400)
        status, data = call(port, body={"prompt": "Once upon a time " * 40})
        self.assertEqual(status, 400)
        self.assertIn("tokens", json.loads(data)["error"])
        self.assertEqual(call(port, body={"prompt": "Once", "max_tokens": 3})[0], 200)                 # still serving

    def test_health_and_metrics(self):
        call(self.running.port, body={"prompt": "Once", "max_tokens": 4, "temperature": 0})
        self.assertEqual(call(self.running.port, "GET", "/healthz"), (200, b'{"status": "ok"}'))
        status, data = call(self.running.port, "GET", "/metrics")
        text = data.decode()
        self.assertEqual(status, 200)
        for wanted in ("llm_tokens_total ", "llm_finished_length_total ", "llm_waiting 0", "llm_running ", 'llm_first_token_seconds_bucket{le="+Inf"} '):
            self.assertIn(wanted, text)


class GoingAway(unittest.TestCase):
    def hang_up_after_first_token(self, cancel):
        """A client asks for 400 tokens, reads the first event and closes. The model is slowed to a few milliseconds
        a step so that the answer cannot be finished before the server notices."""
        running = web.Running(sharp(context=512), TOKENIZER, slots=2, cancel_on_disconnect=cancel)
        forward = running.scheduler.engine.forward
        running.scheduler.engine.forward = lambda *a, **k: (time.sleep(0.004), forward(*a, **k))[1]
        patch = mock.patch("serving.scheduler.choose", always_seven)
        patch.start()
        try:
            client = socket.create_connection(("127.0.0.1", running.port), timeout=30)
            body = json.dumps({"prompt": "Once", "max_tokens": 400, "temperature": 0, "stream": True}).encode()
            client.sendall(b"POST /v1/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            received = b""
            while b"data: " not in received:
                received += client.recv(4096)
            client.close()
            deadline = time.time() + 30
            while time.time() < deadline and running.metrics.count("finished_cancelled") + running.metrics.count("finished_length") == 0:
                time.sleep(0.01)
            return running.metrics
        finally:
            running.stop()
            patch.stop()

    def test_a_client_that_hangs_up_frees_its_slot(self):
        metrics = self.hang_up_after_first_token(cancel=True)
        self.assertEqual((metrics.count("finished_cancelled"), metrics.count("disconnects"), metrics.count("finished_length")), (1, 1, 0))
        self.assertLess(metrics.count("tokens"), 400)

    def test_without_cancelling_the_work_is_done_for_nobody(self):
        metrics = self.hang_up_after_first_token(cancel=False)
        self.assertEqual((metrics.count("finished_cancelled"), metrics.count("finished_length")), (0, 1))
        self.assertEqual(metrics.count("tokens"), 400)

    def test_a_full_server_answers_429_at_once(self):
        running = web.Running(MODEL, TOKENIZER, slots=1, max_queue=0)
        try:
            status, data = call(running.port, body={"prompt": "Once", "max_tokens": 5})
            self.assertEqual((status, running.metrics.count("rejected"), running.metrics.count("http_429")), (429, 1, 1))
            self.assertIn("full", json.loads(data)["error"])
        finally:
            running.stop()

    @mock.patch("serving.scheduler.choose", always_seven)
    def test_stopping_finishes_what_is_running(self):
        running = web.Running(MODEL, TOKENIZER, slots=2)
        answers = []
        thread = threading.Thread(target=lambda: answers.append(call(running.port, body={"prompt": "Once", "max_tokens": 40, "temperature": 0})))
        thread.start()
        deadline = time.time() + 30
        while time.time() < deadline and running.metrics.count("tokens") == 0:
            time.sleep(0.001)
        running.stop()
        thread.join(30)
        self.assertEqual(answers[0][0], 200)
        self.assertEqual(json.loads(answers[0][1])["usage"]["completion_tokens"], 40)
        self.assertFalse(running.scheduler.submit(Request(prompt("Once"))))      # stopped: nothing more is taken
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", running.port), timeout=2).close()


if __name__ == "__main__":
    unittest.main()
