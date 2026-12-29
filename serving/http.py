"""A small HTTP server for the scheduler, on asyncio streams with nothing but the standard library.

    POST /v1/completions    {"prompt": "...", "max_tokens": 64, "temperature": 0.8, "top_k": 40, "seed": 1, "stream": true}
    GET  /metrics           counters and timings in Prometheus's text format
    GET  /healthz

With "stream": true the answer comes as server-sent events, one per token, as soon as each is decoded. If the client
goes away in the middle, the request is cancelled and its slot is free on the scheduler's next pass.
"""

from __future__ import annotations

import asyncio
import codecs
import json

from .scheduler import Request

REASONS = {200: "OK", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed", 413: "Payload Too Large", 429: "Too Many Requests",
           503: "Service Unavailable"}
LIMITS = {"max_tokens": (1, 512), "temperature": (0.0, 5.0), "top_k": (1, 100_000)}


class BadRequest(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


async def read_request(reader, max_body=65536):
    """(method, path, headers, body) of one HTTP/1.1 request."""
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError):
        raise BadRequest(400, "the request head is incomplete or too long")
    lines = head.decode("latin-1").split("\r\n")
    parts = lines[0].split(" ")
    if len(parts) != 3 or not parts[2].startswith("HTTP/1."):
        raise BadRequest(400, "malformed request line")
    headers = {}
    for line in lines[1:]:
        if line:
            name, _, value = line.partition(":")
            headers[name.strip().lower()] = value.strip()
    try:
        length = int(headers.get("content-length", "0"))
    except ValueError:
        raise BadRequest(400, "Content-Length is not a number")
    if length < 0:
        raise BadRequest(400, "Content-Length is negative")
    if length > max_body:
        raise BadRequest(413, f"the body may be at most {max_body} bytes")
    try:
        body = await reader.readexactly(length) if length else b""
    except asyncio.IncompleteReadError:
        raise BadRequest(400, "the body is shorter than Content-Length")
    return parts[0], parts[1].split("?")[0], headers, body


def parse_completion(body):
    """The fields of a completion request, checked. Raises BadRequest with what is wrong."""
    try:
        fields = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise BadRequest(400, "the body is not JSON")
    except RecursionError:                                                # e.g. 60,000 "[": the client still gets a 400
        raise BadRequest(400, "the body is nested too deeply")
    if not isinstance(fields, dict) or not isinstance(fields.get("prompt"), str):
        raise BadRequest(400, 'the body must be an object with a string "prompt"')
    out = {"prompt": fields["prompt"], "max_tokens": fields.get("max_tokens", 64), "temperature": fields.get("temperature", 0.8),
           "top_k": fields.get("top_k", 40), "seed": fields.get("seed"), "stream": fields.get("stream", False), "timeout": fields.get("timeout")}
    for name, (low, high) in LIMITS.items():
        value = out[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high or (name != "temperature" and not isinstance(value, int)):
            raise BadRequest(400, f"{name} must be a number from {low} to {high}")
    if out["seed"] is not None and (isinstance(out["seed"], bool) or not isinstance(out["seed"], int) or not 0 <= out["seed"] < 2 ** 63):
        raise BadRequest(400, "seed must be a whole number, zero or more")
    if not isinstance(out["stream"], bool):
        raise BadRequest(400, "stream must be true or false")
    if out["timeout"] is not None and (isinstance(out["timeout"], bool) or not isinstance(out["timeout"], (int, float)) or out["timeout"] <= 0):
        raise BadRequest(400, "timeout must be a positive number of seconds")
    return out


def response(status, body, kind="application/json", extra=()):
    """A complete response with a body, as bytes."""
    data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
    head = [f"HTTP/1.1 {status} {REASONS[status]}", f"Content-Type: {kind}", f"Content-Length: {len(data)}", "Connection: close", *extra]
    return ("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + data


def event(payload):
    """One server-sent event."""
    return b"data: " + (payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")) + b"\n\n"


class Server:
    def __init__(self, scheduler, tokenizer, metrics, host="127.0.0.1", port=0, cancel_on_disconnect=True):
        self.scheduler, self.tokenizer, self.metrics = scheduler, tokenizer, metrics
        self.host, self.port, self.cancel_on_disconnect = host, port, cancel_on_disconnect
        self.server = None
        self.handlers = set()                                             # connections being answered right now
        metrics.gauge("waiting", lambda: scheduler.depth()[0])
        metrics.gauge("running", lambda: scheduler.depth()[1])

    async def start(self):
        self.server = await asyncio.start_server(self.handle, self.host, self.port)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def stop_listening(self):
        self.server.close()
        await self.server.wait_closed()

    async def finish(self, grace=10.0):
        """Wait for the connections in hand to be answered, up to `grace` seconds, then drop what is left."""
        if self.handlers:
            _, late = await asyncio.wait(set(self.handlers), timeout=grace)
            for task in late:
                task.cancel()
            if late:
                await asyncio.wait(late, timeout=1.0)

    async def handle(self, reader, writer):
        task = asyncio.current_task()
        self.handlers.add(task)
        try:
            try:
                method, path, _, body = await read_request(reader)
                if path == "/healthz" and method == "GET":
                    writer.write(response(200, {"status": "ok"}))
                elif path == "/metrics" and method == "GET":
                    writer.write(response(200, self.metrics.render().encode("utf-8"), "text/plain; version=0.0.4"))
                elif path == "/v1/completions" and method == "POST":
                    await self.complete(parse_completion(body), reader, writer)
                elif path in ("/healthz", "/metrics", "/v1/completions"):
                    raise BadRequest(405, f"{method} is not allowed here")
                else:
                    raise BadRequest(404, f"there is nothing at {path}")
            except BadRequest as problem:
                self.metrics.add(f"http_{problem.status}")
                writer.write(response(problem.status, {"error": problem.message}, extra=("Retry-After: 1",) if problem.status == 429 else ()))
            await writer.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            self.handlers.discard(task)
            writer.close()

    async def complete(self, fields, reader, writer):
        loop, queue = asyncio.get_running_loop(), asyncio.Queue()
        prompt = [self.tokenizer.end] + self.tokenizer.encode(fields["prompt"])
        if len(prompt) > self.scheduler.capacity:
            raise BadRequest(400, f"the prompt has {len(prompt)} tokens; the model reads at most {self.scheduler.capacity}")
        request = Request(prompt, fields["max_tokens"], fields["temperature"], fields["top_k"], fields["seed"], fields["timeout"],
                          sink=lambda kind, value: loop.call_soon_threadsafe(queue.put_nowait, (kind, value)))
        if not self.scheduler.submit(request):
            raise BadRequest(429, "the server is full; try again shortly")
        stream = fields["stream"]
        if stream:
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")
        decoder, text = codecs.getincrementaldecoder("utf-8")(errors="replace"), []
        gone = asyncio.ensure_future(reader.read(1))                      # ends when the client closes the connection
        try:
            while True:
                item = asyncio.ensure_future(queue.get())
                await asyncio.wait({item, gone}, return_when=asyncio.FIRST_COMPLETED)
                if not item.done():                                       # the client hung up first
                    item.cancel()
                    if self.cancel_on_disconnect:
                        self.scheduler.cancel(request)
                        self.metrics.add("disconnects")
                        return
                    kind, value = await queue.get()                       # without cancelling, the answer is still computed
                else:
                    kind, value = item.result()
                if kind == "done":
                    break
                piece = decoder.decode(self.tokenizer.pieces[value])
                text.append(piece)
                if stream and piece and not gone.done():
                    writer.write(event({"choices": [{"text": piece}]}))
                    await writer.drain()
        except ConnectionError:
            self.scheduler.cancel(request)
            return
        finally:
            gone.cancel()
        text.append(decoder.decode(b"", final=True))
        usage = {"prompt_tokens": len(prompt), "completion_tokens": len(request.tokens)}
        timings = {"queue_seconds": (request.started or request.finished) - request.arrived,
                   "first_token_seconds": None if request.first_token is None else request.first_token - request.arrived,
                   "total_seconds": request.finished - request.arrived}
        if gone.done() and not gone.cancelled():
            return                                                        # nobody is listening any more
        if stream:
            writer.write(event({"choices": [{"text": text[-1], "finish_reason": value}], "usage": usage, "timings": timings}) + event(b"[DONE]"))
        else:
            writer.write(response(200, {"id": f"cmpl-{request.id}", "object": "text_completion",
                                        "choices": [{"text": "".join(text), "finish_reason": value}], "usage": usage, "timings": timings}))


class Running:
    """A scheduler and a server started on a thread of their own, for tests and for embedding in another program."""

    def __init__(self, model, tokenizer, slots=8, max_queue=64, port=0, cancel_on_disconnect=True):
        import threading

        from .metrics import Metrics
        from .scheduler import Scheduler
        self.metrics = Metrics()
        self.scheduler = Scheduler(model, tokenizer.end, slots, max_queue, self.metrics).start()
        self.loop = asyncio.new_event_loop()
        self.server = Server(self.scheduler, tokenizer, self.metrics, port=port, cancel_on_disconnect=cancel_on_disconnect)
        ready = threading.Event()

        def serve():
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(self.server.start())
            ready.set()
            self.loop.run_forever()
        self.thread = threading.Thread(target=serve, name="http", daemon=True)
        self.thread.start()
        ready.wait(10)
        self.port = self.server.port

    def stop(self, grace=10.0):
        """Stop taking connections, let the scheduler finish the requests it has, send their answers, and stop."""
        asyncio.run_coroutine_threadsafe(self.server.stop_listening(), self.loop).result(10)
        self.scheduler.stop()
        asyncio.run_coroutine_threadsafe(self.server.finish(grace), self.loop).result(grace + 5)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(10)
        self.loop.close()
