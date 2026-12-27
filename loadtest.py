"""Load-test the server over real sockets, in real time, and write results/loadtest.json.

    python3 loadtest.py                 every scenario, about eight minutes

The server runs as a separate process (server.py) and the clients are asyncio tasks in this one, each a plain HTTP
connection that asks for a streamed story and timestamps every event. Four questions:

  capacity     how many tokens a second 1, 4 and 16 slots can produce when clients are always waiting
  slots        the same arrivals served with 1, 4 and 16 slots
  hang-ups     four in ten clients leave after five tokens: with and without cancelling their requests
  overload     more arrivals than the server can serve: with a short waiting line and with an endless one
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
import socket
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
OPENINGS = ["Once upon a time", "One day, a little girl named Lily", "Tom and his dog", "There was a big red ball", "The sun was shining and",
            "Mia loved to play with", "In a small house near the forest", "Ben found a shiny", "The little bird wanted to", "Sara and her mom went to",
            "A happy cat named", "It was a rainy day and", "The old tree in the park", "Max had a new toy", "One morning, a boy named Sam",
            "The baby bear was", "Anna liked to draw", "A small boat sailed", "The farmer had a", "Two friends went to the"]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerProcess:
    """server.py running in its own process until the with-block ends."""

    def __init__(self, slots, max_queue=100_000, cancel=True, weights=None, threads=4):
        self.port = free_port()
        self.command = [sys.executable, str(ROOT / "server.py"), "--port", str(self.port), "--slots", str(slots), "--max-queue", str(max_queue),
                        "--threads", str(threads)] + ([] if cancel else ["--keep-computing-after-disconnect"]) + (["--weights", str(weights)] if weights else [])

    def __enter__(self):
        self.process = subprocess.Popen(self.command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.time() + 60
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError("the server did not start: " + self.process.stderr.read().decode()[-500:])
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                return self
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("the server did not answer within a minute")

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(30)
        except subprocess.TimeoutExpired:
            self.process.kill()


async def fetch(port, path):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"GET {path} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
    data = await reader.read()
    writer.close()
    return data.partition(b"\r\n\r\n")[2].decode()


async def counter(port, name):
    """One counter from the server's /metrics page."""
    for line in (await fetch(port, "/metrics")).splitlines():
        if line.startswith(f"llm_{name}_total "):
            return float(line.split()[1])
    return 0.0


async def ask(port, prompt, max_tokens, seed, leave_after=None):
    """One streamed request. Returns status, seconds to the first token, seconds in all, events received, and
    whether the answer was complete."""
    begin = time.perf_counter()
    out = {"status": 0, "first": None, "total": None, "events": 0, "complete": False, "left": leave_after is not None}
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        body = json.dumps({"prompt": prompt, "max_tokens": max_tokens, "seed": seed, "stream": True}).encode()
        writer.write(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        await writer.drain()
        head = await reader.readuntil(b"\r\n\r\n")
        out["status"] = int(head.split(b" ", 2)[1])
        if out["status"] == 200:
            while True:
                event = await reader.readuntil(b"\n\n")
                if event.startswith(b"data: [DONE]"):
                    out["complete"] = True
                    break
                if b'"usage"' not in event:
                    out["events"] += 1
                    if out["first"] is None:
                        out["first"] = time.perf_counter() - begin
                    if leave_after is not None and out["events"] >= leave_after:
                        break
        writer.close()
    except (asyncio.IncompleteReadError, ConnectionError, OSError):
        pass
    out["total"] = time.perf_counter() - begin
    return out


async def arrivals(port, rate, count, max_tokens, leaving=0.0, seed=0):
    """`count` requests arriving at random, `rate` a second on average; a share `leaving` hang up after 5 events."""
    rng, tasks = random.Random(seed), []
    for i in range(count):
        tasks.append(asyncio.ensure_future(ask(port, rng.choice(OPENINGS), max_tokens, i, 5 if rng.random() < leaving else None)))
        await asyncio.sleep(rng.expovariate(rate))
    return await asyncio.gather(*tasks)


async def always_waiting(port, clients, seconds, max_tokens):
    """`clients` clients that each ask again as soon as they are answered. Returns tokens and requests a second."""
    stop, events, requests = time.perf_counter() + seconds, 0, 0

    async def one(number):
        nonlocal events, requests
        rng = random.Random(number)
        while time.perf_counter() < stop:
            answer = await ask(port, rng.choice(OPENINGS), max_tokens, rng.randrange(10 ** 6))
            events, requests = events + answer["events"], requests + 1
    begin = time.perf_counter()
    await asyncio.gather(*[one(i) for i in range(clients)])
    took = time.perf_counter() - begin
    return {"tokens_per_second": events / took, "requests_per_second": requests / took, "tokens_per_request": events / max(requests, 1)}


def summary(answers):
    """What the clients that stayed saw."""
    stayed = [a for a in answers if not a["left"]]
    served = [a for a in stayed if a["status"] == 200 and a["complete"] and a["first"] is not None]
    first, total = sorted(a["first"] for a in served), sorted(a["total"] for a in served)

    def at(values, share):
        return values[min(len(values) - 1, int(share * len(values)))] if values else None
    return {"requests": len(answers), "left_early": len(answers) - len(stayed), "served": len(served), "refused": sum(a["status"] == 429 for a in stayed),
            "first_token_mean": statistics.mean(first) if first else None, "first_token_p95": at(first, 0.95),
            "finished_mean": statistics.mean(total) if total else None, "finished_p95": at(total, 0.95),
            "tokens_received": sum(a["events"] for a in answers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=pathlib.Path, help="folder with model.pt and tokenizer.json; default: weights/")
    parser.add_argument("--requests", type=int, default=400)
    parser.add_argument("--seconds", type=float, default=15.0, help="length of each capacity run")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "results/loadtest.json")
    arguments = parser.parse_args()
    n, tokens = arguments.requests, arguments.max_tokens
    results = {"max_tokens": tokens, "requests": n, "capacity": {}, "slots": {}, "hang_ups": {}, "overload": {}}

    for slots in (1, 4, 16):
        with ServerProcess(slots, weights=arguments.weights) as server:
            results["capacity"][str(slots)] = asyncio.run(always_waiting(server.port, slots, arguments.seconds, tokens))
        print(f"capacity, {slots} slots: {results['capacity'][str(slots)]['tokens_per_second']:.0f} tokens/s, "
              f"{results['capacity'][str(slots)]['requests_per_second']:.1f} requests/s", flush=True)
    full = results["capacity"]["16"]["requests_per_second"]

    results["slots"]["requests_per_second"] = 0.7 * full
    for slots in (1, 4, 16):
        with ServerProcess(slots, weights=arguments.weights) as server:
            results["slots"][str(slots)] = summary(asyncio.run(arrivals(server.port, 0.7 * full, n, tokens)))
        row = results["slots"][str(slots)]
        print(f"{0.7 * full:.1f} requests/s, {slots} slots: first token {row['first_token_mean']:.3f} s (95%: {row['first_token_p95']:.3f}), "
              f"finished {row['finished_mean']:.2f} s (95%: {row['finished_p95']:.2f})", flush=True)

    results["hang_ups"]["requests_per_second"], results["hang_ups"]["share_leaving"] = 0.9 * full, 0.4
    for label, cancel in (("cancelled", True), ("kept computing", False)):
        with ServerProcess(16, cancel=cancel, weights=arguments.weights) as server:
            row = summary(asyncio.run(arrivals(server.port, 0.9 * full, n, tokens, leaving=0.4)))
            time.sleep(3.0)                                               # let work for clients that left run out
            row["tokens_computed"] = asyncio.run(counter(server.port, "tokens"))
        results["hang_ups"][label] = row
        print(f"hang-ups, {label}: computed {row['tokens_computed']:.0f} tokens for {row['tokens_received']} received; those who stayed: first token "
              f"{row['first_token_mean']:.3f} s, finished {row['finished_mean']:.2f} s (95%: {row['finished_p95']:.2f})", flush=True)

    results["overload"]["requests_per_second"] = 1.5 * full
    for label, line in (("line of 16", 16), ("endless line", 100_000)):
        with ServerProcess(16, max_queue=line, weights=arguments.weights) as server:
            results["overload"][label] = summary(asyncio.run(arrivals(server.port, 1.5 * full, int(1.5 * n), tokens)))
        row = results["overload"][label]
        print(f"overload, {label}: served {row['served']}, refused {row['refused']}; first token {row['first_token_mean']:.2f} s "
              f"(95%: {row['first_token_p95']:.2f}), finished 95%: {row['finished_p95']:.2f} s", flush=True)

    arguments.out.parent.mkdir(exist_ok=True)
    arguments.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
