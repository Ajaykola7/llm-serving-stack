"""Continuous batching: one loop that decodes every running request together and starts waiting ones as slots free.

Each pass of the loop does three things. It drops requests whose client has gone or whose time is up, which frees
their slots at once. It runs one decoding step for all running requests in a single batch. And it moves waiting
requests into free slots, reading each prompt and producing its first token. A request never waits for another
request to finish, only for a slot.

The waiting line has a limit. When it is full a new request is refused immediately, so the caller can back off
instead of waiting for an answer that would come too late to be of use.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch

from .engine import Engine


@dataclass
class Request:
    prompt: List[int]
    max_tokens: int = 64
    temperature: float = 0.8
    top_k: int = 40
    seed: Optional[int] = None
    timeout: Optional[float] = None                 # seconds from arrival after which the request is ended
    sink: Optional[Callable] = None                 # called as sink("token", id) and sink("done", reason)
    id: int = 0
    tokens: List[int] = field(default_factory=list)
    reason: Optional[str] = None                    # stop, length, cancelled or timeout, once finished
    cancelled: bool = False
    arrived: float = 0.0
    started: Optional[float] = None
    first_token: Optional[float] = None
    finished: Optional[float] = None
    slot: Optional[int] = None


def choose(logits, request, generator):
    """The next token for one request: the most likely at temperature 0, else a draw from its top-k tokens."""
    if request.temperature == 0:
        return int(logits.argmax())
    logits = logits / request.temperature
    if request.top_k < len(logits):
        logits = logits.masked_fill(logits < logits.topk(request.top_k).values[-1], -float("inf"))
    return int(torch.multinomial(torch.softmax(logits, -1), 1, generator=generator))


class Scheduler:
    def __init__(self, model, end, slots=8, max_queue=64, metrics=None, clock=time.monotonic):
        self.engine, self.end, self.max_queue, self.metrics, self.clock = Engine(model, slots), end, max_queue, metrics, clock
        self.capacity = self.engine.capacity
        self.waiting = deque()
        self.running = {}                                                 # slot -> request
        self.generators = {}
        self.lock = threading.Condition()
        self.ids = itertools.count(1)
        self.thread, self.stopping = None, False
        self.steps = 0

    def submit(self, request):
        """Put a request in the waiting line. False if the line is full or the server is stopping."""
        with self.lock:
            if self.stopping or len(self.waiting) >= self.max_queue:
                self._count("rejected")
                return False
            request.id, request.arrived = next(self.ids), self.clock()
            self.waiting.append(request)
            self.lock.notify()
        return True

    def cancel(self, request):
        """Mark a request as no longer wanted; its slot is freed on the scheduler's next pass."""
        request.cancelled = True
        with self.lock:
            self.lock.notify()

    def depth(self):
        return len(self.waiting), len(self.running)

    def _count(self, name, amount=1):
        if self.metrics is not None:
            self.metrics.add(name, amount)

    def _finish(self, request, reason):
        request.reason, request.finished = reason, self.clock()
        if request.slot is not None:
            self.engine.release(request.slot)
            del self.running[request.slot]
            self.generators.pop(request.id, None)
            request.slot = None
        self._count(f"finished_{reason}")
        if self.metrics is not None and request.first_token is not None:
            self.metrics.observe("request_seconds", request.finished - request.arrived)
        if request.sink:
            request.sink("done", reason)

    def _gone(self, request, now):
        if request.cancelled:
            return "cancelled"
        if request.timeout is not None and now - request.arrived > request.timeout:
            return "timeout"
        return None

    def _took(self, request, token):
        """Record one chosen token; True if the request goes on."""
        if token == self.end:
            self._finish(request, "stop")
            return False
        now = self.clock()
        if request.first_token is None:
            request.first_token = now
            if self.metrics is not None:
                self.metrics.observe("first_token_seconds", now - request.arrived)
        request.tokens.append(token)
        self._count("tokens")
        if request.sink:
            request.sink("token", token)
        if len(request.tokens) >= request.max_tokens or int(self.engine.length[request.slot]) + 1 > self.capacity:
            self._finish(request, "length")
            return False
        return True

    def step(self):
        """One pass of the loop. Returns whether anything was running or waiting."""
        now = self.clock()
        with self.lock:
            for request in [r for r in self.waiting if self._gone(r, now)]:
                self.waiting.remove(request)
                self._finish(request, self._gone(request, now))
        for request in [r for r in self.running.values() if self._gone(r, now)]:
            self._finish(request, self._gone(request, now))
        active = sorted(self.running)
        if active:                                                        # one token for everything that is running
            last = torch.tensor([[self.running[s].tokens[-1]] for s in active])
            logits = self.engine.forward(last, slots=active)[:, -1].float()
            for row, slot in enumerate(active):
                request = self.running[slot]
                self._took(request, choose(logits[row], request, self.generators[request.id]))
        free = [s for s in range(len(self.engine.length)) if s not in self.running]
        while free:                                                       # start waiting requests in the free slots
            with self.lock:
                if not self.waiting:
                    break
                request = self.waiting.popleft()
            slot = free.pop(0)
            request.slot, request.started = slot, self.clock()
            if self.metrics is not None:
                self.metrics.observe("queue_seconds", request.started - request.arrived)
            self.running[slot] = request
            self.generators[request.id] = torch.Generator().manual_seed(request.seed if request.seed is not None else request.id)
            self.engine.release(slot)
            logits = self.engine.forward([request.prompt], slots=[slot])[0, -1].float()
            if not self._took(request, choose(logits, request, self.generators[request.id])):
                free.insert(0, slot)                                      # it ended with its first token: the slot is free again
        self.steps += 1
        return bool(self.running or self.waiting)

    def run(self):
        while True:
            busy = self.step()
            with self.lock:
                if self.stopping and not self.running and not self.waiting:
                    return
                if not busy:
                    self.lock.wait(timeout=0.05)

    def start(self):
        self.thread = threading.Thread(target=self.run, name="scheduler", daemon=True)
        self.thread.start()
        return self

    def stop(self, timeout=30.0):
        """Take no new requests, finish the ones in hand, and stop the loop."""
        with self.lock:
            self.stopping = True
            self.lock.notify()
        if self.thread is not None:
            self.thread.join(timeout)
