"""Serve the trained model over HTTP.

    python3 server.py --port 8000 --slots 16

    curl -N localhost:8000/v1/completions -d '{"prompt": "Once upon a time", "max_tokens": 60, "stream": true}'
    curl localhost:8000/metrics
"""

from __future__ import annotations

import argparse
import pathlib
import signal
import time

import torch

from serving.http import Running
from serving.model import load
from serving.tokenizer import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--slots", type=int, default=16, help="requests decoded together")
    parser.add_argument("--max-queue", type=int, default=64, help="requests that may wait; more are refused with 429")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for the model")
    parser.add_argument("--keep-computing-after-disconnect", action="store_true", help="for comparison: do not cancel when a client goes away")
    parser.add_argument("--weights", type=pathlib.Path, default=ROOT / "weights")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    model = load(arguments.weights / "model.pt")[0]
    tokenizer = Tokenizer.load(arguments.weights / "tokenizer.json")
    running = Running(model, tokenizer, arguments.slots, arguments.max_queue, arguments.port, not arguments.keep_computing_after_disconnect)
    print(f"serving on http://127.0.0.1:{running.port} with {arguments.slots} slots", flush=True)
    stop = []
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.append(True))
    while not stop:
        time.sleep(0.2)
    running.stop()
    print("stopped", flush=True)


if __name__ == "__main__":
    main()
