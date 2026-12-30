# llm-serving-stack

A server for a language model, from the socket up: an HTTP API that streams tokens as they are decoded, a scheduler
that batches requests continuously, cancellation when a client goes away, a bounded waiting line that refuses
instead of stalling, and metrics. Standard library and PyTorch only, around a GPT trained in this repository, and
load-tested over real sockets.

![Tokens a second with 1, 4 and 16 slots; waiting times at the same load; tokens computed and received when
clients hang up; waiting times under overload with a bounded and an endless line](docs/overview.png)

On a laptop CPU, decoding 16 requests together serves 2,971 tokens a second, against 577 one at a time. When a
burst of 400 requests arrives at 32 a second, the mean wait for the first token is 16.7 seconds with one slot, 2.9
with four and 0.023 with sixteen. When 40% of clients hang up after five tokens, cancelling their requests saves 36%
of the tokens computed, and the clients who stay get their answers in 0.28 seconds on average in place of 0.62. At
one and a half times what the server can serve, a waiting line of 16 refuses 36% of requests at once and gives 95%
of the rest their first token within 0.38 seconds; an endless line refuses nobody and makes the slowest 5% wait more
than five seconds for theirs.

## Results

Every number is measured over real sockets: the load test starts the server as its own process and opens one
connection per request. Each request asks for 64 tokens, streamed. The model has 5.8 million parameters and runs on
four CPU threads.

**Capacity**, with every slot always busy: as many clients as slots, each asking again as soon as it is answered.

| Slots | Tokens a second | Requests a second |
|---|---|---|
| 1 | 577 | 9.0 |
| 4 | 1,475 | 23.1 |
| 16 | 2,971 | 46.4 |

**The same load, different numbers of slots.** 400 requests arrive at random moments, 32.5 a second on average,
which is 70% of what 16 slots can serve and more than 1 or 4 slots can:

| Slots | First token, mean | First token, slowest 5% | Finished, mean | Finished, slowest 5% |
|---|---|---|---|---|
| 1 | 16.7 s | 31.5 s | 16.8 s | 31.6 s |
| 4 | 2.86 s | 5.29 s | 3.03 s | 5.46 s |
| 16 | 0.023 s | 0.130 s | 0.32 s | 0.50 s |

**Clients that hang up.** 400 requests at 41.8 a second; 159 of the clients close the connection after five tokens.
The times are those of the clients who stayed:

| When a client leaves | Tokens computed | Tokens received | First token, mean | Finished, mean | Finished, slowest 5% |
|---|---|---|---|---|---|
| Its request is cancelled | 16,280 | 16,219 | 0.006 s | 0.28 s | 0.40 s |
| The work carries on | 25,600 | 16,219 | 0.256 s | 0.62 s | 0.91 s |

**Overload.** 600 requests at 69.6 a second, one and a half times what 16 slots can serve:

| Waiting line | Served | Refused with 429 | First token, mean | First token, slowest 5% | Finished, slowest 5% |
|---|---|---|---|---|---|
| At most 16 | 384 | 216 | 0.31 s | 0.38 s | 0.76 s |
| Endless | 600 | 0 | 2.70 s | 5.17 s | 5.54 s |

- **Batching multiplies throughput by 5.1** from 1 slot to 16, on the same four threads: one pass of the model for
  sixteen sequences costs far less than sixteen passes.
- **A request waits for a slot, not for a batch.** With 16 slots at 70% of capacity the first token arrives after 23
  milliseconds on average. With too few slots the line grows for as long as requests keep arriving, so the waits in
  the first two rows are those of this burst of 400 and would be longer for a longer one.
- **Cancelling pays twice.** The server that carries on computes all 25,600 tokens although only 16,219 are ever
  read. The one that cancels computes 16,280, and because the freed slots go to waiting requests, the clients who
  stay finish in less than half the time.
- **Refusing keeps the server usable.** Neither server can serve 69.6 requests a second. The one with a bounded line
  says so to 216 callers immediately and keeps everyone else's wait for a first token under half a second. The one
  with an endless line accepts everything, and the slowest 5% of its callers wait more than five seconds for a
  first token, a wait that would keep growing for as long as the overload lasts.
- **Answers do not depend on the batch.** Each request has its own seeded random generator, and tests check that a
  request gets the same tokens alone, among others, with 1, 3 or 8 slots, and over a socket.

The whole load test took three minutes. Training the model took 26 minutes on the laptop's GPU and reached a
validation loss of 1.64.

## How it works

```
clients --HTTP--> asyncio server --requests--> scheduler thread --batches--> engine (model + key-value cache)
        <--SSE---                <--tokens---
```

1. **The engine** ([`serving/engine.py`](serving/engine.py)) runs the model one token at a time for several
   sequences at once. It keeps each layer's attention keys and values per slot, so sequences of different lengths
   share a batch and a finished one can be replaced without touching the others. It is the engine of my
   [llm-inference-engine](https://github.com/Ajaykola7/llm-inference-engine) repository.
2. **The scheduler** ([`serving/scheduler.py`](serving/scheduler.py)) is one loop on its own thread. Each pass drops
   requests whose client has left or whose time is up, decodes one token for every running request in a single
   batch, and moves waiting requests into free slots. A request waits for a slot, never for another request to
   finish. Each request draws from its own seeded random generator, so its answer does not depend on what else is
   running.
3. **The HTTP server** ([`serving/http.py`](serving/http.py)) is written on asyncio streams: it parses the request,
   checks every field, and answers `POST /v1/completions` either at once or as server-sent events, one per token.
   Tokens are bytes and a character can span two of them, so text is sent only when it is complete.
4. **Cancellation.** While a request runs, the server watches its connection. If the client closes it, the request
   is cancelled and its slot is free on the scheduler's next pass.
5. **Backpressure.** The waiting line has a limit. When it is full the server answers 429 at once, with a
   `Retry-After` header, so that callers can back off.
6. **Stopping** takes no new connections, lets the scheduler finish the requests it has, sends their answers, and
   only then stops.
7. **Metrics** ([`serving/metrics.py`](serving/metrics.py)): counters and timing histograms at `GET /metrics` in the
   text format Prometheus reads.

## Limits

- **One process and one model on a CPU.** No GPU batching, no multiple workers, no model loading or swapping.
- **HTTP/1.1 with one request per connection,** no TLS and no authentication: it is meant to sit behind a proxy,
  and to be read.
- **A small model.** With 5.8 million parameters a decoding step is short, so the Python around it weighs more
  than it would around a large model.
- **Prompts are read one request at a time** when they are admitted, not batched together.
- **Timings were taken once,** on one laptop, with the clients on the same machine.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train the model, download `TinyStoriesV2-GPT4-train.txt` and
`TinyStoriesV2-GPT4-valid.txt` from
[TinyStories on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories) (about 2.2 GB) into
`../datasets/tinystories/download`.

```bash
python3 train.py                       # the model the server serves; about 25 minutes
python3 server.py --port 8000 --slots 16
curl -N localhost:8000/v1/completions -d '{"prompt": "Once upon a time", "max_tokens": 60, "stream": true}'
curl localhost:8000/metrics
python3 loadtest.py                    # every table above; starts its own servers
python3 scripts/plot.py
```

## Tests

26 tests. The scheduler, stepped by hand with a clock the test controls: one request getting the model's own answer;
batching never changing an answer with 1, 3 and 8 slots; waiting requests starting in order as slots free; stopping
at the end token; cancelling a running and a waiting request; a reused slot holding nothing of the old request;
timeouts; a full line refusing; a seed fixing the answer whatever else is running; prompts that fill the context;
choosing a token; the engine against the plain model. Parsing: a request, six kinds of bad request, the completion
fields and thirteen invalid bodies, response and event framing, the metrics text. Over real sockets: a completion
being the model's own answer; streaming sending the same text piece by piece; ten clients at once each getting
their own answer; refusals (404, 405, 400); health and metrics; a client that hangs up freeing its slot; the same
without cancelling; a full server answering 429; and stopping finishing what is running.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). TinyStories is by Eldan and Li (2023) and is not included. Continuous batching is from
Yu et al., "Orca" (2022).
