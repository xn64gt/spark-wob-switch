#!/usr/bin/env python3
"""Measure time to first streamed text, separating warm switches from cold visits."""
import argparse
import http.client
import json
import os
import secrets
import statistics
import time
from urllib.parse import urlsplit

from materialize import require
from verify import MODELS


def sample(conn, path, model, prompt):
    headers = {'Content-Type': 'application/json'}
    if key := os.getenv('SPARK_API_KEY'):
        headers['Authorization'] = 'Bearer ' + key
    body = json.dumps(dict(model=model, prompt=prompt, max_tokens=5, temperature=0,
                           stream=True, stream_options={'include_usage': True}))
    first = None
    usage = None
    done = False
    start = time.perf_counter()
    conn.request('POST', path, body, headers)
    with conn.getresponse() as reply:
        require(reply.status == 200, f'HTTP {reply.status}')
        for line in reply:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                done = True
                continue
            event = json.loads(data)
            require(event.get('model') == model, 'wrong response model')
            if first is None and event.get('choices') and event['choices'][0].get('text'):
                first = time.perf_counter()
            usage = event.get('usage') or usage
    require(first is not None and done and usage, 'expected streaming text and usage')
    return (first - start) * 1000, (usage.get('prompt_tokens_details') or {}).get('cached_tokens')


def measure(base, rounds, lines):
    url = urlsplit(base)
    require(url.scheme in ('http', 'https') and url.hostname and not url.username, 'invalid base URL')
    cls = http.client.HTTPSConnection if url.scheme == 'https' else http.client.HTTPConnection
    conn = cls(url.hostname, url.port, timeout=90)
    path = url.path.rstrip('/') + '/completions'
    samples = {'first visit': [], 'repeat': [], 'revisit after switch': []}
    names = list(MODELS.values())
    try:
        for i in range(rounds):
            prompt = secrets.token_hex(8) + '\n' + 'The blue lake is smooth and clear.\n' * lines
            prompt += 'def square(x):\n    return x'
            a, b, c = (names[(i + j) % 3] for j in range(3))
            seen = set()
            previous = None
            for model in (a, a, b, b, c, c, a, c, b, a):
                delay, cached = sample(conn, path, model, prompt)
                label = ('first visit' if model not in seen else
                         'repeat' if model == previous else 'revisit after switch')
                samples[label].append((delay, cached))
                seen.add(model)
                previous = model
    finally:
        conn.close()
    for label, values in samples.items():
        times, hits = zip(*values)
        cached = [n for n in hits if n is not None]
        print(label, 'n', len(times), 'median ms', round(statistics.median(times), 2),
              'median cached tokens', statistics.median(cached) if cached else 'unreported')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--lines', type=int, default=12)
    args = parser.parse_args()
    require(args.rounds > 0 and args.lines > 0, 'positive rounds and lines required')
    measure(args.base_url, args.rounds, args.lines)
