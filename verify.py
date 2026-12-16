#!/usr/bin/env python3
"""Run deterministic probes against a running server. No changes to the server."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
import secrets
from threading import Barrier
from urllib.request import Request, urlopen

from materialize import SHA256, require

STOCK = 'deepseek-v4.1-flash'
MODELS = {'stock': STOCK, 'glp27': STOCK + '-weightless', 'bf': STOCK + '-blackfrost'}
PROMPTS = ('Write a function that tests parity.\ndef is_even(n):\n    return',
           'The westernmost of the five Great Lakes is Lake',
           'To resolve the failing test, the most likely change is to')


def call(base, path, body=None):
    headers = {'Content-Type': 'application/json'}
    if key := os.getenv('SPARK_API_KEY'):
        headers['Authorization'] = 'Bearer ' + key
    data = json.dumps(body).encode() if body is not None else None
    req = Request(base.rstrip('/') + '/' + path, data, headers)
    with urlopen(req, timeout=90) as reply:
        return json.load(reply)


def probe(base, mode, prompt, length=1, **extra):
    body = dict(model=MODELS[mode], prompt=prompt, temperature=0, top_p=1,
                logprobs=5, max_tokens=length, **extra)
    result = call(base, 'completions', body)
    require(result['model'] == MODELS[mode], f'wrong model for {mode}')
    probs = result['choices'][0]['logprobs']['top_logprobs']
    require(probs and all(len(row) == 5 for row in probs), 'top five logprobs required')
    cached = (result['usage'].get('prompt_tokens_details') or {}).get('cached_tokens')
    return probs, cached


def run(base, strict=False, stress=False):
    listed = {item['id'] for item in call(base, 'models')['data']}
    require(set(MODELS.values()) <= listed, 'missing model ID')
    reference = json.loads(Path(__file__).with_name('reference.json').read_text())
    alone = {}
    for mode in ('stock', 'bf', 'glp27', 'bf', 'stock'):
        scores = [probe(base, mode, p)[0][0] for p in PROMPTS]
        require(alone.setdefault(mode, scores) == scores, f'{mode} changed after switch')
        if strict:
            require(scores == reference[mode], f'{mode} differs from the standalone reference')
    require(len({json.dumps(row, sort_keys=True) for row in alone.values()}) == 3,
            'at least two names produced identical distributions on every prompt')
    flags = {'spark_wob_1214': SHA256, 'weightless_steer': True}
    require(probe(base, 'stock', PROMPTS[0], vllm_xargs=flags)[0][0] == alone['stock'][0],
            'internal flags changed stock output')
    print('PASS model IDs, repeated switches, distinct distributions and stock isolation')
    if strict:
        print('PASS exact standalone top-five matches for all nine probes')
    if not stress:
        return

    prefix = secrets.token_hex(8) + '\n' + 'The blue lake is smooth and clear.\n' * 900 + PROMPTS[0]
    baseline = {}
    for mode in MODELS:
        out, hit = probe(base, mode, prefix, 24)
        require(hit == 0, f'{mode} expected a cold prefix, got {hit}')
        baseline[mode] = out
    for warm, order in [(True, list(MODELS)), (False, ['bf', 'stock', 'glp27', 'bf', 'stock', 'glp27'])]:
        gate = Barrier(len(order))

        def concurrent(mode):
            extra = {} if warm else {'cache_salt': secrets.token_hex(12)}
            gate.wait(timeout=15)
            out, hit = probe(base, mode, prefix, 24, **extra)
            require(hit is not None and (hit > 0 if warm else hit == 0),
                    f'{mode} unexpected cached token count {hit}')
            require(out == baseline[mode], f'{mode} concurrent logprobs changed')

        with ThreadPoolExecutor(len(order)) as pool:
            list(pool.map(concurrent, order))
    print('PASS cold separation, warm reuse and concurrent uncached requests')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--strict', action='store_true', help='exact match to standalone TP4 samples')
    parser.add_argument('--stress', action='store_true', help='long prefills, cache checks and concurrency')
    args = parser.parse_args()
    run(args.base_url, args.strict, args.stress)
