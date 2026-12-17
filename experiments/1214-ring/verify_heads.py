"""Exact first-32 top-five comparison across the three serving modes."""

import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import secrets
import time
from bench import doc, URL, NAMES, post_session

MODELS = dict(zip(("stock", "glp27", "bf"), NAMES))
PROMPTS = (
    "Write a function that tests parity.\ndef is_even(n):\n    return",
    "The westernmost of the five Great Lakes is Lake",
    "To resolve the failing test, the most likely change is to",
)


def probe(base, mode, prompt, length, cache_salt):
    body = dict(
        model=MODELS[mode],
        prompt=prompt,
        temperature=0,
        top_p=1,
        logprobs=5,
        max_tokens=length,
        cache_salt=cache_salt,
    )
    if not args.natural:
        body.update(ignore_eos=True, min_tokens=length)
    with post_session() as client:
        r = client.post(base + "/completions", json=body, timeout=150)
        r.raise_for_status()
        answer = r.json()
    assert answer["model"] == MODELS[mode]
    probs = answer["choices"][0]["logprobs"]["top_logprobs"]
    assert probs and all(len(p) == 5 for p in probs)
    assert len(probs) == length or args.natural
    return probs, answer["usage"]["prompt_tokens_details"]["cached_tokens"]


def emit(row):
    name = "/".join([str(row["size"]), row["mode"], row["run"]])
    encoded = json.dumps(
        row["probs"], sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    assert name not in scores
    scores[name] = [len(row["probs"]), hashlib.sha256(encoded).hexdigest()]


def tests():
    for i, n in enumerate((4113, 32768, 131072)):
        prompt = (
            doc(843 + i, n)[0]["messages"][0]["content"].split(
                "What is the final authorization"
            )[0]
            + "\n"
            + PROMPTS[i]
        )
        salt = secrets.token_hex(19)
        separate = {}
        for mode in MODELS if n < 100000 else ("stock",):
            time.sleep(args.cooldown)
            for warm in (False, True):
                out, hit = probe(URL + "/v1", mode, prompt, 32, cache_salt=salt)
                assert hit > 0 if warm else hit == 0
                assert separate.setdefault(mode, out) == out, (mode, n)
                emit(
                    dict(
                        size=n,
                        mode=mode,
                        hit=hit,
                        probs=out,
                        run="warm" if warm else "cold",
                    )
                )
        if n >= 100000:
            continue
        assert len({json.dumps(x, sort_keys=True) for x in separate.values()}) == 3
        time.sleep(args.cooldown)

        def once(mode):
            out, hit = probe(
                URL + "/v1", mode, prompt, 32, cache_salt=secrets.token_hex(16)
            )
            assert hit == 0 and out == separate[mode], mode
            return dict(size=n, mode=mode, hit=hit, probs=out, run="parallel")

        with cf.ThreadPoolExecutor(3) as pool:
            for row in pool.map(once, MODELS):
                emit(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--natural", action="store_true", help="Allow early end-of-sequence tokens"
    )
    parser.add_argument("--cooldown", type=float, default=15.0)
    args = parser.parse_args()
    assert args.cooldown >= 0
    scores = {}
    tests()
    assert len(scores) == 20
    if args.reference:
        ref = json.loads(args.reference.read_text())
        if scores != ref:
            changed = [
                k for k in sorted(set(scores) | set(ref)) if scores.get(k) != ref.get(k)
            ]
            raise SystemExit("Differences at " + ", ".join(changed))
    print(json.dumps(scores, indent=2, sort_keys=True))
