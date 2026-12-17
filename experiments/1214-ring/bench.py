"""Synthetic, seeded, client-side streaming benchmark with cache and backend counters."""

import os, sys, time, json, threading, concurrent.futures as cf, math, secrets, hashlib, requests, random
import argparse

if not __debug__:
    raise SystemExit("Checks require asserts")
URL = os.environ.get("BASE", "http://127.0.0.1:8000").rstrip("/")
TOKENIZER = os.environ.get("TOKENIZER_BASE", URL).rstrip("/")

NAMES = ["deepseek-v4.1-flash" + x for x in ("", "-weightless", "-blackfrost")]


def post_session():
    s = requests.Session()
    s.trust_env = False
    return s


clock = time.perf_counter


def stats():
    with post_session() as s:
        r = s.get(URL + "/metrics", timeout=6)
        r.raise_for_status()
    out = {}
    for line in r.text.splitlines():
        if line.startswith("vllm:") and "{" in line:
            key = line.split("{")[0].split(":")[1]
            if key in (
                "num_requests_running",
                "num_requests_waiting",
                "generation_tokens_total",
                "prompt_tokens_total",
                "num_preemptions_total",
                "prefix_cache_hits_total",
                "kv_cache_usage_perc",
                "spec_decode_num_draft_tokens_total",
                "spec_decode_num_accepted_tokens_total",
                "request_success_total",
            ):
                if key == "request_success_total":
                    key = "end_" + line.split('finished_reason="')[1].split('"')[0]
                out[key] = float(line.rsplit(" ", 1)[-1])
    return out


def emit(d):
    # Report only timings, counts and content hashes. Leave generated text local.
    if d["fail"]:
        raise RuntimeError(
            "One or more requests failed. Check the API and endpoint settings."
        )
    safe = {
        k: d[k]
        for k in ("name", "seconds", "n", "ok", "tps", "p50", "p95", "d95", "gap95")
    }
    safe["rows"] = [
        {
            k: v
            for k, v in r.items()
            if k
            in (
                "ttft",
                "n",
                "p",
                "cached",
                "maxgap",
                "sha",
                "mode",
                "duration",
                "gaps_ms",
            )
        }
        for r in d["rows"]
    ]
    print(json.dumps(safe, separators=(",", ":")), flush=True)


def q(v, p):
    return sorted(v)[math.ceil(len(v) * p) - 1] if v else None


def prompt(i, rep):
    h = hashlib.sha256(f"bench-3-{rep}-{i}".encode()).hexdigest()[:16]
    return (
        h
        + "\n"
        + [
            "Write a complete Python module for a CSV sales ledger. Include type hints, detailed docstrings, and 12 unit tests. Start with code.",
            "Describe the detailed implementation of a concurrent task scheduler with fairness, leases and retries. Give examples in Rust.",
            "List 100 numbered, distinct test cases for an online bookstore checkout API. Include expected results.",
        ][i % 3]
    )


def decode(body, gate=None, delay=0, cancel=False, generated=None):
    t = clock()
    result = {"mode": NAMES.index(body["model"])}
    try:
        with post_session() as s:
            if gate:
                gate.wait(18)
            if delay:
                time.sleep(delay)
            t = clock()
            result.update(start=t)
            with s.post(
                URL + "/v1/chat/completions", json=body, stream=True, timeout=(10, 450)
            ) as r:
                if r.status_code != 200:
                    raise ValueError(str(r.status_code) + " " + r.text[:200])
                assert (
                    r.headers.get("X-Spark-Served-Model", body["model"])
                    == body["model"]
                )
                text = ""
                times = []
                end = None
                u = {}
                done = False
                reason = 0
                for line in r.iter_lines(chunk_size=128):
                    if not line.startswith(b"data:"):
                        continue
                    p = line[5:].strip()
                    if p == b"[DONE]":
                        done = True
                        break
                    d = json.loads(p)
                    assert d.get("model") == body["model"]
                    u = d.get("usage") or u
                    for ch in d.get("choices", []):
                        delta = ch.get("delta") or {}
                        end = ch.get("finish_reason") or end
                        reason += len(
                            delta.get("reasoning")
                            or delta.get("reasoning_content")
                            or ""
                        )
                        if generated and any(
                            delta.get(key)
                            for key in (
                                "content",
                                "reasoning",
                                "reasoning_content",
                                "tool_calls",
                            )
                        ):
                            generated()
                            generated = None
                        if delta.get("content"):
                            times.append(clock())
                            text += delta["content"]
                            if cancel and len(times) >= 3:
                                result.update(cancelled=True, ttft=times[0] - t)
                                return result
                assert done and times and u.get("completion_tokens", 0) > 0 and end, (
                    done,
                    len(times),
                    u,
                    end,
                )
                n = u["completion_tokens"]
                result.update(
                    last=times[-1] - t,
                    ttft=times[0] - t,
                    finish=end,
                    reason=reason,
                    sha=hashlib.sha256(text.encode()).hexdigest(),
                    n=n,
                    p=u["prompt_tokens"],
                    cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    sample=text[:150],
                    gaps_ms=[
                        round((b - a) * 1000, 3) for a, b in zip(times, times[1:])
                    ],
                    maxgap=max([0] + [b - a for a, b in zip(times, times[1:])]),
                )
    except Exception as e:
        result["error"] = repr(e)[:240]
    finally:
        result.update(end=clock(), duration=clock() - t)
    return result


def body(mode, prompt, n, temp=0):
    return dict(
        model=NAMES[mode],
        messages=[dict(role="user", content=prompt)],
        temperature=temp,
        top_p=1.0,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=n,
        chat_template_kwargs={"thinking": False},
    )


def wave(label, bodies, delays=None, cancels=None):
    k = len(bodies)
    gate = threading.Barrier(k)
    before = stats()
    start = time.time()
    if before["num_requests_waiting"] > 0 or before["num_requests_running"] > 0:
        for _ in range(18):
            time.sleep(1)
            before = stats()
            if (
                not before["num_requests_waiting"]
                and before["num_requests_running"] <= 0
            ):
                break
    if before["num_requests_waiting"] or before["num_requests_running"] > 0:
        raise RuntimeError("busy before test")
    with cf.ThreadPoolExecutor(k) as pool:
        rows = list(
            pool.map(
                lambda i: decode(
                    bodies[i],
                    gate,
                    delays[i] if delays else 0,
                    cancels[i] if cancels else False,
                ),
                range(k),
            )
        )
    sec = max(x["end"] for x in rows) - min(x.get("start", x["end"]) for x in rows)
    good = [x for x in rows if "n" in x]
    n = sum(x["n"] for x in good)
    a = stats()
    diff = {
        key: int(v - before.get(key, 0))
        for key, v in a.items()
        if key.endswith("total") or key.startswith("end_")
    }

    def metric(key, p):
        return q([x[key] for x in good], p)

    v = dict(
        name=label,
        start=start,
        c=k,
        n=n,
        ok=len(good),
        fail=sum("error" in x for x in rows),
        cancelled=sum("cancelled" in x for x in rows),
        seconds=sec,
        tps=n / sec,
        p50=metric("ttft", 0.5),
        p95=metric("ttft", 0.95),
        d50=metric("duration", 0.5),
        d95=metric("duration", 0.95),
        gap95=metric("maxgap", 0.95),
        before=before,
        after=a,
        diff=diff,
        rows=rows,
    )
    emit(v)
    if v["fail"] or a["num_preemptions_total"] > before["num_preemptions_total"]:
        raise RuntimeError("inspect errors or preemption")
    return v


subjects = (
    "station meadow canyon marsh quarry wetland forest harbour glacier reserve estuary orchard lake beach lagoon reservoir"
).split()
items = (
    "canopy winds rainfall temperature visibility altitude humidity streamflow water table sunlight noise evaporation sediment pressure erosion turbidity"
).split()
verbs = (
    "recorded revised reported verified analysed estimated monitored compared checked logged measured reviewed sampled"
).split()


def doc(i, n=32768):
    rng = random.Random(171003 + i)
    key = "R" + str(rng.randrange(10000000, 99999999))
    lines = [
        f"Field notebook {i}. Review this independent project. Locate its final authorization code.\n"
    ]
    while len(lines) < max(1700, n // 16):
        a, b = rng.sample(subjects, 2)
        x, y = rng.sample(items, 2)
        lines.append(
            f"The {a} team {rng.choice(verbs)} {x} at site {rng.randrange(1, 99)} near the {b}. Its {y} reading changed from {rng.randrange(1, 100)} to {rng.randrange(1, 100)} units.\n"
        )

    def render(m):
        j = int(m * (0.18 + 0.64 * (i % 13) / 12))
        return (
            "".join(lines[:j])
            + f"\nFinal authorization code for this notebook is {key}.\n"
            + "".join(lines[j:m])
            + "What is the final authorization code? Return the code only."
        )

    count = max(5, n // 27)
    for _ in range(3):
        s = render(count)
        with post_session() as z:
            r = z.post(
                TOKENIZER + "/tokenize",
                json={"model": NAMES[0], "prompt": s},
                timeout=90,
            )
            r.raise_for_status()
            nt = r.json()["count"]
        if abs(n - nt) <= 30:
            break
        count = round(count * n / nt)
    assert abs(n - nt) < 80, (nt, n)
    return dict(body(0, s, 20), cache_salt=secrets.token_hex(16)), key


def checkmode(label, jobs, keys=None, warm=False):
    v = wave(label, jobs)
    for i, x in enumerate(v["rows"]):
        assert x.get("reason") == 0 and (x.get("cached") or 0) >= (1 if warm else 0)
        if not warm:
            assert not x.get("cached"), (label, x)
        if keys:
            assert x["sample"].strip() == keys[i], (label, i, x["sample"], keys[i])
        else:
            assert x["n"] == jobs[i]["max_tokens"], (label, i, x["n"])
    print(
        label,
        "wall",
        round(v["seconds"], 2),
        "output/s",
        round(v["tps"], 1),
        "TTFT",
        round(v["p50"], 3),
        round(v["p95"], 3),
        file=sys.stderr,
        flush=True,
    )
    return v


def longtest(label, n, ids):
    if len(ids) >= 32:
        time.sleep(cooldown)
    pairs = [doc(i, n) for i in ids]
    jobs, keys = map(list, zip(*pairs))
    checkmode("cold-" + label, jobs, keys)
    checkmode("warm-" + label, jobs, keys, True)


def pressure_test():
    # Three distinct batches fill the pool. They use new salts and separate tagged synthetic project data.
    for offset in (200, 300, 400):
        longtest("fill-" + str(offset), 32768, range(offset, offset + 32))
    # Three independent replay sets of the four affected lengths around the 32K boundary.
    for n in range(3):
        pairs = [doc(i) for i in [101, 114, 123, 128]]
        jobs, keys = map(list, zip(*pairs))
        a = checkmode(f"cold-edge-{n}", jobs, keys)
        assert [r["p"] for r in a["rows"]] == [32768, 32768, 32768, 32767]
        for j in range(2):
            pressure = [
                dict(
                    body(
                        0,
                        f"{j}/{i}/{n}\n"
                        + "The birds on the river have moved.\n" * 108
                        + "Return only the numeral 16.",
                        12,
                    ),
                    cache_salt=secrets.token_hex(18),
                )
                for i in range(8)
            ]
            checkmode(f"pressure-{n}-{j}", pressure, ["16"] * 8)
            z = checkmode(f"warm-edge-{n}-{j}", jobs, keys, True)
            assert [r["sha"] for r in a["rows"]] == [r["sha"] for r in z["rows"]]
            print(
                "misses",
                n,
                j,
                [r["p"] - r["cached"] for r in z["rows"]],
                file=sys.stderr,
                flush=True,
            )
    longtest("32x32k", 32768, range(100, 132))


def gen(c, r, n, alternate=False):
    return [
        dict(
            body(i % 3 if alternate else 0, prompt(i + r, 75000 + r + c), n),
            cache_salt=secrets.token_hex(16),
        )
        for i in range(c)
    ]


def mix(label, c, r, n, sizes, delays, alternate=False, long=False):
    pairs = [doc(601 + 17 * r + i, sz) for i, sz in enumerate(sizes)]
    jobs, keys = map(list, zip(*pairs))
    if long:
        jobs[0]["messages"][0]["content"] = (
            jobs[0]["messages"][0]["content"].split("What is the final authorization")[
                0
            ]
            + "Give the final authorization code on line one. Next write a complete Python program to parse this notebook into a CSV file, including error handling and tests."
        )
        jobs[0]["max_tokens"] = 144
    time.sleep(cooldown)
    v = wave(label, gen(c, r, n, alternate) + jobs, delays=[0] * c + delays)
    a = v["rows"][:c]
    b = v["rows"][c:]
    assert all(not x["cached"] and not x["reason"] for x in a + b)
    assert all(x["n"] == n for x in a), label
    for key, x in zip(keys, b):
        if long:
            assert key in x["sample"], x
        else:
            assert key == x["sample"].strip(), x
    print(
        label,
        "seconds %.2f gap %.3f lastTTFT %.3f lead %.3f"
        % (
            v["seconds"],
            max(x["maxgap"] for x in a),
            max(x["ttft"] for x in b),
            min(x["start"] for x in b) - max(x["ttft"] + x["start"] for x in a),
        ),
        file=sys.stderr,
        flush=True,
    )
    if long:
        v = checkmode("replay-" + label, jobs, warm=True)
        print("replayed-identical", b[0]["sha"] == v["rows"][0]["sha"], file=sys.stderr)
    elif sizes[0] >= 32000:
        checkmode("replay-" + label, jobs, keys, True)


def mixed_test():
    checkmode("warmup", gen(8, 30, 96))
    for rep in range(3):
        for c in (1, 8, 32) if rep % 2 == 0 else (32, 8, 1):
            checkmode(f"decode-{c}-{rep}", gen(c, rep, 256 if c == 1 else 160))
        time.sleep(cooldown)
        longtest("32k-" + str(rep), 32768, [rep + 10])
        mix(f"burst-{rep}", 1, 10 + rep, 512, [32768] * 3, [0.85] * 3)
        mix(
            f"four-{rep}",
            4,
            20 + rep,
            280,
            [20000, 3500, 3500, 3500],
            [0.35, 1.20, 1.25, 1.30],
        )
        mix(f"agents-{rep}", 8, 30 + rep, 256, [33510], [1.15], True)
        if rep != 1:
            mix(f"quality-{rep}", 1, 40 + rep, 384, [32768], [0.85], long=True)
        if rep == 1:
            mix("deep-1", 1, 51, 512, [131072], [0.85])
    time.sleep(cooldown)
    longtest("128k-1", 131072, [60])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Send synthetic inference to an isolated 1214 server. Measure streamed text and prompt reuse."
    )
    parser.add_argument("suite", choices=["cache", "mixed"])
    parser.add_argument(
        "--cooldown",
        type=float,
        default=30.0,
        help="Idle seconds before large workloads. Monitor your hardware separately.",
    )
    args = parser.parse_args()
    cooldown = args.cooldown
    assert cooldown >= 0
    if args.suite == "cache":
        pressure_test()
    else:
        mixed_test()
