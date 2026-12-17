"""Exercise the actual mixin helpers with no vLLM or running requests."""

from pathlib import Path
from types import SimpleNamespace as Bag
import sys, types
from textwrap import dedent, indent
from types import SimpleNamespace as NS

try:
    import numpy  # noqa: F401
except ImportError:
    sys.modules["numpy"] = types.ModuleType("numpy")
if not __debug__ or len(sys.argv) != 3:
    raise SystemExit("Run python3 test_stream.py BASE_ROOT TRIAL_ROOT")
base = Path(sys.argv[1])
trial = Path(sys.argv[2])
mixin = "spark_ds41/spark_ds41/scheduler/mixin.py"
scheduler_path = "vllm/vllm/v1/core/sched/scheduler.py"
parent = base / mixin
import hashlib

for path, digest in {
    "spark_ds41/spark_ds41/scheduler/mixin.py": "00ee962855737412a0f7a0aa0079b0fb5835ff9385753dd71542772bf01aafc7",
    "vllm/vllm/v1/core/sched/scheduler.py": "544375f46feff106250c4b0be71fb3dbc518e4f3e3f5bd2216a169a96505bf0d",
}.items():
    assert hashlib.sha256((base / path).read_bytes()).hexdigest() == digest


def load(p):
    g = {}
    exec(compile(p.read_text(), str(p), "exec"), g)
    return g["SparkSchedulerMixin"]


def mk(c):
    x = c()
    x.scheduler_config = Bag(
        long_prefill_token_threshold=16192,
        align_prefill_chunks=True,
        async_scheduling=True,
    )
    x.prefill_yield = True
    x._needs_no_more_steps = lambda r: r.done
    x._last_prefill_step_at = None
    x._inflight_prefills = set()
    x.num_waiting_for_streaming_input = 0
    x.waiting = []
    x._pause_state = None
    x.max_num_running_reqs = 32
    x.running = []
    return x


def req(n=0, pre=False, done=False):
    return Bag(num_output_tokens=n, is_prefill_chunk=pre, done=done, request_id=str(n))


for cap in (8192,):
    a = mk(load(parent))
    b = mk(load(trial / mixin))
    count = 0
    for active in (True, False):
        a.prefill_yield = b.prefill_yield = active
        for rs in (
            [req(15)],
            [req(8), req(33, True)],
            [],
            [req(7)],
            [req(10, True)],
            [req(12, False, True), req(4)],
            [req(256)],
            [req(1)],
            [],
        ):
            a.running = b.running = rs
            _, *args, n = a._spark_begin_step_yield(16192, 16409)
            _, *other, m = b._spark_begin_step_yield(16192, 16409)
            assert n == m and args == other
            for start in (
                0,
                1,
                8,
                256,
                4095,
                4096,
                8191,
                16192,
                16384,
                131072,
                262143,
                262144,
                262145,
                524287,
                524288,
                1000012,
            ):
                old = a._context_aware_chunk_threshold(start, n)
                expected = (
                    min(cap, old)
                    if active
                    and any(
                        r.num_output_tokens >= 8
                        and not r.done
                        and not r.is_prefill_chunk
                        for r in rs
                    )
                    else old
                )
                assert b._context_aware_chunk_threshold(start, n) == expected
                assert (
                    b._spark_context_aware_chunk_threshold(
                        Bag(num_computed_tokens=start), 16192, n
                    )
                    == expected
                )
                for need in [
                    1,
                    1300,
                    4096,
                    8000,
                    8192,
                    16192,
                    16256,
                    32768,
                    1048576 - start,
                ]:
                    cut = b._aligned_prefill_chunk(start, need, n)
                    assert 0 < cut <= min(need, expected) and (
                        cut == need or (start + cut) % expected == 0
                    )
                    assert b._prefill_finishes_in_chunk(start, start + need, n) == (
                        cut == need
                    )
                    count += 1
    print("PASS", cap, count, "cases")

src = base / scheduler_path
lines = src.read_text().splitlines()


def excerpt(a, b):
    return dedent("\n".join(lines[a - 1 : b])) + "\n"


def scheduler(cap):
    scope = {}
    path = (
        trial / mixin
        if cap != 16192
        else base / mixin
    )
    exec(compile(path.read_text(), str(path), "exec"), scope)
    s = scope["SparkSchedulerMixin"]()
    exec("from __future__ import annotations\n" + excerpt(749, 768), scope)
    s._reserve_prefill_lookahead = types.MethodType(
        scope["_reserve_prefill_lookahead"], s
    )
    s.scheduler_config = NS(
        long_prefill_token_threshold=16192,
        align_prefill_chunks=True,
        enable_chunked_prefill=True,
        async_scheduling=True,
    )
    s.prefill_yield = True
    s._needs_no_more_steps = lambda r: False
    s._last_prefill_step_at = None
    s._inflight_prefills = set()
    s.num_waiting_for_streaming_input = 0
    s.waiting = []
    s._pause_state = None
    s.max_num_running_reqs = 32
    s.running = [NS(num_output_tokens=9, is_prefill_chunk=False)]
    s._spark_begin_step_yield(16192, 16409)
    s.dynamic_sd_lookup = None
    s.num_sampled_tokens_per_step = 1
    s.max_model_len = 1048576
    s.need_mamba_block_aligned_split = False
    s.num_prefill_lookahead = 1
    return s


def replay(extra=""):
    scope = {}
    src = (
        """def run(self, queue):
    _spark_runnable_decodes = 1
    long_prefill_token_threshold = 16192
    _spark_prefill_tokens_scheduled = 0
    _spark_step_prefill_token_cap = None
    prefill_scheduled = False
    scheduled_running_reqs = self.running
    token_budget = 16000
    counts = []
    for n in queue:
        request = NS(num_tokens=n,has_encoder_inputs=False)
        request_id = len(counts)
        request_token_budget = token_budget
        num_computed_tokens = 0
        pad_spec_decode = False
"""
        + indent(
            excerpt(1636, 1709) + extra + excerpt(1710, 1713) + excerpt(1715, 1760),
            "        ",
        )
        + """
        if pad_spec_decode:
            assert num_new_tokens == 1 + self.num_spec_tokens, (num_new_tokens,self.num_spec_tokens+1)
        _spark_prefill_tokens_scheduled += num_new_tokens
        token_budget -= num_new_tokens
        counts.append(num_new_tokens)
    return counts
"""
    )
    exec(src, {"NS": NS}, scope)
    return scope["run"]


if __name__ == "__main__":
    current = replay()
    source = (trial / "vllm/vllm/v1/core/sched/scheduler.py").read_text().splitlines()
    assert source[:1709] == lines[:1709] and source[1713:] == lines[1709:]
    guarded = replay(dedent("\n".join(source[1709:1713])) + "\n")
    for cap in (8192,):
        s = scheduler(cap)
        for d in (5, 30):
            s.num_spec_tokens = d
            assert s._context_aware_chunk_threshold(0, 1) == cap
            failed = []
            for rem in range(0, 2 * (d + 1) + 1):
                queue = (cap - rem, 1)
                try:
                    old = current(s, queue)
                except AssertionError:
                    failed.append(rem)
                else:
                    assert old == guarded(s, queue)
                new = guarded(s, queue)
                expected = [cap - rem] + ([d + 1] if rem >= d + 1 else [])
                assert new == expected
                assert sum(new) <= cap
                if rem < d + 1:
                    assert guarded(s, [1]) == [d + 1]
            assert failed == list(range(1, d + 1))
            print(
                f"cap {cap}, {d} draft positions. Original padding invariant failed with {min(failed)}..{max(failed)} free rows. Guard passes all sizes, deferring to the next step when necessary."
            )
