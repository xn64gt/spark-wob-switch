"""CPU exercise of pinned vLLM queue, cache, SWA retention, free, and lookup code."""

# ruff: noqa: F401,F821
# The extracted pinned definitions below use module imports and supply their own types.
from __future__ import annotations
import ast, weakref, itertools, hashlib, json
from dataclasses import dataclass, field
from collections.abc import Sequence
from types import SimpleNamespace as NS
from pathlib import Path
from typing import ClassVar, overload

here = Path(__file__).resolve().parent
import sys

if not __debug__ or len(sys.argv) != 3:
    raise SystemExit("Run python3 test_replay.py CANDIDATE_ROOT PATCHED_COORDINATOR")
base = Path(sys.argv[1]).resolve() / "vllm/vllm/v1/core"
updated_file = Path(sys.argv[2]).resolve()
assert (
    hashlib.sha256((base / "kv_cache_coordinator.py").read_bytes()).hexdigest()
    == "041082df2da5f87f1ff5aee863a837a362460459994ca72c9a389eff0a5a0550"
)
assert (
    hashlib.sha256(updated_file.read_bytes()).hexdigest()
    == "b23cfaeef280ff7cd52de97f07a29f1327d5e4f2760065ea5c8a797c7b369873"
)
BlockHashWithGroupId = BlockHash = bytes
MEDIUM_GPU = "GPU"
gc_untrack = lambda x: x
cdiv = lambda x, n: (x + n - 1) // n
round_down = lambda x, n: x // n * n


class Group(tuple):
    group_ids = property(lambda self: self[2])
    manager_cls = property(lambda self: self[0].manager_cls)


class MambaManager:
    pass


def extract(path, functions=(), classes=None):
    module = ast.parse(path.read_text())
    keep = []
    for n in module.body:
        if isinstance(n, ast.FunctionDef) and n.name in functions:
            keep.append(n)
        if isinstance(n, ast.ClassDef) and classes and n.name in classes:
            selection = classes[n.name]
            if selection is not None:
                n.body = [
                    k
                    for k in n.body
                    if isinstance(k, (ast.FunctionDef, ast.ClassDef))
                    and k.name in selection
                ]
                n.bases = [k for k in n.bases if k.id != "ABC"]
            keep.append(n)
    module.body = keep
    exec(compile(module, str(path), "exec"), globals())


extract(
    base / "kv_cache_utils.py",
    (
        "make_block_hash_with_group_id",
        "resolve_block_hashes",
        "trim_null_head",
        "null_head_len",
    ),
    {
        "BlockHashListWithBlockSize": None,
        "FreeKVCacheBlockQueue": None,
        "KVCacheBlock": None,
    },
)
extract(base.parent / "kv_cache_interface.py", ("get_reusable_prefix_length",))
extract(
    base / "block_pool.py", classes={"BlockHashToBlockMap": None, "BlockPool": None}
)
extract(
    base / "single_type_kv_cache_manager.py",
    classes={
        "SingleTypeKVCacheManager": (
            "Params",
            "cache_blocks",
            "cache_blocks_on_free",
            "pop_blocks_for_free",
            "prefix_cacheable",
            "prefix_replay_tokens",
            "reachable_block_mask",
        ),
        "FullAttentionManager": (
            "find_longest_cache_hit",
            "cache_blocks",
            "_cache_partial_tail_block",
        ),
        "SlidingWindowManager": (
            "Params",
            "cache_blocks",
            "pop_blocks_for_free",
            "prefix_cacheable",
            "prefix_replay_tokens",
            "reachable_block_mask",
            "find_longest_cache_hit",
            "_resolve_decode_frontier_boundaries",
        ),
    },
)
SingleTypeKVCacheManager.supports_fine_grained_hash_lookup = False
SingleTypeKVCacheManager.retains_longer_hit = False
FullAttentionManager.supports_fine_grained_hash_lookup = True
# Bounded groups have no hashes on the ordinary replay path. They enforce the 128-token replay floor.
RequestStatus = NS(FINISHED_STOPPED=1, FINISHED_LENGTH_CAPPED=2)
extract(
    base.parents[3] / "spark_ds41/spark_ds41/model/ced_cache.py",
    ("_eligible", "install_prefix_restore"),
    {"CEDWindowManager": None},
)
Replay = CEDWindowManager


def coordcls(path):
    extract(
        path,
        classes={
            "KVCacheCoordinator": ("cache_blocks", "free"),
            "HybridKVCacheCoordinator": (
                "get_num_cacheable_tokens",
                "find_longest_cache_hit",
                "_cache_hit_alignment_tokens",
            ),
        },
    )
    return HybridKVCacheCoordinator


stock = coordcls(base / "kv_cache_coordinator.py")
candidate = coordcls(updated_file)


def mgr(pool, cls, gid, blocks):
    m = cls()
    opt = (
        {"sliding_window": 128, "bounded_replay": cls is Replay}
        if cls != FullAttentionManager
        else {}
    )
    if cls is Replay:
        opt.update(replay_tokens=128)
    m.scheduler_block_size = 256
    m.num_retained_tokens = 127
    m.manager_config = NS(manager_cls=cls, params=cls.Params(**opt))
    m.kv_cache_group_id = gid
    m.req_to_blocks = {"r": pool.get_new_blocks(blocks)}
    m.num_cached_block = {}
    m._partial_hit_reqs = {}
    m.block_pool = pool
    m.enable_caching = True
    m.dcp_world_size = 1
    m.cache_hit_alignment_tokens = 256
    m.block_size = m.group_block_size = 256 if cls is FullAttentionManager else 128
    m._req_retained_blocks = {}
    m._req_decode_frontier_blocks = {}
    m._req_last_chain_node = {}
    m._block_prefix_chain = {}
    return m


def hashes(mode, count):
    # Synthetic per-mode hash sequences. Upstream lookup and group suffixes are unchanged.
    out = []
    h = mode.encode()
    for i in range(count):
        h = hashlib.sha256(h + i.to_bytes(2, "little")).digest()
        out.append(h)
    return out


def check_queue(pool):
    q = pool.free_block_queue
    cursor = q.fake_free_list_head
    seen = set()
    while cursor.next_free_block is not q.fake_free_list_tail:
        prev, cursor = cursor, cursor.next_free_block
        assert cursor.prev_free_block is prev and cursor.ref_cnt == 0
        assert cursor.block_id not in seen
        seen.add(cursor.block_id)
    assert q.fake_free_list_tail.prev_free_block is cursor
    assert len(seen) == q.num_free_blocks == pool.get_num_free_blocks()
    assert seen == {b.block_id for b in pool.blocks if not b.is_null and b.ref_cnt == 0}


def run(cls, p, extra=1, interval=8192, occupy=False, mode="stock", evictions=1):
    # Final scheduling event caches p+extra tokens (extra may differ from output length).
    blocks = cdiv(p + extra, 256)
    pool = BlockPool(9 * blocks + 32, True, 128)
    total = pool.get_num_free_blocks()
    c = cls()
    c.enable_partial_hash_hits = False
    c.prefix_replay_tokens = 128
    c.retention_interval = interval
    c.scheduler_block_size = 256
    c.block_pool = pool
    c.single_type_managers = [
        mgr(pool, typ, i, blocks if typ is FullAttentionManager else 2 * blocks)
        for i, typ in enumerate((FullAttentionManager, SlidingWindowManager, Replay))
    ]
    c.kv_cache_config = NS(kv_cache_groups=c.single_type_managers)
    c.attention_groups = [
        Group((m.manager_config, m.block_size, [i]))
        for i, m in enumerate(c.single_type_managers[:2])
    ]
    r = NS(
        request_id="r",
        num_prompt_tokens=p,
        block_hashes=hashes(mode, 2 * blocks),
        shared_prefix_boundary=0,
    )
    r.status = 1
    r.num_computed_tokens = p + extra
    r.num_tokens = p
    r.sampling_params = NS(prompt_logprobs=None)
    r.num_preemptions = 0
    r.get_max_cache_hit_length = (
        lambda bound: min(p - 1, bound) if bound is not None else p - 1
    )
    regular = lambda req, bound=None: c.find_longest_cache_hit(
        req.block_hashes, min(p - 128, bound) if bound is not None else p - 128, p
    )
    km = NS(
        enable_caching=True,
        enable_kv_cache_events=False,
        coordinator=c,
        get_computed_blocks=regular,
        get_num_cached_tokens=lambda req: regular(req)[1],
        prefix_cache_lookup_enabled=lambda req: True,
        create_kv_cache_blocks=lambda x: x,
    )
    install_prefix_restore(NS(kv_cache_manager=km, connector=None), prefix_extend=False)
    # Add older idle cache blocks to model a queue which has seen earlier requests.
    # Their metadata contains independent hashes and is fully evictable.
    if occupy:
        prior = pool.get_new_blocks(160)
        pool.cache_full_blocks(
            NS(block_hashes=hashes("unrelated", 160)), prior, 0, 160, 128, 8
        )
        pool.free_blocks(prior)
    c.cache_blocks(r, p)
    c.cache_blocks(r, p + extra)
    m = c.single_type_managers[1]

    # Prior sliding-window pages have already returned to the pool during decoding.
    def remove_skipped(manager):
        items = manager.req_to_blocks["r"]
        skipped = (p + extra - 127) // manager.block_size
        pool.free_blocks(items[:skipped])
        items[:skipped] = [pool.null_block] * skipped

    remove_skipped(m)
    remove_skipped(c.single_type_managers[2])
    target = (p - 128) // 256 * 256

    def hit(ident=mode):
        replay = NS(**vars(r))
        replay.block_hashes = hashes(ident, 2 * blocks)
        replay.request_id = "s"
        observed = km.get_num_cached_tokens(replay)
        assert observed == km.get_computed_blocks(replay)[1]
        return observed

    assert hit() == target, (p, hit(), target)
    used = []
    if occupy:
        # Consume unallocated slots so cached blocks can actually face eviction.
        # The first cache entries at this point are the already-freed SWA pages.
        q = pool.free_block_queue
        sz = 0
        cursor = q.fake_free_list_head.next_free_block
        while cursor is not q.fake_free_list_tail and cursor.block_hash is None:
            sz += 1
            cursor = cursor.next_free_block
        used.extend(pool.get_new_blocks(sz))
    c.free(r)
    target = (p - 1) // 256 * 256 if 1 <= p % 256 and p % 256 + extra < 127 else target
    assert hit() == target, (hit(), target, p)
    check_queue(pool)
    assert pool.get_num_free_blocks() == total - len(used)
    for alt in ("stock", "glp", "blackfrost", "other-salt"):
        if alt != mode:
            assert hit(alt) == 0
    # Allocate through the chosen number of cached evictions, then recheck lookup.
    q = pool.free_block_queue
    sz = 0
    cursor = q.fake_free_list_head.next_free_block
    while cursor is not q.fake_free_list_tail and cursor.block_hash is None:
        sz += 1
        cursor = cursor.next_free_block
    used.extend(pool.get_new_blocks(sz + evictions))
    observed = hit()
    check_queue(pool)
    used.extend(pool.get_new_blocks(pool.get_num_free_blocks()))
    assert pool.get_num_free_blocks() == 0 and hit() == 0 and len(used) == total
    pool.free_blocks(used)
    check_queue(pool)
    return observed


if __name__ == "__main__":
    rows = json.loads((here / "observed.json").read_text())
    prev = sum(p - h for p, h in rows)
    for busy in (False, True):
        for ev in (1, 8, 64) if busy else (1,):
            parent = [run(stock, p, occupy=busy, evictions=ev) for p, h in rows]
            updated = [run(candidate, p, occupy=busy, evictions=ev) for p, h in rows]
            assert parent == [h for p, h in rows], (parent, rows)
            assert updated == [(p - 1) // 256 * 256 for p, h in rows], (updated, rows)
            now = sum(p - h for (p, orig), h in zip(rows, updated))
            print(
                f"extra idle history={busy}, cached evictions={ev}: matched parent 32/32, improved={sum(a != b for a, b in zip(parent, updated))}, uncached {prev} -> {now} (CPU simulation)"
            )
    tested = 0
    for p in (16384, 24576, 32768, 65536):
        for offset in (-12, -2, -1, 0, 1, 2, 64, 125, 128, 255):
            for extra in (0, 1, 4, 32, 256):
                mode = ("stock", "glp", "blackfrost")[tested % 3]
                par = run(
                    stock, p + offset, extra=extra, occupy=True, mode=mode, evictions=16
                )
                new = run(
                    candidate,
                    p + offset,
                    extra=extra,
                    occupy=True,
                    mode=mode,
                    evictions=16,
                )
                assert new >= par, (p, offset, extra, par, new)
                tested += 1
    print(
        f"{tested} additional paired inputs, independently salted lookups missed, queue integrity held and full pool reallocation succeeded for both implementations."
    )
    print(
        "No GPU computation, request tokenizer, model alias handling or output parity tested here."
    )
