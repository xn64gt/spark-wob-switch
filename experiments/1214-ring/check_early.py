"""Check a pinned attention overlay on CPU. Run on trusted source files."""
import ast
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace


def check_source(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != "56588e081ae2b676b0b4eda9e4c1bb362ad9adf650b2b1e9f3e0b0916456583a":
        raise SystemExit("Expected the result of applying early.patch to the pinned integration")
    names = {"_FULL_SP_STOP", "_SITE_GLP_LAYERS", "_full_sp_stop", "stock_sp_prefill"}
    nodes = []
    for obj in ast.parse(raw).body:
        if isinstance(obj, ast.Assign):
            if getattr(obj.targets[0], "id", None) in names:
                nodes.append(obj)
        elif isinstance(obj, ast.FunctionDef) and obj.name in names:
            nodes.append(obj)
    ns = dict(ContextVar=ContextVar, contextmanager=contextmanager)
    assert len(nodes) == 4
    exec(compile(ast.Module(nodes, []), str(path), "exec"), ns)
    return ns["_FULL_SP_STOP"], ns["stock_sp_prefill"]


def dispatch(path):
    stop, scope = check_source(path)
    base = dict(layers=set(range(11, 38)), hook_point="hc_fold_pre_engram", capture_enabled=None)
    for case, active, expected in [
        (0, False, 20), (1, True, 8), (2, False, 14), (3, False, 14), (3, True, 8),
        (2, True, 0), (1, False, 0), (0, True, 0), (9, False, 0),
    ]:
        trial = dict(base, bf_case=case, step_active=active)
        with scope(SimpleNamespace(**trial)):
            assert stop.get() == expected
            for edit in ({"capture_enabled": True}, {"bf_case": None}, {"step_active": None}):
                with scope(SimpleNamespace(**(trial | edit))):
                    assert stop.get() == 0
            assert stop.get() == expected
        assert stop.get() == 0
    for edit in ({"layers": {2}}, {"hook_point": "other"}):
        meta = dict(base, bf_case=3, step_active=True) | edit
        with scope(SimpleNamespace(**meta)):
            assert stop.get() == 0
    print("PASS scope and dispatch checks")


def rows_available(stop, n, rank):
    # At a new index source, either every token or just local tokens are indexed.
    span = (n + 3) // 4
    local = set(range(rank * span, min(n, (rank + 1) * span)))
    full = set(range(n))
    for layer in range(2, 20):
        needed = local if layer < stop else full
        if layer in (2, 8, 14):
            saved = needed
        if not needed <= saved:
            return False
    return True


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require assertions")
    dispatch(Path(sys.argv[1]))
    sizes = [204, 205, 206, 207, 208, 4095, 4096, 4097, 8192, 16192]
    for size, rank in product(sizes, range(4)):
        assert all(rows_available(stop, size, rank) for stop in (8, 14, 20))
        assert not rows_available(11, size, rank)
    print("PASS 120 simulated valid layouts and 40 negative controls")
